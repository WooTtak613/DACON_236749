"""Offline audio inference with separate presence and routing policies."""
import argparse
import csv
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
sys.dont_write_bytecode = True
MODEL = Path(__file__).resolve().parent / 'model'
sys.path.insert(0, str(MODEL))

import numpy as np
import torch
import audio_runtime as audio_io
from panns_for_presence import PANNsForPresence, score_files
from silence_fallback import spectrum_digest, neutral_probability

COLUMNS = ['ID', 'FILE_FAKE_PROB', 'VOICE_FAKE_PROB', 'MUSIC_FAKE_PROB',
           'VOICE_PRESENT_PROB', 'MUSIC_PRESENT_PROB']


class DualPresence(PANNsForPresence):
    def score(self, clipwise, embeddings=None, legacy_mask=None):
        return dict(for_presence=super().score(clipwise, embeddings, legacy_mask),
                    for_routing=self.for_routing.score(clipwise, embeddings, legacy_mask))


def choose_route(voice, music, voice_threshold=.5, music_threshold=.5):
    if not all(np.isfinite(p) and 0 <= p <= 1 for p in (voice, music)):
        raise ValueError('Invalid routing probabilities')
    has_voice, has_music = voice >= voice_threshold, music >= music_threshold
    forced = not has_voice and not has_music
    if forced:
        # A tie is deterministic and selects voice only.
        has_voice, has_music = voice >= music, music > voice
    route = 'mixed' if has_voice and has_music else ('voice_only' if has_voice else 'music_only')
    return route, forced


def probability(logit):
    return float(np.exp(-np.logaddexp(0., -logit)))


def resolve_inputs(test_dir, sample_path):
    if test_dir is None:
        candidates = [Path(p) for p in ('data/test', 'open/data/test', 'open/test', 'open', 'data')]
        valid = [p for p in candidates if p.is_dir() and any(
            f.is_file() and f.suffix.lower() in audio_io.SUPPORTED_AUDIO_EXTENSIONS for f in p.iterdir())]
        if len(valid) != 1:
            raise ValueError('Specify --test-dir; expected exactly one audio directory')
        test_dir = valid[0]
    files = audio_io.find_audio_files(test_dir)
    if sample_path is None:
        sample_path = next((p for p in (test_dir.parent / 'sample_submission.csv',
                                        test_dir / 'sample_submission.csv') if p.is_file()), None)
    if sample_path is not None:
        _, rows = audio_io.read_sample_submission(sample_path)
        files = audio_io.order_audio_files(files, rows)
    return files


class Components:
    def __init__(self, device, voice_threshold=.5, music_threshold=.5):
        self.device = device
        self.thresholds = voice_threshold, music_threshold
        self.voices = {}
        self.music = {}
        self.separator = None

    def load_voice(self, kind):
        from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing
        directory = MODEL / ('df_arena_1b' if kind == 'voice_only' else 'df_arena_separated')
        previous = Path.cwd()
        os.chdir(MODEL / 'df_arena_1b')
        try:
            model, info = DF_Arena_1B_Antispoofing.from_pretrained(
                str(directory), local_files_only=True, low_cpu_mem_usage=True,
                output_loading_info=True)
        finally:
            os.chdir(previous)
        if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError('Voice checkpoint does not match inference architecture: ' + str(info))
        return model.to(self.device).eval()

    @torch.inference_mode()
    def voice(self, audio, kind):
        if kind not in ('voice_only', 'separated_voice'):
            raise ValueError(kind)
        if audio_io.calculate_rms(audio) < audio_io.SILENCE_RMS:
            return None
        if kind not in self.voices:
            self.voices[kind] = self.load_voice(kind)
        model = self.voices[kind]
        fake, real = int(model.config.label2id['spoof']), int(model.config.label2id['bonafide'])
        margins = []
        for start in audio_io.get_segment_starts(len(audio)):
            segment = torch.from_numpy(audio_io.extract_segment(audio, start)).to(self.device)
            logits = model(input_values=segment)['logits'].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite voice logits')
            margins.append(float(logits[0, fake] - logits[0, real]))
        return float(np.mean(margins))

    def music_score(self, audio, kind):
        if kind not in ('music_only', 'separated_music'):
            raise ValueError(kind)
        if audio_io.calculate_rms(audio) < audio_io.SILENCE_RMS:
            return None
        if kind not in self.music:
            from finetuned_music_runtime import MusicDetector
            directory = 'original_music' if kind == 'music_only' else 'separated_music'
            self.music[kind] = MusicDetector(MODEL / directory, self.device)
        return self.music[kind].score(audio)

    def separate(self, path):
        if self.separator is None:
            self.separator = audio_io.load_htdemucs_model().to(self.device)
        return audio_io.separate_voice_and_music(path, self.separator, self.device)

    def predict(self, path, presence):
        for_presence, for_routing = presence['for_presence'], presence['for_routing']
        route, forced = choose_route(*for_routing, *self.thresholds)
        audio = audio_io.load_audio(path)
        margins = dict(voice=None, music=None)
        if audio_io.calculate_rms(audio) >= audio_io.SILENCE_RMS:
            if route == 'voice_only':
                margins['voice'] = self.voice(audio, 'voice_only')
            elif route == 'music_only':
                margins['music'] = self.music_score(audio, 'music_only')
            else:
                voice, music = self.separate(path)
                margins['voice'] = self.voice(voice, 'separated_voice')
                margins['music'] = self.music_score(music, 'separated_music')
        missing = [kind for kind, value in margins.items() if value is None]
        digest = spectrum_digest(audio) if missing else None
        scores = {}
        for kind, value in margins.items():
            if value is not None and not np.isfinite(value):
                raise RuntimeError('Nonfinite component margin')
            scores[kind] = neutral_probability(digest, kind) if value is None else probability(value)
        evaluated = [scores[kind] for kind, value in margins.items() if value is not None]
        row = dict(zip(COLUMNS, [path.stem, max(evaluated) if evaluated else .5,
                               scores['voice'], scores['music'], *for_presence]))
        if not all(np.isfinite(row[k]) and 0 <= row[k] <= 1 for k in COLUMNS[1:]):
            raise RuntimeError('Invalid prediction')
        return row, dict(ID=path.stem, route=route, forced_single=forced,
                         routing_probabilities=list(for_routing), presence_probabilities=list(for_presence),
                         voice_logit=margins['voice'], music_logit=margins['music'],
                         fallback_components=missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-dir', type=Path)
    parser.add_argument('--sample-submission', type=Path)
    parser.add_argument('--output', type=Path, default=Path('output/submission.csv'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cuda-memory-fraction', type=float, default=.9)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
    files = resolve_inputs(args.test_dir, args.sample_submission)
    policy = DualPresence.load(MODEL / 'panns/policy_for_presence.json')
    presence = score_files(files, audio_io, device, MODEL, policy)
    components = Components(device, policy.for_routing.voice_threshold, policy.for_routing.music_threshold)
    rows = []
    for i, path in enumerate(files, 1):
        row, detail = components.predict(path, presence[path.stem])
        rows.append(row)
        print('Components', i, '/', len(files), detail['route'], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(args.output)
    print('Saved', len(rows), 'predictions to', args.output, flush=True)


if __name__ == '__main__':
    main()
