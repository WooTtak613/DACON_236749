"""File-independent frozen-PANNs voice scoring and separate routing gates.

This policy supplies the probabilities used to choose the final detector route.
"""
import json
from pathlib import Path
import numpy as np


def temporal_starts(audio_length, window=64600):
    """Keep all legacy windows and bridge their boundaries; include the tail."""
    if audio_length <= 0 or window <= 0:
        raise ValueError('Audio and window must be nonempty')
    last = max(0, audio_length-window)
    legacy = list(range(0, last+1, window))
    if legacy[-1] != last:
        legacy.append(last)
    starts = sorted(set(legacy + [(a+b)//2 for a,b in zip(legacy,legacy[1:])]))
    return starts, np.isin(starts, legacy)


def iter_panns_batches(audio, official, batch_size=4, temporal=False, bridges_only=False):
    """Bound segment storage by batch size, independently of recording length."""
    import librosa
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if temporal:
        starts, mask = temporal_starts(len(audio), official.SEGMENT_SAMPLES)
        if bridges_only:
            starts=[s for s,old in zip(starts,mask) if not old]
            mask=np.zeros(len(starts),dtype=bool)
    else:
        if bridges_only:
            raise ValueError('Bridge selection requires temporal windows')
        starts = official.get_segment_starts(len(audio))
        mask = np.ones(len(starts), dtype=bool)
    for at in range(0, len(starts), batch_size):
        segments = [librosa.resample(official.extract_segment(audio,s),
                    orig_sr=official.AUDIO_SAMPLE_RATE, target_sr=official.PANNS_SAMPLE_RATE,
                    res_type='soxr_hq') for s in starts[at:at+batch_size]]
        yield np.stack(segments), mask[at:at+batch_size]


class PANNsForRouting:
    def __init__(self, config):
        self.config = config
        self.kind = config['kind']
        self.temporal = config.get('temporal')
        if self.temporal:
            if self.kind != 'embedding' or self.score_mode_invalid(config):
                raise ValueError('Temporal policy requires a guarded embedding head')
            for key in ['voice_offset','music_offset','length_penalty']:
                if not np.isfinite(self.temporal[key]) or self.temporal[key] < 0:
                    raise ValueError('Invalid temporal calibration')
            if self.temporal.get('evidence_mode','continuous') not in {'continuous','decision_floor'}:
                raise ValueError('Unknown temporal evidence mode')
        self.score_mode = config.get('score_mode', 'max')
        self.head_logit_offset = float(config.get('head_logit_offset', 0.))
        if not np.isfinite(self.head_logit_offset):
            raise ValueError('Invalid decision offset')
        if self.score_mode not in {'max','head'}:
            raise ValueError('Unknown voice score mode')
        if self.kind not in {'routing_only', 'semantic', 'embedding'}:
            raise ValueError('Unknown presence policy')
        self.voice_threshold = float(config['voice_threshold'])
        self.music_threshold = float(config.get('music_threshold', .5))
        if not all(np.isfinite(v) and 0 < v <= 1 for v in [self.voice_threshold, self.music_threshold]):
            raise ValueError('Thresholds must be in (0, 1]')
        self.voice_indices = np.asarray(config['voice_indices'], dtype=int)
        self.music_indices = np.asarray(config['music_indices'], dtype=int)
        if self.kind != 'routing_only':
            self.mean = np.asarray(config['mean'], dtype=np.float64)
            self.scale = np.asarray(config['scale'], dtype=np.float64)
            self.coef = np.asarray(config['coef'], dtype=np.float64)
            self.intercept = float(config['intercept'])
            if self.mean.shape != self.scale.shape or self.mean.shape != self.coef.shape:
                raise ValueError('Inconsistent classifier dimensions')
            if not all(np.isfinite(x).all() for x in [self.mean, self.scale, self.coef]) or not np.isfinite(self.intercept) or np.any(self.scale <= 0):
                raise ValueError('Invalid classifier parameters')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def score_mode_invalid(config):
        return config.get('score_mode','max') != 'max' or config['voice_threshold'] != .5

    def score(self, clipwise, embeddings=None, legacy_mask=None):
        if not self.temporal:
            return self._score_base(clipwise, embeddings)
        p=np.asarray(clipwise);e=np.asarray(embeddings)
        mask=np.asarray(legacy_mask)
        if mask.dtype != np.bool_ or mask.shape != (len(p),) or not mask.any():
            raise ValueError('Temporal scoring requires the legacy window mask')
        # Validate every window, including new overlapping windows.
        self._score_base(p,e)
        voice,music=self._score_base(p[mask],e[mask])
        penalty=self.temporal['length_penalty']*np.log(len(p))
        local_logits=((e-self.mean)/self.scale)@self.coef+self.intercept
        z=float(local_logits.max())-self.temporal['voice_offset']-penalty
        local_voice=float(np.exp(-np.logaddexp(0.,-z)))
        local_music=float(p[:,self.music_indices].max())
        q=np.clip(local_music,1e-7,1-1e-7)
        z=np.log(q)-np.log1p(-q)-self.temporal['music_offset']-penalty
        local_music=float(np.exp(-np.logaddexp(0.,-z)))
        if self.temporal.get('evidence_mode')=='decision_floor':
            # Local evidence is a detection safeguard, not a replacement for
            # globally estimated confidence. Keep every confident global score.
            local_voice=.5 if local_voice>=.5 else 0.
            local_music=.5 if local_music>=.5 else 0.
        voice=max(voice,local_voice)
        music=max(music,local_music)
        return voice,music

    def _score_base(self, clipwise, embeddings=None):
        """Aggregate segments from exactly one file; never across files."""
        p = np.asarray(clipwise)
        if p.ndim != 2 or len(p) == 0 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Expected finite segment-by-class probabilities')
        tags = p.max(axis=0)
        voice = float(tags[self.voice_indices].max())
        music = float(tags[self.music_indices].max())
        if self.kind == 'semantic':
            x = np.clip(tags[self.voice_indices], 1e-5, 1-1e-5)
            x = np.log(x) - np.log1p(-x)
        elif self.kind == 'embedding':
            e = np.asarray(embeddings)
            if e.ndim != 2 or e.shape[0] != p.shape[0] or not np.isfinite(e).all():
                raise ValueError('Expected one finite embedding per segment')
            x = e.mean(axis=0)
        if self.kind != 'routing_only':
            if x.shape != self.mean.shape:
                raise ValueError('Classifier feature dimension differs')
            z = ((x-self.mean)/self.scale) @ self.coef + self.intercept - self.head_logit_offset
            head = float(np.exp(-np.logaddexp(0., -z)))
            voice = max(voice, head) if self.score_mode == 'max' else head
        return voice, music

    def choose_route(self, voice, music):
        if not all(np.isfinite(v) and 0 <= v <= 1 for v in [voice, music]):
            raise ValueError('Invalid presence probabilities')
        if voice >= self.voice_threshold and music < self.music_threshold:
            return 'voice_only'
        if music >= self.music_threshold and voice < self.voice_threshold:
            return 'music_only'
        return 'mixed'


def score_files(files, official, device, model_dir, policy, batch_size=4, diagnostics=None):
    import gc
    import sys
    import torch
    model_dir = Path(model_dir)
    import hashlib
    for key, relative in [('frozen_checkpoint_sha256','panns/Cnn14_mAP=0.431.pth'),
                          ('class_labels_sha256','panns/class_labels_indices.csv')]:
        if key in policy.config:
            h=hashlib.sha256()
            with (model_dir/relative).open('rb') as f:
                for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
            if h.hexdigest()!=policy.config[key]:
                raise ValueError('Policy does not match PANNs assets: '+relative)
    if policy.config.get('preprocessing',{}).get('window_samples',64600)!=official.SEGMENT_SAMPLES:
        raise ValueError('Policy does not match segmentation')
    sys.path.insert(0, str(model_dir))
    from panns_impl.models import Cnn14
    model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320,
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    checkpoint = torch.load(model_dir/'panns/Cnn14_mAP=0.431.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.to(device).eval()
    scores = {}
    with torch.inference_mode():
        for path in files:
            if path.stem in scores:
                raise ValueError('Duplicate file ID')
            audio=official.load_audio(path)
            probs = []; embeddings = []; masks=[]
            def infer(batches):
                for segments,mask in batches:
                    pred = model(torch.from_numpy(segments).to(device), None)
                    probs.append(pred['clipwise_output'].cpu().numpy())
                    masks.append(mask)
                    if policy.kind == 'embedding':
                        embeddings.append(pred['embedding'].cpu().numpy())
            adaptive=bool(policy.temporal and policy.temporal.get('evidence_mode')=='decision_floor')
            infer(iter_panns_batches(audio,official,batch_size,bool(policy.temporal) and not adaptive))
            skipped=False
            if adaptive:
                global_scores=policy._score_base(np.concatenate(probs),np.concatenate(embeddings))
                # All legacy windows, including the tail, have already run.
                # The decision floor cannot change two globally positive scores.
                skipped=all(s>=.5 for s in global_scores)
                if not skipped:
                    infer(iter_panns_batches(audio,official,batch_size,True,bridges_only=True))
            scores[path.stem] = policy.score(np.concatenate(probs), np.concatenate(embeddings) if embeddings else None,
                                            np.concatenate(masks))
            if diagnostics is not None:
                diagnostics[path.stem]=dict(samples=len(audio),sample_rate=official.AUDIO_SAMPLE_RATE,
                    windows_processed=sum(len(p) for p in probs),legacy_windows=int(np.concatenate(masks).sum()),
                    last_window_start=max(0,len(audio)-official.SEGMENT_SAMPLES),
                    full_audio_covered=True,temporal_enabled=bool(policy.temporal),bridge_pass_skipped=skipped)
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return scores
