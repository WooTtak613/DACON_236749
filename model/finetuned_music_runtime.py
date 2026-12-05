"""Portable inference for the fully fine-tuned music encoder and AASIST."""
from contextlib import contextmanager
import json
from pathlib import Path
import numpy as np
import torch
import torchaudio
from music_features import starts, pad_window
from music_finetune_model import MusicFineTune


@contextmanager
def music_precision():
    # Match training numerics only while running music; restore voice settings.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                        deterministic=True, allow_tf32=True):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def encode_window(wave):
    wave = pad_window(torch.as_tensor(wave, dtype=torch.float32).cpu())
    bank = torchaudio.compliance.kaldi.fbank(
        wave.unsqueeze(0) * 2**15, num_mel_bins=128, sample_frequency=16000,
        frame_length=25, frame_shift=10)
    return (bank - 15.41663) / (2 * 6.55582)


class MusicDetector:
    def __init__(self, directory, device):
        directory = Path(directory).resolve()
        selected = json.loads((directory / 'selected.json').read_text())
        assert selected['format'] == 'music_ssl_full_finetune_v1'
        assert selected['kind'] == 'beats' and selected['encoder_finetuned']
        config = dict(kind='beats', assets=str(directory / 'assets'),
                      initial_head=str(directory / 'head.pt'),
                      architecture=selected['architecture'],
                      head_dropout=selected['dropout'])
        self.device = torch.device(device)
        self.batch_size = selected['inference_batch_size']
        # Keep the training model's parameter flags: disabling requires_grad
        # changes BF16 kernel numerics even in inference_mode. Forward methods
        # below disable autograd, so no gradients or optimizer are constructed.
        self.model = MusicFineTune(config).to(self.device).eval()

    @torch.inference_mode()
    def logits(self, banks):
        with music_precision():
            result = self.model(banks.to(self.device))
        if not torch.isfinite(result).all():
            raise RuntimeError('Nonfinite fine-tuned music logits')
        return result

    @torch.inference_mode()
    def score(self, audio16):
        wave = torch.as_tensor(np.asarray(audio16), dtype=torch.float32).cpu()
        if wave.ndim != 1 or not len(wave) or not torch.isfinite(wave).all():
            raise ValueError('Expected finite nonempty mono 16 kHz audio')
        offsets = starts(len(wave))
        margins = []
        for i in range(0, len(offsets), self.batch_size):
            banks = torch.stack([encode_window(wave[s:s+80000])
                                 for s in offsets[i:i+self.batch_size]])
            logits = self.logits(banks)
            margins.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        return float(np.mean(margins))
