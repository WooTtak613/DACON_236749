"""Per-audio deterministic neutral scores for components skipped as silence."""
import hashlib
import numpy as np

MEAN = 0.5
STD = 0.05 / 1.959963984540054


def spectrum_digest(audio):
    """Fingerprint the original 16 kHz mono audio, independent of file/order."""
    audio = np.asarray(audio, dtype=np.float64).reshape(-1)
    if not np.isfinite(audio).all():
        raise ValueError('Nonfinite fallback seed audio')
    magnitude = np.abs(np.fft.rfft(audio)) if audio.size else np.zeros(1)
    magnitude /= max(float(magnitude.max()), 1e-30)
    # Quantization removes insignificant floating-point spectrum differences.
    bins = np.rint(magnitude * 1_000_000).astype('<u4')
    h = hashlib.sha256(b'v5_2-silence-spectrum-v1-16000Hz')
    h.update(int(audio.size).to_bytes(8, 'little'))
    h.update(bins.tobytes())
    return h.digest()


def neutral_probability(digest, component):
    if component not in ('voice', 'music'):
        raise ValueError(component)
    seed = int.from_bytes(hashlib.sha256(digest + component.encode('ascii')).digest()[:16], 'little')
    rng = np.random.Generator(np.random.PCG64(seed))
    return float(np.clip(rng.normal(MEAN, STD), 0.0, 1.0))

