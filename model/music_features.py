"""Inference definitions exported from the existing submission."""


import importlib


import importlib.util


import sys


import types


from pathlib import Path


import torch


from torch import nn


import torch.nn.functional as F


import torchaudio


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_head(assets, dropout=.5):
    module = load_module('aasist_for_music', Path(__file__).resolve().parent / 'music_assets/AASIST_SSL.py')
    cfg = dict(filts=[70, [1,32], [32,32], [32,64], [64,64]],
               gat_dims=[64,32], pool_ratios=[.5,.7,.5,.5],
               temperatures=[2.,2.,100.,100.])
    model = module.Model(cfg)
    model.drop.p = dropout
    return model


class MusicRepresentationLoader(nn.Module):
    def __init__(self, kind, assets, device='cuda'):
        super().__init__()
        self.kind = kind
        # BEATs attention overflows in FP16; BF16 preserves its exponent range.
        self.amp_dtype = torch.float16 if kind == 'mert' else torch.bfloat16
        assets = Path(assets).resolve()
        if kind == 'mert':
            name = 'mert_source'
            package = types.ModuleType(name)
            package.__path__ = [str(assets / 'mert')]
            sys.modules[name] = package
            mod = importlib.import_module(name + '.modeling_MERT')
            config_mod = importlib.import_module(name + '.configuration_MERT')
            config = config_mod.MERTConfig.from_pretrained(assets / 'mert', local_files_only=True)
            config._attn_implementation = 'eager'
            self.model = mod.MERTModel.from_pretrained(assets / 'mert', config=config,
                                                       local_files_only=True)
            self.resample = torchaudio.transforms.Resample(16000,24000)
        elif kind == 'beats':
            # BEATs upstream uses absolute imports between its three source files.
            load_module('modules', Path(__file__).resolve().parent / 'music_assets/beats/modules.py')
            load_module('backbone', Path(__file__).resolve().parent / 'music_assets/beats/backbone.py')
            mod = load_module('beats_for_music', Path(__file__).resolve().parent / 'music_assets/beats/BEATs.py')
            checkpoint = torch.load(assets / 'beats/weights.pt', map_location='cpu', weights_only=False)
            cfg = mod.BEATsConfig(checkpoint['cfg'])
            assert not cfg.finetuned_model, 'Use representation pretraining checkpoint'
            self.model = mod.BEATs(cfg)
            self.model.load_state_dict(checkpoint['model'], strict=True)
            self.frequency_patches = 128 // cfg.input_patch_size
        else:
            raise ValueError(kind)
        self.requires_grad_(False)
        self.to(device)
        self.eval()

    def train(self, mode=True):
        # Parent training must never turn on SSL dropout/masking/layerdrop.
        return super().train(False)

    @torch.no_grad()
    def forward(self, wave16):
        assert wave16.ndim == 2 and wave16.shape[1] == 80000
        if self.kind == 'mert':
            x = self.resample(wave16)
            # MERT feature-extractor config: per-window zero mean/unit variance.
            x = (x - x.mean(-1,keepdim=True)) / torch.sqrt(x.var(-1,unbiased=False,keepdim=True)+1e-7)
            x = self.model(x, output_hidden_states=False).last_hidden_state
            # Fixed temporal pooling bounds cache size/GAT cost; no learned fusion.
            x = F.adaptive_avg_pool1d(x.transpose(1,2),96).transpose(1,2)
        else:
            x, _ = self.model.extract_features(wave16, padding_mask=None)
            b,n,d = x.shape
            assert n % self.frequency_patches == 0 and d == 768
            # Upstream flatten order is time-major, then frequency patch.
            x = x.reshape(b,n//self.frequency_patches,self.frequency_patches,d).mean(2)
        assert x.shape[-1] == 768 and torch.isfinite(x).all()
        return x.float()


def starts(length, window=80000):
    if length <= window:
        return [0]
    result = list(range(0,length-window+1,window))
    if result[-1]+window < length:
        result.append(length-window)
    return result


def pad_window(x):
    if len(x) == 0:
        raise ValueError('Empty audio')
    if len(x) < 80000:
        x = x.repeat((80000+len(x)-1)//len(x))
    return x[:80000]

