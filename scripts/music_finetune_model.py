"""Differentiable BEATs -> layer-mixture AASIST with layer-wise learning rates."""
from contextlib import contextmanager
from pathlib import Path
import re
import torch
from torch import nn
from torch.nn import functional as F
from music_features import MusicRepresentationLoader
from music_architecture import ArchitectureHead

FORMAT = 'music_ssl_full_finetune_v1'


@contextmanager
def capture(modules, transpose):
    hidden, handles = {}, []
    try:
        for index in (4, 8):
            def hook(module, args, output, index=index):
                x = output[0] if isinstance(output, (tuple, list)) else output
                hidden[index] = (x.transpose(0, 1) if transpose else x).clone()
            handles.append(modules[index-1].register_forward_hook(hook))
        yield hidden
    finally:
        for handle in handles:
            handle.remove()


def moments(x, kind, bins=96, frequency_patches=8):
    x = x.float()
    if kind == 'mert':
        x = x.transpose(1, 2)
        mean = F.adaptive_avg_pool1d(x, bins)
        var = F.adaptive_avg_pool1d(x.square(), bins) - mean.square()
        return torch.stack((mean.transpose(1, 2), var.clamp_min(1e-5).sqrt().transpose(1, 2)), 1)
    b,n,d = x.shape
    assert n % frequency_patches == 0
    x = x.reshape(b, n//frequency_patches, frequency_patches, d)
    return torch.stack((x.mean(2), x.var(2, unbiased=False).clamp_min(1e-5).sqrt()), 1)


class TrainableEncoder(nn.Module):
    def __init__(self, kind, assets):
        super().__init__()
        loaded = MusicRepresentationLoader(kind, assets, 'cpu')
        self.kind = kind
        self.model = loaded.model.requires_grad_(True)
        if kind == 'mert':
            self.resample = loaded.resample
            self.model.config.apply_spec_augment = False
            self.model.config.layerdrop = 0.
            self.model.encoder.config.layerdrop = 0.
            if hasattr(self.model, 'masked_spec_embed'):
                self.model.masked_spec_embed.requires_grad_(False)
        else:
            self.frequency_patches = loaded.frequency_patches
            self.model.encoder.layerdrop = 0.
            self.model.encoder.layer_wise_gradient_decay_ratio = 1.

    def forward(self, audio):
        with capture(self.model.encoder.layers, self.kind=='beats') as hidden:
            if self.kind == 'mert':
                assert audio.ndim == 2 and audio.shape[-1] == 80000
                x = self.resample(audio)
                x = (x-x.mean(-1,keepdim=True))/torch.sqrt(x.var(-1,unbiased=False,keepdim=True)+1e-7)
                final = self.model(x, output_hidden_states=False).last_hidden_state
            else:
                # CPU workers compute the unchanged Kaldi fbank before transfer.
                # Waveform input remains supported for inference callers.
                fbank = self.model.preprocess(audio) if audio.ndim == 2 else audio
                assert fbank.ndim == 3 and fbank.shape[-1] == 128
                x = self.model.patch_embedding(fbank.unsqueeze(1))
                x = x.reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
                x = self.model.layer_norm(x)
                if self.model.post_extract_proj is not None:
                    x = self.model.post_extract_proj(x)
                final, _ = self.model.encoder(self.model.dropout_input(x), padding_mask=None)
            hidden[12] = final
            features = torch.stack([moments(hidden[i], self.kind, frequency_patches=getattr(self,'frequency_patches',8))
                                    for i in (4,8,12)], 1)
        return features


class MusicFineTune(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = TrainableEncoder(config['kind'], Path(config['assets']))
        self.head = ArchitectureHead(Path(config['assets']), config['architecture'], config['head_dropout'])
        self.head.load_state_dict(torch.load(config['initial_head'], map_location='cpu', weights_only=True), strict=True)

    def forward(self, audio):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=audio.is_cuda):
            features = self.encoder(audio)
        # FP32 moment pooling and AASIST keep low-variance and graph operations stable.
        return self.head(features.float())[1].float()


def parameter_groups(model, config):
    groups = {}
    for name,p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('head.'):
            lr = config['head_lr']
            depth = 'head'
        else:
            match = re.search(r'encoder\.model\.encoder\.layers\.(\d+)\.', name)
            depth = int(match[1])+1 if match else 0
            if 'encoder.model.encoder.layer_norm.' in name:
                depth=12
            lr = config['encoder_lr'] * config['layer_lr_decay']**(12-depth)
        wd = 0. if p.ndim < 2 or name.endswith('.bias') or 'norm' in name.lower() else config['weight_decay']
        key=(depth,lr,wd)
        groups.setdefault(key,[]).append(p)
    return [dict(params=params,lr=lr,initial_lr=lr,weight_decay=wd,depth=str(depth))
            for (depth,lr,wd),params in groups.items()]
