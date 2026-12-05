"""Inference definitions exported from the existing submission."""


from contextlib import contextmanager


import torch


from torch import nn


from torch.nn import functional as F


from music_features import MusicRepresentationLoader, load_head


def validate_architecture(config):
    assert config['version'] == 'v2_1'
    layers = config['layers']
    assert layers == [4, 8, 12]
    assert config['temporal_bins'] == 96, 'Expected temporal resolution'
    assert config['pooling'] == 'mean_std'
    return config


class ArchitectureHead(nn.Module):
    def __init__(self, assets, config, dropout=.5):
        super().__init__()
        self.architecture = validate_architecture(dict(config))
        self.aasist = load_head(assets, dropout)
        self.layer_logits = nn.Parameter(torch.zeros(len(config['layers'])))
        # Keep the graph size at 128 projected channels; do not widen the GAT.
        self.aasist.input_norm = nn.LayerNorm(1536)
        self.aasist.input_projection = nn.Linear(1536, 128)

    def forward(self, features):
        assert features.ndim == 5 and features.shape[1] == len(self.architecture['layers'])
        weights = self.layer_logits.softmax(0).view(1, -1, 1, 1, 1)
        mixed = (features * weights).sum(1)
        x = torch.cat((mixed[:, 0], mixed[:, 1]), dim=-1)
        return self.aasist(x.float())

    def layer_weights(self):
        weights = self.layer_logits.detach().softmax(0).cpu().tolist()
        return dict(zip(map(str, self.architecture['layers']), weights))

