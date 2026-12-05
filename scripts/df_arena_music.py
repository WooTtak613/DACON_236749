"""Batched DF-Arena fine-tuning adapter; original assets remain untouched."""
import os
import sys
from pathlib import Path
import torch
from torch import nn


def should_stop(progress, config):
    return (progress['epoch'] > config['min_epochs']
        and progress['bad_epochs'] >= config['patience']
        and progress['best'] is not None
        and progress['best']['dev']['eer'] < config['early_stop_requires_best_eer_below'])


class BatchedDFArena(nn.Module):
    def __init__(self, official):
        super().__init__()
        self.backbone = official.backbone

    def forward(self, wave):
        b = self.backbone
        states = b.ssl_model(wave).hidden_states
        pooled, full = b.get_attenF1D(states)
        weights = b.sig(b.fc0(pooled)).unsqueeze(-1)
        full = (full * weights).sum(dim=1)
        full = b.selu(b.first_bn(full.unsqueeze(1))).squeeze(1)
        return b.conformer(full)[0]


def load_model(directory):
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory.parent))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing
    previous = Path.cwd()
    os.chdir(directory)
    try:
        official, info = DF_Arena_1B_Antispoofing.from_pretrained(
            str(directory), local_files_only=True, low_cpu_mem_usage=True,
            output_loading_info=True)
    finally:
        os.chdir(previous)
    assert all(not info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')), info
    assert official.config.label2id == {'bonafide': 1, 'spoof': 0}
    return BatchedDFArena(official), official


def parameter_groups(model, lr=1e-6):
    front, back = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert name == 'backbone.conformer.positional_emb', name
            continue
        (front if name.startswith('backbone.ssl_model.') else back).append(param)
    assert front and back
    return [dict(params=front, lr=lr, name='frontend'),
            dict(params=back, lr=lr, name='backend')]


class RankBatches:
    """Partition each identical global balanced batch without padding or dropping."""
    def __init__(self, sampler, rank, world, start_step=0):
        assert sampler.batch_size % world == 0
        self.sampler, self.rank, self.world, self.start_step = sampler, rank, world, start_step

    def __len__(self):
        return len(self.sampler) - self.start_step

    def __iter__(self):
        for step, batch in enumerate(self.sampler):
            if step >= self.start_step:
                yield batch[self.rank::self.world]
