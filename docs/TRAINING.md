# Training Configuration and Reference Code

## Implementation map

| Purpose | Entry point |
|---|---|
| Korean adaptation of original voice | `scripts/train_voice_korean.py` |
| Separated-voice adaptation | `scripts/train_df_arena_separated_voice.py` |
| Full BEATs fine-tuning for music | `scripts/train_music_finetune.py` |
| Separated-accompaniment adaptation | `scripts/train_music_separation.py` |
| Presence-policy fitting | `scripts/fit_panns_for_presence.py` |
| Presence-policy evaluation | `scripts/evaluate_panns_for_presence.py` |

These entry points contain the training algorithms used for the final model. Shared data-loading, checkpoint, and training utilities are in `training_utils.py`, `training_state.py`, `voice_source_io.py`, and `presence_feature_io.py`. Input paths are based on the repository and `data/`.

## Reproduction scope

This code is a **reference implementation** for training new models with the same approach. It connects original voice, separated voice, original music, separated accompaniment, and presence training. Original data, intermediate initial checkpoints, per-file train/dev manifests, and feature arrays require separate preparation.

Training requires input manifests and initial assets consistent with source terms. Script paths and settings depend on the execution environment. Commands use paths relative to the repository root. Full training has not been rerun using this published layout.

## Original voice

The original-voice expert was adapted using KDFC, ASVspoof5, CtrSVDD, and InTheWild. The Korean sample ratio is 0.75. The last 4 SSL layers and backend are adapted, while BatchNorm statistics remain fixed. Training used frontend LR 3e-7, backend LR 1e-6, effective batch size 32, non-Korean replay teacher weight 0.5, and distillation temperature 2.0.

Selection prioritizes Korean clean dev EER while constraining non-Korean macro and individual-corpus degradation. The final selected epoch is 16. The stopping point was set manually; `configs/voice_original.json` summarizes the settings used. Runtime and stopping conditions for new training depend on available resources and validation results.

## Separated voice

This DF-Arena expert is adapted to HTDemucs-separated voice. Training used frontend/backend LR 1e-6, AdamW, weight decay 1e-4, effective batch size 40, DDP across two GPUs, and a sharded optimizer. Selection uses separated-voice dev EER, with loss as the tie-breaker. The final selected epoch is 14. Settings are in `configs/voice_separated.json`.

## Original music

Music training used 51,047 files: 48,494 train and 2,553 dev. Splitting accounted for original songs, tracks, artists, and exact source-hash relationships, while preserving the initial head's existing train/dev assignments. This does not establish removal of all near-duplicates or unknown source leakage.

Every training track is used once per epoch. Segments of 4 or 5 seconds are fitted to a 5-second input. Real and AI-generated examples receive MP3 compression, gain, and light-noise augmentation with equal probabilities. Training used BEATs maximum LR 1e-5, layer-wise decay 0.85, AASIST LR 5e-5, effective batch size 64, AdamW, and a cosine schedule. This was a single run with seed 42; the final selected epoch is 19.

The inference definition is in `model/music_finetune_model.py`; the training definition is in `scripts/music_finetune_model.py`. Original music and separated accompaniment use different weights.

## Separated accompaniment

The original-music expert was adapted to separated accompaniment. Selection uses the average of clean-music and separated-music EER, with loss as the tie-breaker. The final selected epoch is 11. The separated-accompaniment validation set contains 10,212 files. `records/final_expert_metrics.json` includes the selected expert's clean, separated, and condition-specific results.

## Data and distribution

The [data sources](DATA_SOURCES.md) document final sources, roles, and links. Training used public voice and music resources and Korean data. Music data includes FMA, FakeMusicCaps, and additional music collections. Final voice adaptation corpora are listed in the original-voice section above.

Datasets are not redistributed in this repository. Corpus names alone do not reproduce the same files or usage rights. Retraining requires source-specific terms, original manifests, and source-based splits.

Main source references: [ASVspoof5](https://github.com/asvspoof-challenge/asvspoof5), [FMA](https://github.com/mdeff/fma), [FakeMusicCaps](https://zenodo.org/records/15063698).

## Input paths and roles

| Path | Required input |
|---|---|
| `data/music_initialization/beats/` | Initial AASIST head, BEATs assets, and architecture settings for music fine-tuning |
| `data/voice_sources/` | Original-voice manifests preserving sources, speaker groups, and licenses |
| `data/source_mixtures/` | Voice lists for separation adaptation and source-license records |
| `data/presence_features/` | `FIT_ROWS.json`, `FEATURE_BACKBONE.json`, `arrays/train_p.npy`, `train_e.npy`, `dev_p.npy`, `dev_e.npy`, `policy_for_routing.json` |
| `runs/music_finetune/`, `runs/music_separation/`, `runs/voice_separation/`, `runs/panns_for_presence/` | Training outputs by role; excluded from GitHub |

The presence model fits PCA on train data, then selects voice and music heads on dev with source balancing. A routing policy is a separate initial input and can be extracted from the final asset JSON. Previously reviewed sets are marked separately as regression checks. Conditions for interpreting independent validation results are documented in the [evaluation conditions](RESULTS.md).

Weight-format names, JSON keys, and sampling seeds remain compatible with the final submission. Changing the silence fallback seed constant changes the CSV for identical inputs. Preserving these values is necessary for the same computation as the final submission.
