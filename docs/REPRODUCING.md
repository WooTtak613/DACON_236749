# Reproduction Guide

This guide describes the paths for exploring and running the model. Final weights are available in the [GitHub Release](https://github.com/WooTtak613/DACON_236749/releases/tag/final-model). The decision-flow example runs without weights.

| Goal | Required input | Starting point |
|---|---|---|
| Understand the final design and inference decisions | Code and NumPy | Example requiring neither weights nor a GPU |
| Run the final model on new audio | 9 final fine-tuned assets, audio, and a CUDA environment | Release download or ZIP restoration → hash checks → inference |
| Retrain with the same approach | Original data, group splits, initial weights, run configurations, and GPUs | Reference algorithms and settings; not a complete retraining package |

## 1. Setup

The following commands download the repository and prepare a Python 3.11 environment. Private-repository access requires permission.

```sh
git clone https://github.com/WooTtak613/DACON_236749.git
cd DACON_236749
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-test.txt
```

## 2. Routing and aggregation example

```sh
python3 examples/explain_decision.py
```

The example shows routing and scores in five scenarios.

| Scenario | Routing and aggregation behavior |
|---|---|
| Voice-only | Only the original-voice expert runs; unevaluated music fallback is excluded from the file maximum |
| Music-only | Only the original-music expert runs |
| Mixed | Both experts run after separation; the file probability is the maximum of the two evaluated components |
| Low presence probabilities | A single-component route is forced using the higher probability |
| Silence | No detector runs; file probability is 0.5 |

Expert values and waveform arrays are illustrative inputs. The example calls the actual decision and aggregation code in `script.py` and `model/silence_fallback.py` without loading neural networks. Its outputs explain routing and aggregation rather than model accuracy. Performance and competition scores are documented separately in the [results](RESULTS.md).

Source checks:

```sh
python3 tools/check_assets.py --source-only
python3 -m unittest discover -s tests -v
```

## 3. Final weights and real inference

Audio inference requires the CUDA, FFmpeg, and package environment described in the [running guide](RUNNING.md). With [GitHub CLI](https://cli.github.com/), `gh auth login` provides authentication for private-repository access. HTTPS downloads work without authentication once the repository is public.

```sh
python3 tools/download_assets.py
python3 tools/check_assets.py
python3 script.py --test-dir /path/to/audio --output output/submission.csv --device cuda
```

For a public repository without CLI transport, the download command is `python3 tools/download_assets.py --transport https`. Authentication tokens do not need to appear in code or command arguments. The default transport is `gh` when GitHub CLI is available, otherwise HTTPS.

Large voice checkpoints are split into chunks smaller than 2 GiB; other assets are single files. The tool verifies chunk sizes and SHA-256 from `assets/final_model_release.json` and complete-asset hashes from `assets/required_assets.json`. It restores model files directly without creating a combined ZIP. Temporary chunks are removed only for completed assets. Verified chunks from interrupted downloads are reused on retry; unrelated existing model and cache files are not overwritten. Downloads total approximately 10.33 GB, with approximately 20 GB of free disk space recommended.

The following commands restore only required assets from an existing final submission ZIP. Full extraction is unnecessary.

```sh
python3 tools/restore_assets.py --archive /path/to/submit.zip
python3 tools/check_assets.py
python3 script.py --test-dir /path/to/audio --output output/submission.csv --device cuda
```

`check_assets.py` verifies the size and SHA-256 of all 9 final assets. Public pretrained weights with matching filenames do not reproduce the final fine-tuned model. The fitted presence JSON is also a model asset.

## 4. Output checks and evaluation

```sh
python3 -m pip install pandas scikit-learn
python3 -m dacon236749.evaluate output/submission.csv
```

These commands check output IDs, columns, and probability ranges. The optional `--expected-ids sample_submission.csv` checks against an expected input ID list.

An independent labeled local set supports score computation as follows.

```sh
python3 -m dacon236749.evaluate output/submission.csv --labels /path/to/labels.csv
```

The label CSV uses the columns below. FAKE and PRESENT values are 0 or 1. File FAKE must agree with whether any present voice or music component is FAKE.

```text
ID,FILE_FAKE,VOICE_FAKE,MUSIC_FAKE,VOICE_PRESENT,MUSIC_PRESENT
```

Voice and music EER use rows where the corresponding component is actually present. Presence AUC requires both classes in the evaluation set. These scores describe the supplied local set, which differs from the official competition evaluation set.

## 5. Training with new data

The required inputs are listed below. Sources and settings are documented in the [data sources](DATA_SOURCES.md) and [training guide](TRAINING.md).

| Stage | Required inputs | Reference entry points | Outputs to inspect |
|---|---|---|---|
| Original music | Train/dev lists split by source and track groups; BEATs and initial AASIST head | `scripts/train_music_finetune.py` | Selected weights, dev EER, and best-checkpoint reload results |
| Mixture data | Original voice and music, source and speaker/singer groups, HTDemucs | `scripts/music_separation_data.py`, `scripts/df_voice_separation_data.py` | Mixture plans, separation manifests, and hashes |
| Separated accompaniment | Original-music training outputs; clean and separated data | `scripts/train_music_separation.py` | Weights selected by average dev EER across both inputs |
| Original voice | Original DF-Arena; Korean and non-Korean train/dev lists; run configuration | `scripts/train_voice_korean.py` | Weights prioritizing Korean EER within non-Korean degradation limits |
| Separated voice | Original DF-Arena; separated-voice train/dev lists; run configuration | `scripts/train_df_arena_separated_voice.py` | Weights selected by separated dev EER |
| Presence probabilities | Prepared Cnn14 feature arrays, FIT_ROWS, and routing JSON | `scripts/fit_panns_for_presence.py` | Train-only PCA, voice/music heads, and dev report |

Both voice trainers assume `torchrun --nproc_per_node=2`. `configs/voice_*.json` summarizes the final training method; these files are not executable run configurations with populated paths, hashes, and manifests. Trainer execution requires manifests, initial assets, and executable run configurations.

The minimum audio-manifest fields read by the voice trainers are `id,audio_path,frames,target_fake,corpus`. Evaluation `audio_path` values must refer to valid mono files at 16 kHz, and `frames` must match actual frame counts. A `target_fake` value of 1 indicates AI generation. Music preparation and separation tools additionally require source, track-group, original-hash, generator, and license fields; an arbitrary CSV is not interchangeable with the original manifest.

The voice, music, and presence training algorithms are provided as reference code. Complete original datasets, initial AASIST training weights, identical splits, and training run configurations require separate preparation. This code is a starting point for training on new data, not a package for reproducing the original training to identical numerical results.
