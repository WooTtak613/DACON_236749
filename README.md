# DACON 236749 — Audio Deepfake Detection with Separate Voice and Music Experts

**Tae Gyeong Woo** · [우타끄 (@WooTtak613)](https://github.com/WooTtak613) · [wootk613@gmail.com](mailto:wootk613@gmail.com)

This repository presents an individual entry in the [DACON audio deepfake detection competition](https://dacon.io/competitions/official/236749/overview/description). It documents the reasoning behind the approach and provides the code, weights, and results of the **final submitted model**, together with procedures for running it on new audio.

## The task

An input can contain voice, music, or both. Singing vocals count as voice. If any voice or music component is AI-generated, the entire file is FAKE. Each file requires five predictions.

| Prediction | Question |
|---|---|
| File AI-generation probability | Is any present component AI-generated? |
| Voice and music AI-generation probabilities | Is each component AI-generated? |
| Voice and music presence probabilities | Is each component actually present? |

## How the problem was divided

The approach treats **component presence**, **AI generation**, and **detector input** as separate decisions.

| Design question | Final design and rationale |
|---|---|
| Which detector should run? | PANNs selects voice-only, music-only, or mixed routing. HTDemucs separates components only in the mixed route. |
| How is AI-generated music detected? | Representations from multiple BEATs layers feed AASIST, with both models fine-tuned together. |
| Can the same model handle separated audio? | Separate experts handle original voice, original music, separated voice, and separated accompaniment to account for differences between original and separated inputs. |
| How can Korean adaptation retain performance on other speech? | Korean sampling is combined with non-Korean replay. Model selection constrains non-Korean EER degradation. |
| Does better presence prediction guarantee better routing? | Submitted presence probabilities and detector routing use separate policies. ROC-AUC and decisions at a fixed threshold are different objectives. |
| How do component scores become a file score? | Segment logits are averaged before sigmoid. The file score is the maximum probability among components actually evaluated. |

The rationale and code references are in the [design process](docs/DESIGN_PROCESS.md). Calculations, window lengths, and silence handling are in the [method](docs/METHOD.md).

```mermaid
flowchart TD
    A[Input audio] --> P[PANNs Cnn14]
    P --> C[panns_for_presence: Submitted presence probabilities]
    P --> R[panns_for_routing: Detector routing]
    R -->|Voice-only| V[Original voice DF-Arena]
    R -->|Music-only| M[Original music BEATs + AASIST]
    R -->|Mixed| S[HTDemucs separation]
    S --> SV[Separated voice DF-Arena]
    S --> SM[Separated accompaniment BEATs + AASIST]
    V --> F[Max probability of evaluated components]
    M --> F
    SV --> F
    SM --> F
    F --> O[submission.csv]
    C --> O
```

## Results

**Individual entry · Final rank 44 · Total score 0.85521 · ADS 0.83998 · CPS 0.99233**

The individual entry finished at rank 44. The scores above are the final competition results confirmed by the author.

The following **local dev EER** values were recorded during expert selection. Each expert uses a different validation set, so these are individual validation results rather than a direct comparison between models.

| Final expert | Evaluation files | Dev EER ↓ |
|---|---:|---:|
| Original voice | 8,000 | 0.375% |
| Separated voice | 3,200 | 3.000% |
| Original music | 2,553 | 0.471% |
| Separated accompaniment | 10,212 | 4.407% |

The presence policy was evaluated separately on 1,505 inputs, yielding voice AUC **0.997563** and music AUC **0.990038**. This is a narrow-domain split by VocalSet singer and NSynth instrument ID. NSynth instruments had appeared in an earlier corpus regression check.

Before submission, the model ran without network access on an RTX 3090 using 10 inputs covering WAV, MP3, FLAC, 4–60 seconds, mono, and stereo. These checks covered format handling, asset loading, and the output contract. Evaluation conditions and detailed numbers are in the [results](docs/RESULTS.md).

## Training data

Voice adaptation used KDFC, ASVspoof 5, CtrSVDD, and InTheWild. Music training used FMA, FakeMusicCaps, and additional public music and performance sources. Presence prediction used separate speech, singing, instrument, and environmental-sound sources. The [data sources](docs/DATA_SOURCES.md) document their roles, links, and final music source counts. Dataset audio is not redistributed.

## Reproduction paths

### 1. Decision flow without weights

The following commands run from the repository root in a Python 3.11 environment.

```sh
python3 -m pip install -r requirements-test.txt
python3 examples/explain_decision.py
python3 tools/check_assets.py --source-only
python3 -m unittest discover -s tests -v
```

The example exposes the inference flow without loading weights. It calls the actual routing, score aggregation, and fallback code, using illustrative expert outputs and input arrays. **Its output values are examples, not final neural-network predictions or a performance evaluation.** It shows which experts run for voice-only, music-only, mixed, and silent inputs.

### 2. Inference with the final model

The [final-model Release](https://github.com/WooTtak613/DACON_236749/releases/tag/final-model) provides **9 assets**, including the final fine-tuned weights and presence policy. A private repository requires access permission and `gh auth login`. A public repository supports unauthenticated downloads with `--transport https`.

```sh
python3 tools/download_assets.py
python3 tools/check_assets.py
python3 script.py --test-dir /path/to/audio --output output/submission.csv --device cuda
```

Inference requires the CUDA, FFmpeg, and package environment described in the [running guide](docs/RUNNING.md). The downloader verifies SHA-256 for both chunks and reconstructed assets. If an existing file differs, it preserves that file and stops. After reconstruction, temporary chunks for completed assets are removed to avoid duplication. No additional combined ZIP is created. Downloads total approximately 10.33 GB; approximately 20 GB of free disk space is recommended for reconstruction and temporary files. The [license notices](THIRD_PARTY_NOTICES.md) cover conditions including research and non-commercial use of DF-Arena-derived weights.

The [reproduction guide](docs/REPRODUCING.md) also covers selective asset restoration from an existing final submission ZIP.

### 3. Training on new data

The settings and reference code in the [training guide](docs/TRAINING.md) provide a starting point for implementing the same approach on new data. Original datasets, split manifests, initial checkpoints, and executable run configurations require separate preparation. The [reproduction guide](docs/REPRODUCING.md) lists inputs, commands, and outputs for each stage.

## Reading order

1. [Design process](docs/DESIGN_PROCESS.md): reasons behind the architecture
2. [Results](docs/RESULTS.md): outcomes and scope of validation
3. [Reproduction](docs/REPRODUCING.md): code exploration → asset preparation → inference → training
4. [Method](docs/METHOD.md) · [Training](docs/TRAINING.md) · [Running](docs/RUNNING.md)
5. [Data sources](docs/DATA_SOURCES.md) · [Attribution and licenses](THIRD_PARTY_NOTICES.md)

For a walkthrough of the code, [`script.py`](script.py) shows how each file is routed and scored. The [decision example](examples/explain_decision.py) illustrates that logic without weights. The [training guide](docs/TRAINING.md#implementation-map) links each expert to its training script.

## Contributions and attribution

The starting point was the competition baseline's audio processing, DF-Arena, PANNs, and HTDemucs components. The added components are BEATs + AASIST music detection, adaptation for original and separated components, Korean replay training and model selection, separate presence and routing policies, and final inference aggregation. Upstream sources and original licenses are preserved in the [attribution notices](THIRD_PARTY_NOTICES.md).

Modules use purpose-based names such as `panns_for_presence`, `panns_for_routing`, `music_features`, and `music_architecture`. The repository focuses on materials needed to understand and run the final model. Data and weights remain subject to [their source terms](THIRD_PARTY_NOTICES.md).
