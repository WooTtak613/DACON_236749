# Training Data Sources

This document lists the data sources and their roles in training the final model, along with terms relevant to implementing the same approach. Audio is not redistributed; only sources and counts are documented. Pretrained-model sources are listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Voice AI detection

| Source | Role and provenance |
|---|---|
| KDFC | Korean adaptation for original and separated voice; local dev validation |
| [ASVspoof 5](https://zenodo.org/records/14498691) | Real and AI-generated speech; non-Korean replay and separation adaptation |
| [CtrSVDD](https://zenodo.org/records/10467648) | Real and AI-generated singing vocals; non-Korean replay and separation adaptation; the m4singer subset used for training |
| [InTheWild](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild) | Real and AI-generated speech in real-world conditions; non-Korean replay and separation adaptation |

Korean adaptation used a KDFC sample ratio of 0.75 with non-Korean replay. Singing vocals were treated as voice. Mixing and separation were preprocessing steps for training inputs; transformed CtrSVDD audio is not redistributed.

## Music AI detection

Music training used **51,047 files: 48,494 train / 2,553 dev**. The sources below actually appear in the final train/dev lists. The same music list supported original-music training and separated-accompaniment adaptation. Voice inputs mixed in to produce separated accompaniment came from ASVspoof 5 and CtrSVDD.

| Main sources | Purpose |
|---|---|
| [FMA](https://github.com/mdeff/fma), [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset), [JamendoMaxCaps](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps) | Real music; splits account for artist and track relationships |
| [FakeMusicCaps](https://zenodo.org/records/15063698) | Public generated music; MusicCaps prompts and metadata were used, but original MusicCaps audio was not collected |
| [AIME](https://huggingface.co/datasets/disco-eth/AIME), [HAIM](https://huggingface.co/datasets/mippia/HAIM), [Echoes](https://huggingface.co/datasets/Octavian97/Echoes) | Additional music sources and generator diversity |
| [MusicArena](https://huggingface.co/datasets/music-arena/music-arena-dataset), [MuseBench](https://huggingface.co/datasets/Anonymousv22222/MuseBench-part1) | Public generated music; MuseBench uses the text-only conditioning subset |
| [MinimaxMusic3](https://huggingface.co/datasets/AngelSoftware/minimax-music-3-dataset), [SunoCurated](https://huggingface.co/datasets/Kukedlc/suno-ai-music-dataset) | Additional public generated music |
| [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), [MusicNet](https://zenodo.org/records/5120004), [GuitarSet](https://zenodo.org/records/3371780), and others | Additional instrument and performance coverage |

Source counts, distribution links, and license wording checked during collection are in the [source summary JSON](../records/training_data_sources.json). FMA and Jamendo have track-specific terms rather than a single shared CC license. A public link alone does not grant unrestricted use or redistribution rights.

<details>
<summary>Final music file counts by source</summary>

| Source | Train | Dev |
|---|---:|---:|
| AIME | 3,659 | 191 |
| BachViolin_CC | 13 | 0 |
| BRID | 240 | 0 |
| Candombe | 12 | 0 |
| CCOM_HuQin_excerpts | 23 | 1 |
| Echoes | 655 | 46 |
| FMA_full | 3,503 | 189 |
| fma | 6,078 | 325 |
| fakemusiccaps | 7,778 | 396 |
| FourWayTabla | 60 | 0 |
| GuitarSet | 330 | 0 |
| GuitarTECHS_music | 11 | 0 |
| HAIM | 839 | 47 |
| Incompetech | 60 | 0 |
| JamendoMaxCaps | 11,520 | 626 |
| MAESTRO | 889 | 46 |
| MinimaxMusic3 | 82 | 5 |
| mshoxxDB | 10 | 0 |
| MTG | 539 | 40 |
| MUSAN | 6 | 0 |
| MuseBench_text_only | 6,439 | 327 |
| MusicArena | 5,428 | 300 |
| MusicNet | 114 | 3 |
| SunoCurated | 206 | 11 |

</details>

Splitting accounted for relationships between original songs, tracks, artists, and exact source/PCM hashes. Music with low estimated vocal presence was automatically screened; absence of vocals was not certified by exhaustive human listening. Processing included mono conversion at 16 kHz, segment extraction, codec/gain/noise augmentation, and HTDemucs separation. Music authenticity labels remain independent of voice authenticity.

## Voice and music presence

| Role | Sources |
|---|---|
| Final presence-head training and dev | [FSD50K](https://zenodo.org/records/4060432), [FLEURS](https://huggingface.co/datasets/google/fleurs), [Medley-solos-DB](https://zenodo.org/records/3464194), [VocalSet](https://zenodo.org/records/1442513), [NSynth](https://magenta.tensorflow.org/datasets/nsynth) |
| Features reused from initial presence and routing policies | ASVspoof 5, [GTSinger](https://github.com/AaronZ345/GTSinger), instrumental music, [ESC-50](https://github.com/karolpiczak/ESC-50), [MUSAN](https://www.openslr.org/17/) |
| Dev only | [OpenMIC](https://github.com/cosmir/openmic-2018) — excluded from final head fitting |
| Separately held-out validation | VocalSet singer and NSynth instrument ID splits; earlier NSynth corpus regression exposure is disclosed in the [results](RESULTS.md) |

NSynth was used to learn component presence. Synthesized instruments were not labeled music AI-FAKE simply because they were synthesized. MUSDB18 tracks recorded as Restricted were excluded from final presence-head fitting and dev selection. These sources concern task-specific adaptation, not a complete inventory of pretraining data for PANNs, BEATs, or DF-Arena.

## Reuse scope

The final weights support inference on new audio. New training requires inputs prepared under the applicable data terms and group splits. Audio and identical per-file train/dev manifests are not included, so reproducing the original training exactly requires additional preparation. Inputs and commands are described in the [training guide](TRAINING.md) and [reproduction guide](REPRODUCING.md).
