# Attribution and Licenses

The competition baseline's input processing, PANNs, HTDemucs, and DF-Arena served as the starting point. Music detection, component-specific adaptation, presence policies, and inference aggregation were added. The external implementations and their preserved licenses are listed below.

| Component | Source | Preserved license |
|---|---|---|
| DF-Arena 1B | [sparkaiur/dfd-1b-v1](https://huggingface.co/sparkaiur/dfd-1b-v1) and the official baseline | `model/df_arena_1b/LICENSE.txt` |
| AASIST | [NAVER/clovaai AASIST](https://github.com/clovaai/aasist) | `model/music_assets/AASIST_LICENSE` |
| BEATs | [Microsoft UniLM/BEATs](https://github.com/microsoft/unilm/tree/master/beats) | `model/music_assets/beats/LICENSE` |
| HTDemucs | [Meta Demucs](https://github.com/facebookresearch/demucs) | `model/htdemucs/LICENSE` |
| PANNs | [PANNs inference](https://github.com/qiuqiangkong/panns_inference), [AudioSet tagging CNN](https://github.com/qiuqiangkong/audioset_tagging_cnn) | `model/panns_impl/LICENSE.MIT` |

The DF-Arena license distinguishes upstream MIT portions from non-commercial terms for original contributions and modifications. Research and non-commercial use and distribution of those contributions require inclusion of the full license, identification of modifications, and retention of the non-commercial conditions. Commercial use has separate permission requirements. The two fine-tuned voice experts are derivative models subject to these non-commercial conditions. Final checkpoints are available in the GitHub Release; modifications are documented in `model/df_arena_1b/MODIFICATIONS.txt`.

Modules, variables, and paths use names based on their roles. Original external license texts remain unchanged. `assets/runtime_source_manifest.json` distinguishes the published code's paths and hashes from those of the original submission ZIP.

A unified license for the entire project has not been selected. Reuse conditions for external implementations are specified in their original licenses. No separate MIT permission has been granted for project-specific portions.

Terms for training data and trained assets are separate from code licenses. Raw data and per-file dataset lists are not redistributed. Final weights are provided in the GitHub Release, together with full original licenses and modification notices in `model-licenses.zip`. Training sources, roles, and links are documented in the [data sources](docs/DATA_SOURCES.md).
