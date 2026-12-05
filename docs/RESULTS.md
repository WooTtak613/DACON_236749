# Competition and Validation Results

## Competition result

| Entry | Final rank | Total score | ADS | CPS |
|---|---:|---:|---:|---:|
| Individual, no separate team name | 44 | 0.85521 | 0.83998 | 0.99233 |

The author reported the leaderboard rank and scores on October 1, 2026. No leaderboard screenshot is included. The total score is 0.9 × ADS + 0.1 × CPS. The table gives the reported total because the displayed component scores are rounded.

## Local results for selected experts

These dev results were recorded during expert selection. Different rows use different validation sets, so they describe each model's selection result rather than a performance ranking between experts.

| Expert | Selected epoch | Evaluation files | Dev EER |
|---|---:|---:|---:|
| Original voice | 16 | 8,000 | 0.375% |
| Separated voice | 14 | 3,200 | 3.000% |
| Original music | 19 | 2,553 | 0.471% |
| Separated accompaniment | 11 | 10,212 | 4.407% |

The separated-accompaniment model has clean-music EER of 0.587%. Selection used the average of clean and separated EER, 2.497%. The original-voice expert has KDFC subset EER of 0.250%, distinct from its overall voice EER.

Detailed expert metrics are in `records/final_expert_metrics.json`. These are local model-selection results, not official competition scores or ADS/CPS for the full pipeline.

## Final presence policy

Reporting metadata was reduced when exporting the inference presence policy. Its baseline, PCA, heads, and thresholds were checked against the fitted policy before documenting the evaluation below. Asset hashes and evaluation conditions are in `records/final_presence_metrics.json`.

| Set and purpose | Voice AUC | Music AUC |
|---|---:|---:|
| Dev, for model selection | 0.986211 | 0.986006 |
| VocalSet/NSynth split, excluded from current fit and selection | 0.997563 | 0.990038 |

The external split includes 1,505 evaluations for each of voice and music. At threshold 0.5, voice FPR is 1.311% with recall 97.833%; music FPR is 4.750% with recall 95.656%. Singer and instrument IDs were split, but the domain is narrow, with limited singers and predominantly single-note synthesized or sampled instruments. NSynth instruments had appeared in an earlier corpus regression check. These results therefore describe performance on that particular split.

This evaluation concerns the presence probabilities from `panns_for_presence`. It is not the score of the complete audio deepfake pipeline routed by `panns_for_routing`.

## Offline execution before submission

- The actual submission ZIP was extracted and run on an RTX 3090 with network access blocked.
- The 10 inputs covered WAV, MP3, FLAC, 4–60 seconds, mono, and stereo.
- Checks covered CRC for 44 ZIP entries, asset SHA-256, and agreement with the two selected voice checkpoints.
- Checks covered output IDs, columns, ordering, probability ranges, detector routes, and fallback behavior. Only the three mixed inputs triggered separation.
- The run took 31.08 seconds. Peak GPU allocation was 9.79 GiB and peak process RSS was 8.39 GiB.

These measurements describe the 10 local inputs. Throughput on the official L4 across the full private evaluation was not measured in this check.

The original submission ZIP was 9,390,755,530 bytes (10,329,633,064 bytes extracted). Its SHA-256 is `09668470629395712c145d52c0885b56632467eb6f729d82b40d0824f11ba03d`. The [release manifest](../assets/final_model_release.json) lists the separate checksums for the downloadable model files.

## Repository checks

File and module names were changed to reflect their roles. Inference AST comparisons checked that calculations remained consistent with the original submission code. `tools/check_assets.py --source-only` checks inference-file SHA-256. Tests in `tests/` call the actual routing and aggregation code without a GPU or checkpoints to check:

- Mixed routing when both components are present; forced single-component routing when both probabilities are low; voice selection on a tie.
- Exclusion of unevaluated-component fallback values from the file maximum.
- Separate roles for submitted presence probabilities and routing probabilities.
- No detector calls for silence, with file probability 0.5.
- Fallback independence from filenames and processing order.
- Reporting of missing or differing assets while preserving existing files during restoration.

Split-weight restoration also covers corrupted downloads, resumption after interruption, incorrect chunk order, preservation of existing models and caches, and symlink-path checks. All 20 tests passed. The actual GitHub Release license asset and final music AASIST head were used to verify authenticated transfer, hashes, restoration to the intended paths, temporary-file cleanup, and skipping on a repeat run. The environment used for repository preparation could not connect to the NVIDIA driver, so full GPU inference was not rerun. The RTX 3090 figures above are from the pre-submission execution.

Check commands are in the [running guide](RUNNING.md). Repository checks are distinct from rerunning full neural-network inference or retraining the models.
