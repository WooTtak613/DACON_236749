# From the Task to the Final Design

The task was divided into component presence, AI generation, and detector input. This document explains the reasons for the final choices. Individual ablations did not establish how much each choice contributed to the competition score.

## 1. Component predictions before the file decision

A file-level FAKE label does not identify the AI-generated component when voice and music coexist. The task separately requires presence and AI-generation predictions for voice and music, so component detection precedes file-level aggregation.

For example, real voice over AI-generated accompaniment should have low voice AI-generation probability but high music and file AI-generation probabilities. Instrumental music also needs a route that avoids unnecessary voice detection. These examples motivated the design; the scope of observed behavior is documented in the [validation results](RESULTS.md).

## 2. Routing inputs to the appropriate experts

Presence is assessed before separation rather than running the separator on every input. PANNs selects three routes. Single-component routes evaluate the original audio directly; only the mixed route invokes HTDemucs.

Four experts account for possible differences between original and separated audio. Separated voice and accompaniment use weights adapted to those inputs. Expert dev results are in the [results document](RESULTS.md). Differences in EER across different validation sets do not establish the benefit of separation adaptation.

## 3. Joint training of music representations and classification

The music path combines BEATs layers 4, 8, and 12 with learnable weights. Mean/std pooling feeds AASIST for AI-generation detection. The final music model fine-tunes the BEATs encoder and AASIST together.

Original-music training uses every training track once per epoch. Real and AI-generated samples receive the same codec, gain, and light-noise augmentation. Segment outputs are aggregated per file; dev EER selects weights, with loss as the tie-breaker. The accompaniment expert adapts the original-music expert and is selected by the average of clean and separated dev EER.

The detector builds on public BEATs and AASIST implementations. The two architectures are connected, trained jointly for this task, and applied to original music and separated accompaniment.

## 4. Other corpora as constraints during Korean adaptation

The original-voice expert uses 75% Korean samples and non-Korean replay. Adaptation updates the last 4 SSL layers and the backend, fixes BatchNorm statistics, and distills information from the original teacher on non-Korean inputs.

Selection prioritizes Korean clean dev EER, with degradation limits of 0.5 percentage points for non-Korean macro EER and 2.0 percentage points for individual corpora. These constraints aim to avoid overlooking degradation in other input distributions while optimizing Korean performance. They are the values used for this training run; appropriate limits for other data depend on language-specific validation results.

## 5. Different roles for presence and routing

CPS evaluates presence probabilities using ROC-AUC. Routing depends on voice and music decisions at a threshold. Good probability ranking does not eliminate false positives or misses at that threshold.

Separate policies allow presence ranking and routing decisions to be managed independently.

| Purpose | Code | Final behavior |
|---|---|---|
| Submitted presence probabilities | `model/panns_for_presence.py` | PANNs tags, embeddings, train-fitted PCA, and bounded tree heads |
| Detector routing | `model/panns_for_routing.py` | Separate routing policy; voice and music thresholds both 0.5 |

If both probabilities are below threshold, the higher-probability component determines a single-component route; ties select voice. Presence-head evaluation also used a VocalSet/NSynth split excluded from the current fitting and model selection. It does not represent the entire competition distribution or all unseen sources.

## 6. File scores from evaluated components

Segment-wise fake−real logits are averaged within a file before sigmoid. The file AI-generation probability is the maximum of the probabilities for components actually evaluated. Presence probabilities are not multiplied into that score.

CSV fields for unevaluated components use the final model's deterministic neutral fallback. These values are excluded from the file maximum. With no evaluated components, as for silence, the file probability is 0.5. The [weight-free example](../examples/explain_decision.py) illustrates this distinction.

## Application to new data

Relevant review points are component definitions, routing thresholds, original/separated input distributions, language-specific validation, and source-based splits. Appropriate learning rates and selected epochs depend on the new validation set rather than direct transfer of this run's settings.

The [reproduction guide](REPRODUCING.md) provides the implementation starting point. Detailed settings and reference code are linked in the [training guide](TRAINING.md).
