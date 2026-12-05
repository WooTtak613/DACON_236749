# Method

## Component-wise formulation

The task requires AI-generation probabilities for the file, voice, and music, plus presence probabilities for voice and music. Singing vocals count as voice. If either voice or music is AI-generated, the entire file is FAKE. A single file-level detector therefore cannot readily identify which component caused an error.

Inputs are routed as voice-only, music-only, or mixed. HTDemucs runs only on mixed inputs, and the separated components are classified individually. Four experts account for differences between original and separated inputs.

| Route | Input | Detector |
|---|---|---|
| Voice-only | Original mono audio at 16 kHz | Korean-adapted DF-Arena 1B |
| Music-only | Original mono audio at 16 kHz | Music-fine-tuned BEATs + AASIST |
| Voice in mixed audio | HTDemucs-separated voice | DF-Arena 1B adapted to separated voice |
| Music in mixed audio | HTDemucs-separated accompaniment | BEATs + AASIST adapted to separated accompaniment |

## Separate presence and routing policies

Voice and music presence probabilities use PANNs Cnn14 outputs and embeddings. The policy producing submitted presence probabilities is separate from the policy selecting detectors.

- Submitted probabilities: voice and music presence policy in `model/panns_for_presence.py`.
- Route selection: detector routing policy in `model/panns_for_routing.py`.
- Voice and music routing thresholds are both 0.5.
- If both probabilities are below threshold, the higher-probability component determines a forced single-component route. Ties select voice.

Improved presence ROC-AUC can still coincide with increased false positives at a particular threshold, triggering unnecessary separation or component detection. Probability ranking and threshold-based routing are therefore treated separately. Each policy requires its own validation on new data.

## Music detector

BEATs layers 4, 8, and 12 provide representations whose mean and standard deviation are pooled across frequency patches at each time position. Learnable weights combine the three layers. Concatenating the 768-dimensional mean and standard-deviation representations produces a 1,536-dimensional input. LayerNorm and a 128-dimensional projection precede AASIST classification. BEATs and AASIST are trained jointly with dropout 0.5 and a pooling variance floor of 1e-5.

Pooling for the actual BEATs path is implemented in `moments()` in `model/music_finetune_model.py`. It aggregates frequency patches while preserving time positions. The configuration value `temporal_bins=96` is read for compatibility; it does not mean that the final BEATs path adaptively pools time into 96 bins.

`model/original_music/` holds assets for the original-music expert. **The final BEATs encoder is fine-tuned.** Original music and separated accompaniment use different selected weights.

The music path uses a BF16 encoder with FP32 pooling and AASIST. Precision settings are restored after music inference to avoid affecting the voice path. The runtime implementation is `model/finetuned_music_runtime.py`.

## Korean voice adaptation

The original-voice expert uses a Korean training-sample ratio of 0.75, adaptation of the last 4 SSL layers, fixed BatchNorm statistics, and a non-Korean replay teacher. Selection prioritizes Korean validation EER while limiting non-Korean macro EER degradation to 0.005 and individual non-Korean corpus EER degradation to 0.02. These are probability-scale values, corresponding to 0.5 and 2.0 percentage points.

The separated-voice expert is selected by EER on a separate validation set of separated voice, with loss as the tie-breaker. Original and separated inputs use distinct expert roles rather than a single voice model across all routes.

## Within-file segment aggregation

Each component uses the mean of segment-wise `fake_logit − real_logit`, followed by sigmoid.

```text
component_logit = mean(segment_fake_logit - segment_real_logit)
component_probability = sigmoid(component_logit)
FILE_FAKE_PROB = max(probabilities of actually evaluated components)
```

DF-Arena windows contain 64,600 samples; music windows contain 80,000 samples. Both operate at 16 kHz. Window placement covers the file, including its end. The exact handling of the final segment is implemented in `audio_runtime.py` and `music_features.py`.

Presence probabilities are not multiplied into the final file score. They affect routing, while the file score is the maximum probability among components actually evaluated.

## Unevaluated components and silence

Inputs or components with RMS below 1e-5 skip detection. CSV values for unevaluated components are drawn from a normal distribution with mean 0.5 and standard deviation approximately 0.02551. The normalized magnitude spectrum of the original mono audio at 16 kHz and the component name determine a fixed seed.

This fallback supplies near-neutral values rather than learned detection probabilities. Identical input and component pairs produce identical values regardless of filename or processing order. Fallback values are excluded from the file-level maximum. If no component is evaluated, the file probability is 0.5.

## Independence between files

Segmentation is performed only within each file. No calibration or additional training uses scores, statistics, or labels from other evaluation files. Inference can run without internet access once all [final assets](RUNNING.md) are available.
