# Installation and Inference

## Source checks

Python 3.11 is recommended. The following basic checks run from the repository root.

```sh
python -m pip install -r requirements-test.txt
python tools/check_assets.py --source-only
python -m unittest discover -s tests -v
```

These commands check inference-file SHA-256 and routing, file aggregation, and fallback behavior. File and module names and asset paths reflect their roles; original submission ZIP paths and hashes are also recorded. Full neural-network inference requires the environment and weights described below.

## Inference environment

The final submission was validated with PyTorch `2.7.1+cu128` and the matching torchaudio version. The following installation commands target CUDA 12.8.

```sh
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Other CUDA environments require a compatible PyTorch and torchaudio combination for the device. FFmpeg is also required. The competition environment supplied its own packages. [`requirements.txt`](../requirements.txt) lists the versions used for local validation.

## Required assets

`assets/required_assets.json` lists the exact size and SHA-256 of these 9 files:

- 2 DF-Arena checkpoints for original and separated voice.
- 4 BEATs checkpoint and AASIST head files for original music and separated accompaniment.
- 1 PANNs Cnn14 checkpoint.
- 1 HTDemucs checkpoint.
- 1 fitted PANNs presence-policy JSON.

These assets are distributed through the [final-model Release](https://github.com/WooTtak613/DACON_236749/releases/tag/final-model) rather than Git files. Large voice weights are split into chunks, which the downloader verifies and restores to their model paths. A private repository requires access permission and GitHub CLI authentication through `gh auth login`.

```sh
python3 tools/download_assets.py
```

A public repository also supports `--transport https`. Inference with the final model requires the final fine-tuned weights from the Release. The following command verifies restored assets.

```sh
python tools/check_assets.py
```

An existing final submission ZIP can also supply only the required assets. Restoration skips existing files with matching hashes and preserves differing files before stopping.

```sh
python tools/restore_assets.py --archive /path/to/submit.zip
python tools/check_assets.py
```

## Inference

```sh
python script.py \
  --test-dir /path/to/audio \
  --sample-submission /path/to/sample_submission.csv \
  --output output/submission.csv \
  --device cuda
```

Without `--sample-submission`, the runtime searches for a sample CSV above and inside the input folder. Output IDs are audio filenames without their extensions. Supported extensions follow the list in `model/audio_runtime.py`. The competition validation record includes WAV, MP3, and FLAC.

Output columns:

```text
ID,FILE_FAKE_PROB,VOICE_FAKE_PROB,MUSIC_FAKE_PROB,VOICE_PRESENT_PROB,MUSIC_PRESENT_PROB
```

`--device cpu` is also supported. Full-pipeline validation used CUDA. Full CPU behavior and runtime require separate validation.

## Local evaluation

`dacon236749/evaluate.py` evaluates independent local sets with ground-truth labels.

```sh
python -m pip install -r requirements-training.txt
python -m dacon236749.evaluate --help
```

It checks prediction and label IDs, columns, and probability ranges, and computes component EER only for files where that component is present. It is not intended to infer labels for the official private evaluation or tune models on those files.
