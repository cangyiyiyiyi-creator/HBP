# HBP: historical observation-boundary propagation

HBP reconstructs tropospheric NO₂ columns from current observations, seven days of observed history, and prepared covariates. Its explicit history branch propagates residual masses and support, uses daily residual centering and conflict attenuation, and retains current visible observations exactly.

This repository provides the HBP model, its required encoder/geometry components, prepared-input training and inference, and synthetic examples. The six files in `hbp_source/` retain the audited production source byte for byte; `SOURCE_IDENTITY.json` records their hashes. `rfa_reference.py`, `links_reference.py`, `obct_guarded.py` and `original.py` supply inherited components used by HBP. Run the complete HBP through `cli.py`.

[中文说明](README_CN.md) · [Input contract](INPUT_OUTPUT.md) · [Training recipe](TRAINING_RECIPE.md)

## Installation

Use a separate Python 3.9+ environment on Linux. Install an appropriate official PyTorch build for your CUDA hardware, then:

```sh
python -m pip install -r requirements.txt
```

The pinned versions are NumPy 1.26.4, SciPy 1.13.1 and PyTorch 2.8.0. Complete HBP inference/training uses NVIDIA CUDA, FP32, deterministic algorithms and disabled TF32. The mask-only geometry cache reads Linux `/proc/meminfo` and retains a 12 GiB available-host-memory guard.

## Quick start

From the repository directory:

```sh
# CPU: execute the actual historical propagation suboperator
python -B cli.py demo --device cpu

# GPU: execute the full HBP model with random weights and dummy inputs
python -B cli.py demo --device cuda
```

These examples check software execution and observation copying. Their synthetic inputs and random weights are not accuracy evidence.

## Inference

```sh
python -B cli.py infer --input prepared_case.npz --weights selected_hbp.pt --output prediction.npz
```

Provide a compatible HBP state dictionary and all fourteen prepared input groups described in [INPUT_OUTPUT.md](INPUT_OUTPUT.md). Weights are loaded with strict keys and `weights_only=True`. The input contains 99 channels, including frozen teacher features. The frozen teacher checkpoint is included in `pretrained/teacher/`. Use `teacher_generate.py` or the batch command in `repro/README.md` to generate these channels from the frozen prepared49 inputs. See [TEACHER_INPUT.md](TEACHER_INPUT.md). Output `prediction` has shape 1×H×W and represents log₁₀(C), where C is tropospheric NO₂ in units of 10¹⁵ molecules cm⁻². Current retained observations K are copied exactly.

## Training

```sh
python -B train_prepared.py --manifest cases.json --output outputs/hbp_s3 --seed 3
python -B train_prepared.py --manifest cases.json --output outputs/hbp_s3 --seed 3 --resume
```

The manifest schema is documented in [INPUT_OUTPUT.md](INPUT_OUTPUT.md). The default recipe uses 7,200 updates, complete development evaluation every 200 updates, batch size four, a common independent region/case sampler RNG0, pooled Q-pixel log-domain L1 loss and Adam with learning rate 0.001. Checkpoints are chosen by the lowest case-averaged development MAE, with ties resolved by the earliest step. Selection uses 2024 development cases; training accepts 2022–2023 cases. Resume only from a `latest.pt` produced by your own trusted run because it includes optimizer/RNG objects.

`--seed` takes the actual training RNG seed: 0, 2, 3, 4 or 6. Display initialization IDs 0–4 correspond to actual seeds 0, 3, 4, 2 and 6; see [configs/initializations.json](configs/initializations.json). The default is actual seed 3.

For a tiny synthetic software check, run in a new working directory:

```sh
python -B make_training_fixture.py --output fixture
python -B train_prepared.py --manifest fixture/cases.json --output smoke_run --seed 3 --steps 4 --interval 2
```

Paths used for generated fixtures/runs must be new. A four-update check only verifies the executable path. The portable trainer loads prepared cases serially; production throughput is not reproduced by this serial loader.

## Files

|Path|Purpose|
|---|---|
|`hbp_source/model.py`|HBP history initialization, propagation and reception|
|`hbp_source/` remaining modules|Required encoder, spatial reanalysis, residual anchors, guards and geometry|
|`cli.py`|Synthetic examples and strict prepared-input inference|
|`train_prepared.py`|Training, validation, checkpoint selection and resume|
|`inputs.py`|Input validation, batching and synthetic tensors|
|`make_training_fixture.py`|Tiny labeled synthetic fixture|

## Pretrained weights and license

The repository includes the frozen step-7000 teacher and ten HBP state dictionaries: five initializations selected by each of the log-MAE and regional-mean validation criteria. All eleven files retain their supplied bytes; exact sizes, checkpoint steps, actual RNG seeds and SHA256 values are in [WEIGHTS_MANIFEST.json](WEIGHTS_MANIFEST.json). See [the weight index](pretrained/README.md) for individual downloads.

```sh
# No PyTorch required: check all eleven files and the HBP source identity.
python -B verify_weights.py
# CPU: safely load all files, check finite tensors and strictly load the teacher plus all ten HBP models.
python -B verify_weights.py --load
```

The matching teacher architecture and feature-generation implementation are included: [teacher definition](teacher_source/teacher.py), [U-Net](teacher_source/network.py), [feature operations](teacher_source/legacy_ops.py), and [prepared-input generation CLI](teacher_generate.py). `verify_weights.py --load` strictly loads the teacher and every HBP checkpoint. The teacher takes four model arguments; the complete prepared interface also carries `extra_climate` and coordinates for derived feature construction.

```sh
python -B teacher_generate.py --input prepared49.npz --output prepared99.npz
python -B cli.py infer --input prepared99.npz --weights pretrained/hbp/original/hbp_init1_rng3_step4400.pt --output prediction.npz
```

See [TEACHER_INPUT.md](TEACHER_INPUT.md) for the five prepared groups, coordinates and units. The published path retains the frozen sliding-window and blending operations. Its fourteen outputs were checked against the archived generator on synthetic inputs, and all ten supplied HBP checkpoints were exercised on the resulting tensors. [Verification record](TEACHER_VERIFICATION.json).

Code and the supplied weights are distributed under the [MIT License](LICENSE). Real observations, prepared cases and experiment outputs are not included. See [REPRODUCTION_SCOPE.md](REPRODUCTION_SCOPE.md) and [LICENSE_STATUS.md](LICENSE_STATUS.md).


## Fixed experiment inputs and reproducibility

The exact train/dev/test registry (1,920/647/974 cases), packed K/Q masks, input verification, batch teacher generation, CUDA prediction and original-linear-reference scoring are documented in [repro/README.md](repro/README.md). The exact inputs and labels are available in the [HBP data Release](https://github.com/cangyiyiyiyi-creator/HBP/releases/tag/hbp-data-20261130). See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for sources and download instructions. The original `xs[0]` contains spatially interpolated values outside K; these values must be preserved.
