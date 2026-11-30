# Reproduce the fixed HBP artificial-gap experiment

The complete registry contains 1,920 training cases (2022–2023), 647 development cases (2024), and 974 artificial-gap test cases (2025), in the original record order. `cases.json` gives target/donor dates, region, split, original and exported file identities, per-array hashes, dimensions and support counts. `fixed_masks.npz` stores the exact K/Q masks, bit-packed in C order with little-endian bit order. These are fixed masks, not a new random mask generator. The retained initialization display IDs 0/1/2/3/4 map to training RNG seeds 0/3/4/2/6. No 2026 artificial experiment is included.

## Obtain the exact data

A complete local archive of the five prepared input groups (49 channels), coordinates and original labels has been assembled and checked. It is separate from the public code repository because redistribution of the provider-supplied observational data has not been arranged. There is currently no public data-download URL. See [DATA_AVAILABILITY.md](../DATA_AVAILABILITY.md). An original-satellite portal alone cannot regenerate these particular provider-processed cases.

After obtaining the matching authorized input archive, extract its `data/` directory. `inputs/{split}/{case_id}.npz` contains exactly `xs`, `xt`, `xc`, `extra`, `extra_climate`, `lat`, and `lon`; `labels/{split}/{case_id}.npz` contains `y`, `miss`, and, for 2025, the original `linear` reference. All observations/covariates are preserved as float32, labels retain original dtypes, and masks retain their original values. Coordinates increase with array indices. `xs[0]` is the interpolated current log field outside K and must NOT be zeroed there. The separate HBP `observed` group is zero-filled outside K by the published teacher output adapter.

## Verify, generate, train, predict and score

Run from the repository root with the documented CUDA environment:

```sh
# Verify all 3,541 input files, labels, per-array identities and fixed masks.
python -B -m repro.verify_dataset --data /path/to/data --report outputs/data_check.json

# Generate all 99-channel inputs once. This does not train or reselect the teacher.
python -B -m repro.prepare_cases --data /path/to/data --output outputs/prepared

# Optional: retrain the original log-MAE-selected HBP using the fixed train/dev cases.
python -B train_prepared.py --manifest outputs/prepared/train_dev.json --output outputs/hbp_rng3 --seed 3

# Evaluate an already published fixed checkpoint. Use the same checkpoint for all metrics.
python -B -m repro.predict --manifest outputs/prepared/test2025.json --weights pretrained/hbp/original/hbp_init1_rng3_step4400.pt --output outputs/prediction_rng3
python -B -m repro.score --data /path/to/data --predictions outputs/prediction_rng3/predictions.json --output outputs/scores_rng3.json
```

All generated output directories/files must be new. Rerunning with different output names preserves failed/previous attempts. `outputs/` is ignored by Git. Generation can be limited to `--split train`, `--split dev`, or `--split test2025`. For an installation check, repeat `--case CASE_ID` to generate a predetermined subset. Subset scoring is explicitly marked and never labeled a full 974-case result. The generator copies supervision only after teacher inference; the model receives no labels or query mask. CUDA uses the unchanged production FP32 and deterministic settings.

The published teacher is update 7000 selected within the original 7200-update budget. Both archived HBP checkpoint-selection tracks remain in `WEIGHTS_MANIFEST.json`; the preparation/scoring tools do not select checkpoints. The portable trainer retains its original log-MAE development criterion; recreating the separate area-mean checkpoint-selection analysis requires the frozen development-node analysis, not test-set selection. Hardware/library changes can affect floating-point replay, and no claim of bitwise retraining equivalence across platforms is made.

## Metrics and linear-reference fidelity

The five reported endpoints match the sealed artificial-2025 scoring definitions:

- Overall and high-value MAE in log10 column, computed on Q. The fixed high threshold is stored in `cases.json`; equality at the threshold is excluded (`y > threshold`).
- Absolute error of the Q area-weighted linear-column mean, with latitude weights `cos(latitude)`.
- Linear pixel MAE and RMSE on Q.

Linear predictions use float64 `10**prediction`; references come directly from the original archived `labels.linear`, never from exponentiating rounded log labels. Linear units are 10^15 molecules cm^-2. All endpoints first compute case metrics and then average equally over cases; the high metric excludes cases with no high query pixels. This macro average differs from pooling all pixels. Predictions must retain K exactly, be finite, and match the fixed shapes. Overflow is a recorded failure, not a clipped or dropped case. These are artificial-Q metrics, not whole-region errors including natural gaps. OMI/GEMS auxiliary consistency analyses have separate protocols and are not rerun by these commands.

The real-case replay report in `REAL_REPLAY_VERIFICATION.json` records the exact validation scope. Fixed cases were selected from original manifest order before replay, not according to their errors.
