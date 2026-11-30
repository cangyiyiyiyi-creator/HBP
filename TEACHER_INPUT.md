# Frozen teacher interface

The supplied teacher is selected update 7000 within a 7200-update budget, SHA256 `76859034c195818d9530ab5ce00f2385b190a0ac078b495261767b0c670dcf8a`. It is shared by all included HBP models. The architecture is `teacher_source/teacher.py:FrozenTeacher` with a 24-channel U-Net representation; `teacher_source/network.py` supplies the U-Net.

`teacher_generate.py` accepts a prepared NPZ containing exactly:

|Array|Shape|Type|
|---|---|---|
|xs|8×H×W|float32|
|xt|26×H×W|float32|
|xc|9×H×W|float32|
|extra|3×H×W|float32|
|extra_climate|3×H×W|float32|
|lat|H|finite, strictly increasing|
|lon|W|finite, strictly increasing|

H and W must be at least 40. The five channel groups total 49 channels and must be finite. `xs[1]` is the nonempty binary current K mask; `xs[0]` is the spatially interpolated current log-column field; on K it equals current observations, and outside K its interpolated values must be retained. Only the separate downstream `observed` group is zero-filled outside K. `xt[12:19]` contains seven history values in chronological order, oldest to newest; `xt[19:26]` contains matching binary masks. These are prepared covariates with the formal channel meanings, not arbitrary raw satellite arrays.

The original feature generator evaluates 40×40 windows at stride 20 (including the last edge), in batches of 12, and blends overlapping outputs with the frozen edge weights. It produces the fourteen float32 groups / 99 channels specified in [INPUT_OUTPUT.md](INPUT_OUTPUT.md), with the teacher prediction, pre-copy-derived features and latent representation. It requires CUDA. It does not read labels or artificial query masks.

```sh
python -B teacher_generate.py --input prepared49.npz --output prepared99.npz
```

Output paths must be new. `--weights` may override the local default path but must identify the exact frozen teacher. The SHA256 is checked before strict tensor loading. Real prepared inputs, native TROPOMI QA/IQR, CAMS/history/climatology preparation and label generation are separate data preparation steps.
