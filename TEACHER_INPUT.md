# Frozen teacher checkpoint and prepared interface

The supplied teacher is selected update 7000 within a 7200-update budget, SHA256
`76859034c195818d9530ab5ce00f2385b190a0ac078b495261767b0c670dcf8a`.
It is shared by all included HBP checkpoints.

The accompanying weight package describes an upstream prepared interface:

| Array | Shape | Type |
|---|---|---|
| xs | 8 x H x W | float32 |
| xt | 26 x H x W | float32 |
| xc | 9 x H x W | float32 |
| extra | 3 x H x W | float32 |
| extra_climate | 3 x H x W | float32 |
| lat | H | finite, strictly increasing |
| lon | W | finite, strictly increasing |

The five channel groups total 49 channels. The package specifies H and W at least
40, finite covariates, `xs[1]` as the nonempty binary K mask and `xs[0]` as current
log-column observations (zero outside K). `xt[12:19]` holds seven historical values
from oldest to newest; `xt[19:26]` holds their binary masks. The original weight
manifest's teacher `input_groups` lists four model arguments; the prepared package
interface additionally carries `extra_climate`. That distinction needs to be checked
against the original teacher implementation before generating features.

The package describes a 24-channel U-Net representation and 40 x 40 windows at stride
20, including edge windows, batches of 12 and frozen overlap blending. These details
are supplied documentation, not an independently verified teacher implementation.

This repository snapshot does not contain the referenced `teacher_source/teacher.py`,
`teacher_source/network.py` or `teacher_generate.py`. A checkpoint does not replace
those files. Supply the original matching teacher implementation before attempting
to generate the fourteen HBP input groups from the 49 upstream channels. The current
HBP inference entry point accepts the fourteen already prepared groups described in
[INPUT_OUTPUT.md](INPUT_OUTPUT.md).

`python -B verify_weights.py --load` safely loads the teacher state dictionary and
checks finite tensors, but does not instantiate or run the teacher architecture.
Native satellite preprocessing, real prepared inputs, CAMS/history/climatology
preparation and label generation remain separate steps.
