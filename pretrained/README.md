# Pretrained teacher and HBP weights

All files in this directory are included in the repository under the MIT License. Each is approximately 2 MiB and can be uploaded as a normal GitHub repository file. SHA256 values and exact byte sizes are in [WEIGHTS_MANIFEST.json](../WEIGHTS_MANIFEST.json).

## Teacher

[Download/view teacher_step7000.pt](teacher/teacher_step7000.pt): the frozen teacher selected at update **7000 within a 7200-update budget**. It is shared by all HBP weights below. The matching teacher architecture and feature-generation implementation still need to be supplied; see [TEACHER_INPUT.md](../TEACHER_INPUT.md).

## HBP

|Display initialization|Actual training RNG seed|Original overall-MAE selection: checkpoint step|Area-mean selection: checkpoint step|
|---|---|---|---|
|0|0|[4800](hbp/original/hbp_init0_rng0_step4800.pt)|[5400](hbp/area/hbp_init0_rng0_step5400.pt)|
|1|3|[4400](hbp/original/hbp_init1_rng3_step4400.pt)|[5400](hbp/area/hbp_init1_rng3_step5400.pt)|
|2|4|[4800](hbp/original/hbp_init2_rng4_step4800.pt)|[4400](hbp/area/hbp_init2_rng4_step4400.pt)|
|3|2|[6000](hbp/original/hbp_init3_rng2_step6000.pt)|[4400](hbp/area/hbp_init3_rng2_step4400.pt)|
|4|6|[4800](hbp/original/hbp_init4_rng6_step4800.pt)|[4800](hbp/area/hbp_init4_rng6_step4800.pt)|

`original` and `area` are two selection rules applied to the same completed training trajectories; they are not additional trainings. The displayed initialization IDs do not change the original RNG seed. The inference command below uses log-MAE-selected init1 / actual seed3 / step4400. Use the exact manifest entry when reproducing a particular table.

GitHub file pages provide a **Download raw file** action. If downloading the whole repository as a ZIP or cloning it, these weights are included directly. No separate account or weight request is needed for files published in this directory.

```sh
python -B verify_weights.py
python -B verify_weights.py --load
python -B cli.py infer --input prepared99.npz --weights pretrained/hbp/original/hbp_init1_rng3_step4400.pt --output prediction.npz
```

Prepared inputs are required; native satellite preprocessing and real observation data are outside this repository. See [TEACHER_INPUT.md](../TEACHER_INPUT.md).
