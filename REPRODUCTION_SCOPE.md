# Reproduction scope

The six HBP runtime model files match the previously audited source hashes in `SOURCE_IDENTITY.json`. The model implements the 99-channel encoder, current observed-boundary solve, a mid-solve spatial feature refresh, and explicit seven-day history residual/support propagation and reception. The default solve has 16+16 iterations.

The executable scope starts with fourteen prepared input groups. Inference additionally requires a compatible trained state dictionary. The trainer requires a manifest of prepared training/development cases and their SHA256 values. The frozen step-7000 teacher and ten selected HBP state dictionaries are included under `pretrained/`, with exact provenance and hashes in `WEIGHTS_MANIFEST.json`. The matching teacher architecture and prepared49-to-prepared99 feature-generation code are included in teacher_source/ and teacher_generate.py. The prepared49 inputs contain the original processed observations and CAMS covariates. Access to those inputs and the documented reproduction boundary are in `DATA_AVAILABILITY.md`.

CPU synthetic execution exercises the historical suboperator. CUDA synthetic execution exercises the full model. Synthetic training and inference verify program operation and mask handling, without establishing scientific accuracy. Serial prepared-input loading is portable but does not claim the throughput of the original cached/parallel research runner.

Only the retained actual RNG seeds 0/3/4/2/6 are exposed by the training CLI. Their display IDs are recorded separately in `configs/initializations.json`.

`verify_weights.py` checks every supplied weight hash and byte size. With `--load`,
it uses CPU tensor-only loading, checks tensor finiteness and strictly matches every
teacher/HBP state dictionary to its matching model code. This command performs CPU loading; the separate teacher/HBP CUDA synthetic pipeline checks are recorded in TEACHER_VERIFICATION.json. `SOURCE_IDENTITY.json` preserves the
original audited source snapshot metadata; its historical `trained_weights_included`
flag describes that snapshot. Current weight inclusion is defined by
`WEIGHTS_MANIFEST.json` and this document.


The later `repro/` extension adds the complete fixed case registry and experimental masks, exact prepared49 dataset verification, batch generation, fixed-checkpoint CUDA evaluation and the archived artificial-2025 metric definitions. The exact experimental arrays are available as attachments in the [HBP data Release](https://github.com/cangyiyiyiyi-creator/HBP/releases/tag/hbp-data-20261130). These commands start from authorized prepared49 cases and do not reconstruct the provider's original L2 QA/IQR processing. See DATA_AVAILABILITY.md and repro/README.md.
