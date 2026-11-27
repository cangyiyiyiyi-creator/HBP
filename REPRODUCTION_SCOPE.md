# Reproduction scope

The six HBP runtime model files match the previously audited source hashes in `SOURCE_IDENTITY.json`. The model implements the 99-channel encoder, current observed-boundary solve, a mid-solve spatial feature refresh, and explicit seven-day history residual/support propagation and reception. The default solve has 16+16 iterations.

The executable scope starts with fourteen prepared input groups. Inference additionally requires a compatible trained state dictionary. The trainer requires a manifest of prepared training/development cases and their SHA256 values. Upstream teacher training/inference, raw TROPOMI preprocessing, CAMS preparation, real observations, trained weights and manuscript statistics are outside this source-only export.

CPU synthetic execution exercises the historical suboperator. CUDA synthetic execution exercises the full model. Synthetic training and inference verify program operation and mask handling, without establishing scientific accuracy. Serial prepared-input loading is portable but does not claim the throughput of the original cached/parallel research runner.

Only the retained actual RNG seeds 0/3/4/2/6 are exposed by the training CLI. Their display IDs are recorded separately in `configs/initializations.json`.
