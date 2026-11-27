# Frozen downstream recipe and evidence rules

The shared encoder has width64, six residual blocks with dilations1,2,4,8,16,1, GroupNorm8 and SiLU. The current screened residual solve uses three mask-only nearest-visible anchors and32 iterations arranged as16+16 around a spatial feature/base refresh. HBP adds seven observed-history residual masses and support states, detached daily lower-median centering when at least32 historical values are present, causal day-to-day state transfer, low-current-support reception and bounded conflict attenuation. Full equations are in the accompanying manuscript's complete algorithm; the source map is `SOURCE_IDENTITY.json`.

The teacher is fixed for all downstream seeds: selected update7000 in a7200-update budget, SHA256 `76859034c195818d9530ab5ce00f2385b190a0ac078b495261767b0c670dcf8a`. The downstream teacher input is not an independent prior for all development targets, because teacher checkpoint selection had already used overlapping development targets. That exposure is retained in the manuscript.

Each training update draws one of the three regions uniformly and four cases with replacement. The independent sampler RNG is0 for all retained training RNG seeds0/3/4/2/6. Batch loss pools all Q cells with equal cell weight; it has no area/high-value weight. Development overall MAE instead averages per-case Q MAEs equally. The actual production run evaluates647 cases every200 updates for7200 updates, saving36 nodes. Lowest development overall MAE selects the earliest tied node for each2400/4800/7200 budget; high and external endpoints use this same point. No external score enters selection.

The training-visible pooled q90 high threshold is1.0974153280258179 in log10 units. Artificial regional-mean error is the absolute cos(latitude)-weighted mean linear-column error on Q. It is not the mean absolute pixel error or the whole natural-region burden. OMI/GEMS check common coarse-support auxiliary consistency, with identical pairing and quality/time conditions for candidate/reference models. Neither sensor is treated as natural fine-grid truth or trained as a target conversion model.

2025/2026H1 results have participated in exploratory method assessment and are not newly independent confirmation. Every favorable/adverse endpoint, thin-support group and null endpoint must be retained. The package is software infrastructure; execution on synthetic tensors is not scientific validation.


The retained display initialization IDs 0,1,2,3,4 map to actual training RNG seeds 0,3,4,2,6 respectively. `--seed` accepts the actual RNG seed. Relabeling is presentation metadata and never changes the RNG seed or checkpoint contents. The default seed remains 3. See `configs/initializations.json`.
