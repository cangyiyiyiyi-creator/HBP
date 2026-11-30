# Data and code availability

## Public code, weights and experiment definitions

HBP source code, frozen teacher architecture and feature generation, the teacher7000 checkpoint, ten selected HBP checkpoint entries, and file checksums are available at https://github.com/cangyiyiyiyi-creator/HBP under the repository MIT license. `repro/cases.json` and `repro/fixed_masks.npz` provide the fixed 3,541-case experiment registry and artificial K/Q masks. `repro/` provides input verification, prepared49-to-prepared99 generation, fixed-model CUDA inference and artificial-2025 scoring.

## Exact processed experimental inputs

The TROPOMI-derived daily files used by this study were supplied directly by Xie or the research group associated with Xie et al., *Satellite-Based Estimation of Urban CO₂ Emissions in Shandong Province, China, Using TROPOMI NO₂ Observations and Differential Evolution Algorithm* (https://doi.org/10.3390/rs18101470). The supplied multi-year files extend beyond the period analyzed in that article; they should not be described as a public multi-year dataset released with the article. Redistribution terms for these supplied files and their derived observational arrays have not yet been established.

The authors have locally assembled the exact pre-teacher inputs and original supervision for all 1,920 training, 647 development and 974 test cases, preserving float32 values, seven-day histories, coordinates, masks and the original 2025 linear reference. The complete archive is currently local, not publicly hosted or covered by the code license. No public download link, unrestricted sharing right, provider application channel, or provider approval is asserted. Obtain redistribution authorization or an actual agreed access arrangement before public release. Input hashes and generated-array contracts are available now. A copy of the archive can be verified with `python -B -m repro.verify_dataset` after authorized transfer.

The repository therefore supplies executable reconstruction from these exact prepared49 cases. It does not claim to reproduce the provider's undocumented historical L2-to-daily QA/IQR production pipeline from raw satellite orbits. Unknown upstream details remain identified in the source records.

## Original product portals

- Sentinel-5P/TROPOMI: https://dataspace.copernicus.eu/ ; official raw products are a source reference, not the exact provider-processed archive.
- CAMS input source used in this study: Earth Engine collection ECMWF/CAMS/NRT, band `total_column_nitrogen_dioxide_surface`: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_CAMS_NRT . These total-column mass covariates are separate from the TROPOMI tropospheric target.
- GEMS L2 tropospheric NO2: NIER Environmental Satellite Center, https://nesc.nier.go.kr/en/html/datasvc/index.do . The study's downloader used the same site's listing `/en/data/search/listData.do` and download `/en/svc/image/dwld.do` POST services; the target variable is `ColumnAmountNO2Trop` in molecules cm^-2.

Third-party observations retain their original access and reuse conditions. The software/weight MIT license does not grant rights to redistribute those observations.
