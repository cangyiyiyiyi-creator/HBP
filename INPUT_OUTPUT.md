# Prepared input and output contract

NPZ arrays use `allow_pickle=False`. Each input array is float32 CHW; cases within a batch share H and W. The names/order/channel counts are:

|Name|Channels|Role|
|---|---:|---|
|features|10|Prepared teacher/observation features|
|climate_pair|2|Prepared climate pair|
|p0|1|Fixed teacher base prediction|
|keep|1|Current retained-observation binary mask K|
|observed|1|Current log10 observation, read only on K|
|latent|24|Fixed teacher representation|
|kernel_base|9|Prepared local base fields|
|prior_cams|1|Prepared CAMS prior|
|prior_climate|1|Prepared climate prior|
|xs|8|Spatial/current covariates; channel1 equals K|
|xt|26|Temporal covariates; channels12:19 are previous seven values,19:26 their masks|
|xc|9|Prepared climatology fields|
|extra|3|Additional prepared covariates|
|extra_climate|3|Additional climate covariates|

The fourteen groups total99 channels. All arrays except `observed` must be finite; current values must be finite on K. Placeholders outside K may be NaN and are replaced with zero before prediction. Historical values in xt must be finite even where the corresponding mask is zero. At least one K cell per case is required; all-K cases are returned exactly. Historical masks are binary. The interface describes prepared arrays; arbitrary raw satellite channels are not equivalent inputs.

Supervised training NPZ files additionally contain `y` and `miss`, both1xHxW. `miss` is the binary artificial query set Q, nonempty and disjoint from K. y must be finite on Q; the loss indexes Q before checking labels. The model forward receives neither y nor miss. Actual training uses case arrays assembled from the original frozen formal/raw inputs; joining these into a single NPZ must preserve every float and mask.

Inference writes an NPZ with `prediction`, shape1xHxW. Its units are log10(C), where C is tropospheric NO2 column in10^15 molecules cm^-2. There is no added-one transform. The misleading legacy supplier field `no2_total_column` does not mean total atmospheric column in this study.

The synthetic generator emits dummy tensors only. Its p0/latent arrays are not an upstream teacher realization. No satellite product version, QA threshold or geophysical accuracy can be inferred from them.

## Training manifest

```json
{
  "records": [
    {"file": "cases/train_case.npz", "sha256": "SHA256_OF_FILE", "split": "train", "region": "ncp", "date": "2022-01-01", "donor": "2022-01-05"},
    {"file": "cases/dev_case.npz", "sha256": "SHA256_OF_FILE", "split": "dev", "region": "ncp", "date": "2024-01-01", "donor": "2024-01-05"}
  ]
}
```

File paths are relative to the manifest directory. Region names are `ncp`, `yrd`, and `yinchuan_helan`; each needs training cases. Training years are 2022/2023 and development year is 2024. This abbreviated schema is illustrative. Generate a complete synthetic manifest using `make_training_fixture.py` to check execution.
