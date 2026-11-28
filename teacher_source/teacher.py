import numpy as np
import torch
from torch import nn
from network import InputUNet
import legacy_ops as ops
from io_helpers import KEYS, CHANNELS
SPATIAL_CHANNELS=8
TEMPORAL_CHANNELS=26
SEASON_CHANNELS=9

class FrozenTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = InputUNet(SPATIAL_CHANNELS + TEMPORAL_CHANNELS + SEASON_CHANNELS + 3,
                                 24, base=24, depth=3)
        self.residual = nn.Conv2d(24, 1, 1)
        self.gate = nn.Conv2d(24, 1, 1)

    def forward(self, xs, xt, xc, extra):
        f = self.backbone(torch.cat((xs, xt, xc, torch.zeros_like(extra)), 1))
        raw = xs[:, :1] + self.residual(f)
        return torch.where(xs[:, 1:2] > .5, xs[:, :1], raw), raw, f

@torch.no_grad()
def build(model, raw, lat, lon):
    assert set(raw) == set(KEYS[9:])
    h, w = raw['xs'].shape[-2:]
    assert h >= 40 and w >= 40
    for k, ch in zip(KEYS[9:], CHANNELS[9:]):
        assert raw[k].dtype == np.float32 and raw[k].shape == (ch, h, w) and np.isfinite(raw[k]).all()
    positions = [(i, j) for i in ops.starts(h) for j in ops.starts(w)]
    final, precopy, den = [np.zeros((h, w), dtype=np.float64) for _ in range(3)]
    latent = np.zeros((24, h, w), dtype=np.float64)
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, 40)))
    weight = edge[:, None] * edge[None, :]
    for begin in range(0, len(positions), 12):
        crops = positions[begin:begin + 12]
        inputs = [torch.stack([torch.from_numpy(raw[k][:, i:i + 40, j:j + 40].copy())
                               for i, j in crops]).cuda() for k in KEYS[9:13]]
        a, b, c = model(*inputs)
        for (i, j), pp, rr, ff in zip(crops, a[:, 0].cpu().numpy(), b[:, 0].cpu().numpy(), c.cpu().numpy()):
            final[i:i + 40, j:j + 40] += pp * weight
            precopy[i:i + 40, j:j + 40] += rr * weight
            latent[:, i:i + 40, j:j + 40] += ff * weight[None]
            den[i:i + 40, j:j + 40] += weight
    assert (den > 0).all()
    # This cast is in the original combo2 legacy_ops.teacher_extract. The older
    # natural evaluator kept float64 p0 while forming features; do not reuse it.
    p0 = (final / den).astype('float32')
    precopy = (precopy / den).astype('float32')
    latent = (latent / den[None]).astype('float32')
    f, cp = ops.features(*(raw[k] for k in KEYS[9:]), p0, precopy)
    result = dict(features=f, climate_pair=cp, p0=p0[None], keep=raw['xs'][1:2] > .5,
                  observed=raw['xs'][0:1].copy(), latent=latent,
                  kernel_base=ops.kernel_features(raw['xt'], raw['xc'][0], raw['xc'][3:5], lat, lon),
                  prior_cams=raw['extra'][0:1].copy(), prior_climate=raw['extra_climate'][0:1].copy())
    result.update({k: raw[k].copy() for k in KEYS[9:]})
    for k, ch in zip(KEYS, CHANNELS):
        assert result[k].shape == (ch, h, w) and np.isfinite(result[k]).all()
        assert result[k].dtype == (np.bool_ if k == 'keep' else np.float32)
    return result
