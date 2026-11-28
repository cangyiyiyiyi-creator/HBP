"""Exact function copies from frozen formal data.py; origin in SOURCE_FREEZE."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

def starts(size):
    return sorted(set(list(range(0, size - 40 + 1, 20)) + [size - 40]))

def features(xs, xt, xc, extra, extra_climate, p0, raw):
    # No label/miss argument; raw pre-copy neural values avoid zero innovation.
    keep = xs[1] > .5
    residual = np.where(keep, xs[0] - raw, 0.)
    support = gaussian_filter(keep.astype(float), 4, mode='constant', cval=0)
    propagated = gaussian_filter(residual, 4, mode='constant', cval=0) / (support + .02)
    f = np.stack((extra[0] - p0, extra[1] - p0, keep.astype(float), support, residual,
                  propagated, xc[0] - p0, xt[0] - p0, xs[2], xs[4])).astype('float32')
    cp = np.stack((extra_climate[0] - p0, extra_climate[1] - p0)).astype('float32')
    if not np.isfinite(f).all() or not np.isfinite(cp).all():
        raise FloatingPointError('features')
    return f, cp

@torch.no_grad()
def teacher_extract(model, z, device):
    """Sliding-window extraction of teacher prediction, pre-copy value and 24-channel latent.

    One frozen forward pass per crop.  Hooks read the InputUNet feature f and the
    residual output, so p0/raw are bit-identical to Reconstruction.forward while
    the latent is the same 24-channel representation used by FICA.
    """
    model.eval()
    h, w = z['y'].shape[-2:]
    positions = [(i, j) for i in starts(h) for j in starts(w)]
    final = np.zeros((h, w), dtype=np.float64)
    raw = np.zeros_like(final)
    latent = np.zeros((24, h, w), dtype=np.float64)
    den = np.zeros_like(final)
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, 40)))
    weight = edge[:, None] * edge[None, :]
    features_seen = []
    residuals_seen = []
    h_feature = model.backbone.register_forward_hook(
        lambda _m, _i, out: features_seen.append(out))
    h_residual = model.residual.register_forward_hook(
        lambda _m, _i, out: residuals_seen.append(out))
    try:
        for begin in range(0, len(positions), 12):
            crops = positions[begin:begin + 12]
            inputs = [torch.stack([
                torch.from_numpy(z[k][:, i:i + 40, j:j + 40].copy()) for i, j in crops
            ]).to(device) for k in ('xs', 'xt', 'xc', 'extra')]
            features_seen.clear()
            residuals_seen.clear()
            pred = model(*inputs)
            if len(features_seen) != 1 or len(residuals_seen) != 1:
                raise RuntimeError('unexpected teacher hook count')
            xs = inputs[0]
            raw_batch = xs[:, :1] + residuals_seen[-1]
            expected = torch.where(xs[:, 1:2] > .5, xs[:, :1], raw_batch)
            if not torch.equal(pred, expected):
                raise RuntimeError('teacher extraction disagrees with frozen forward')
            f = features_seen[-1]
            for (i, j), a, b, c in zip(
                    crops, pred[:, 0].cpu().numpy(), raw_batch[:, 0].cpu().numpy(),
                    f.cpu().numpy()):
                final[i:i + 40, j:j + 40] += a * weight
                raw[i:i + 40, j:j + 40] += b * weight
                latent[:, i:i + 40, j:j + 40] += c * weight[None]
                den[i:i + 40, j:j + 40] += weight
    finally:
        h_feature.remove()
        h_residual.remove()
    return (final / den).astype('float32'), (raw / den).astype('float32'), \
        (latent / den[None]).astype('float32')

def kernel_features(xt, rawclimate, annual, lat, lon):
    """Current-observation-free kernel features; kept identical to the frozen C3K builder."""
    hist = xt[12:19][::-1]
    mask = xt[19:26][::-1] > .5
    means = []
    availability = []
    for days in (3, 7):
        count = mask[:days].sum(0)
        value = np.where(mask[:days], hist[:days], 0).sum(0)
        mean = np.divide(value, count, out=rawclimate.copy(), where=count > 0)
        means.append((mean - rawclimate) / .1)
        availability.append(count / days)
    yy, xx = np.meshgrid(
        (np.asarray(lat, float) - 34) / 7,
        (np.asarray(lon, float) - 112) / 11, indexing='ij')
    result = np.stack((*means, *availability, rawclimate / .3, yy, xx,
                       annual[0], annual[1])).astype('float32')
    if result.shape[0] != 9 or not np.isfinite(result).all():
        raise RuntimeError('kernel features')
    return result
