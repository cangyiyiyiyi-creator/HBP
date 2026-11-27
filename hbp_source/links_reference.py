"""Positive direct links to actually visible residual anchors, on original OBCT."""
import torch
from obct_guarded import Model as OBCT
from geometry import CACHE


def anchor_terms(h, cond, target, keep):
    batch, channels, height, width = h.shape; size = height * width
    drives, degrees = [], []
    for b in range(batch):
        arrays = CACHE.get(keep[b, 0].detach().cpu().numpy())
        indices, distance, valid = (torch.from_numpy(x).to(h.device) for x in arrays)
        valid_count = valid.sum(-1).clamp_min(1).to(h.dtype)
        flat = h[b].reshape(channels, size)
        endpoints = flat[:, indices.reshape(-1)].reshape(channels, size, 3)
        difference = (flat[:, :, None] - endpoints).abs().mean(0)
        c = cond[b, 0].reshape(size)
        weights = .5 * (c[:, None] + c[indices]) / valid_count[:, None]
        weights = weights * torch.exp(-distance.to(h.dtype) / 16.) * torch.exp(-difference)
        weights = weights * valid.to(h.dtype)
        residual = target[b, 0].reshape(size)
        drives.append((weights * residual[indices]).sum(-1).reshape(1, height, width))
        degrees.append(weights.sum(-1).reshape(1, height, width))
    return torch.stack(drives), torch.stack(degrees)


class Model(OBCT):
    def _solve_transport(self, base, observed, keep, h):
        source = .25 * torch.tanh(self.head_source(h))
        cond = .05 + 1.95 * torch.sigmoid(self.head_cond(h))
        lam = .02 + .18 * torch.sigmoid(self.head_lam(h))
        masks = [torch.ones_like(cond) for _ in range(4)]
        masks[0][..., :, -1] = 0.; masks[1][..., :, 0] = 0.
        masks[2][..., -1, :] = 0.; masks[3][..., 0, :] = 0.
        edges = tuple(.5 * (cond + shift(cond)) * mask for shift, mask in zip(
            (self._east, self._west, self._south, self._north), masks))
        target = torch.where(keep, observed - base, torch.zeros_like(base))
        drive, degree = anchor_terms(h, cond, target, keep)
        ae, aw, ass, an = edges
        den = lam + ae + aw + ass + an + 1e-6
        den = den + degree
        r = target
        for _ in range(self.iterations):
            num = source
            num = num + ae * self._east(r)
            num = num + aw * self._west(r)
            num = num + ass * self._south(r)
            num = num + an * self._north(r)
            r = torch.where(keep, target, (num + drive) / den)
        return base + r
