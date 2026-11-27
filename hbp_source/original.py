import math
from typing import Any

import torch
import torch.nn as nn


def _batch_attr(batch: Any, *names: str) -> Any:
    for name in names:
        if isinstance(batch, dict):
            if name in batch:
                return batch[name]
        elif hasattr(batch, name):
            return getattr(batch, name)
    return None


class _ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm1(x))
        y = self.conv1(y)
        y = self.act(self.norm2(y))
        y = self.conv2(y)
        return x + y


class Model(nn.Module):
    """
    R29B candidate: Observation-Boundary Conductance Transport.

    control=False:
        full-input encoder -> direct base b -> learned conductance/source
        -> clamped screened graph diffusion with K as Dirichlet boundary.
    control=True:
        the same encoder and the same direct base b, no boundary solve.
        Main-only 1x1 heads are frozen explicitly; state_dict keys/shapes
        remain identical.
    """

    def __init__(
        self,
        control: bool = False,
        width: int = 64,
        depth: int = 6,
        iterations: int = 32,
    ) -> None:
        super().__init__()
        if width % 8 != 0:
            raise ValueError("width must be divisible by 8 for GroupNorm")
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if iterations < 1:
            raise ValueError("iterations must be >= 1")

        self.control = bool(control)
        self.width = int(width)
        self.iterations = int(iterations)

        base_dilations = (1, 2, 4, 8, 16, 1, 2, 4)
        dilations = tuple(
            base_dilations[i % len(base_dilations)] for i in range(depth)
        )

        self.stem = nn.Conv2d(
            99, width, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.stem_norm = nn.GroupNorm(8, width)
        self.stem_act = nn.SiLU()
        self.blocks = nn.ModuleList([_ResBlock(width, d) for d in dilations])

        # Five channels with O-free semantics under the supplied contract:
        # prior_cams, prior_climate, extra[0], extra_climate[0], xc[0].
        self.prior_mix = nn.Conv2d(
            5, 1, kernel_size=1, stride=1, padding=0, bias=True
        )

        self.head_base = nn.Conv2d(
            width, 1, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.head_source = nn.Conv2d(
            width, 1, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.head_cond = nn.Conv2d(
            width, 1, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.head_lam = nn.Conv2d(
            width, 1, kernel_size=1, stride=1, padding=0, bias=True
        )

        self._init_weights()

        # The control is the ordinary full-information direct estimator.
        # It shares encoder and base head; main-only transport heads are
        # explicitly frozen. Total state keys/shapes remain the same.
        if self.control:
            for module in (self.head_source, self.head_cond, self.head_lam):
                for p in module.parameters():
                    p.requires_grad_(False)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for module in (
            self.head_base,
            self.head_source,
            self.head_cond,
            self.head_lam,
        ):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

        # Equal-weight mean of five O-free log-domain priors.
        with torch.no_grad():
            self.prior_mix.weight.fill_(0.2)
            self.prior_mix.bias.zero_()

    @staticmethod
    def _check_input(
        name: str,
        t: torch.Tensor,
        channels: int,
        batch: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        if not torch.is_tensor(t):
            raise TypeError(f"{name} must be a torch.Tensor")
        if t.ndim != 4:
            raise ValueError(f"{name} must be BCHW, got ndim={t.ndim}")
        if (
            t.shape[0] != batch
            or t.shape[1] != channels
            or t.shape[2] != height
            or t.shape[3] != width
        ):
            raise ValueError(
                f"{name} shape mismatch: got {tuple(t.shape)}, "
                f"expected ({batch},{channels},{height},{width})"
            )
        if t.device != device:
            raise ValueError(f"{name} device mismatch: {t.device} vs {device}")
        if t.dtype != torch.float32:
            t = t.to(dtype=torch.float32)
        return t

    @staticmethod
    def _east(x: torch.Tensor) -> torch.Tensor:
        # out[..., j] = x[..., j+1], last column zero.
        pad = x.new_zeros((x.shape[0], x.shape[1], x.shape[2], 1))
        return torch.cat((x[..., :, 1:], pad), dim=-1)

    @staticmethod
    def _west(x: torch.Tensor) -> torch.Tensor:
        # out[..., j] = x[..., j-1], first column zero.
        pad = x.new_zeros((x.shape[0], x.shape[1], x.shape[2], 1))
        return torch.cat((pad, x[..., :, :-1]), dim=-1)

    @staticmethod
    def _south(x: torch.Tensor) -> torch.Tensor:
        # out[..., i] = x[..., i+1], last row zero.
        pad = x.new_zeros((x.shape[0], x.shape[1], 1, x.shape[3]))
        return torch.cat((x[..., 1:, :], pad), dim=-2)

    @staticmethod
    def _north(x: torch.Tensor) -> torch.Tensor:
        # out[..., i] = x[..., i-1], first row zero.
        pad = x.new_zeros((x.shape[0], x.shape[1], 1, x.shape[3]))
        return torch.cat((pad, x[..., :-1, :]), dim=-2)

    def _solve_transport(
        self,
        b: torch.Tensor,
        observed_k: torch.Tensor,
        keep_bool: torch.Tensor,
        h: torch.Tensor,
    ) -> torch.Tensor:
        source = 0.25 * torch.tanh(self.head_source(h))
        cond = 0.05 + 1.95 * torch.sigmoid(self.head_cond(h))
        lam = 0.02 + 0.18 * torch.sigmoid(self.head_lam(h))

        # K: Dirichlet boundary O_K - b_K. Q: zero initial residual.
        target = torch.where(keep_bool, observed_k - b, torch.zeros_like(b))

        mask_e = torch.ones_like(cond)
        mask_w = torch.ones_like(cond)
        mask_s = torch.ones_like(cond)
        mask_n = torch.ones_like(cond)
        mask_e[..., :, -1] = 0.0
        mask_w[..., :, 0] = 0.0
        mask_s[..., -1, :] = 0.0
        mask_n[..., 0, :] = 0.0

        # Edge conductance from a positive node conductance field.
        a_e = 0.5 * (cond + self._east(cond)) * mask_e
        a_w = 0.5 * (cond + self._west(cond)) * mask_w
        a_s = 0.5 * (cond + self._south(cond)) * mask_s
        a_n = 0.5 * (cond + self._north(cond)) * mask_n
        den_base = lam + a_e + a_w + a_s + a_n + 1.0e-6

        r = torch.where(keep_bool, target, torch.zeros_like(target))
        for _ in range(self.iterations):
            num = source
            num = num + a_e * self._east(r)
            num = num + a_w * self._west(r)
            num = num + a_s * self._south(r)
            num = num + a_n * self._north(r)
            r_new = num / den_base
            r = torch.where(keep_bool, target, r_new)

        return b + r

    def forward(
        self,
        features10: torch.Tensor,
        climate_pair2: torch.Tensor,
        p0: torch.Tensor,
        keep: torch.Tensor,
        observed: torch.Tensor,
        latent24: torch.Tensor,
        kernel_base9: torch.Tensor,
        prior_cams: torch.Tensor,
        prior_climate: torch.Tensor,
        xs: torch.Tensor,
        xt: torch.Tensor,
        xc: torch.Tensor,
        extra: torch.Tensor,
        extra_climate: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(features10) or features10.ndim != 4:
            raise ValueError("features10 must be a 4-D tensor")
        B, C0, H, W = features10.shape
        if C0 != 10:
            raise ValueError(f"features10 must have 10 channels, got {C0}")
        device = features10.device

        features10 = self._check_input(
            "features10", features10, 10, B, H, W, device
        )
        climate_pair2 = self._check_input(
            "climate_pair2", climate_pair2, 2, B, H, W, device
        )
        p0 = self._check_input("p0", p0, 1, B, H, W, device)
        keep = self._check_input("keep", keep, 1, B, H, W, device)
        observed = self._check_input("observed", observed, 1, B, H, W, device)
        latent24 = self._check_input("latent24", latent24, 24, B, H, W, device)
        kernel_base9 = self._check_input(
            "kernel_base9", kernel_base9, 9, B, H, W, device
        )
        prior_cams = self._check_input(
            "prior_cams", prior_cams, 1, B, H, W, device
        )
        prior_climate = self._check_input(
            "prior_climate", prior_climate, 1, B, H, W, device
        )
        xs = self._check_input("xs", xs, 8, B, H, W, device)
        xt = self._check_input("xt", xt, 26, B, H, W, device)
        xc = self._check_input("xc", xc, 9, B, H, W, device)
        extra = self._check_input("extra", extra, 3, B, H, W, device)
        extra_climate = self._check_input(
            "extra_climate", extra_climate, 3, B, H, W, device
        )

        if not torch.all((keep == 0.0) | (keep == 1.0)):
            raise ValueError("keep must be binary (0/1)")
        keep_bool = keep > 0.5
        if not torch.all(keep_bool.flatten(1).any(dim=1)):
            raise ValueError("keep must be nonempty for every batch item")

        for name, t in (
            ("features10", features10),
            ("climate_pair2", climate_pair2),
            ("p0", p0),
            ("latent24", latent24),
            ("kernel_base9", kernel_base9),
            ("prior_cams", prior_cams),
            ("prior_climate", prior_climate),
            ("xs", xs),
            ("xt", xt),
            ("xc", xc),
            ("extra", extra),
            ("extra_climate", extra_climate),
        ):
            if not torch.isfinite(t).all():
                raise ValueError(f"{name} contains non-finite values")

        observed_at_k = observed[keep_bool]
        if not torch.isfinite(observed_at_k).all():
            raise ValueError("observed contains non-finite values at keep==1")
        observed_k = torch.where(
            keep_bool, observed, torch.zeros_like(observed)
        )

        inp = torch.cat(
            (
                features10,
                climate_pair2,
                p0,
                keep,
                observed_k,
                latent24,
                kernel_base9,
                prior_cams,
                prior_climate,
                xs,
                xt,
                xc,
                extra,
                extra_climate,
            ),
            dim=1,
        )
        if inp.shape[1] != 99:
            raise AssertionError(
                f"internal input channel count is {inp.shape[1]}, expected 99"
            )

        h = self.stem(inp)
        h = self.stem_norm(h)
        h = self.stem_act(h)
        for block in self.blocks:
            h = block(h)

        prior_cat = torch.cat(
            (
                prior_cams,
                prior_climate,
                extra[:, 0:1, :, :],
                extra_climate[:, 0:1, :, :],
                xc[:, 0:1, :, :],
            ),
            dim=1,
        )
        if prior_cat.shape[1] != 5:
            raise AssertionError("prior_cat must have 5 channels")

        b0 = self.prior_mix(prior_cat)
        b = b0 + 1.5 * torch.tanh(self.head_base(h))

        if self.control:
            out = b
        else:
            out = self._solve_transport(b, observed_k, keep_bool, h)

        # Exact K copy; Q keeps the learned field. Outside K observed may
        # contain placeholders and must not affect the selected Q output.
        out = torch.where(keep_bool, observed, out)
        if not torch.isfinite(out).all():
            raise FloatingPointError("model produced non-finite output")
        return out

    def loss_for_batch(self, batch: Any) -> torch.Tensor:
        pred = _batch_attr(batch, "pred")
        if pred is None:
            raise ValueError("batch.pred is required before loss_for_batch")
        y = _batch_attr(batch, "y", "target")
        if y is None:
            raise ValueError("batch.y (or batch.target) is required")
        miss = _batch_attr(batch, "miss", "Q", "q")
        if miss is None:
            raise ValueError("batch.miss (or batch.Q/batch.q) is required")
        keep = _batch_attr(batch, "keep", "K")
        if keep is None:
            raise ValueError(
                "batch.keep (or batch.K) is required for Q/K disjoint guard"
            )

        if not torch.is_tensor(pred) or pred.ndim != 4:
            raise ValueError("batch.pred must be a 4-D tensor")
        if not torch.is_tensor(y) or y.shape != pred.shape:
            raise ValueError(
                "batch.y must be a tensor with the same shape as batch.pred"
            )
        if not torch.is_tensor(miss) or miss.shape != pred.shape:
            raise ValueError(
                "batch.miss must be a tensor with the same shape as batch.pred"
            )
        if not torch.is_tensor(keep) or keep.shape != pred.shape:
            raise ValueError(
                "batch.keep must be a tensor with the same shape as batch.pred"
            )
        if (
            y.device != pred.device
            or miss.device != pred.device
            or keep.device != pred.device
        ):
            raise ValueError(
                "batch.pred/y/miss/keep must be on the same device"
            )

        if not torch.all((miss == 0.0) | (miss == 1.0)):
            raise ValueError("batch.miss must be binary (0/1)")
        if not torch.all((keep == 0.0) | (keep == 1.0)):
            raise ValueError("batch.keep must be binary (0/1)")

        q = miss > 0.5
        if not bool(q.any().item()):
            raise ValueError("empty Q: loss is undefined")
        if bool(torch.any(q & (keep > 0.5)).item()):
            raise ValueError("Q and K must be disjoint")

        # Index Q before any value check: non-supervised placeholders must
        # not pollute the gradient.  Non-finite true Q labels are rejected.
        y_q = y[q]
        pred_q = pred[q]
        if not torch.isfinite(y_q).all():
            raise ValueError("batch.y contains non-finite values on Q")
        if not torch.isfinite(pred_q).all():
            raise ValueError("batch.pred contains non-finite values on Q")

        return torch.abs(pred_q - y_q).mean()
