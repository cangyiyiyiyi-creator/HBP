"""Canonical raw14 guards; unchanged OBCT mathematical forward and initialization."""
import torch
from original import Model as Original

class Model(Original):
    def forward(self, *args):
        if len(args) != 14 or any(not torch.is_tensor(t) or not t.is_cuda for t in args):
            raise RuntimeError('exact raw14 CUDA tensors required')
        if any(t.device != args[0].device for t in args):
            raise RuntimeError('raw14 input devices must match')
        out = super().forward(*(t.to(dtype=torch.float32) for t in args))
        if out.ndim != 4 or out.shape[1] != 1 or out.dtype != torch.float32 or not out.is_cuda:
            raise RuntimeError('CUDA float32 B1HW output required')
        return out

    def loss_for_batch(self, batch):
        pred, y, keep, miss = (batch[k] for k in ('pred', 'y', 'keep', 'miss'))
        if any(not torch.is_tensor(t) for t in (pred,y,keep,miss)):
            raise TypeError('canonical loss tensors required')
        if pred.ndim != 4 or pred.shape[1] != 1 or any(t.shape != pred.shape for t in (y,keep,miss)):
            raise ValueError('canonical pred/y/keep/miss B1HW shapes must agree')
        if not pred.is_cuda or pred.dtype != torch.float32:
            raise RuntimeError('CUDA float32 prediction required')
        if any(t.device != pred.device for t in (y,keep,miss)) or y.dtype != torch.float32:
            raise RuntimeError('canonical target/masks must share CUDA device; y float32')
        if not torch.isfinite(pred).all():
            raise FloatingPointError('prediction must be finite everywhere')
        if torch.is_grad_enabled() and not pred.requires_grad:
            raise RuntimeError('differentiable prediction required')
        return super().loss_for_batch(batch)

    def active_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
