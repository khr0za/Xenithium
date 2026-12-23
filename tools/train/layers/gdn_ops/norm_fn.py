"""The two RMS norms of Qwen3.5 with a hand-written backward: the same FP32 maths as transformers,
but only the inputs stay in VRAM, not the FP32 copies that autograd keeps."""
import torch
import torch.nn.functional as F


def _wide(x):
    return x.dtype if x.dtype == torch.float64 else torch.float32


def _r(xf, eps):
    return torch.rsqrt(torch.linalg.vecdot(xf, xf).div_(xf.shape[-1]).add_(eps)).unsqueeze(-1)


def _dx(xf, r, dn):
    """n = x r, r = (mean(x^2) + eps)^-1/2  ->  dx = r dn - r^3 mean(x dn) x. Uses dn and xf as work space."""
    c = torch.linalg.vecdot(xf, dn).unsqueeze(-1).div_(xf.shape[-1]).mul_(r * r)
    return dn.sub_(xf.mul_(c)).mul_(r)


class RMSNorm(torch.autograd.Function):
    """y = x r (1 + weight)"""
    @staticmethod
    def forward(ctx, x, weight, eps):
        xf = x.to(_wide(x))
        r = _r(xf, eps)
        ctx.save_for_backward(x, weight, r)
        return (xf * r).mul_(1.0 + weight.to(xf.dtype)).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, r = ctx.saved_tensors
        dt = _wide(x)
        xf, d = x.to(dt, copy=True), dy.to(dt)
        dw = (d * xf).mul_(r).flatten(0, -2).sum(0).to(weight.dtype)
        return _dx(xf, r, d * (1.0 + weight.to(dt))).to(x.dtype), dw, None


class RMSNormGated(torch.autograd.Function):
    """y = weight (x r) silu(gate); x r goes back to the input type before the product, as in transformers."""
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        xf = x.to(_wide(x))
        r = _r(xf, eps)
        ctx.save_for_backward(x, gate, weight, r)
        return (F.silu(gate.to(xf.dtype)) * (weight * (xf * r).to(x.dtype))).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, r = ctx.saved_tensors
        dt = _wide(x)
        xf, gf, d = x.to(dt, copy=True), gate.to(dt), dy.to(dt)
        n = (xf * r).to(x.dtype)
        sg = torch.sigmoid(gf)
        dgate = (d * (weight * n)).mul_(sg * (1 + gf * (1 - sg))).to(gate.dtype)
        dh = d * (gf * sg)
        dw = (dh * n).flatten(0, -2).sum(0).to(weight.dtype)
        return _dx(xf, r, dh.mul_(weight)).to(x.dtype), dgate, dw, None


def connect_norms(modeling):
    modeling.Qwen3_5RMSNorm.forward = lambda self, x: RMSNorm.apply(x, self.weight, self.eps)
    modeling.Qwen3_5RMSNormGated.forward = \
        lambda self, h, gate: RMSNormGated.apply(h, gate, self.weight, self.variance_epsilon)
