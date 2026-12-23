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
    """y = x r (1 + weight), optionally per group of size group_size along the last dim."""
    @staticmethod
    def forward(ctx, x, weight, eps, group_size=None):
        xf = x.to(_wide(x))
        w = weight.to(xf.dtype)
        if group_size is not None:
            xf = xf.unflatten(-1, (-1, group_size))
            w = w.unflatten(-1, (-1, group_size))
        r = _r(xf, eps)
        ctx.save_for_backward(x, weight, r)
        ctx.group_size = group_size
        out = (xf * r).mul_(1.0 + w)
        if group_size is not None:
            out = out.flatten(-2)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, r = ctx.saved_tensors
        gs = ctx.group_size
        dt = _wide(x)
        xf, d, w = x.to(dt, copy=True), dy.to(dt), weight.to(dt)
        if gs is not None:
            xf = xf.unflatten(-1, (-1, gs))
            d = d.unflatten(-1, (-1, gs))
            w = w.unflatten(-1, (-1, gs))
            dw = (d * xf).mul_(r).flatten(0, -3).sum(0).reshape_as(weight).to(weight.dtype)
            dx = _dx(xf, r, d * (1.0 + w)).flatten(-2).to(x.dtype)
        else:
            dw = (d * xf).mul_(r).flatten(0, -2).sum(0).to(weight.dtype)
            dx = _dx(xf, r, d * (1.0 + w)).to(x.dtype)
        return dx, dw, None, None


class RMSNormGated(torch.autograd.Function):
    """y = weight (x r) act(gate); x r goes back to the input type before the product, as in transformers."""
    @staticmethod
    def forward(ctx, x, gate, weight, eps, activation="silu"):
        xf = x.to(_wide(x))
        r = _r(xf, eps)
        ctx.save_for_backward(x, gate, weight, r)
        ctx.activation = activation
        gf = gate.to(xf.dtype)
        act = F.silu(gf) if activation == "silu" else torch.sigmoid(gf)
        return (act * (weight * (xf * r).to(x.dtype))).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, r = ctx.saved_tensors
        dt = _wide(x)
        xf, gf, d = x.to(dt, copy=True), gate.to(dt), dy.to(dt)
        n = (xf * r).to(x.dtype)
        sg = torch.sigmoid(gf)
        if ctx.activation == "silu":
            act = gf * sg
            dact = sg * (1.0 + gf * (1.0 - sg))
        else:
            act = sg
            dact = sg * (1.0 - sg)
        dgate = (d * (weight * n)).mul_(dact).to(gate.dtype)
        dh = d * act
        dw = (dh * n).flatten(0, -2).sum(0).to(weight.dtype)
        return _dx(xf, r, dh.mul_(weight)).to(x.dtype), dgate, dw, None, None


def connect_norms(modeling):
    if hasattr(modeling, "Qwen3_5RMSNorm"):
        modeling.Qwen3_5RMSNorm.forward = lambda self, x: RMSNorm.apply(x, self.weight, self.eps)
    if hasattr(modeling, "Qwen3_5RMSNormGated"):
        modeling.Qwen3_5RMSNormGated.forward = \
            lambda self, h, gate: RMSNormGated.apply(h, gate, self.weight, self.variance_epsilon)
    if hasattr(modeling, "Qwen4MoeTextRMSNorm"):
        modeling.Qwen4MoeTextRMSNorm.forward = \
            lambda self, x: RMSNorm.apply(x, self.weight, self.eps, self.group_size)
    if hasattr(modeling, "Qwen4MoeTextRMSNormGated"):
        orig = modeling.Qwen4MoeTextRMSNormGated.forward
        def _q4_gated(self, h, gate):
            if self.activation in ("silu", "sigmoid"):
                return RMSNormGated.apply(h, gate, self.weight, self.variance_epsilon, self.activation)
            return orig(self, h, gate)
        modeling.Qwen4MoeTextRMSNormGated.forward = _q4_gated
