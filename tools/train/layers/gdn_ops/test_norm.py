"""The norms of norm_fn against transformers: output and gradients in FP64, FP32 and BF16."""
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from gdn_ops.norm_fn import RMSNorm, RMSNormGated

torch.manual_seed(0)
ok = True
for dt, tol in ((torch.float64, 1e-12), (torch.float32, 2e-6), (torch.bfloat16, 1e-2)):
    for gated in (False, True):
        D = 128 if gated else 640
        m = (M.Qwen3_5RMSNormGated if gated else M.Qwen3_5RMSNorm)(D).to(dt)
        torch.nn.init.normal_(m.weight, 1.0 if gated else 0.0, 0.3)
        xs = [torch.randn(2, 300, D, dtype=dt).requires_grad_() for _ in range(1 + gated)]
        with torch.no_grad():
            xs[0].mul_(torch.logspace(-3, 1, 300, dtype=dt)[:, None])
        dy = torch.randn(2, 300, D, dtype=dt)
        ps = xs + [m.weight]
        y0 = m(*xs)
        g0 = torch.autograd.grad(y0, ps, dy)
        y1 = (RMSNormGated if gated else RMSNorm).apply(*ps, 1e-6)
        g1 = torch.autograd.grad(y1, ps, dy)
        # transformers computes a FP64 input in FP32: the reference for FP64 is then only FP32
        e = [((a - b).double().norm() / b.double().norm()).item() for a, b in zip((y1, *g1), (y0, *g0))]
        good = max(e) < (2e-6 if dt == torch.float64 else tol) and all(a.dtype == b.dtype for a, b in zip((y1, *g1), (y0, *g0)))
        ok &= good
        print(f"{str(dt)[6:]:9s} gated={gated!s:5s} rel. error out and grads: " + " ".join(f"{v:.1e}" for v in e), "OK" if good else "FAIL")
    if dt == torch.float64:
        x, g, w = (torch.randn(s, dtype=dt).requires_grad_() for s in ((2, 3, 8), (2, 3, 8), (8,)))
        ok &= torch.autograd.gradcheck(lambda a, b: RMSNorm.apply(a, b, 1e-6), (x, w))
        ok &= torch.autograd.gradcheck(lambda a, b, c: RMSNormGated.apply(a, b, c, 1e-6), (x, g, w))
        print("finite differences OK")
print("ALL OK" if ok else "FAILED")
