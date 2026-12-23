#!/usr/bin/env python3
"""Reference (torch) adjoint recurrence for the gated-delta scan backward, and a CPU self-check
against autograd. This proves the maths before they are ported to the SYCL backward kernel; it is
not the fast path (it has the same per-chunk launch overhead as autograd).

Forward per chunk c (state S_in -> S_out):
  vn    = u - kc @ S_in
  out   = q @ S_in + a @ vn
  S_out = d * S_in + k^T @ vn
Adjoint (reverse over chunks, carrying dS = dL/dS_out):
  dvn   = k @ dS + a^T @ dout
  dq    = dout @ S_in^T
  dk    = vn   @ dS^T
  da    = dout @ vn^T
  du    = dvn
  dkc   = -(dvn @ S_in^T)
  dd    = <S_in, dS>                         (sum over DK,DV)
  dS_in = d * dS + q^T @ dout - kc^T @ dvn   (carry to chunk c-1)
"""
import torch


def scan_backward_ref(q, k, u, kc, a, d, dout, S0=None):
    """All tensors [B,H,NC,C,*]; d is [B,H,NC]; dout [B,H,NC,C,DV]. Returns grads for
    (q, k, u, kc, a, d) matching the gdn._scan inputs."""
    B, H, NC, C, DK = q.shape
    DV = u.shape[-1]
    tr = lambda x: x.transpose(-1, -2)
    S = torch.zeros(B, H, DK, DV, dtype=q.dtype, device=q.device) if S0 is None else S0.clone()
    S_traj, vn_traj = [], []
    for c in range(NC):
        S_traj.append(S)
        vn = u[:, :, c] - kc[:, :, c] @ S
        vn_traj.append(vn)
        S = d[:, :, c][..., None, None] * S + tr(k[:, :, c]) @ vn

    dq, dk, du = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(u)
    dkc, da, dd = torch.zeros_like(kc), torch.zeros_like(a), torch.zeros_like(d)
    dS = torch.zeros(B, H, DK, DV, dtype=q.dtype, device=q.device)
    for c in reversed(range(NC)):
        S_in, vn, do = S_traj[c], vn_traj[c], dout[:, :, c]
        di = d[:, :, c][..., None, None]
        dvn = k[:, :, c] @ dS + tr(a[:, :, c]) @ do
        dq[:, :, c] = do @ tr(S_in)
        dk[:, :, c] = vn @ tr(dS)
        da[:, :, c] = do @ tr(vn)
        du[:, :, c] = dvn
        dkc[:, :, c] = -(dvn @ tr(S_in))
        dd[:, :, c] = (S_in * dS).sum(dim=(-1, -2))
        dS = di * dS + tr(q[:, :, c]) @ do - tr(kc[:, :, c]) @ dvn
    return dq, dk, du, dkc, da, dd


def _selfcheck():
    from gdn import _scan
    torch.manual_seed(0)
    B, H, NC, C, DK, DV = 1, 2, 5, 64, 128, 128
    mk = lambda *s: torch.randn(*s, dtype=torch.float64)
    q = mk(B, H, NC, C, DK).requires_grad_(True)
    k = mk(B, H, NC, C, DK).requires_grad_(True)
    u = mk(B, H, NC, C, DV).requires_grad_(True)
    kc = mk(B, H, NC, C, DK).requires_grad_(True)
    a = mk(B, H, NC, C, C).tril().requires_grad_(True)  # intra is lower-tri
    d = (-torch.rand(B, H, NC).double()).requires_grad_(True)  # per-chunk decay <= 0 -> use exp? here raw
    dout = mk(B, H, NC, C, DV)

    out, _ = _scan(q, k, u, kc, a, d[..., None, None], None)
    out.backward(dout)
    ga = [q.grad, k.grad, u.grad, kc.grad, a.grad, d.grad]

    with torch.no_grad():
        gr = scan_backward_ref(q, k, u, kc, a, d, dout, None)
    worst = 0.0
    names = ["q", "k", "u", "kc", "a", "d"]
    for n, x, y in zip(names, ga, gr):
        e = (x - y).abs().max().item() / (x.abs().max().item() + 1e-12)
        worst = max(worst, e)
        print(f"  d{n:3s} rel err = {e:.2e}")
    print(f"worst = {worst:.2e}  ->  {'OK' if worst < 1e-9 else 'MISMATCH'}")
    return 0 if worst < 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
