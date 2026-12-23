"""The whole gated-delta core as one autograd function, with a backward written by hand.

Same maths as gdn._preprocess + gdn._scan, FP32 throughout. What is different from autograd:
  - k k^T and q k^T are computed once for each key head, not once for each value head;
  - the backward of the unit-triangular inverse needs two products with inv^T, not a backward
    through each doubling step;
  - the scan is scan_fn.recur.

For one value head and one chunk, with e = exp(cumsum(g)), pw[i,j] = e_i / e_j for j <= i, else 0:
  A = strict_lower(b_i (k_i . k_j) pw)     intra = (q_i . k_j) pw     inv = (I + A)^-1
  u = inv (b v)     kc = inv (b e k)       q1 = e q     k1 = (e_last / e) k     d = e_last
Tensor layout: [K, R, NC, C, *] with K = batch * key heads and R = value heads for each key head;
a tensor that is the same for all value heads of a key head has R = 1.
"""
import torch
import torch.nn.functional as F

try:
    from . import scan_fn
except ImportError:  # run from this folder
    import scan_fn

EPS = 1e-6


def _chunks(x, C, K_first, R, dt):
    """[B, T, heads, D] -> [B * nk, R, NC, C, D]; heads = nk * R."""
    B, T, H, D = x.shape
    x = F.pad(x, (0, 0, 0, 0, 0, -T % C)) if T % C else x
    return x.unflatten(1, (-1, C)).permute(0, 3, 1, 2, 4).to(dt).reshape(K_first, R, -1, C, D)


def _unchunk(x, B, T, dt):
    """The inverse of _chunks."""
    K, R, NC, C, D = x.shape
    return x.reshape(B, -1, NC, C, D).permute(0, 2, 3, 1, 4).to(dt).flatten(1, 2)[:, :T]


def _normalize(x, scale):
    r = torch.rsqrt((x * x).sum(-1, keepdim=True).add_(EPS))
    return x * (r * scale), r


def _normalize_bwd(y, r, scale, dy):
    """y = scale r x, r = (x.x + eps)^-1/2  ->  dx = scale r dy - scale r^3 (x.dy) x, with x = y / (scale r)."""
    dot = (y * dy).sum(-1, keepdim=True)
    return (dy * (r * scale)).sub_(y * (dot * r / scale))


def _unit_lower_inverse(A):
    C = A.shape[-1]
    inv, p, n = torch.eye(C, dtype=A.dtype, device=A.device) - A, A @ A, 2
    while n < C:
        inv = torch.baddbmm(inv.flatten(0, 2), inv.flatten(0, 2), p.flatten(0, 2)).view_as(A)
        n *= 2
        if n < C:
            p = p @ p
    return inv


class Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, g, beta, C):
        B, T, nk, dk = key.shape
        nv = value.shape[2]
        K, R, out_dt = B * nk, nv // nk, query.dtype
        dt = torch.float64 if key.dtype == torch.float64 else torch.float32
        scale = dk ** -0.5
        q, rq = _normalize(_chunks(query, C, K, 1, dt), scale)
        k, rk = _normalize(_chunks(key, C, K, 1, dt), 1.0)
        v = _chunks(value, C, K, R, dt)
        b = _chunks(beta.unsqueeze(-1), C, K, R, dt)                          # [K, R, NC, C, 1]
        cd = _chunks(g.unsqueeze(-1), C, K, R, dt).cumsum(3)
        e = cd.exp()
        pw = (cd - cd.mT).exp_().tril_()
        kk = k @ k.mT
        A = (kk * pw).mul_(b).tril_(-1)
        intra = (q @ k.mT) * pw
        inv = _unit_lower_inverse(A)
        u, kc = inv @ (v * b), inv @ (k * (b * e))
        el = (cd[..., -1:, :] - cd).exp_()                                    # e_last / e
        q1, k1, d = q * e, k * el, e[..., -1, 0]
        flat = [x.flatten(0, 1) for x in (q1, k1, u, kc, intra)]
        traj, vn = scan_fn.recur(flat[3], flat[1], flat[2], None, d.flatten(0, 1), -1.0, 1.0, False)
        out = (flat[0] @ traj).add_(flat[4] @ vn)
        ctx.save_for_backward(q, rq, k, rk, value, b, e, el, pw, kk, A, intra, inv, u, kc, q1, k1, d, traj, vn)
        ctx.meta = (B, T, K, R, C, dt, scale, tuple(x.dtype for x in (query, key, value, g, beta)))
        return _unchunk(out.unflatten(0, (K, R)), B, T, out_dt)

    @staticmethod
    def backward(ctx, dout):
        q, rq, k, rk, value, b, e, el, pw, kk, A, intra, inv, u, kc, q1, k1, d, traj, vn = ctx.saved_tensors
        B, T, K, R, C, dt, scale, dts = ctx.meta
        do = _chunks(dout, C, K, R, dt).flatten(0, 1)
        n = lambda x: x.flatten(0, 1)
        # the scan (scan_fn.Scan.backward)
        dtraj, du = scan_fn.recur(n(k1), n(kc), n(intra).mT @ do, n(q1).mT @ do, n(d), 1.0, -1.0, True)
        h = lambda x: x.unflatten(0, (K, R))
        dq1, dk1 = h(do @ traj.mT), h(vn @ dtraj.mT)
        dkc = h((du @ traj.mT).neg_())
        dintra = h(do @ vn.mT)
        dd = (traj.flatten(2).unsqueeze(2) @ dtraj.flatten(2).unsqueeze(3)).view_as(d)
        du = h(du)
        del traj, dtraj, vn, do
        # u = inv y, kc = inv z: dy = inv^T du, dz = inv^T dkc, dA = -(dy u^T + dz kc^T)
        dy, dz = inv.mT @ du, inv.mT @ dkc
        dA = (dy @ u.mT).add_(dz @ kc.mT).neg_()
        v = _chunks(value, C, K, R, dt)
        kz = (k * dz).sum(-1, keepdim=True)                                   # k . dz
        db = (v * dy).sum(-1, keepdim=True) + e * kz
        dval = dy * b
        # the logarithm of each scale factor: dcd collects d/d(cumsum(g))
        tA, tI = dA * A, dintra * intra
        s = tA.tril(-1).add_(tI)
        dcd = s.sum(-1, keepdim=True).sub_(s.sum(-2, keepdim=True).mT)
        dcd += (q1 * dq1).sum(-1, keepdim=True) + b * e * kz
        sk = (k1 * dk1).sum(-1, keepdim=True)
        dcd -= sk
        dcd[..., -1:, :] += sk.sum(-2, keepdim=True) + (dd * d)[..., None, None]
        # products with k: G = strict_lower(dA pw), H = dintra pw
        G, H = dA.mul_(pw).tril_(-1), dintra.mul_(pw)
        db += (G * kk).sum(-1, keepdim=True)
        G.mul_(b)
        s1 = lambda x: x.sum(1, keepdim=True)                                 # over the value heads
        Gs, Hs = s1(G), s1(H)
        dq = s1(dq1.mul_(e)).add_(Hs @ k)
        dk = s1(dk1.mul_(el).add_(dz.mul_(b * e))).add_((Gs + Gs.mT) @ k).add_(Hs.mT @ q)
        dg = dcd.flip(3).cumsum(3).flip(3)
        dquery = _normalize_bwd(q, rq, scale, dq)
        dkey = _normalize_bwd(k, rk, 1.0, dk)
        back = lambda x, i: _unchunk(x, B, T, dts[i])
        return back(dquery, 0), back(dkey, 1), back(dval, 2), back(dg, 3).squeeze(-1), back(db, 4).squeeze(-1), None


def gated_delta_core(query, key, value, g, beta, chunk_size=64):
    return Core.apply(query, key, value, g, beta, chunk_size)
