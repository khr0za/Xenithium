#!/usr/bin/env python3
"""Pack a bf16 weight [E, N, K] (row-major, output-major like nn.Linear) into the
VNNI DPAS tile layout the ESIMD xmx::dpas B operand needs.

One 16K x 16N "call" is 256 bf16 at element  (kin//2)*32 + lane*2 + (kin & 1),
where kin = k within the call (0..15) and lane = n within the 16-col tile (0..15).
Blocks are ordered [g = K/128][t = N/16]; each block has 8 calls (j = 0..7) of 256.
Call (g, t, j) base offset = ((g*(N//16) + t)*8 + j) * 256. Requires N % 16 == 0
and K % 128 == 0 (true for Qwen4-35B: gate_up N=1024 K=2048, down N=2048 K=512).

The reference index function matches src/kernels/pack.cpp dense_elem (no-tail case).
Run this file to self-test the vectorized packer against that reference.
"""
import torch


def vnni_pack(W):
    """W [E, N, K] bf16 -> [E, N*K] bf16 in DPAS call order."""
    E, N, K = W.shape
    assert N % 16 == 0 and K % 128 == 0, (N, K)
    # dims: [E, t(N/16), lane(16), g(K/128), j(8), kin_hi(8), kin_lo(2)]
    w = W.view(E, N // 16, 16, K // 128, 8, 8, 2)
    # target order [E, g, t, j, kin_hi, lane, kin_lo]
    w = w.permute(0, 3, 1, 4, 5, 2, 6).contiguous()
    return w.view(E, N * K)


def _dense_elem(N, K, row, col):
    """Reference element offset of W[row][col] in the packed layout (K%128==0)."""
    tiles = N // 16
    t = row // 16
    lane = row % 16
    g = col // 128
    kk = col % 128
    j = kk // 16
    kin = kk % 16
    in_call = j * 256 + (kin // 2) * 32 + lane * 2 + (kin & 1)
    return (g * tiles + t) * (8 * 256) + in_call


def _selftest():
    torch.manual_seed(0)
    for N, K in [(32, 128), (1024, 2048), (2048, 512)]:
        W = torch.arange(N * K, dtype=torch.float32).view(1, N, K)
        packed = vnni_pack(W.to(torch.bfloat16)).view(-1).float()
        # spot-check a scatter of (row, col) pairs against the reference index
        bad = 0
        rng = torch.Generator().manual_seed(1)
        for _ in range(2000):
            row = int(torch.randint(N, (1,), generator=rng))
            col = int(torch.randint(K, (1,), generator=rng))
            want = W[0, row, col]
            got = packed[_dense_elem(N, K, row, col)]
            # bf16 round-trip of a large int differs; compare the bf16-rounded value
            if got.item() != want.to(torch.bfloat16).float().item():
                bad += 1
        print(f"N={N} K={K} packed_numel={packed.numel()} mismatches={bad}/2000")
        assert bad == 0
    print("vnni_pack self-test PASS")


if __name__ == "__main__":
    _selftest()
