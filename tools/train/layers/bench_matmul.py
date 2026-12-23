#!/usr/bin/env python3
"""BF16 matmul ceiling for one Arc Pro B70 at the 150 W cap, with Qwen3.8-27B layer shapes.

Step 1 of the training-speed work: the real upper limit. We time only plain BF16 GEMMs of the
shapes that the 8-layer stage runs (6 linear-attention layers + 2 full-attention layers, hidden
5120, seq 4096, micro-batch 1). For each weight matrix we time the three GEMMs of a training step:
forward (fprop), input-gradient (dgrad), weight-gradient (wgrad). The step also recomputes the
forward (activation checkpointing), so the step cost per matrix is 2*fprop + dgrad + wgrad.

The tok/s ceiling it prints is GEMM-only: it assumes the attention cores, the norms, the elementwise
work, every launch gap and every host<->card copy all cost zero. No real layer can beat it.

Run on card 4 under gpu4.lock, pinned to the training CPUs. It reads the card's own energy counter
and clock, so it reports the watts and MHz that held during the GEMMs.
"""
import argparse, glob, json, os, threading, time

BDF = os.environ.get("CARD_BDF", "0000:83:00.0")
PEAK = 183.5e12  # BF16 FLOP/s of one B70 at 2,800 MHz (datasheet)

# Qwen3.8-27B text config.
H, I, HEAD = 5120, 17408, 256
KEY_DIM, VAL_DIM, CONV_DIM = 128 * 16, 128 * 48, 128 * 16 * 2 + 128 * 48   # 2048, 6144, 10240
NH, NKV = 24, 4

# Weight GEMMs of one layer, as (name, K, N). M (= tokens) is set at run time.
MLP = [("mlp.gate_up", H, 2 * I), ("mlp.down", I, H)]
LINEAR = [("lin.in_qkv", H, CONV_DIM), ("lin.in_z", H, VAL_DIM),
          ("lin.in_b", H, 48), ("lin.in_a", H, 48), ("lin.out", VAL_DIM, H)]
FULL = [("full.q", H, NH * HEAD * 2), ("full.k", H, NKV * HEAD),
        ("full.v", H, NKV * HEAD), ("full.o", NH * HEAD, H)]
# 8 contiguous layers = 6 linear + 2 full (full_attention_interval = 4).
STACK = [(6, LINEAR + MLP), (2, FULL + MLP)]


def sampler():
    hw = glob.glob(f"/sys/bus/pci/devices/{BDF}/hwmon/hwmon*")[0]
    fq = f"/sys/bus/pci/devices/{BDF}/tile0/gt0/freq0/act_freq"
    rows, stop = [], threading.Event()

    def run():
        while not stop.is_set():
            rows.append((time.time(), int(open(hw + "/energy1_input").read()), int(open(fq).read())))
            time.sleep(0.02)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return rows, stop


def window(rows, t0, t1):
    r = [x for x in rows if t0 <= x[0] <= t1]
    if len(r) < 3:
        return 0.0, 0.0
    clk = [x[2] for x in r if x[2] > 0]
    return round((r[-1][1] - r[0][1]) / 1e6 / (r[-1][0] - r[0][0]), 1), round(sum(clk) / max(1, len(clk)))


def time_gemm(a, b, secs, rows):
    import torch
    for _ in range(3):
        c = a @ b
    torch.xpu.synchronize()
    n, t0 = 0, time.time()
    while n < 3 or time.time() - t0 < secs:
        c = a @ b
        torch.xpu.synchronize()   # bound submission: measure GPU throughput, not an async enqueue backlog
        n += 1
    t1 = time.time()
    del c
    w, mhz = window(rows, t0, t1)
    return (t1 - t0) / n, w, mhz


def bench_matrix(M, K, N, secs, rows):
    """fprop, dgrad, wgrad seconds for one weight matrix at M tokens."""
    import torch
    dev = "xpu"
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    go = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
    wt = w.t().contiguous()
    xt = x.t().contiguous()
    out = {}
    out["fprop"] = time_gemm(x, w, secs, rows)        # [M,K]@[K,N]
    out["dgrad"] = time_gemm(go, wt, secs, rows)       # [M,N]@[N,K]
    out["wgrad"] = time_gemm(xt, go, secs, rows)       # [K,M]@[M,N]
    del x, w, go, wt, xt
    torch.xpu.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[4096])
    ap.add_argument("--secs", type=float, default=1.5)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "matmul.jsonl"))
    a = ap.parse_args()
    import torch
    rows, stop = sampler()
    print("device", torch.xpu.get_device_name(0), torch.__version__, flush=True)
    results = []

    def emit(**kw):
        results.append(kw)
        print(json.dumps(kw), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(kw) + "\n")

    # Absolute peak: one big square GEMM.
    for S in (4096, 8192):
        x = torch.randn(S, S, device="xpu", dtype=torch.bfloat16)
        w = torch.randn(S, S, device="xpu", dtype=torch.bfloat16)
        s, watt, mhz = time_gemm(x, w, a.secs, rows)
        emit(kind="square", S=S, ms=round(s * 1e3, 3), tflops=round(2 * S**3 / s / 1e12, 1),
             pct_peak=round(2 * S**3 / s / PEAK, 3), watts=watt, mhz=mhz)
        del x, w
        torch.xpu.empty_cache()

    # Per-matrix, and the GEMM-only step ceiling, for each token count M.
    seen = {}
    for M in a.m:
        for count, mats in STACK:
            for name, K, N in mats:
                key = (M, K, N)
                if key not in seen:
                    t = bench_matrix(M, K, N, a.secs, rows)
                    seen[key] = t
                    for pss in ("fprop", "dgrad", "wgrad"):
                        s, watt, mhz = t[pss]
                        emit(kind="matrix", m=M, name=name, K=K, N=N, pass_=pss, ms=round(s * 1e3, 3),
                             tflops=round(2 * M * K * N / s / 1e12, 1), watts=watt, mhz=mhz)
        # Step time (GEMM only), 8-layer mix, with recompute: 2*fprop + dgrad + wgrad per matrix.
        t_step = 0.0
        for count, mats in STACK:
            for name, K, N in mats:
                f, d, g = (seen[(M, K, N)][p][0] for p in ("fprop", "dgrad", "wgrad"))
                t_step += count * (2 * f + d + g)
        emit(kind="ceiling", m=M, note="GEMM-only, 8 layers (6 linear + 2 full), recompute, per-step",
             step_tokens=M, s_step=round(t_step, 4), tok_s=round(M / t_step))
    stop.set()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
