# Qwen4-35B-A3B & Qwen3.8-27B Fine-Tuning Speed Results (`core5`, 8x Arc Pro B70)

- **Branch / commits:** `co/qwen4-35b-27b-fine-tuning-spee-63182200` (from `co/training-speed-grouped-experts-28b583d8`, `29c66b5e`)
- **Date:** December 23, 2026 (all 150 W & 175 W runs completed before 12:30 PM EST / 17:30 UTC; `0` `xe` GPU faults across all runs)
- **Constraints enforced:** `FT_MAX_VRAM_GB=30` (hard 30 GiB/card cap), seq len `4,096`, CPU affinity `0-23,48-71,96-119,144-167`, `ft.py` untouched, all new `ft_ngram.py` flags opt-in (default OFF).

---

## 1. Measured 150 W Results (Partial / 1-Card & 2-Card)

### Item 1 — `gdn_ops` core + Qwen4 light norms (`bmm` experts, card `0`, `hc_count=4`)
| Config (`measured`, 5-layer 1-card, 150 W) | `4 linear + 1 full` tok/s (ms, res VRAM) | `3 linear + 2 full` tok/s (ms, res VRAM) |
|---|---|---|
| Baseline `stack + bmm` (`recompute=all`) | `2,470.5` (`1,658.2 ms`, `24.78 GiB`) | `2,396.5` (`1,709.3 ms`, `23.55 GiB`) |
| `core + bmm` (`recompute=all`) | `2,629.5` (`1,557.6 ms`, `21.36 GiB` alloc) | `2,493.5` (`1,642.6 ms`, `21.43 GiB` alloc) |
| `core + bmm` (`recompute=core_moe`) | **`2,966`** (`1,381.2 ms`, `25.49 GiB`) | **`2,764`** (`1,481.8 ms`, `27.00 GiB`) |

### Item 2 — ESIMD XMX grouped-expert forward (64-row) + backward (`dX`, `dW`, card `0`)
| Standalone MoE layer (`measured`, 4,096 tok, `max/mean=9.11`) | Fwd | Bwd | Fwd+Bwd | With recompute | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `bmm` | `33.44 ms` | `134.70 ms` | `168.14 ms` | `201.59 ms` | `5.00 GiB` |
| **`xmx`** (zero atomics, zero stack spills) | **`28.29 ms`** | **`54.86 ms`** (`2.46x`) | **`83.15 ms`** (`2.02x`) | **`111.44 ms`** (`1.81x`) | **`3.75 GiB`** |

- 5-layer 1-card (`core + xmx`, `4+1` / `3+2`):
  - `recompute=all`: `3,341 tok/s` (`21.25 GiB` res) / `3,150.5 tok/s` (`20.69 GiB` res)
  - `recompute=core`: **`4,245.5 tok/s`** (`964.8 ms`, `24.39 GiB` res) / **`4,091.5 tok/s`** (`1,001.1 ms`, `25.27 GiB` res)

### Item 3 — "Other 18%" (`fast_other_ext.so`: 5 fused ESIMD kernels, card `0`)
- Layer split deltas with recompute: `attn_hc` `17.58 -> 5.45 ms` (`3.23x`), `mlp_hc` `17.59 -> 5.51 ms` (`3.19x`), rest of linear attn `27.46 -> 18.70 ms`, full attn `137.77 -> 131.35 ms`; linear layer `319.19 -> 191.84 ms`, full layer `365.29 -> 269.03 ms`.
- 5-layer 1-card (`core + xmx + fast_other`, `4+1` / `3+2`, `149.8-149.9 W`):
  - `recompute=core`: **`4,960 tok/s`** (`825.8 ms`, `24.36 GiB` res) / **`4,728 tok/s`** (`866.4 ms`, `25.15 GiB` res)
  - `recompute=none`: **`5,176 tok/s`** (`791.4 ms`, `27.51 GiB` res, `2.20x` vs ~2,350) / **`4,866 tok/s`** (`841.7 ms`, `27.07 GiB` res, `2.13x` vs ~2,280)

### Item 4 — Pipeline & AVX-512 CPU Optimizer (`--fast-opt --fast-pipe`, 2-card `0-1`, `mb=16`, `65,536 tok/step`, 150 W)
| Run (`measured`, 2-card, 150 W) | tok/s | Step (pipe + opt) | Peak res GB (decimal) | Avg watts (c0, c1) | Step-1 loss / gnorm |
|---|---:|---|---|---|---|
| `w4_35b_base` (8L, `stack+bmm`) | `1,679.9` | `39.01 s` (`30.14 + 8.87`) | `[25.21, 26.10]` | `(115.0, 128.3 W)` | `12.7973 / 10.215` |
| `w4_35b_k123` (8L, Items 1+2+3) | `2,400.7` | `27.30 s` (`18.50 + 8.80`) | `[30.90, 27.51]` | `(102.4, 122.7 W)` | `12.8003 / 10.227` |
| **`w4b_35b_k1234`** (8L, Items 1-4, `--core-layers 3,4`) | **`3,075.4`** (`+83.1%`) | **`21.31 s`** (`18.36 + 2.95`) | `[27.98, 27.51]` | `(118.6, 137.8 W)` | `12.8003 / 10.227` |
| `w4b_35b_k1234v2` (`--vpipe 2`) | `2,989.9` | `21.92 s` (`19.33 + 2.59`) | `[32.14, 30.77]` | `(115.1, 141.4 W)` | `12.8003 / 10.227` |
| `w4_27b_base` (16L, `gdn=core`, `--core-layers 0,3`) | `1,298.0` | `50.49 s` (`42.78 + 7.71`) | `[24.62, 31.14]` | `(118.2, 135.5 W)` | `16.5068 / 10.531` |
| **`w4b_27b_fast`** (16L, `--fast-opt --fast-pipe`) | **`1,427.1`** (`+10.0%`) | **`45.92 s`** (`42.73 + 3.19`) | `[25.10, 31.17]` | `(123.7, 142.9 W)` | `16.5068 / 10.531` |

---

## 2. Exact 150 W vs 175 W A/B Results (`measured`, cards `0-1`, `0` GPU faults)

| Workload (`measured`) | 150 W tok/s | 175 W tok/s | Gain | Avg watts (150 -> 175 W) | GPU clocks (150 -> 175 W) | Peak temp (175 W) |
|---|---:|---:|---:|---|---|---|
| 1c 5L 35B `4+1` `core` | `4,954.5` | **`5,284.0`** | `+6.65%` | `149.9 -> 174.8 W` | `2,238 -> 2,502 MHz` | `74.0 C` (`c0:vram_ch_8`) |
| 1c 5L 35B `3+2` `core` | `4,715.0` | **`5,059.0`** | `+7.30%` | `149.8 -> 174.6 W` | `2,213 -> 2,479 MHz` | `74.0 C` (`c0:vram_ch_8`) |
| 1c 5L 35B `4+1` `none` | `5,163.0` | **`5,519.0`** | `+6.90%` | `149.9 -> 174.9 W` | `2,243 -> 2,504 MHz` | `74.0 C` (`c0:vram_ch_8`) |
| 1c 5L 35B `3+2` `none` | `4,851.5` | **`5,210.5`** | `+7.40%` | `149.8 -> 174.9 W` | `2,216 -> 2,480 MHz` | `74.0 C` (`c0:vram_ch_8`) |
| 2c 8L 35B optimized | `3,075.4` | **`3,283.4`** | **`+6.76%`** | `(118.6, 137.8) -> (132.6, 155.5) W` | `-> (2,561, 2,428) MHz` | `72.0 C` (`c0:vram_ch_5`) |
| 2c 16L 27B optimized | `1,427.1` | **`1,617.3`** | **`+13.33%`** | `(123.7, 142.9) -> (139.9, 163.2) W` | `-> (2,020, 1,839) MHz` | **`80.0 C`** (`c1:vram_ch_2`) |

---

## 3. 8-Card Scaling Projections (`m=32`, `131,072 tok/step`)

| Model & Config | Type | 8-card tok/s | Days / 1B tok | Notes |
|---|---|---:|---:|---|
| Qwen4-35B baseline (150 W, `stack+bmm`) | `calculated` | `1,346` | `8.60 d` | `fs20_frozen` (`1,473.5`) × 4c->8c bubble `39/35` |
| Qwen4-35B optimized (150 W, conservative 2c ratio) | `calculated` | **`2,378`** | **`4.87 d`** | `fs20_frozen` × measured 2c `pipe` (`0.609`) & `opt` (`0.333`) |
| Qwen4-35B optimized (150 W, 5L full-core model) | `calculated` | **`3,065`** | **`3.78 d`** | `39 × 0.869 s` (`3+2` stage) × `1.10` comm + `5.5 s` opt |
| Qwen4-35B optimized (175 W, conservative / 5L-core) | `calculated` | `2,585` / `3,258` | `4.48 d` / `3.55 d` | Measured 175 W/150 W `pipe` ratio (`0.912` / `0.932`) |
| Qwen3.8-27B baseline (150 W, `p2_fc8card`, `gdn core`) | `measured` | `1,389.6` | `8.33 d` | `pipe = 84.94 s`, `opt = 9.38 s` |
| Qwen3.8-27B optimized (150 W, `--fast-opt --fast-pipe`) | `calculated` | **`1,476`** | **`7.84 d`** | `pipe = 84.94 s`, `opt = 3.88 s` (`0.414x`) |
| Qwen3.8-27B optimized (175 W, `--fast-opt --fast-pipe`) | `calculated` | `1,698` | `6.82 d` | `pipe = 73.31 s` (`0.863x`), `opt = 3.88 s` |

---

## 4. Exact Parity Checks (`measured`)

- **Item 1 (`gdn_ops` + Qwen4 norms):** CPU `RMSNorm`/`RMSNormGated` FP32 err `<= 1.0e-7`, `gradcheck PASS`; CPU Qwen3.5 `test_connect.py` `2.3e-5` (`ALL OK`). GPU FP32 1L `core` vs `stack`: loss `6.2444296` identical, `input_grad_err = 1.63e-6`, median `1.28e-6`, worst `A_log = 6.94e-5`. GPU BF16 5L: loss `6.26023` vs `6.26010`, median `3.59%`.
- **Item 2 (`xmx` MoE):** 4,096 tok vs eager & `bmm`: FP32 `out=0.00525, dX=0.00550, dtopw=0.00526, dWgu=0.00525, dWd=0.00524`; BF16 `out=0.00552, dX=0.00527 (0.00506 vs bmm), dtopw=0.00458, dWgu=0.00358, dWd=0.00354`.
- **Item 3 (`fast_other`):** Unit BF16 vs HF: `grouped_rmsnorm <= 6.1e-5`, `rmsnorm_gated <= 3.31e-3`, `hc_mix <= 3.99e-3`, `hc_inject <= 2.70e-3`, `causal_conv4 <= 3.10e-3`. End-to-end 1L FP32 loss `6.2444305` vs `6.2444296` (median `3.62e-3`); 5L BF16 loss `6.260335` vs `6.260349` (median `3.78%`).
- **Item 4 (`fast_adamw_cpu.so` + `FastPipe`):** CPU 5-step AdamW+SR `rel = 1.09e-9`, `2.92 Gparam/s` (`5.0x` PyTorch); 4-rank CPU `dense:tiny` identical step-1 loss `5.605583` & gnorm `2.57159` across base, fast, and `--vpipe 2`; 1-card XPU `FastHostAdamW` (0.82B params) `1.650 s -> 0.397 s` (`4.16x`, `master_rel = 1.06e-9`); 2-card 27B identical step-1 loss `16.5068` and gnorm `10.531`.

---

## 5. Exact Reproduction Commands & Opt-In Flags (`core5`)

All runs require `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FT_MAX_VRAM_GB=30` and CPU pinning `taskset -c 0-23,48-71,96-119,144-167`.

**Opt-in flags in `ft_ngram.py` (all default OFF):**
- `--gdn core --core-layers <per-rank list>` (or `--core-moe-layers`, `--none-layers`)
- `--experts xmx` (ESIMD XMX forward + backward)
- `--fast-other` (5 fused ESIMD kernels for non-GDN/non-MoE ops)
- `--fast-opt` (`FastHostAdamW` with `fast_adamw_cpu.so` + overlapped pinned PCIe transfers)
- `--fast-pipe` (cached RoPE/mask, pinned async `irecv`, `_foreach_norm`)
- `--vpipe <V>` (interleaved 1F1B; keep `1` on 2 cards)

**8-card Qwen4-35B-A3B optimized (40 layers, `hc_count=4`, `m=32`, frozen or used n-gram):**
```bash
taskset -c 0-23,48-71,96-119,144-167 venv/bin/python -u ft_ngram.py \
  --name o8_35b_frozen --cards 0,1,2,3,4,5,6,7 \
  --model /home/agents/asrock-llm/models/Qwen4-35B-A3B-BF16-verified \
  --layers 40 --split 0,5,10,15,20,25,30,35,40 --hc-count 4 \
  --data synthetic --seq-len 4096 --micro-batches 32 --steps 4 --warmup 1 \
  --ngram frozen --ngram-vocab-base 1000000 \
  --gdn core --core-layers 0,0,0,0,0,1,2,2 --experts xmx --fast-other --fast-opt --fast-pipe \
  --ram-limit-gb 650 --mem-floor-gb 80 --box --max-seconds 360
```
*(Swap `--ngram frozen` to `--ngram used` for trained used-rows table; for 32-layer fallback under 665 GB free RAM use `--layers 32 --split 0,4,8,12,16,20,24,28,32 --core-layers 0,0,0,0,1,2,3,3`.)*

**8-card Qwen3.8-27B optimized (64 layers, uneven split, `m=64`):**
```bash
taskset -c 0-23,48-71,96-119,144-167 venv/bin/python -u ft_ngram.py \
  --name o8_27b_m64 --cards 0,1,2,3,4,5,6,7 \
  --model /home/agents/asrock-llm/models/Qwen3.8-27B-BF16-verified \
  --layers 64 --split 0,6,15,24,33,42,50,58,64 \
  --data synthetic --seq-len 4096 --micro-batches 64 --steps 4 --warmup 1 \
  --gdn core --core-layers 0,0,0,0,0,3,4,2 --fast-opt --fast-pipe \
  --ram-limit-gb 650 --mem-floor-gb 80 --check-changed --box --max-seconds 660
```

---

## 6. Kept `.so` Binaries on `core5` and Rebuild Recipe

Common ESIMD build rules: set `PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx TORCH_XPU_ARCH_LIST=bmg`; never source `setvars.sh`; never pass `-fsycl` in `extra_ldflags`.

1. **`/home/agents/asrock-train/ops/layers/gdn_ops/build_recur/gdn_recur.so`** (`280K`)
   - Rebuild: `cd /home/agents/asrock-train/ops/layers/gdn_ops && PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx TORCH_XPU_ARCH_LIST=bmg taskset -c 0-23,48-71,96-119,144-167 /home/agents/asrock-train/venv/bin/python build_recur.py`
2. **`/home/agents/asrock-train/ops/moe/experts_ext/build_xmx/moe_experts_xmx_ext.so`** (`411K`)
   - Rebuild: `cd /home/agents/asrock-train/ops/moe/experts_ext && PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx TORCH_XPU_ARCH_LIST=bmg taskset -c 0-23,48-71,96-119,144-167 /home/agents/asrock-train/venv/bin/python build.py --xmx`
3. **`/home/agents/asrock-train/ops/moe/fast_other_ext/build/fast_other_ext.so`** (`442K`)
   - Rebuild: `cd /home/agents/asrock-train/ops/moe/fast_other_ext && PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx TORCH_XPU_ARCH_LIST=bmg taskset -c 0-23,48-71,96-119,144-167 /home/agents/asrock-train/venv/bin/python build.py`
4. **`/home/agents/asrock-train/fast_adamw_cpu.so`** (`17K`)
   - Rebuild: `cd /home/agents/asrock-train && g++ -O3 -march=native -fopenmp -shared -fPIC fast_adamw_cpu.cpp -o fast_adamw_cpu.so`

---

## 7. Hardware Power & Thermal Limits (150 W vs 175 W on `core5`)

- **PSU & breaker topology:** Two `1,300 W` Titanium PSUs share **one `15 A / 1,800 W` wall circuit**. PSU #1 powers the motherboard, both EPYC CPUs (`200 W` cap each; `275-277 W` measured during training), and **5 GPUs**; PSU #2 powers **3 GPUs**.
- **Do NOT run 8 cards at 175 W:** `8 × 175 W` (`1,400 W` GPUs) + `~280-320 W` CPUs + `~120 W` system = `~1,800-1,840 W` DC (`~1,950-2,000 W` AC), exceeding the `15 A / 1,800 W` wall breaker and driving PSU #1 to `~1,295 W / 1,300 W` continuous.
- **Thermal limit:** With only 2 active cards at 175 W, dense 27B reached `80.0 C` VRAM (`c1:vram_ch_2`) in `99 s` (`5 C` below the `85 C` hard stop). All 8 adjacent blower cards at 175 W would risk crossing `85 C`.
- **Safe operating caps:** Keep `power1_cap=150000000` (150 W) and `power1_crit=165000000` (165 W) for all 8-card runs. Reserve `175 W` for `<= 4` active cards (or after moving PSU #2 to a separate 15 A circuit and balancing `<= 4` GPUs per PSU).
