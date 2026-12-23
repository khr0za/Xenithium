#!/usr/bin/env python3
"""Full-weight fine-tuning on Intel XPU cards: a pipeline of whole layers, one process per card.

Every weight is trained. BF16 weights and gradients stay on the cards (4 B per parameter).
FP32 master weights and AdamW state stay in host RAM (12 B per parameter). Each process
updates only the layers of its own card, on the CPUs of its own socket.

Card-to-card traffic: none directly. Each process sees exactly one card (ZE_AFFINITY_MASK),
and the only process group is gloo on CPU tensors. Activations and their gradients go
card -> host RAM -> gloo over 127.0.0.1 -> host RAM -> next card. No oneCCL/XCCL group exists.

Examples (see HANDOVER.md for the full commands):
  venv/bin/python ft.py --cards 4 --model dense:1b --data tinystories --tokenizer <hf dir> --steps 50
  venv/bin/python ft.py --cards 0,1,2,3,4,5,6,7 --model dense:27b --data synthetic --steps 10
  venv/bin/python ft.py --cards 0-7 --model <hf dir> --data tinystories --steps 150 --save ckpt
  venv/bin/python ft.py --cards 0-7 --model <hf dir> --load ckpt --steps 0      # reload check
"""
import argparse
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = {
    "train": HERE / "data/tinystories-v2-train-40mb.txt",
    "valid": HERE / "data/tinystories-v2-valid.txt",
}

# Random-weight shapes for the size ladder: Qwen3 layout, untied head, vocab from --vocab (fixed across sizes).
DENSE = {  # hidden, layers, intermediate, heads, kv heads
    "tiny": (256, 4, 512, 4, 2),
    "1b": (2048, 16, 6144, 16, 8),
    "4b": (2560, 36, 9728, 32, 8),
    "8b": (4096, 36, 12288, 32, 8),
    "14b": (5120, 40, 17408, 40, 8),
    "27b": (5120, 64, 19456, 64, 8),
    "32b": (5120, 64, 25600, 64, 8),
    "45b": (6144, 64, 31744, 48, 8),
    "56b": (7168, 64, 33792, 56, 8),
}
MOE = {  # hidden, layers, experts, top-k, expert intermediate, heads, kv heads
    "tiny": (256, 4, 8, 2, 128, 4, 2),
    "35b-a3b": (2048, 40, 128, 8, 1088, 16, 4),
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default="0", help="card ordinals, e.g. 4 or 0-7 or 0,1,2,3. One pipeline stage per card.")
    ap.add_argument("--device", default="xpu", choices=["xpu", "cpu"], help="cpu = test of the code without a card")
    ap.add_argument("--model", required=True, help="HF model dir, or dense:<size> / moe:<size> with random weights")
    ap.add_argument("--load", help="read the weights from this checkpoint dir (written by --save)")
    ap.add_argument("--tokenizer", help="tokenizer dir (default: --model when it is a dir)")
    ap.add_argument("--vocab", type=int, default=151936, help="vocab of a random-weight model (>= tokenizer size)")
    ap.add_argument("--data", default="tinystories", choices=["tinystories", "synthetic"])
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=0, help="override num_hidden_layers of an HF-folder config (0 = keep)")
    ap.add_argument("--hc-count", type=int, default=0,
                    help="override Qwen4 hc_count (hyper-connection residual streams); 1 collapses it to a single 2048-dim stream (measure WITHOUT the hyper-connection); 0 = keep the real value (4)")
    ap.add_argument("--gdn", choices=["stack", "hf", "core"], default="stack",
                    help="linear-attention (gated-delta) form: stack = the faster matmul form, hf = the transformers fallback, core = the a7b82ffe fast core")
    ap.add_argument("--core-layers", default="", help="--gdn core only: layers per rank using recompute=core (rest=all); comma list len=world, or one int for all ranks")
    ap.add_argument("--core-moe-layers", default="", help="--gdn core only: layers per rank using recompute=core_moe (recompute GDN core + MoE experts only)")
    ap.add_argument("--none-layers", default="", help="--gdn core only: layers per rank using recompute=none (no recompute, most VRAM); taken before core, rest=all")
    ap.add_argument("--split", default="", help="explicit stage boundaries, comma list len=world+1 e.g. 0,7,16,25,32; overrides the auto split")
    ap.add_argument("--experts", choices=["grouped_mm", "eager", "bmm", "xmx"], default="grouped_mm",
                    help="MoE expert form: grouped_mm/eager = transformers, bmm = batched form, xmx = ESIMD XMX forward+backward")
    ap.add_argument("--fast-opt", action="store_true", help="opt-in: fused AVX-512 CPU AdamW + BF16 stochastic rounding + overlapped pinned PCIe transfers")
    ap.add_argument("--fast-pipe", action="store_true", help="opt-in: cached rotary/mask, pinned async irecv pipeline, foreach grad norm")
    ap.add_argument("--fast-other", action="store_true", help="opt-in: exact-math speed-ups for non-expert/non-GDN layer ops")
    ap.add_argument("--vpipe", type=int, default=1, help="opt-in: virtual pipeline stages per rank (interleaved 1F1B when >1, reduces bubble)")
    ap.add_argument("--micro-batches", type=int, default=16, help="sequences per step (1 sequence per micro-batch)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-seqs", type=int, default=0, help="held-out sequences, evaluated before and after training")
    ap.add_argument("--check-changed", action="store_true",
                    help="keep a BF16 copy of the start weights in RAM (+2 B/param) and report which tensors changed")
    ap.add_argument("--save", help="write the BF16 weights here after training (HF safetensors names)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop training after the step that passes this time")
    ap.add_argument("--mem-floor-gb", type=float, default=0, help="stop cleanly after a step if host MemAvailable < this GB (0 = off)")
    ap.add_argument("--stop-file", default="", help="stop cleanly after a step if this file exists (an external 1 Hz watcher writes it)")
    ap.add_argument("--box", action="store_true", help="run each worker in a bwrap sandbox exposing only its own card")
    ap.add_argument("--ram-limit-gb", type=float, default=460,
                    help="refuse to start if the FP32 master + AdamW state (+ start copy) needs more host RAM than this")
    ap.add_argument("--name", help="result name (results/<name>.json)")
    ap.add_argument("--ngram", choices=["off", "frozen", "used"], default="off",
                    help="Qwen4 n-gram table (CPU-resident): off=unchanged, frozen=no grad, used=sparse AdamW on read rows")
    ap.add_argument("--ngram-vocab-base", type=int, default=0,
                    help="override ngram_vocab_size_base (small value = small table for a smoke); 0 = the real size")
    ap.add_argument("--ngram-moments", choices=["fp32", "bf16"], default="fp32",
                    help="dtype of the two n-gram optimizer moments (bf16 = 1024 B/row, fp32 = 1536 B/row)")
    return ap.parse_args()


def card_list(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


# ---------------------------------------------------------------- launcher

def xe_cards():
    """BDF and NUMA node of each xe card, in PCI order (= ordinal order with ZE_ENABLE_PCI_ID_DEVICE_ORDER=1)."""
    root = Path("/sys/bus/pci/drivers/xe")
    bdfs = sorted(p.name for p in root.iterdir() if ":" in p.name) if root.exists() else []
    return [(b, int(Path(f"/sys/bus/pci/devices/{b}/numa_node").read_text())) for b in bdfs]


def render_node(bdf):
    """/dev/dri path whose device is this PCI BDF, e.g. 0000:83:00.0 -> /dev/dri/renderD134."""
    import glob
    for r in glob.glob("/sys/class/drm/renderD*/device"):
        if os.path.basename(os.path.realpath(r)) == bdf:
            return "/dev/dri/" + os.path.basename(os.path.dirname(r))
    raise SystemExit(f"no render node for {bdf}")


def node_cpus(node):
    cpus = set()
    for part in Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(","):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def core_of(cpu):
    return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_cpus_list").read_text().replace("-", ",").split(",")[0])


def launch(args):
    cards = card_list(args.cards)
    allowed = os.sched_getaffinity(0)
    xe = xe_cards()
    cpu_sets = []
    for c in cards:
        if args.device == "xpu":
            node = xe[c][1]
            peers = [d for d in cards if xe[d][1] == node]
            pool = sorted(allowed & node_cpus(node), key=lambda c: (core_of(c), c))  # both threads of a core together
            k = peers.index(c)
            cpu_sets.append(pool[k * len(pool) // len(peers):(k + 1) * len(pool) // len(peers)])
        else:  # CPU test: 4 threads per rank, so that a busy machine does not stall the OpenMP barriers
            cpu_sets.append(sorted(allowed)[4 * len(cpu_sets):4 * len(cpu_sets) + 4])
    # Start by a file, not by a TCP store: no port is open to the network. gloo uses the lo interface only.
    rdzv = HERE / "run" / f"rdzv-{os.getpid()}-{time.time_ns()}"
    rdzv.parent.mkdir(exist_ok=True)
    rdzv.unlink(missing_ok=True)
    procs = []
    for rank, (card, cpus) in enumerate(zip(cards, cpu_sets)):
        env = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(len(cards)), FT_INIT=f"file://{rdzv}",
                   GLOO_SOCKET_IFNAME="lo", FT_CPUS=",".join(map(str, cpus)),
                   OMP_NUM_THREADS=str(len(cpus)), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="true")
        cmd = [sys.executable, __file__] + sys.argv[1:]
        if args.device == "xpu":
            env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS="1",
                       FT_CARD=f"{card} {xe[card][0]} node{xe[card][1]}")
            if args.box:  # each worker sees only its own card (device 0); no mask, like card4.sh
                env.pop("ZE_AFFINITY_MASK", None)
                node = render_node(xe[card][0])
                cmd = ["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/dev/dri", "--dev-bind", node, node] + cmd
            else:
                env["ZE_AFFINITY_MASK"] = str(card)
        else:
            env.setdefault("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
            if args.box:  # CPU worker: hide all cards so torch cannot open any
                cmd = ["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/dev/dri"] + cmd
        procs.append(subprocess.Popen(cmd, env=env))
    failed = 0

    def stop(signum, frame):  # timeout --foreground signals only this process: pass it on to the ranks
        nonlocal failed
        failed = failed or 128 + signum
        for q in procs:
            q.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while procs:
        for p in list(procs):
            rc = p.poll()
            if rc is None:
                continue
            procs.remove(p)
            if rc != 0 and not failed:
                failed = rc
                print(f"[launcher] a rank exited with code {rc}; stopping the other ranks", flush=True)
                for q in procs:
                    q.terminate()
        time.sleep(0.5)
    rdzv.unlink(missing_ok=True)
    sys.exit(failed)


# ---------------------------------------------------------------- power and RAM sampling (rank 0)

class Sampler(threading.Thread):
    """Card energy counters (xe hwmon 'card' rail, uJ), CPU socket power (amd_hsmp, uW), and MemAvailable, at 1 Hz."""

    def __init__(self):
        super().__init__(daemon=True)
        hw = {}
        for h in Path("/sys/class/hwmon").iterdir():
            name = (h / "name").read_text().strip()
            if name == "xe":
                hw[os.path.realpath(h / "device").rsplit("/", 1)[-1]] = h / "energy1_input"
            elif name.startswith("amd_hsmp"):
                hw.setdefault("cpu", []).append(h / "power1_input")
        self.energy = {c: hw[b] for c, (b, _) in enumerate(xe_cards())}  # all cards: shows which card did the work
        self.cpu = hw.get("cpu", [])
        self.cpu_w, self.mem_avail = [], []
        self.stop = threading.Event()

    def read_energy(self):
        return time.time(), {c: int(p.read_text()) for c, p in self.energy.items()}

    def run(self):
        while not self.stop.wait(1.0):
            self.cpu_w.append(sum(int(p.read_text()) for p in self.cpu) / 1e6)
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable"):
                    self.mem_avail.append(int(line.split()[1]) * 1024)


# ---------------------------------------------------------------- model

def build_config(args):
    import torch
    from transformers import AutoConfig, Qwen3Config, Qwen3MoeConfig
    kind, _, size = args.model.partition(":")
    if kind == "dense" and size in DENSE:
        h, n, i, a, kv = DENSE[size]
        cfg = Qwen3Config(vocab_size=args.vocab, hidden_size=h, num_hidden_layers=n, intermediate_size=i,
                          num_attention_heads=a, num_key_value_heads=kv, head_dim=128 if h >= 1024 else 64,
                          max_position_embeddings=32768, tie_word_embeddings=False)
        return cfg, cfg, None
    if kind == "moe" and size in MOE:
        h, n, e, k, i, a, kv = MOE[size]
        cfg = Qwen3MoeConfig(vocab_size=args.vocab, hidden_size=h, num_hidden_layers=n, num_experts=e,
                             num_experts_per_tok=k, moe_intermediate_size=i, num_attention_heads=a,
                             num_key_value_heads=kv, head_dim=128 if h >= 1024 else 64,
                             max_position_embeddings=32768, tie_word_embeddings=False)
        return cfg, cfg, None
    top = AutoConfig.from_pretrained(args.model)
    text = top.get_text_config()
    if getattr(args, "hc_count", 0) and hasattr(text, "hc_count"):
        text.hc_count = args.hc_count  # 1 = collapse the hyper-connection to one residual stream (speed WITHOUT it)
    if getattr(args, "ngram_vocab_base", 0) and hasattr(text, "ngram_vocab_size_base"):
        text.ngram_vocab_size_base = args.ngram_vocab_base  # small table for a smoke; ids shrink to match
    if args.layers:  # run the architecture with fewer layers (shape test with random weights)
        text.num_hidden_layers = args.layers
        if getattr(text, "layer_types", None):
            text.layer_types = text.layer_types[:args.layers]
    return top, text, Path(args.model)


class Stage:
    """Holds layers [lo, hi) of the text model; card 0 also the embedding, the last card the norm and head."""

    def __init__(self, base, text_cfg, lo, hi, first, last, device, recompute=None, ngram=None,
                 chunks=None, fast_pipe=False):
        import torch
        from torch import nn
        self.cfg, self.first, self.last, self.device = text_cfg, first, last, device
        self.chunks = chunks if chunks is not None else [list(range(lo, hi))]
        layer_ids = [i for ch in self.chunks for i in ch]
        self.recompute = recompute  # None, or a list aligned to layer_ids (--gdn core)
        self.recompute_map = ({lid: r for lid, r in zip(layer_ids, recompute)}
                              if recompute is not None else None)
        self.fast_pipe = fast_pipe
        self._fwd_cache = {}
        self._run_layer = None
        if recompute is not None:
            from gdn_ops.connect import run_layer
            self._run_layer = run_layer
        with torch.device("meta"):
            mods = {"layers": nn.ModuleDict({str(i): base.layers[i] for i in layer_ids})}
            if first:
                mods["embed_tokens"] = base.embed_tokens
            if last:
                mods["norm"] = base.norm if hasattr(base, "norm") else nn.Identity()
                mods["lm_head"] = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, dtype=torch.bfloat16)
                if getattr(base, "hyper_connection_mixer", None) is not None and getattr(text_cfg, "hc_count", 1) > 1:
                    mods["mixer"] = base.hyper_connection_mixer  # contracts hc_count streams -> hidden before the head
            self.module = nn.ModuleDict(mods)
        self.ngram = _attach_ngram(self.module, ngram) if (ngram and first) else None
        self.module.to_empty(device=device)
        for _m in self.module.modules():  # to_empty wipes derived buffers; re-materialize them
            try:
                base._init_weights(_m)
            except Exception:
                pass
        self.rotary = type(base.rotary_emb)(text_cfg).to(device)
        theta = getattr(text_cfg, "layer_rope_theta", None)  # Muse-Glimmer: theta 0 = layer without RoPE
        self.nope = {i: theta is not None and not theta[i] for i in layer_ids}
        self.softcap = getattr(text_cfg, "final_logit_softcapping", None)
        self.logit_mult = getattr(text_cfg, "output_multiplier", 1.0)

    def named_parameters(self):
        return list(self.module.named_parameters())

    def forward(self, x, chunk=0):
        import torch
        from torch.utils.checkpoint import checkpoint
        is_first_chunk = self.first and chunk == 0
        is_last_chunk = self.last and chunk == len(self.chunks) - 1
        h = self.module["embed_tokens"](x) if is_first_chunk else x
        ids = x if is_first_chunk else None  # Qwen4 ple (n-gram) layers need the raw token ids
        if is_first_chunk and getattr(self.cfg, "hc_count", 1) > 1:
            h = h.repeat(1, 1, self.cfg.hc_count)  # expand to hc_count residual streams (match the model)
        ckey = (h.shape[0], h.shape[1], h.dtype)
        if self.fast_pipe and ckey in self._fwd_cache:
            pos, pe, amask = self._fwd_cache[ckey]
        else:
            pos = torch.arange(h.shape[1], device=h.device)[None]
            pe = self.rotary(h, pos)
            amask = None
            if getattr(self.cfg, "ngram_vocab_size_base", None) is not None:  # Qwen4 sparse full-attention mask
                from transformers.masking_utils import create_compression_mask
                amask = create_compression_mask(config=self.cfg, inputs_embeds=h, attention_mask=None, cache=None)
            if self.fast_pipe:
                self._fwd_cache[ckey] = (pos, pe, amask)
        for lid in self.chunks[chunk]:
            layer = self.module["layers"][str(lid)]
            kw = dict(attention_mask=amask, position_ids=pos, position_embeddings=None if self.nope[lid] else pe)
            if ids is not None and getattr(layer, "ple", None) is not None:
                kw["ple_input_ids"] = ids
            if torch.is_grad_enabled() and self._run_layer is not None:
                h = self._run_layer(layer, h, recompute=self.recompute_map[lid], **kw)
            elif torch.is_grad_enabled():
                h = checkpoint(layer, h, use_reentrant=False, **kw)
            else:
                h = layer(h, **kw)
        if is_last_chunk:
            if "mixer" in self.module:
                h = self.module["mixer"](h)  # hc_count>1: contract streams before norm+head
            return self.module["norm"](h)  # norm = Identity for models with no top-level norm
        return h

    def loss(self, h, labels, chunk=1024):
        """Mean next-token cross-entropy. The head runs on chunks of tokens so that the full logits never exist."""
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint

        def part(hc, yc):
            z = self.module["lm_head"](hc).float() * self.logit_mult
            if self.softcap:
                z = self.softcap * torch.tanh(z / self.softcap)
            return F.cross_entropy(z.flatten(0, 1), yc.flatten(), reduction="sum")

        total = 0
        for s in range(0, labels.shape[1], chunk):
            hc, yc = h[:, s:s + chunk], labels[:, s:s + chunk]
            total = total + (checkpoint(part, hc, yc, use_reentrant=False) if torch.is_grad_enabled() else part(hc, yc))
        return total / labels.numel()


def gdn_stack(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, **kw):
    """Faster gated-delta (linear-attention) core, same result as transformers to ~6e-6 (FP32).
    The chunk outputs go to a list (no in-place slice writes), and the unit-triangular inverse uses
    log2(chunk)=6 matmul doublings in place of solve_triangular (which has no XPU kernel)."""
    import torch
    import torch.nn.functional as F
    dt, (B, T, nk, dk), nv = query.dtype, key.shape, value.shape[2]
    q, k = (x.repeat_interleave(nv // nk, dim=2) for x in (query, key))
    q, k, v, b, d = (x.transpose(1, 2).float() for x in (q, k, value, beta, g))
    q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    q = q * dk ** -0.5
    pad = -T % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    b, d = (F.pad(x, (0, pad)) for x in (b, d))
    q, k, kb, vb = (x.reshape(B, nv, -1, chunk_size, x.shape[-1]) for x in (q, k, k * b[..., None], v * b[..., None]))
    cd = d.reshape(B, nv, -1, chunk_size).cumsum(3)
    up = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pw = (cd.unsqueeze(4) - cd.unsqueeze(3)).masked_fill(up, float("-inf")).exp()
    A = ((kb @ k.transpose(-1, -2)) * pw).tril(-1)
    intra = (q @ k.transpose(-1, -2)) * pw
    inv, p = torch.eye(chunk_size, device=q.device) - A, A @ A
    n = 2
    while n < chunk_size:
        inv = inv + inv @ p
        n *= 2
        if n < chunk_size:
            p = p @ p
    nv_, kc = inv @ vb, inv @ (kb * cd.exp()[..., None])
    q, k = q * cd.exp()[..., None], k * (cd[..., -1:] - cd).exp()[..., None]
    cdec = cd[..., -1].exp()[..., None, None]
    S = initial_state if initial_state is not None else q.new_zeros(B, nv, dk, v.shape[-1])
    out = []
    for qi, ki, vi, kci, ai, di in zip(*(x.unbind(2) for x in (q, k, nv_, kc, intra, cdec))):
        vn = vi - kci @ S
        out.append(qi @ S + ai @ vn)
        S = S * di + ki.transpose(-1, -2) @ vn
    y = torch.stack(out, 2).reshape(B, nv, -1, v.shape[-1])[:, :, :T]
    return y.transpose(1, 2).to(dt).contiguous(), (S if output_final_state else None)


def apply_fast_kernels(cfg, args):
    """Patch the model's gated-delta core to the stack form when --gdn stack. MoE bmm experts need the
    ops/moe module (owned by the expert-speed session); --experts bmm without it raises, so Phase C is safe."""
    mt = getattr(cfg, "model_type", "")
    mod = {"qwen3_5_text": "qwen3_5", "qwen4_moe_text": "qwen4_moe"}.get(mt)
    if args.gdn == "stack" and mod:
        import importlib
        m = importlib.import_module(f"transformers.models.{mod}.modeling_{mod}")
        if hasattr(m, "torch_chunk_gated_delta_rule"):
            m.torch_chunk_gated_delta_rule = gdn_stack
    elif args.gdn == "core":
        if not mod:
            raise SystemExit(f"--gdn core: no fast core for model_type {mt!r}")
        if "/home/agents/asrock-train/ops/layers" not in sys.path:
            sys.path.insert(0, "/home/agents/asrock-train/ops/layers")
        import importlib
        m = importlib.import_module(f"transformers.models.{mod}.modeling_{mod}")
        from gdn_ops.connect import connect
        connect(m)
    if args.experts == "bmm":
        import importlib.util
        if mt != "qwen4_moe_text":
            raise SystemExit(f"--experts bmm supports qwen4_moe only, not {mt}; use --experts grouped_mm")
        if importlib.util.find_spec("ops.moe.moe_experts") is None:
            raise SystemExit("--experts bmm needs the ops/moe module; run --experts grouped_mm until it is in place")
        from ops.moe import moe_experts
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        M.Qwen4MoeTextExperts.forward = moe_experts.qwen4moe_experts_forward
    elif args.experts == "xmx":
        if mt != "qwen4_moe_text":
            raise SystemExit(f"--experts xmx supports qwen4_moe only, not {mt}; use --experts grouped_mm")
        xmx_dir = "/home/agents/asrock-train/ops/moe/experts_ext"
        if xmx_dir not in sys.path:
            sys.path.insert(0, xmx_dir)
        import moe_experts_xpu
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        M.Qwen4MoeTextExperts.forward = moe_experts_xpu.qwen4moe_experts_xmx
    if getattr(args, "fast_other", False) and mt == "qwen4_moe_text":
        moe_dir = "/home/agents/asrock-train/ops/moe"
        if moe_dir not in sys.path:
            sys.path.insert(0, moe_dir)
        import fast_other
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        fast_other.patch_qwen4_module(M)


def meta_model(cfg, args):
    """The text model with no memory behind its weights. BF16, SDPA attention, chosen expert form (MoE only)."""
    import torch
    from transformers import AutoModel
    impl = "eager" if args.experts in ("bmm", "xmx") else args.experts  # bmm/xmx installed by apply_fast_kernels
    kw = {"experts_implementation": impl} if hasattr(cfg, "num_experts") else {}
    with torch.device("meta"):
        return AutoModel.from_config(cfg, attn_implementation="sdpa", dtype=torch.bfloat16, **kw)


def split_layers(n_layers, n_stages, head_cost):
    """Contiguous layer ranges with about equal work; the last stage also runs the head (head_cost layers of work)."""
    per = (n_layers + head_cost) / n_stages
    return [min(n_layers, round(per * k)) for k in range(n_stages)] + [n_layers]


def weight_prefix(src):
    """Name prefix of the text model in a checkpoint: 'model.language_model.' for the multimodal models."""
    if src is None:
        return "model."
    names = weight_index(src)
    return "model.language_model." if "model.language_model.embed_tokens.weight" in names else "model."


def weight_index(src):
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    from safetensors import safe_open
    with safe_open(src / "model.safetensors", "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def global_name(local, prefix):
    return local if local.startswith("lm_head.") else prefix + local


def load_weights(stage, src, prefix):
    import torch
    from safetensors import safe_open
    index = weight_index(src)
    params = dict(stage.named_parameters())
    by_file = defaultdict(list)
    for n in params:
        by_file[index[global_name(n, prefix)]].append(n)
    with torch.no_grad():
        for fname, names in sorted(by_file.items()):
            with safe_open(src / fname, "pt") as f:
                for n in names:
                    t = f.get_tensor(global_name(n, prefix))
                    assert t.shape == params[n].shape, (n, t.shape, params[n].shape)
                    params[n].data = t.to(stage.device, copy=True)  # keeps the checkpoint dtype (e.g. FP32 A_log)


def random_init(stage, prefix):
    """Seeded by the global tensor name, so the model is the same for every card count."""
    import torch
    with torch.no_grad():
        for n, p in stage.named_parameters():
            torch.manual_seed(zlib.crc32(global_name(n, prefix).encode()))
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
            else:
                p.fill_(1.0)


def _attach_ngram(module, cfg):
    """Replace the single nn.Embedding at ...ple_embedding.ngram_embedding with a CPU-resident table.
    Done while the module is on meta, so the ~41 GB table is never allocated on a card."""
    import torch
    from torch import nn
    if "/home/agents/asrock-train/speed" not in sys.path:
        sys.path.insert(0, "/home/agents/asrock-train/speed")
    from ngram_cpu import CPUNGramEmbedding
    for name, m in module.named_modules():
        if name.endswith("ngram_embedding") and isinstance(m, nn.Embedding):
            parent = module.get_submodule(name.rsplit(".", 1)[0])
            table = torch.zeros(m.num_embeddings, m.embedding_dim, dtype=torch.bfloat16)
            md = torch.bfloat16 if cfg.get("moments") == "bf16" else torch.float32
            ng = CPUNGramEmbedding(table, mode=cfg["mode"], lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8,
                                   weight_decay=cfg["wd"], moment_dtype=md)
            setattr(parent, name.rsplit(".", 1)[1], ng)
            return ng
    return None


def load_ngram_table(ng, src, prefix):
    """Fill the CPU table from the checkpoint 128 shards (keys ...ngram_embedding.shard_<i>.weight)."""
    import torch
    from safetensors import safe_open
    from collections import defaultdict
    index = weight_index(src)
    tpl = prefix + "layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight"
    shards = []
    while (tpl % len(shards)) in index:
        shards.append(tpl % len(shards))
    assert shards, "no ngram shard keys in the checkpoint index"
    S = ng.N // len(shards)
    assert S * len(shards) == ng.N, (ng.N, len(shards))
    by_file = defaultdict(list)
    for i, k in enumerate(shards):
        by_file[index[k]].append((i, k))
    with torch.no_grad():
        for fname, items in sorted(by_file.items()):
            with safe_open(src / fname, "pt") as f:
                for i, k in items:
                    t = f.get_tensor(k)
                    assert tuple(t.shape) == (S, ng.dim), (k, t.shape, S, ng.dim)
                    ng.table[i * S:(i + 1) * S].copy_(t.to(torch.bfloat16))


def _random_ngram(ng):
    import torch
    with torch.no_grad():
        ng.table.normal_(0.0, 0.02)


# ---------------------------------------------------------------- data

def token_file(path, tok):
    """Token ids of a TinyStories text file, documents joined by an end-of-text id. Cached next to the text."""
    import numpy as np
    cache = path.with_name(f"{path.name}.{Path(tok.name_or_path).name}-{len(tok)}.u32.npy")
    if not cache.exists():
        docs = [d.strip() for d in path.read_text(encoding="utf-8").split("<|endoftext|>")]
        docs = [d for d in docs if d]
        sep = tok.convert_tokens_to_ids("<|endoftext|>")
        if sep is None or sep == tok.unk_token_id:
            sep = tok.eos_token_id
        ids = tok(docs, add_special_tokens=False)["input_ids"]
        flat = np.fromiter((t for doc in ids for t in doc + [sep]), dtype=np.uint32)
        tmp = cache.with_suffix(".tmp.npy")
        np.save(tmp, flat)
        os.replace(tmp, cache)
    return np.load(cache)


class Data:
    def __init__(self, args, vocab, rank, last, tok_dir):
        import numpy as np
        self.args, self.vocab, self.L = args, vocab, args.seq_len
        self.needed = rank == 0 or last
        if args.data == "synthetic" or not self.needed:
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_dir)
        assert len(tok) <= vocab, f"tokenizer has {len(tok)} ids, model vocab is {vocab}"
        n = self.L + 1
        tr = token_file(DATA["train"], tok)
        self.train = tr[: len(tr) // n * n].reshape(-1, n)
        va = token_file(DATA["valid"], tok)
        self.valid = va[: len(va) // n * n].reshape(-1, n)
        self.order = np.random.default_rng(0).permutation(len(self.train))
        self.tokens_train, self.tokens_valid = int(self.train.size), int(self.valid.size)

    def train_seq(self, step, j):
        import torch
        m = self.args.micro_batches
        if self.args.data == "synthetic":
            g = torch.Generator().manual_seed(step * 100003 + j)
            return torch.randint(0, self.vocab, (1, self.L + 1), generator=g)
        i = self.order[(step * m + j) % len(self.order)]
        return torch.from_numpy(self.train[i].astype("int64"))[None]

    def valid_seq(self, j):
        import torch
        if self.args.data == "synthetic":
            g = torch.Generator().manual_seed(10**9 + j)
            return torch.randint(0, self.vocab, (1, self.L + 1), generator=g)
        return torch.from_numpy(self.valid[j].astype("int64"))[None]


# ---------------------------------------------------------------- optimizer

class HostAdamW:
    """FP32 master weights and AdamW moments in host RAM: one fused CPU AdamW per tensor.
    After the step, the master goes to the card and is rounded to BF16 there by stochastic rounding.
    Round-to-nearest would drop each update below half a BF16 step: at lr 1e-5 a norm weight near 1.0
    (half step 0.002) would never change on the card."""

    def __init__(self, named, args):
        import torch
        self.named = named
        self.master = [p.detach().to("cpu", torch.float32, copy=True) for _, p in named]
        self.opts = [torch.optim.AdamW([m], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.wd, fused=True)
                     for m in self.master]

    def step(self, lr, coef):
        import torch
        for (_, p), m, opt in zip(self.named, self.master, self.opts):
            g = p.grad.to("cpu", torch.float32, copy=True) if p.grad is not None else torch.zeros_like(m)
            if coef < 1.0:
                g.mul_(coef)
            m.grad = g
            opt.param_groups[0]["lr"] = lr
            opt.step()
            m.grad = None
            p.grad = None
            with torch.no_grad():
                self.write(p, m)

    @staticmethod
    def write(p, m, chunk=1 << 24):
        import torch
        if p.dtype != torch.bfloat16:
            p.copy_(m)
            return
        dst, src = p.view(-1), m.view(-1)
        for s in range(0, src.numel(), chunk):
            bits = src[s:s + chunk].to(p.device).view(torch.int32)
            noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=p.device)
            dst[s:s + chunk].copy_(((bits + noise) & -65536).view(torch.float32))  # exact: low 16 bits are 0


class FastHostAdamW:
    """Fused AVX-512/OpenMP CPU AdamW + BF16 stochastic rounding (fast_adamw_cpu.so)
    with 3-way overlapped double-buffered pinned BF16 D2H/H2D on a dedicated XPU stream."""

    def __init__(self, named, args, xpu):
        import ctypes
        import torch
        so = HERE / "fast_adamw_cpu.so"
        if not so.exists():
            raise SystemExit(f"--fast-opt needs {so} (compile fast_adamw_cpu.cpp)")
        self.lib = ctypes.CDLL(str(so))
        self.lib.zero_f32_omp.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        self.lib.adamw_fused_step.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_int64, ctypes.c_int, ctypes.c_uint64,
        ]
        self.named = named
        self.xpu = xpu
        self.wd = float(args.wd)
        self.step_num = 0
        self.master = [p.detach().to("cpu", torch.float32, copy=True).contiguous() for _, p in named]
        self.exp_avg = []
        self.exp_avg_sq = []
        for m in self.master:
            ea = torch.empty_like(m)
            es = torch.empty_like(m)
            self.lib.zero_f32_omp(ea.data_ptr(), ea.numel())
            self.lib.zero_f32_omp(es.data_ptr(), es.numel())
            self.exp_avg.append(ea)
            self.exp_avg_sq.append(es)
        self.chunk = 1 << 25  # 32M elems = 64 MiB BF16 per staging buffer (256 MiB total pinned)
        if xpu:
            max_n = min(self.chunk, max((m.numel() for m in self.master), default=1))
            self.pin_g = [torch.empty(max_n, dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
            self.pin_w = [torch.empty(max_n, dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
            self.stream = torch.xpu.Stream()

    def step(self, lr, coef):
        import torch
        self.step_num += 1
        step_n = self.step_num
        base_seed = (step_n * 0x9e3779b97f4a7c15) & 0xFFFFFFFFFFFFFFFF
        if not self.xpu:
            for idx, ((_, p), m, ea, es) in enumerate(zip(self.named, self.master, self.exp_avg, self.exp_avg_sq)):
                g = p.grad
                g_ptr = 0
                g_bf16 = 0
                if g is not None:
                    gc = g.contiguous()
                    g_bf16 = 1 if gc.dtype == torch.bfloat16 else 0
                    if not g_bf16 and gc.dtype != torch.float32:
                        gc = gc.float()
                    g_ptr = gc.data_ptr()
                out_ptr = p.data_ptr() if p.dtype == torch.bfloat16 else 0
                self.lib.adamw_fused_step(
                    m.data_ptr(), ea.data_ptr(), es.data_ptr(), g_ptr, out_ptr,
                    m.numel(), float(lr), 0.9, 0.95, 1e-8, self.wd, float(coef),
                    step_n, g_bf16, (base_seed ^ (idx + 1) * 0x517cc1b727220a95) & 0xFFFFFFFFFFFFFFFF)
                p.grad = None
                if p.dtype != torch.bfloat16:
                    with torch.no_grad():
                        p.copy_(m)
            return

        # XPU path: build chunk list for BF16 params; handle any non-BF16 directly
        work = []
        chunk = self.chunk
        for idx, ((_, p), m, ea, es) in enumerate(zip(self.named, self.master, self.exp_avg, self.exp_avg_sq)):
            if p.dtype != torch.bfloat16:
                g = p.grad.to("cpu", torch.float32, copy=True).contiguous() if p.grad is not None else None
                self.lib.adamw_fused_step(
                    m.data_ptr(), ea.data_ptr(), es.data_ptr(),
                    g.data_ptr() if g is not None else 0, 0,
                    m.numel(), float(lr), 0.9, 0.95, 1e-8, self.wd, float(coef),
                    step_n, 0, (base_seed ^ (idx + 1)) & 0xFFFFFFFFFFFFFFFF)
                p.grad = None
                with torch.no_grad():
                    p.copy_(m)
                continue
            pf = p.view(-1)
            mf, eaf, esf = m.view(-1), ea.view(-1), es.view(-1)
            gf = p.grad.view(-1) if p.grad is not None else None
            n_tot = mf.numel()
            for s in range(0, n_tot, chunk):
                e = min(n_tot, s + chunk)
                is_last_of_p = (e == n_tot)
                work.append((p, is_last_of_p, pf[s:e], mf[s:e], eaf[s:e], esf[s:e],
                             gf[s:e] if gf is not None else None))

        if not work:
            return
        cur_stream = torch.xpu.current_stream()
        cs = self.stream
        cs.wait_stream(cur_stream)
        ev_d2h = [None, None]
        ev_h2d = [None, None]

        def start_d2h(k, slot):
            _, _, _, _, _, _, gsl = work[k]
            if gsl is None:
                ev_d2h[slot] = None
                return
            with torch.xpu.stream(cs):
                self.pin_g[slot][:gsl.numel()].copy_(gsl, non_blocking=True)
                ev = torch.xpu.Event()
                ev.record(cs)
                ev_d2h[slot] = ev

        start_d2h(0, 0)
        for k, (p_obj, is_last, psl, msl, easl, essl, gsl) in enumerate(work):
            cur = k & 1
            nxt = cur ^ 1
            if k + 1 < len(work):
                start_d2h(k + 1, nxt)
            if ev_d2h[cur] is not None:
                ev_d2h[cur].synchronize()
            if is_last:
                p_obj.grad = None
            if ev_h2d[cur] is not None:
                ev_h2d[cur].synchronize()
            n_el = msl.numel()
            g_ptr = self.pin_g[cur].data_ptr() if gsl is not None else 0
            w_ptr = self.pin_w[cur].data_ptr()
            self.lib.adamw_fused_step(
                msl.data_ptr(), easl.data_ptr(), essl.data_ptr(), g_ptr, w_ptr,
                n_el, float(lr), 0.9, 0.95, 1e-8, self.wd, float(coef),
                step_n, 1, (base_seed ^ ((k + 1) * 0x517cc1b727220a95)) & 0xFFFFFFFFFFFFFFFF)
            with torch.no_grad(), torch.xpu.stream(cs):
                psl.copy_(self.pin_w[cur][:n_el], non_blocking=True)
                ev = torch.xpu.Event()
                ev.record(cs)
                ev_h2d[cur] = ev

        cs.synchronize()
        cur_stream.wait_stream(cs)
        torch.xpu.empty_cache()


# ---------------------------------------------------------------- pipeline schedule

class Pipe:
    """1F1B schedule over the stages. Sends are asynchronous (isend of CPU tensors); receives block."""

    def __init__(self, stage, rank, world, shape, device):
        self.stage, self.rank, self.world, self.shape, self.device = stage, rank, world, shape, device
        self.sends = []

    def send(self, t, dst, tag):
        import torch.distributed as dist
        buf = t.detach().to("cpu", copy=True)
        self.sends.append((dist.isend(buf, dst, tag=tag), buf))

    def recv(self, src, tag):
        import torch
        import torch.distributed as dist
        buf = torch.empty(self.shape, dtype=torch.bfloat16)
        dist.recv(buf, src, tag=tag)
        return buf.to(self.device)

    def wait_sends(self):
        for w, _ in self.sends:
            w.wait()
        self.sends = []

    def train_step(self, seqs):
        """seqs[j] = (1, L+1) token ids on ranks that need them. Returns the mean loss (last rank) or 0."""
        r, P, m = self.rank, self.world, len(seqs)
        first, last = r == 0, r == P - 1
        queue, losses = deque(), []

        def fwd(j):
            x = seqs[j][:, :-1].to(self.device) if first else self.recv(r - 1, j).requires_grad_()
            out = self.stage.forward(x)
            if last:
                out = self.stage.loss(out, seqs[j][:, 1:].to(self.device))
                losses.append(out.item())
            else:
                self.send(out, r + 1, j)
            queue.append((x, out))

        def bwd(j):
            x, out = queue.popleft()
            if last:
                (out / m).backward()
            else:
                out.backward(self.recv(r + 1, 100000 + j))
            if not first:
                self.send(x.grad, r - 1, 100000 + j)

        warm = min(P - r - 1, m)
        for j in range(warm):
            fwd(j)
        for j in range(m - warm):
            fwd(warm + j)
            bwd(j)
        for j in range(m - warm, m):
            bwd(j)
        self.wait_sends()
        return sum(losses) / m if last else 0.0

    def eval_loss(self, seqs):
        import torch
        r, P = self.rank, self.world
        total = 0.0
        with torch.no_grad():
            for j, s in enumerate(seqs):
                x = s[:, :-1].to(self.device) if r == 0 else self.recv(r - 1, 200000 + j)
                out = self.stage.forward(x)
                if r == P - 1:
                    total += self.stage.loss(out, s[:, 1:].to(self.device)).item()
                else:
                    self.send(out, r + 1, 200000 + j)
        self.wait_sends()
        return total / max(1, len(seqs)) if r == P - 1 else 0.0


class FastPipe:
    """Pinned-buffer async-irecv 1F1B pipeline supporting vpipe >= 1 (interleaved 1F1B when > 1)."""

    def __init__(self, stage, rank, world, shape, device, vpipe=1):
        import torch
        self.stage, self.rank, self.world, self.shape, self.device = stage, rank, world, shape, device
        self.vpipe = vpipe
        self.xpu = (device.type == "xpu")
        self.sends = []
        self.free_send_bufs = []
        self.recv_fwd_buf = torch.empty(shape, dtype=torch.bfloat16, pin_memory=self.xpu)
        self.recv_bwd_buf = torch.empty(shape, dtype=torch.bfloat16, pin_memory=self.xpu)

    def _get_send_buf(self):
        import torch
        # Reap completed sends first to reuse pinned buffers without growing RAM
        still = []
        for w, b in self.sends:
            if w.is_completed():
                self.free_send_bufs.append(b)
            else:
                still.append((w, b))
        self.sends = still
        if self.free_send_bufs:
            return self.free_send_bufs.pop()
        return torch.empty(self.shape, dtype=torch.bfloat16, pin_memory=self.xpu)

    def send(self, t, dst, tag):
        import torch.distributed as dist
        buf = self._get_send_buf()
        buf.copy_(t.detach())
        self.sends.append((dist.isend(buf, dst, tag=tag), buf))

    def recv(self, src, tag, buf):
        import torch.distributed as dist
        dist.recv(buf, src, tag=tag)
        return buf.to(self.device, non_blocking=self.xpu)

    def wait_sends(self):
        for w, b in self.sends:
            w.wait()
            self.free_send_bufs.append(b)
        self.sends = []

    def train_step(self, seqs):
        import torch.distributed as dist
        r, P, V, m = self.rank, self.world, self.vpipe, len(seqs)
        if P == 1:
            losses = []
            for j in range(m):
                h = seqs[j][:, :-1].to(self.device, non_blocking=self.xpu)
                for v in range(V):
                    h = self.stage.forward(h, chunk=v)
                loss = self.stage.loss(h, seqs[j][:, 1:].to(self.device, non_blocking=self.xpu))
                losses.append(loss.item())
                (loss / m).backward()
            return sum(losses) / m

        prev_r, next_r = (r - 1) % P, (r + 1) % P
        last_stage = V * P - 1
        # Build forward and backward schedules (identical for V=1 and interleaved for V>1)
        if V == 1:
            fwd_seq = [(0, j) for j in range(m)]
            bwd_seq = [(0, j) for j in range(m)]
            warm = min(P - r - 1, m)
        else:
            assert m % P == 0, f"--vpipe {V} requires --micro-batches ({m}) divisible by world ({P})"
            G = m // P
            fwd_seq = [(v, g * P + k) for g in range(G) for v in range(V) for k in range(P)]
            bwd_seq = [(V - 1 - v, g * P + k) for g in range(G) for v in range(V) for k in range(P)]
            warm = min(len(fwd_seq), (P - 1 - r) * 2 + (V - 1) * P)

        queues = [deque() for _ in range(V)]
        losses = []
        pending_fwd = None  # (work, buf)
        pending_bwd = None

        def post_fwd_recv(fi):
            nonlocal pending_fwd
            if fi >= len(fwd_seq):
                return
            v, j = fwd_seq[fi]
            s = v * P + r
            if s == 0:
                return
            prev_s = s - 1
            pending_fwd = (dist.irecv(self.recv_fwd_buf, prev_r, tag=prev_s * 10000 + j), self.recv_fwd_buf)

        def post_bwd_recv(bi):
            nonlocal pending_bwd
            if bi >= len(bwd_seq):
                return
            v, j = bwd_seq[bi]
            s = v * P + r
            if s == last_stage:
                return
            next_s = s + 1
            pending_bwd = (dist.irecv(self.recv_bwd_buf, next_r, tag=1000000 + next_s * 10000 + j), self.recv_bwd_buf)

        def do_fwd(fi):
            nonlocal pending_fwd
            v, j = fwd_seq[fi]
            s = v * P + r
            if s == 0:
                x = seqs[j][:, :-1].to(self.device, non_blocking=self.xpu)
            else:
                if pending_fwd is None:
                    post_fwd_recv(fi)
                w, buf = pending_fwd
                w.wait()
                pending_fwd = None
                x = (buf.to(self.device) if self.xpu else buf.clone()).detach().requires_grad_()
            out = self.stage.forward(x, chunk=v)
            if s == last_stage:
                out = self.stage.loss(out, seqs[j][:, 1:].to(self.device, non_blocking=self.xpu))
                losses.append(out.item())
            else:
                self.send(out, next_r, s * 10000 + j)
            queues[v].append((x, out))

        def do_bwd(bi):
            nonlocal pending_bwd
            v, j = bwd_seq[bi]
            s = v * P + r
            x, out = queues[v].popleft()
            if s == last_stage:
                (out / m).backward()
            else:
                if pending_bwd is None:
                    post_bwd_recv(bi)
                w, buf = pending_bwd
                w.wait()
                pending_bwd = None
                out.backward(buf.to(self.device) if self.xpu else buf.clone())
            if s > 0:
                self.send(x.grad, prev_r, 1000000 + s * 10000 + j)

        total = len(fwd_seq)
        post_fwd_recv(0)
        for fi in range(warm):
            do_fwd(fi)
            if fi + 1 < total:
                post_fwd_recv(fi + 1)
        if total > 0:
            post_bwd_recv(0)
        for step_i in range(total - warm):
            fi = warm + step_i
            bi = step_i
            do_fwd(fi)
            if fi + 1 < total:
                post_fwd_recv(fi + 1)
            do_bwd(bi)
            if bi + 1 < total:
                post_bwd_recv(bi + 1)
        for bi in range(total - warm, total):
            do_bwd(bi)
            if bi + 1 < total:
                post_bwd_recv(bi + 1)
        self.wait_sends()
        return sum(losses) / m if r == P - 1 else 0.0

    def eval_loss(self, seqs):
        import torch
        r, P, V = self.rank, self.world, self.vpipe
        prev_r, next_r = (r - 1) % P, (r + 1) % P
        last_stage = V * P - 1
        total = 0.0
        with torch.no_grad():
            for j, seq in enumerate(seqs):
                for v in range(V):
                    s = v * P + r
                    x = (seq[:, :-1].to(self.device, non_blocking=self.xpu) if s == 0
                         else self.recv(prev_r, 2000000 + (s - 1) * 10000 + j, self.recv_fwd_buf))
                    out = self.stage.forward(x, chunk=v)
                    if s == last_stage:
                        total += self.stage.loss(out, seq[:, 1:].to(self.device, non_blocking=self.xpu)).item()
                    else:
                        self.send(out, next_r, 2000000 + s * 10000 + j)
        self.wait_sends()
        return total / max(1, len(seqs)) if r == P - 1 else 0.0


# ---------------------------------------------------------------- one rank

def worker(args):
    os.sched_setaffinity(0, [int(c) for c in os.environ["FT_CPUS"].split(",")])
    import torch
    import torch.distributed as dist
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    dist.init_process_group("gloo", init_method=os.environ["FT_INIT"], rank=rank, world_size=world,
                            timeout=timedelta(minutes=60))
    xpu = args.device == "xpu"
    if xpu:
        assert torch.xpu.device_count() == 1, "each process must see exactly one card (ZE_AFFINITY_MASK)"
        device = torch.device("xpu", 0)
        sync = torch.xpu.synchronize
        _mx = os.environ.get("FT_MAX_VRAM_GB")
        if _mx:
            _tot = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
            torch.xpu.set_per_process_memory_fraction(min(1.0, float(_mx) / _tot), 0)
            print(f"VRAM cap {_mx} GiB of {_tot:.1f} GiB (fraction {min(1.0, float(_mx)/_tot):.3f})", flush=True)
    else:
        device = torch.device("cpu")
        sync = lambda: None  # noqa: E731
        # A CPU-only test still sees the XPU runtime, and optimizer.step() would try to start a card.
        torch.optim.Optimizer._accelerator_graph_capture_health_check = lambda self: None
    first, last = rank == 0, rank == world - 1

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    def mem_avail_gb():
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
        except Exception:
            pass
        return 1e9  # on failure, never trigger a false stop

    def all_sum(values):
        t = torch.tensor(values, dtype=torch.float64)
        dist.all_reduce(t)
        return t.tolist()

    top_cfg, cfg, src = build_config(args)
    if getattr(top_cfg, "tie_word_embeddings", False) and world > 1:
        raise SystemExit("tied input/output embeddings across cards are not supported")
    if "sliding_attention" in (getattr(cfg, "layer_types", None) or []) and args.seq_len > cfg.sliding_window:
        # ft.py gives SDPA no mask (that keeps the fused kernel), so a window layer is exact only up to the window.
        raise SystemExit(f"--seq-len must be <= sliding_window {cfg.sliding_window} for this model")
    prefix = weight_prefix(src)

    # Partition: the head costs vocab*hidden parameters of work, measured in average layers.
    apply_fast_kernels(cfg, args)
    meta = meta_model(cfg, args)
    if hasattr(meta, "hyper_connection_mixer"):
        log("WARNING: this pipeline does not model the Qwen4 hyper-connection mixer or its final norm; "
            "the reported LOSS is NOT faithful for the full model. The n-gram table mechanism is still "
            "exercised correctly (swap, CPU lookup, sparse AdamW).")
    n_layers = cfg.num_hidden_layers
    layer_params = sum(p.numel() for p in meta.layers.parameters()) / n_layers
    total_params = sum(p.numel() for p in meta.parameters()) + cfg.vocab_size * cfg.hidden_size
    vpipe = max(1, int(args.vpipe))
    if args.split.strip():
        bounds = [int(x) for x in args.split.split(",")]
        expected = world * vpipe + 1
        if len(bounds) != expected or bounds[0] != 0 or bounds[-1] != n_layers or any(bounds[i] > bounds[i + 1] for i in range(expected - 1)):
            raise SystemExit(f"--split must be {expected} non-decreasing ints from 0 to {n_layers}, got {bounds}")
    else:
        bounds = split_layers(n_layers, world * vpipe, cfg.vocab_size * cfg.hidden_size / layer_params)
    chunks = [list(range(bounds[v * world + rank], bounds[v * world + rank + 1])) for v in range(vpipe)]
    lo, hi = bounds[rank], bounds[rank + 1]

    t0 = time.time()
    def per_rank(spec):
        spec = spec.strip()
        if spec == "":
            return 0
        if "," in spec:
            parts = [int(x) for x in spec.split(",")]
            return parts[rank] if rank < len(parts) else 0
        return int(spec)
    recompute = None
    if args.gdn == "core":
        L = sum(len(ch) for ch in chunks)
        n_none = max(0, min(per_rank(args.none_layers), L))
        n_core = max(0, min(per_rank(args.core_layers), L - n_none))
        n_cmoe = max(0, min(per_rank(args.core_moe_layers), L - n_none - n_core))
        recompute = (["none"] * n_none + ["core"] * n_core + ["core_moe"] * n_cmoe
                     + ["all"] * (L - n_none - n_core - n_cmoe))
    ngram_cfg = ({"mode": args.ngram, "lr": args.lr, "wd": args.wd, "moments": args.ngram_moments}
                 if args.ngram != "off" else None)
    stage = Stage(meta, cfg, lo, hi, first, last, device, recompute, ngram_cfg,
                  chunks=chunks, fast_pipe=args.fast_pipe)
    del meta
    weights = Path(args.load) if args.load else (None if args.layers and src is not None else src)
    for r in range(world):  # one rank at a time: concurrent H2D copies from mmap'd files fault B70 cards (torch-xpu-ops#5867)
        if r == rank:
            if weights is None:
                random_init(stage, prefix)
            else:
                load_weights(stage, weights, prefix)
            sync()
        dist.barrier()
    if getattr(stage, "ngram", None) is not None:
        if weights is not None:
            load_ngram_table(stage.ngram, weights, prefix)
        else:
            _random_ngram(stage.ngram)
        log(stage.ngram.report())
    named = stage.named_parameters()
    my_params = sum(p.numel() for _, p in named)
    log(f"model {args.model}: {total_params / 1e9:.2f}B params, {n_layers} layers, stages {bounds}, "
        f"weights {'random' if weights is None else weights}, loaded in {time.time() - t0:.0f}s")
    if xpu:
        print(f"[rank {rank}] card {os.environ['FT_CARD']}, cpus {os.environ['FT_CPUS']}, layers {lo}-{hi}, "
              f"{my_params / 1e9:.2f}B params, {torch.xpu.get_device_properties(0).name}", flush=True)

    tok_dir = args.tokenizer or (str(src) if src else None)
    if first:
        data = Data(args, cfg.vocab_size, rank, last, tok_dir)
    dist.barrier()  # rank 0 writes the token cache before the last rank reads it
    if not first:
        data = Data(args, cfg.vocab_size, rank, last, tok_dir)
    if first and args.data == "tinystories":
        log(f"data: TinyStories V2 GPT-4, train {data.tokens_train / 1e6:.1f}M tokens "
            f"({len(data.train)} seqs of {args.seq_len + 1}), held-out {data.tokens_valid / 1e6:.1f}M tokens")

    need_gb = all_sum([my_params * (14 if args.check_changed else 12)])[0] / 1e9
    log(f"host RAM for the FP32 master + AdamW state{' + start copy' if args.check_changed else ''}: {need_gb:.0f} GB")
    if need_gb > args.ram_limit_gb:
        raise SystemExit(f"needs {need_gb:.0f} GB of host RAM, more than --ram-limit-gb {args.ram_limit_gb:.0f}")
    t0 = time.time()
    opt = FastHostAdamW(named, args, xpu) if args.fast_opt else HostAdamW(named, args)
    start = [p.detach().to("cpu", copy=True) for _, p in named] if args.check_changed else None
    log(f"FP32 master + AdamW state in RAM: built in {time.time() - t0:.0f}s")

    pipe_shape = (1, args.seq_len, cfg.hidden_size * getattr(cfg, "hc_count", 1))
    pipe = (FastPipe(stage, rank, world, pipe_shape, device, vpipe=vpipe)
            if (args.fast_pipe or vpipe > 1) else Pipe(stage, rank, world, pipe_shape, device))
    sampler = None
    if xpu and rank == 0:
        sampler = Sampler()
        sampler.start()

    def evaluate():
        seqs = [data.valid_seq(j) if data.needed else None for j in range(args.eval_seqs)]
        return all_sum([pipe.eval_loss(seqs)])[0]

    result = {"args": vars(args), "params": total_params, "stages": bounds}
    if args.eval_seqs:
        result["eval_before"] = evaluate()
        log(f"held-out loss before: {result['eval_before']:.4f} ({args.eval_seqs} x {args.seq_len} tokens)")

    if xpu:
        torch.xpu.reset_peak_memory_stats()
    steps, zero_grad, pipe_s, opt_s = [], [], 0.0, 0.0
    tokens_per_step = args.micro_batches * args.seq_len
    t_train = time.time()
    energy0 = None
    for step in range(1, args.steps + 1):
        if step == 2 and sampler:
            energy0 = sampler.read_energy()
        ts = time.time()
        seqs = [data.train_seq(step, j) if data.needed else None for j in range(args.micro_batches)]
        loss = pipe.train_step(seqs)
        if args.fast_pipe or args.fast_opt:
            grads_nz = [p.grad for _, p in named if p.grad is not None]
            if step == 1:
                gn = torch._foreach_norm(grads_nz) if grads_nz else []
                it_gn = iter(gn)
                zero_grad = []
                sq_t = torch.zeros((), device=device, dtype=torch.float32)
                for n, p in named:
                    if p.grad is None:
                        zero_grad.append(n)
                    else:
                        v = next(it_gn).float()
                        if v.item() == 0.0:
                            zero_grad.append(n)
                        sq_t = sq_t + v.square()
                sq = float(sq_t.item())
                del gn, it_gn, sq_t
            else:
                if grads_nz:
                    gn = torch._foreach_norm(grads_nz)
                    sq = float(torch.stack([g.float() for g in gn]).square().sum().item())
                    del gn
                else:
                    sq = 0.0
            del grads_nz
        else:
            norms = [p.grad.norm().float() if p.grad is not None else torch.zeros((), device=device) for _, p in named]
            if step == 1:
                zero_grad = [n for (n, _), g in zip(named, norms) if g.item() == 0.0]
            sq = float(sum(g.square() for g in norms)) if norms else 0.0
        stop_reason = ""
        if args.max_seconds and time.time() - t_train > args.max_seconds:
            stop_reason = f"--max-seconds {args.max_seconds:.0f}"
        elif args.mem_floor_gb and mem_avail_gb() < args.mem_floor_gb:
            stop_reason = f"host MemAvailable {mem_avail_gb():.0f} GB < --mem-floor-gb {args.mem_floor_gb:.0f}"
        elif args.stop_file and os.path.exists(args.stop_file):
            stop_reason = f"--stop-file {args.stop_file}"
        stop = 1.0 if stop_reason else 0.0
        sq, loss, stop = all_sum([sq, loss, stop])
        gnorm = math.sqrt(sq)
        tp = time.time()
        if step <= args.warmup:
            lr = args.lr * step / args.warmup
        else:
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup))))
        coef = min(1.0, args.clip / (gnorm + 1e-6))
        opt.step(lr, coef)
        if getattr(stage, "ngram", None) is not None and stage.ngram.mode == "used":
            stage.ngram.optimizer_step(lr, coef)
        sync()
        te = time.time()
        pipe_s += tp - ts
        opt_s += te - tp
        steps.append({"step": step, "loss": loss, "gnorm": gnorm, "lr": lr, "s": te - ts, "opt_s": te - tp})
        log(f"step {step}/{args.steps} loss {loss:.4f} gnorm {gnorm:.3f} lr {lr:.2e} {te - ts:.1f}s "
            f"(optimizer {te - tp:.1f}s) {tokens_per_step / (te - ts):.0f} tok/s")
        if stop:
            log(f"stopped cleanly after step {step}: {stop_reason or 'a peer rank signalled stop'}")
            break
    if getattr(stage, "ngram", None) is not None:
        result["ngram"] = {"mode": stage.ngram.mode, "used_rows": stage.ngram.used,
                           "state_gb": round(stage.ngram.state_bytes() / 1e9, 3)}
        log(stage.ngram.report())
    timed = steps[1:] or steps
    if steps:
        mean_s = sum(s["s"] for s in timed) / len(timed)
        result.update(steps=steps, step_s=mean_s, tokens_per_step=tokens_per_step, tokens_per_s=tokens_per_step / mean_s,
                      timed_steps=len(timed))
    if sampler and energy0 and len(steps) > 1:
        t1, e1 = sampler.read_energy()
        dt = t1 - energy0[0]
        result["card_watts"] = {c: (e1[c] - energy0[1][c]) / 1e6 / dt for c in e1}
        result["cpu_watts_mean"] = sum(sampler.cpu_w) / max(1, len(sampler.cpu_w))
        result["mem_available_min_gb"] = min(sampler.mem_avail) / 1e9 if sampler.mem_avail else None

    if args.eval_seqs:
        result["eval_after"] = evaluate()
        log(f"held-out loss after: {result['eval_after']:.4f}")

    me = {"rank": rank, "layers": [lo, hi], "params": my_params, "pipe_s": pipe_s, "opt_s": opt_s,
          "n_none": sum(1 for x in (recompute or []) if x == "none"),
          "n_core": sum(1 for x in (recompute or []) if x == "core"),
          "rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, "zero_grad_tensors_step1": zero_grad}
    if xpu:
        free, total = torch.xpu.mem_get_info()
        me.update(card=os.environ["FT_CARD"], vram_peak_alloc_gb=torch.xpu.max_memory_allocated() / 1e9,
                  vram_peak_reserved_gb=torch.xpu.max_memory_reserved() / 1e9, vram_used_end_gb=(total - free) / 1e9)
    if start is not None:
        ch = []
        for (n, p), m, s0 in zip(named, opt.master, start):
            ch.append({"name": global_name(n, prefix), "numel": p.numel(),
                       "master_frac_changed": (m != s0.float()).float().mean().item(),
                       "bf16_frac_changed": (p.detach().cpu() != s0).float().mean().item()})
        me["changed"] = ch

    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file
        save_file({global_name(n, prefix): p.detach().to("cpu").contiguous() for n, p in named},
                  str(out / f"model-{rank + 1:05d}-of-{world:05d}.safetensors"), metadata={"format": "pt"})
    dist.barrier()
    if args.save and rank == 0:
        from safetensors import safe_open
        wmap = {}
        for r in range(world):
            fname = f"model-{r + 1:05d}-of-{world:05d}.safetensors"
            with safe_open(out / fname, "pt") as f:
                wmap.update({k: fname for k in f.keys()})
        (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=1))
        if src is None:
            top_cfg.save_pretrained(out)
        else:
            for f in src.iterdir():
                if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
                    shutil.copy2(f, out / f.name)
        log(f"saved BF16 weights of {len(wmap)} tensors to {out} (text model only)")

    ranks = [None] * world
    dist.all_gather_object(ranks, me)
    if rank == 0:
        result["ranks"] = ranks
        if start is not None:
            ch = [c for r in ranks for c in r.pop("changed")]
            result["changed"] = {
                "tensors": len(ch),
                "master_changed": sum(c["master_frac_changed"] > 0 for c in ch),
                "bf16_changed": sum(c["bf16_frac_changed"] > 0 for c in ch),
                "min_master_frac": min(c["master_frac_changed"] for c in ch),
                "unchanged_master": [c["name"] for c in ch if c["master_frac_changed"] == 0],
                "per_tensor": ch,
            }
        name = args.name or f"{args.model.replace('/', '_').replace(':', '-')}-c{world}-L{args.seq_len}"
        path = HERE / "results" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        summary = {k: result.get(k) for k in ("params", "tokens_per_s", "step_s", "eval_before", "eval_after", "card_watts",
                                              "cpu_watts_mean", "mem_available_min_gb")}
        summary["rss_gb_sum"] = sum(r["rss_gb"] for r in ranks)
        summary["vram_peak_reserved_gb"] = [round(r.get("vram_peak_reserved_gb", 0), 2) for r in ranks]
        summary["zero_grad_tensors_step1"] = sum(len(r["zero_grad_tensors_step1"]) for r in ranks)
        if start is not None:
            summary["changed"] = {k: v for k, v in result["changed"].items() if k != "per_tensor"}
        print("RESULT " + json.dumps(summary), flush=True)
        print(f"wrote {path}", flush=True)
    if sampler:
        sampler.stop.set()
    dist.destroy_process_group()


if __name__ == "__main__":
    a = parse_args()
    if "RANK" in os.environ:
        worker(a)
    else:
        launch(a)
