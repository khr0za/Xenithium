#!/usr/bin/env python3
"""connect() and run_layer() on a small Qwen3.8 text model against the transformers code: output and all
gradients, for each recompute setting and a mix. CPU, FP32: card4.sh --none python test_connect.py"""
import sys

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as M

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from gdn_ops import connect as C  # noqa: E402

cfg = M.Qwen3_5TextConfig(vocab_size=64, hidden_size=96, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=6,
                          linear_key_head_dim=32, linear_value_head_dim=32,
                          layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
cfg._attn_implementation = "sdpa"
torch.manual_seed(0)
m = M.Qwen3_5TextModel(cfg).train()
x = torch.randn(1, 200, 96)
pos = torch.arange(200)[None]
do = torch.randn(1, 200, 96)
calls = []


def run(modes):
    m.zero_grad()
    h = x.clone().requires_grad_()
    x0, pe = h, m.rotary_emb(h, pos)
    for layer, mode in zip(m.layers, modes):
        h = C.run_layer(layer, h, mode, attention_mask=None, position_ids=pos, position_embeddings=pe)
    h.backward(do)
    return [h.detach(), x0.grad] + [p.grad.clone() for p in m.layers.parameters()]


ref = run(["all"] * 4)
fast = C.gated_delta_core
C.gated_delta_core = lambda *a: (calls.append(1), fast(*a))[1]
C.connect(M)
ok = True
for name, modes, want in (("all", ["all"] * 4, 6), ("core", ["core"] * 4, 6), ("none", ["none"] * 4, 3),
                          ("mixed", ["all", "core", "none", "all"], 5)):
    calls.clear()
    got = run(modes)
    e = max(((a - b).norm() / (b.norm() + 1e-30)).item() for a, b in zip(got, ref))
    ok &= e < 1e-4 and len(calls) == want
    print(f"{name:6s} worst rel err {e:.1e} over {len(got)} tensors, core calls {len(calls)} (expected {want})")
print("ALL OK" if ok else "FAIL")
sys.exit(not ok)
