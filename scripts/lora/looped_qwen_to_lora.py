#!/usr/bin/env python3
# Changed by khr0za.
"""Turn a Looped-Qwen3.8-27B adapter into a plain single-pass PEFT LoRA that `blueshift-server --lora DIR` serves.

The Looped-Qwen adapter (https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B, `gated_workspace`, e.g.
v3.1/ckpt_200.safetensors + its .json) runs the core layers 24..39 again after a first, plain pass, with a workspace
entry before the second pass and a cross-pass mixer before each of its layers. In v3.1/ckpt_200, at a second pass of
two, the entry gate that carries the first pass's state in is nearly closed (|tanh(g_state)| 0.015 on average, at most
0.07) and the mixers' weights are of the same size (|gamma| 0.014 on average, at most 0.10; the input scale delta_kappa
at most 0.09 per channel), so the second pass starts close to where the first started and the adapter's effect is
mostly its LoRA. This script keeps that LoRA and drops the rest of the loop (an approximation of the looped model, not
the same function):

  core layer 24 + j  <- the adapter's core step j LoRA, as pass 1 of T = 2 runs it (its per-pass gate folded into B)
  coda layer 40 + k  <- the adapter's coda LoRA k (k < coda_lora_layers)

The modules are self_attn q / k / v / o, mlp up / down and the Gated DeltaNet's linear_attn in_proj_qkv / in_proj_a /
in_proj_b / out_proj. The scale lora_alpha / r is folded into B, so the written config has lora_alpha == r.

usage: looped_qwen_to_lora.py ADAPTER.safetensors OUT_DIR [--meta ADAPTER.json] [--base NAME]
needs: torch, safetensors
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PEFT = "base_model.model.model.language_model.layers."
PROJS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")
# The loop_config keys the conversion reads. Each one moves layers or scales, so none has a default: a guessed value
# writes an adapter that loads and gives wrong replies.
LOOP_KEYS = ("mode", "core_start", "core_end", "lora_alpha", "coda_lora_layers", "per_pass_conditioning")


def loop_config(meta_p):
    """The adapter's loop_config from its .json; stops with the reason when the file or a key is missing."""
    if not meta_p.is_file():
        raise SystemExit(f"{meta_p}: not found; the adapter's .json (its loop_config) is needed, pass it with --meta")
    lc = json.loads(meta_p.read_text()).get("loop_config")
    if not isinstance(lc, dict):
        raise SystemExit(f"{meta_p}: no loop_config object")
    missing = [k for k in LOOP_KEYS if k not in lc]
    if missing:
        raise SystemExit(f"{meta_p}: loop_config lacks {', '.join(missing)}")
    if lc["mode"] != "gated_workspace":
        raise SystemExit(f"{meta_p}: loop_config mode {lc['mode']!r}; this conversion is for gated_workspace adapters")
    return lc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--meta", help="the adapter's .json (default: next to it)")
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B", help="base_model_name_or_path to write (the model you serve)")
    a = ap.parse_args()
    raw = load_file(a.adapter, device="cpu")
    meta_p = Path(a.meta) if a.meta else Path(a.adapter).with_suffix(".json")
    lc = loop_config(meta_p)
    cs, ce = int(lc["core_start"]), int(lc["core_end"])
    alpha, n_coda = float(lc["lora_alpha"]), int(lc["coda_lora_layers"])
    per_pass = bool(lc["per_pass_conditioning"])

    out, ranks = {}, set()

    def put(layer, proj, prefix, pass_gate):
        ka, kb = prefix + ".lora_a", prefix + ".lora_b"
        if ka not in raw or kb not in raw:
            return
        A, B = raw[ka].float(), raw[kb].float()
        r = A.shape[0]
        ranks.add(r)
        g = torch.ones(r)
        if pass_gate and per_pass and prefix + ".pass_delta" in raw:  # pass 1 of T = 2: pass slot 0, remaining slot 0
            g = g + raw[prefix + ".pass_delta"].float()[0] + raw[prefix + ".rem_delta"].float()[0]
        out[f"{PEFT}{layer}.{proj}.lora_A.weight"] = A.contiguous()
        out[f"{PEFT}{layer}.{proj}.lora_B.weight"] = (B * (g * (alpha / r)).unsqueeze(0)).contiguous()

    for j in range(ce - cs):
        for proj in PROJS:
            put(cs + j, proj, f"core_steps.{j}.layer.{proj}", True)
    for k in range(n_coda):
        for proj in PROJS:
            put(ce + k, proj, f"coda.{k}.{proj}", False)
    if not out:
        raise SystemExit("no core_steps.* / coda.* LoRA tensors: not a Looped-Qwen gated_workspace adapter?")
    if len(ranks) != 1:
        raise SystemExit(f"non-uniform LoRA ranks {sorted(ranks)}")
    r = ranks.pop()
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    save_file(out, str(od / "adapter_model.safetensors"))
    targets = sorted({k[len(PEFT):].split(".", 1)[1].rsplit(".lora_", 1)[0].split(".")[-1] for k in out})
    cfg = {"peft_type": "LORA", "r": r, "lora_alpha": r, "target_modules": targets, "bias": "none",
           "base_model_name_or_path": a.base}
    (od / "adapter_config.json").write_text(json.dumps(cfg, indent=1) + "\n", newline="\n")
    layers = sorted({int(k[len(PEFT):].split(".", 1)[0]) for k in out})
    print(f"{len(out)} tensors, rank {r}, layers {layers[0]}..{layers[-1]} -> {od}")


if __name__ == "__main__":
    main()
