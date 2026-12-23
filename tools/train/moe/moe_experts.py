"""Fast SwiGLU MoE experts for one Arc Pro B70 (Xe2) training card.

The transformers expert loop runs one small matmul per hit expert. On the B70 at
4,096 tokens and 128 experts that reaches under 1% of the card's BF16 peak,
because each matmul is far too small to fill the XMX units.

This module replaces the loop with batched matmuls. Sort the token slots by
expert, order the experts by load, split them into groups, pad each group to the
largest expert load in the group, and run the gate|up projection and the down
projection as torch.bmm. Grouping experts of similar load keeps the padding
small. One host sync reads the per-group pad sizes.

`grouped_bmm_experts` takes the weights as arguments, so it fits any module that
stores a fused gate|up weight and a down weight. `qwen4moe_experts_forward` is
the drop-in for transformers Qwen4MoeTextExperts.forward.

Autograd differentiates every step here, so the backward pass needs no hand
code. The weight gather and the token gather are copies that autograd keeps for
the backward pass; with full activation checkpointing only one layer's copies
live at a time.
"""
import torch


def grouped_bmm_experts(hidden_states, top_k_index, top_k_weights,
                        gate_up_proj, down_proj, act_fn, num_experts, groups=16):
    """SwiGLU MoE experts as batched matmuls.

    hidden_states : (N, D)      token rows
    top_k_index   : (N, K)      expert id of each of a token's K slots
    top_k_weights : (N, K)      router weight of each slot
    gate_up_proj  : (E, 2I, D)  fused gate and up weight per expert
    down_proj     : (E, D, I)   down weight per expert
    act_fn        : the gate activation (SiLU for SwiGLU)
    num_experts   : E
    groups        : how many expert groups to pad and batch separately

    Returns (N, D), the sum over each token's K slots of
    router_weight * down(act(gate(x)) * up(x)), in the dtype of hidden_states.
    """
    N, K = top_k_index.shape
    D = hidden_states.shape[-1]
    E = num_experts

    expert_of_slot, slot_order = torch.sort(top_k_index.reshape(-1))   # (N*K,)
    load = torch.bincount(expert_of_slot, minlength=E)
    by_load = torch.argsort(load, descending=True)
    start = (load.cumsum(0) - load)[by_load]        # first slot of each expert in slot_order
    load = load[by_load]
    pad_size = load.tolist()                        # the one host sync

    gate_up = gate_up_proj[by_load]
    down = down_proj[by_load]
    weight_flat = top_k_weights.reshape(-1)

    g = E // groups
    out_rows, out_tokens = [], []
    for gu, dn, grp_start, grp_load, grp0 in zip(
            gate_up.split(g), down.split(g), start.split(g), load.split(g), range(0, E, g)):
        pad = pad_size[grp0]                         # largest load in this group (experts are load-descending)
        if pad == 0:
            break                                    # this group and every later group are empty
        pos = torch.arange(pad, device=hidden_states.device)
        valid = pos[None] < grp_load[:, None]        # (g, pad)
        slot = slot_order[torch.where(valid, grp_start[:, None] + pos[None], 0)]   # (g, pad)
        token = slot // K                            # (g, pad) token row of each slot
        x = hidden_states[token.reshape(-1)].view(-1, pad, D)              # (g, pad, D)
        gate, up = torch.bmm(x, gu.transpose(1, 2)).chunk(2, dim=-1)       # (g, pad, I) each
        y = torch.bmm(act_fn(gate) * up, dn.transpose(1, 2))               # (g, pad, D)
        scale = (weight_flat[slot] * valid).unsqueeze(-1)                  # zero on the pad slots
        out_rows.append((y * scale).to(hidden_states.dtype).view(-1, D))
        out_tokens.append(token.reshape(-1))

    return torch.zeros_like(hidden_states).index_add(0, torch.cat(out_tokens), torch.cat(out_rows))


def qwen4moe_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Drop-in for transformers Qwen4MoeTextExperts.forward.

    Install with: Qwen4MoeTextExperts.forward = qwen4moe_experts_forward
    """
    return grouped_bmm_experts(hidden_states, top_k_index, top_k_weights,
                               self.gate_up_proj, self.down_proj, self.act_fn, self.num_experts)
