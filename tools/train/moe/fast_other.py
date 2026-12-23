"""Exact-math ESIMD speed-ups for Qwen4-35B-A3B non-expert, non-GDN layer ops ("other 18%").

Replaces:
  - Qwen4MoeTextRMSNorm (hc_norm with group_size=2048, q_norm, k_norm) -> single-pass ESIMD
  - Qwen4MoeTextRMSNormGated (D=128 sigmoid/silu) -> single-pass ESIMD
  - Qwen4MoeTextGatedResidual mix (mean_c(sigmoid(u) * x)) -> single-pass ESIMD
  - Qwen4MoeTextDecoderLayer residual inject (hyper + h * inj_w) -> single-pass ESIMD
  - Qwen4MoeTextGatedDeltaNet causal_conv1d_forward (K=4, direct [B,T,C] + SiLU, no transpose)
"""
import importlib.util
import os
import torch
import torch.nn.functional as F

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "fast_other_ext", "build", "fast_other_ext.so")
        spec = importlib.util.spec_from_file_location("fast_other_ext", so)
        _EXT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_EXT)
    return _EXT


class _FastRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, group_size):
        orig_shape = x.shape
        D = group_size if group_size is not None else orig_shape[-1]
        G = orig_shape[-1] // D
        x3 = x.reshape(-1, G, D).contiguous()
        w2 = weight.reshape(G, D).contiguous()
        y, r = _ext().grouped_rmsnorm_fwd(x3, w2, float(eps))
        ctx.save_for_backward(x3, w2, r)
        ctx.meta = (orig_shape, weight.shape)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x3, w2, r = ctx.saved_tensors
        orig_shape, w_shape = ctx.meta
        dx, dw = _ext().grouped_rmsnorm_bwd(dy.reshape_as(x3).contiguous(), x3, w2, r)
        return dx.view(orig_shape), dw.view(w_shape), None, None


class _FastRMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, is_silu):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1]).contiguous()
        g2 = gate.reshape(-1, orig_shape[-1]).contiguous()
        w1 = weight.contiguous()
        y, r = _ext().rmsnorm_gated_fwd(x2, g2, w1, float(eps), bool(is_silu))
        ctx.save_for_backward(x2, g2, w1, r)
        ctx.meta = (orig_shape, bool(is_silu))
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x2, g2, w1, r = ctx.saved_tensors
        orig_shape, is_silu = ctx.meta
        dx, dg, dw = _ext().rmsnorm_gated_bwd(
            dy.reshape_as(x2).contiguous(), x2, g2, w1, r, is_silu)
        return dx.view(orig_shape), dg.view(orig_shape), dw, None, None


class _FastHcMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, x, hc_count, hidden_size):
        bs_shape = u.shape[:-1]
        u3 = u.reshape(-1, hc_count, hidden_size).contiguous()
        x3 = x.reshape(-1, hc_count, hidden_size).contiguous()
        y = _ext().hc_mix_fwd(u3, x3)
        ctx.save_for_backward(u3, x3)
        ctx.meta = (u.shape, x.shape, (*bs_shape, hidden_size))
        return y.view(*bs_shape, hidden_size)

    @staticmethod
    def backward(ctx, dy):
        u3, x3 = ctx.saved_tensors
        u_shape, x_shape, _ = ctx.meta
        du, dx = _ext().hc_mix_bwd(dy.reshape(-1, u3.size(2)).contiguous(), u3, x3)
        return du.view(u_shape), dx.view(x_shape), None, None


class _FastHcInjectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hyper, h, w):
        bs_shape = h.shape[:-1]
        D = h.shape[-1]
        C = w.shape[-1]
        hy3 = hyper.reshape(-1, C, D).contiguous()
        h2 = h.reshape(-1, D).contiguous()
        w2 = w.reshape(-1, C).contiguous()
        out = _ext().hc_inject_fwd(hy3, h2, w2)
        ctx.save_for_backward(h2, w2)
        ctx.meta = (hyper.shape, h.shape, w.shape, C, D)
        return out.view(hyper.shape)

    @staticmethod
    def backward(ctx, dout):
        h2, w2 = ctx.saved_tensors
        hy_shape, h_shape, w_shape, C, D = ctx.meta
        dh, dw = _ext().hc_inject_bwd(dout.reshape(-1, C, D).contiguous(), h2, w2)
        # d(hyper) is dout directly (zero copy!)
        return dout, dh.view(h_shape), dw.view(w_shape)


class _FastCausalConv4SiluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_btc, weight_c4):
        x_c = x_btc.contiguous()
        w_c = weight_c4.contiguous()
        y, z = _ext().causal_conv1d_silu_fwd(x_c, w_c)
        ctx.save_for_backward(x_c, w_c, z)
        return y

    @staticmethod
    def backward(ctx, dy):
        x_c, w_c, z = ctx.saved_tensors
        dx, dw = _ext().causal_conv1d_silu_bwd(dy.contiguous(), x_c, w_c, z)
        return dx, dw


def patch_qwen4_module(M):
    """Patch transformers.models.qwen4_moe.modeling_qwen4_moe with exact ESIMD ops (BF16 XPU)."""
    orig_rmsnorm = M.Qwen4MoeTextRMSNorm.forward
    orig_gated = M.Qwen4MoeTextRMSNormGated.forward
    orig_hc = M.Qwen4MoeTextGatedResidual.forward
    orig_layer = M.Qwen4MoeTextDecoderLayer.forward
    orig_gdn = M.Qwen4MoeTextGatedDeltaNet.forward

    def fast_rmsnorm(self, x):
        D = self.group_size if self.group_size is not None else x.shape[-1]
        if x.is_xpu and x.dtype == torch.bfloat16 and D % 32 == 0:
            return _FastRMSNormFn.apply(x, self.weight, self.eps, self.group_size)
        return orig_rmsnorm(self, x)

    def fast_rmsnorm_gated(self, h, gate):
        if (h.is_xpu and h.dtype == torch.bfloat16 and h.shape[-1] == 128
                and self.activation in ("silu", "sigmoid")):
            return _FastRMSNormGatedFn.apply(
                h, gate, self.weight, self.variance_epsilon, self.activation == "silu")
        return orig_gated(self, h, gate)

    def fast_hc_forward(self, hyper_input):
        if not (hyper_input.is_xpu and hyper_input.dtype == torch.bfloat16
                and self.hidden_size % 32 == 0):
            return orig_hc(self, hyper_input)
        hyper_input_normed = self.hc_norm(hyper_input)
        mix_d = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        mix_u = self.input_mix_weight_up(mix_d)
        mixed_input = _FastHcMixFn.apply(mix_u, hyper_input_normed, self.hc_count, self.hidden_size)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights

    def fast_decoder_layer_forward(self, hidden_states, position_embeddings, attention_mask=None,
                                   conv_mask=None, cache=None, ple_input_ids=None, **kwargs):
        if not (hidden_states.is_xpu and hidden_states.dtype == torch.bfloat16 and cache is None):
            return orig_layer(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                              conv_mask=conv_mask, cache=cache, ple_input_ids=ple_input_ids, **kwargs)
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
            )
        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            hidden_states, _ = self.self_attn(
                hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
            )
        hidden_states = _FastHcInjectFn.apply(hyper_input, hidden_states, injection_weights)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = _FastHcInjectFn.apply(hyper_input, hidden_states, injection_weights)
        return hidden_states

    def fast_gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not (cache is None and attention_mask is None and hidden_states.is_xpu
                and hidden_states.dtype == torch.bfloat16 and self.conv_kernel_size == 4
                and self.activation == "silu" and self.conv_dim % 32 == 0):
            return orig_gdn(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        B, T, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        # Direct [B, T, C] causal conv1d + SiLU (zero transposes!)
        mixed_qkv = _FastCausalConv4SiluFn.apply(mixed_qkv, self.conv1d.weight.squeeze(1))
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(B, T, -1, self.head_k_dim)
        key = key.reshape(B, T, -1, self.head_k_dim)
        value = value.reshape(B, T, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core_attn_out, _ = M.torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(B, T, -1)
        return self.out_proj(core_attn_out)

    M.Qwen4MoeTextRMSNorm.forward = fast_rmsnorm
    M.Qwen4MoeTextRMSNormGated.forward = fast_rmsnorm_gated
    M.Qwen4MoeTextGatedResidual.forward = fast_hc_forward
    M.Qwen4MoeTextDecoderLayer.forward = fast_decoder_layer_forward
    M.Qwen4MoeTextGatedDeltaNet.forward = fast_gdn_forward


def patch_qwen4_other(model=None):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    patch_qwen4_module(M)
