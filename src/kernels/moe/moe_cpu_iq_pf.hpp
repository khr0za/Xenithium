// Xenithium · private: the IQ kernels' variants for the CPU pool's fast schedule (moe_cpu.cpp).
// Same sums as moe_cpu_iq_gate_up / moe_cpu_iq_down. Native AVX2 gate
// jobs can have width 12. Pass card >= 0 only for the pool's zero-padded
// DeepSeek TP4/8 scratch. All other calls use the entire down row.
#pragma once

#include "xenithium/kernels/moe/moe_cpu.hpp"

namespace xenithium::kernels {

void moe_cpu_iq_gate_up_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask,
                           int t0, int t1, uint16_t *h, int width = 16);
void moe_cpu_iq_down_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y,
                        int ldy, int card = -1);
// Prefetch into L2 about `bytes` of each stream from tile t0 on: gate and up rows (down false) or down rows.
void moe_cpu_iq_lead_in(const IqBlobLayout &l, const IqExpertView &v, bool down, int t0, int bytes);

}  // namespace xenithium::kernels
