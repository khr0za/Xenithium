// Changed by khr0za.
// Xenithium · host references of the vision encoder's own kernels (semantics in xenithium/kernels/encoder/vit.hpp);
// bf16 as raw bits. Host-only (xenithium_pack, -fp-model=precise).
#pragma once

#include <cstdint>

namespace xenithium::kernels {

void vit_pos_add_ref(int n, int hidden, const uint16_t *table, const int32_t *idx, const uint16_t *w, uint16_t *x);
void vit_rope_ref(int n, int heads, int hd, const float *cs, const float *sn, uint16_t *qkv);
// vit_rope from fp32 rows [n][3][heads][hd]: all three parts as out, less centre [heads][hd] on the keys (null: none).
void vit_rope_ref(int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, const float *centre, uint16_t *out);
void vit_layer_norm_ref(int m, int n, const uint16_t *x, const float *gamma, const float *beta, float eps, uint16_t *y);

// One query row's attention in double on the bf16 q, k, v of qkv [seq][3][heads][hd], no intermediate rounding:
// o [heads][hd] = softmax((q . k^T) x hd^-0.5) . v. The truth the tower's attention kernels are bounded against.
void vit_attention_ref(int seq, int heads, int hd, const uint16_t *qkv, int row, double *o);

}  // namespace xenithium::kernels
