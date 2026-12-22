// Xenithium · DeepSeek-V4.1 CSA prefill attention, four rows per thread (csa_pf_attn.hpp).
//
// The 128-GRF kernel (model_group.cpp, csa_attn_online_impl<1>) gives each row its own 16 threads, so four threads read
// every 32-dim slice of a KV tile from SLM, once for Q K^T and once for P V: about 1.1 MiB of SLM traffic per 64 keys.
// Here a work-group is 16 threads. Thread i owns dims [32 i, 32 i + 32) of all four rows x 8 heads and keeps its part of
// Q (32 GRFs), O (64) and the 64-key KV tile (64) in registers. KV goes from the cache to registers and never to SLM.
// SLM holds only the partial scores and P: about 0.4 MiB per 64 keys, with 8 barriers and not 23.
//
// The arithmetic is that of the 128-GRF kernel, in the same order: per 16 keys and 32 dims two chained DPAS, the 16
// slices summed in slice order, one online-softmax step per 64 keys, P split in two bf16 parts, P V by ascending keys.
//
// 256-GRF library: at 128 GRF the register-held state alone does not fit. At most 32 threads per work-group there.
#include "xenithium/kernels/attention/csa_pf_attn.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat;               // 512
constexpr int kG = kCsaHeadGroup;         // 8 heads
constexpr int kR = kCsaPfGroupRows;       // 4 rows
constexpr int kRH = kR * kG;              // 32 (row, head) pairs per work-group
constexpr int kWg = 16;                   // threads per work-group
constexpr int kDims = kL / kWg;           // 32 dims per thread, two DPAS halves of 16
constexpr int kMine = kRH / kWg;          // 2 heads of one row per thread in the softmax
constexpr int kT = kCsaTile;              // 64 keys per tile
constexpr int kSub = 16;                  // keys per DPAS
constexpr int kSubs = kT / kSub;          // 4
constexpr int kRot0 = kL - kCsaRot;       // first roped dim
constexpr float kScale = 0.044194173824159216f;  // 1 / sqrt(512)
static_assert(kWg <= 32, "a 256-GRF work-group has at most 32 threads");
static_assert(kL == 512 && kG == 8 && kT == 64 && kCsaPage == 64 && kCsaRing >= kT && kCsaRing64 >= kT);

// SLM bytes
constexpr uint32_t kSpOff = 0;                                     // [16 slices][32 pairs][16 keys] fp32 partial scores
constexpr uint32_t kPOff = kSpOff + kWg * kRH * kSub * 4;          // [4 subs][4 rows][hi | lo][8 heads][16 keys] bf16
constexpr uint32_t kAlphaOff = kPOff + kSubs * kRH * 2 * kSub * 2; // [32] fp32: the tile's rescale of o
constexpr uint32_t kInvOff = kAlphaOff + kRH * 4;                  // [32] fp32: 1 / L
constexpr uint32_t kSlm = kInvOff + kRH * 4;
static_assert(kSlm <= 65536);

}  // namespace

class CsaPfAttnGroupsK;

sycl::event csa_pf_attn_groups(sycl::queue &q, const CsaShape &s, const CsaWeights &w, const CsaKv &kv, const CsaPfGroups &g) {
  if (g.rows <= 0) return {};
  if (g.rows % kR != 0 || g.hq % kG != 0 || g.ratio <= 0 || g.ring_rows < kT || kv.fmt != CsaKvFmt::bf16)
    throw std::invalid_argument("csa_pf_attn_groups: bad shape");
  const int groups = g.rows / kR, hgn = g.hq / kG;
  const int hq = g.hq, ratio = g.ratio, top_k = s.top_k, rr = g.ring_rows, u_max = g.u_max_keys, u0 = g.first_union;
  const int pos_out = g.pos_out, pos_batch = g.pos_batch;
  const uint64_t lat = reinterpret_cast<uint64_t>(kv.lat);
  const uint64_t ring = reinterpret_cast<uint64_t>(g.win_ring + static_cast<size_t>(g.slot) * rr * kL);
  const uint64_t batch = reinterpret_cast<uint64_t>(g.win_batch);
  const int32_t *pages = kv.pages + static_cast<size_t>(g.slot) * kv.slot_pages;
  const int32_t *sel_n = g.sel_n, *u_ids = g.u_ids, *u_counts = g.u_counts;
  const uint8_t *u_masks = g.u_masks;
  const float *sinks = w.sinks + static_cast<size_t>(g.card) * hq, *rope = w.rope, *yq = g.yq;
  bf16 *ol = g.ol;
  return q.parallel_for<CsaPfAttnGroupsK>(
      sycl::nd_range<3>({static_cast<size_t>(groups), static_cast<size_t>(hgn), static_cast<size_t>(kWg)},
                        {1, 1, static_cast<size_t>(kWg)}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int qg = static_cast<int>(it.get_group(0));
        const int hg = static_cast<int>(it.get_group(1));
        const int i = static_cast<int>(it.get_local_id(2));
        const int r0 = qg * kR;
        const int p0 = pos_out + r0;
        const bool rot = i * kDims >= kRot0;
        const int my_row = i >> 2, my_head = (i & 3) * kMine;  // the softmax pairs of this thread

        // Q: [row][head][16 dims] bf16 of both halves, roped.
        esimd::simd<bf16, kG * 16> qa0[kR], qa1[kR];
        esimd::simd<float, kG * 16> o0[kR], o1[kR];
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          esimd::simd<float, 8> rc0(1.f), rs0(0.f), rc1(1.f), rs1(0.f);
          if (rot) {
            const float *cs = rope + static_cast<size_t>(p0 + r) * kCsaRot + (i * kDims - kRot0) / 2;
            rc0 = esimd::block_load<float, 8>(cs);
            rs0 = esimd::block_load<float, 8>(cs + kCsaRot / 2);
            rc1 = esimd::block_load<float, 8>(cs + 8);
            rs1 = esimd::block_load<float, 8>(cs + kCsaRot / 2 + 8);
          }
          qa0[r] = esimd::simd<bf16, kG * 16>(bf16(0.f));
          qa1[r] = esimd::simd<bf16, kG * 16>(bf16(0.f));
#pragma unroll
          for (int h = 0; h < kG; ++h) {
            const float *src = yq + (static_cast<size_t>(r0 + r) * hq + hg * kG + h) * kL + i * kDims;
            esimd::simd<float, 16> v0 = esimd::block_load<float, 16>(src);
            esimd::simd<float, 16> v1 = esimd::block_load<float, 16>(src + 16);
            if (rot) {
              const esimd::simd<float, 8> a0 = v0.template select<8, 2>(0), a1 = v0.template select<8, 2>(1);
              v0.template select<8, 2>(0) = a0 * rc0 - a1 * rs0;
              v0.template select<8, 2>(1) = a0 * rs0 + a1 * rc0;
              const esimd::simd<float, 8> b0 = v1.template select<8, 2>(0), b1 = v1.template select<8, 2>(1);
              v1.template select<8, 2>(0) = b0 * rc1 - b1 * rs1;
              v1.template select<8, 2>(1) = b0 * rs1 + b1 * rc1;
            }
            qa0[r].template select<16, 1>(h * 16) = v0;
            qa1[r].template select<16, 1>(h * 16) = v1;
          }
          o0[r] = esimd::simd<float, kG * 16>(0.f);
          o1[r] = esimd::simd<float, kG * 16>(0.f);
        }
        float M_acc[kMine], L_acc[kMine];
#pragma unroll
        for (int j = 0; j < kMine; ++j) {
          M_acc[j] = sinks[hg * kG + my_head + j];
          L_acc[j] = 1.f;
        }

        // Keys: the union of the rows' windows, then the compressed keys (a dense prefix, or the merged list).
        const int w_lo = p0 + 1 - kCsaWin > 0 ? p0 + 1 - kCsaWin : 0;
        const int nw = p0 + kR - w_lo;
        const bool prefix = (p0 + kR) / ratio <= top_k;
        esimd::simd<int32_t, kR> nv(0);
        int nc = 0;
        if (prefix) {
          nv = esimd::block_load<int32_t, kR>(sel_n + r0);
          nc = esimd::hmax<int32_t>(nv);
        } else {
          nc = u_counts[u0 + qg];
        }

        bool win = true;
        int pos = 0;
#pragma unroll 1
        for (;;) {
          const int left = (win ? nw : nc) - pos;
          if (left <= 0) {
            if (!win) break;
            win = false;
            pos = 0;
            continue;
          }
          const int nt = left < kT ? left : kT;

          // Addresses and row masks of the tile's keys. Keys past nt repeat a live key with mask 0.
          esimd::simd<uint64_t, kT> at;
          esimd::simd<uint32_t, kT> mask(0u);
          {
            const esimd::simd<int32_t, kT> lane(0, 1);
            const esimd::simd_mask<kT> live = lane < nt;
            esimd::simd<int32_t, kT> key = lane;
            key.merge(esimd::simd<int32_t, kT>(nt - 1), lane >= nt);
            if (win) {
              const esimd::simd<int32_t, kT> pk = key + (w_lo + pos);
              esimd::simd<int32_t, kT> row = key + (w_lo + pos) % rr;
              row.merge(row - rr, row >= rr);
              const esimd::simd_mask<kT> fresh = pk >= pos_batch;
              row.merge(pk - pos_batch, fresh);
              at = esimd::simd<uint64_t, kT>(ring);
              at.merge(esimd::simd<uint64_t, kT>(batch), fresh);
              at += esimd::simd<uint64_t, kT>(row) * static_cast<uint64_t>(kL * sizeof(bf16));
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                const esimd::simd_mask<kT> in = live & (pk <= p0 + r) & (pk > p0 + r - kCsaWin);
                mask.merge(mask | (1u << static_cast<uint32_t>(r)), in);
              }
            } else {
              esimd::simd<int32_t, kT> id = key + pos;
              if (prefix) {
#pragma unroll
                for (int r = 0; r < kR; ++r) {
                  const esimd::simd_mask<kT> in = live & (id < static_cast<int32_t>(nv[r]));
                  mask.merge(mask | (1u << static_cast<uint32_t>(r)), in);
                }
              } else {
                const size_t u = static_cast<size_t>(u0 + qg) * static_cast<size_t>(u_max) + static_cast<size_t>(pos);
                id = esimd::block_load<int32_t, kT>(u_ids + u);
                mask = esimd::simd<uint32_t, kT>(esimd::block_load<uint8_t, kT>(u_masks + u));
              }
              esimd::simd<uint32_t, kT> page_at = esimd::simd<uint32_t, kT>(id >> 6) * 4u;
              esimd::simd<int32_t, kT> page;
              page.template select<32, 1>(0) = esimd::gather<int32_t, 32>(pages, esimd::simd<uint32_t, 32>(page_at.template select<32, 1>(0)));
              page.template select<32, 1>(32) = esimd::gather<int32_t, 32>(pages, esimd::simd<uint32_t, 32>(page_at.template select<32, 1>(32)));
              const esimd::simd<int32_t, kT> row = page * kCsaPage + (id & (kCsaPage - 1));
              at = esimd::simd<uint64_t, kT>(row) * static_cast<uint64_t>(kL * sizeof(bf16)) + lat;
            }
            at += static_cast<uint64_t>(i) * static_cast<uint64_t>(kDims * sizeof(bf16));
          }
          pos += kT;

          // K = V: [key][32 dims] of the tile, held until P V.
          esimd::simd<bf16, kSub * kDims> kvr[kSubs];
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            kvr[sub] = esimd::simd<bf16, kSub * kDims>(bf16(0.f));
            if (sub * kSub < nt) {
#pragma unroll
              for (int t = 0; t < kSub; ++t) {
                const uint64_t a = static_cast<uint64_t>(at[sub * kSub + t]);
                kvr[sub].template select<kDims, 1>(t * kDims) = esimd::block_load<bf16, kDims>(reinterpret_cast<const bf16 *>(a));
              }
            }
          }

          {
            esimd::simd<float, kMine * kT> sv(-INFINITY);
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
              if (sub * kSub >= nt) break;
              if (sub > 0) esimd::barrier();  // every thread has read the partial scores of the sub before
              {
                // [key][dword] -> [dword][key]: four perfect shuffles of 256 dwords swap the index nibbles.
                esimd::simd<uint32_t, 256> b = kvr[sub].template bit_cast_view<uint32_t>().read();
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                  esimd::simd<uint32_t, 256> z;
                  z.template select<128, 2>(0) = b.template select<128, 1>(0);
                  z.template select<128, 2>(1) = b.template select<128, 1>(128);
                  b = z;
                }
                esimd::simd<uint32_t, 128> bl = b.template select<128, 1>(0), bh = b.template select<128, 1>(128);
#pragma unroll
                for (int r = 0; r < kR; ++r) {
                  esimd::simd<float, kG * kSub> c(0.f);
                  c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bl.template bit_cast_view<bf16>().read(), qa0[r]);
                  c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bh.template bit_cast_view<bf16>().read(), qa1[r]);
                  const uint32_t sp = kSpOff + static_cast<uint32_t>((i * kRH + r * kG) * kSub * 4);
                  esimd::slm_block_store<float, 64>(sp, esimd::simd<float, 64>(c.template select<64, 1>(0)));
                  esimd::slm_block_store<float, 64>(sp + 256u, esimd::simd<float, 64>(c.template select<64, 1>(64)));
                }
              }
              esimd::barrier();
              esimd::simd<float, kMine * kSub> acc(0.f);
#pragma unroll
              for (int d = 0; d < kWg; ++d)
                acc += esimd::slm_block_load<float, kMine * kSub>(kSpOff + static_cast<uint32_t>((d * kRH + i * kMine) * kSub * 4));
#pragma unroll
              for (int j = 0; j < kMine; ++j)
                sv.template select<kSub, 1>(j * kT + sub * kSub) = acc.template select<kSub, 1>(j * kSub) * kScale;
            }

            // One online-softmax step of this thread's two heads -> P (hi + lo) and the rescale of o.
            const esimd::simd_mask<kT> invalid = (mask & (1u << static_cast<uint32_t>(my_row))) == 0u;
#pragma unroll
            for (int j = 0; j < kMine; ++j) {
              esimd::simd<float, kT> p = sv.template select<kT, 1>(j * kT);
              p.merge(esimd::simd<float, kT>(-INFINITY), invalid);
              const float Mh = esimd::hmax<float>(p);
              const float M_new = M_acc[j] > Mh ? M_acc[j] : Mh;
              const float alpha = esimd::exp(esimd::simd<float, 1>(M_acc[j] - M_new))[0];
              p = esimd::exp(p - M_new);
              p.merge(esimd::simd<float, kT>(0.f), invalid);
              L_acc[j] = L_acc[j] * alpha + esimd::reduce<float>(p, std::plus<>());
              M_acc[j] = M_new;
#pragma unroll
              for (int sub = 0; sub < kSubs; ++sub) {
                const esimd::simd<float, kSub> p16 = p.template select<kSub, 1>(sub * kSub);
                const esimd::simd<bf16, kSub> hi = p16;
                const esimd::simd<bf16, kSub> lo = p16 - esimd::simd<float, kSub>(hi);
                const uint32_t po = kPOff + static_cast<uint32_t>((sub * kR + my_row) * 512 + (my_head + j) * 32);
                esimd::slm_block_store<bf16, kSub>(po, hi);
                esimd::slm_block_store<bf16, kSub>(po + 256u, lo);
              }
              esimd::slm_scalar_store<float>(kAlphaOff + static_cast<uint32_t>((i * kMine + j) * 4), alpha);
            }
          }
          // The next writes of P and alpha come after the next tile's first barrier, so P V needs none.
          esimd::barrier();

          {
            esimd::simd<float, kRH> al = esimd::slm_block_load<float, kRH>(kAlphaOff);
#pragma unroll
            for (int r = 0; r < kR; ++r) {
#pragma unroll
              for (int h = 0; h < kG; ++h) {
                const float a = static_cast<float>(al[r * kG + h]);
                o0[r].template select<16, 1>(h * 16) *= a;
                o1[r].template select<16, 1>(h * 16) *= a;
              }
            }
          }
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * kSub >= nt) break;
            esimd::simd<uint32_t, 16> m16 = mask.template select<16, 1>(sub * kSub);
            esimd::simd<uint32_t, 8> m8 = m16.template select<8, 1>(0) | m16.template select<8, 1>(8);
            esimd::simd<uint32_t, 4> m4 = m8.template select<4, 1>(0) | m8.template select<4, 1>(4);
            const uint32_t any = static_cast<uint32_t>(m4[0]) | static_cast<uint32_t>(m4[1]) | static_cast<uint32_t>(m4[2]) |
                                 static_cast<uint32_t>(m4[3]);
            // [key pair][dim][2 keys] of both halves
            esimd::simd<bf16, 256> b0, b1;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              b0.template select<16, 2>(p * 32) = kvr[sub].template select<16, 1>(2 * p * kDims);
              b0.template select<16, 2>(p * 32 + 1) = kvr[sub].template select<16, 1>((2 * p + 1) * kDims);
              b1.template select<16, 2>(p * 32) = kvr[sub].template select<16, 1>(2 * p * kDims + 16);
              b1.template select<16, 2>(p * 32 + 1) = kvr[sub].template select<16, 1>((2 * p + 1) * kDims + 16);
            }
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              if ((any & (1u << static_cast<uint32_t>(r))) == 0u) continue;
              const uint32_t po = kPOff + static_cast<uint32_t>((sub * kR + r) * 512);
              esimd::simd<uint32_t, 64> hd = esimd::slm_block_load<uint32_t, 64>(po);
              esimd::simd<uint32_t, 64> ld = esimd::slm_block_load<uint32_t, 64>(po + 256u);
              const esimd::simd<bf16, kG * kSub> ph = hd.template bit_cast_view<bf16>().read();
              const esimd::simd<bf16, kG * kSub> pl = ld.template bit_cast_view<bf16>().read();
              o0[r] = xmx::dpas<8, 8, float, float, bf16, bf16>(o0[r], b0, ph);
              o0[r] = xmx::dpas<8, 8, float, float, bf16, bf16>(o0[r], b0, pl);
              o1[r] = xmx::dpas<8, 8, float, float, bf16, bf16>(o1[r], b1, ph);
              o1[r] = xmx::dpas<8, 8, float, float, bf16, bf16>(o1[r], b1, pl);
            }
          }
        }

        // o / L, the inverse rope, bf16.
#pragma unroll
        for (int j = 0; j < kMine; ++j)
          esimd::slm_scalar_store<float>(kInvOff + static_cast<uint32_t>((i * kMine + j) * 4),
                                         esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::simd<float, 1>(L_acc[j]))[0]);
        esimd::barrier();
        esimd::simd<float, kRH> inv = esimd::slm_block_load<float, kRH>(kInvOff);
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          esimd::simd<float, 8> rc0(1.f), rs0(0.f), rc1(1.f), rs1(0.f);
          if (rot) {
            const float *cs = rope + static_cast<size_t>(p0 + r) * kCsaRot + (i * kDims - kRot0) / 2;
            rc0 = esimd::block_load<float, 8>(cs);
            rs0 = esimd::block_load<float, 8>(cs + kCsaRot / 2);
            rc1 = esimd::block_load<float, 8>(cs + 8);
            rs1 = esimd::block_load<float, 8>(cs + kCsaRot / 2 + 8);
          }
#pragma unroll
          for (int h = 0; h < kG; ++h) {
            const float a = static_cast<float>(inv[r * kG + h]);
            esimd::simd<float, 16> v0 = o0[r].template select<16, 1>(h * 16) * a;
            esimd::simd<float, 16> v1 = o1[r].template select<16, 1>(h * 16) * a;
            if (rot) {
              const esimd::simd<float, 8> a0 = v0.template select<8, 2>(0), a1 = v0.template select<8, 2>(1);
              v0.template select<8, 2>(0) = a0 * rc0 + a1 * rs0;
              v0.template select<8, 2>(1) = a1 * rc0 - a0 * rs0;
              const esimd::simd<float, 8> b0 = v1.template select<8, 2>(0), b1 = v1.template select<8, 2>(1);
              v1.template select<8, 2>(0) = b0 * rc1 + b1 * rs1;
              v1.template select<8, 2>(1) = b1 * rc1 - b0 * rs1;
            }
            esimd::simd<bf16, 32> out;
            out.template select<16, 1>(0) = v0;
            out.template select<16, 1>(16) = v1;
            esimd::block_store<bf16, 32>(ol + (static_cast<size_t>(r0 + r) * hq + hg * kG + h) * kL + i * kDims, out);
          }
        }
      });
}

}  // namespace xenithium::kernels
