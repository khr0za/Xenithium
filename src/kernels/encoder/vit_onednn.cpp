// Changed by khr0za.
// Xenithium · the vision encoder's oneDNN ops (xenithium/kernels/encoder/vit.hpp): linear layers with bias +
// activation / residual post-ops and the fused bidirectional attention (oneDNN Graph SDPA). Primitives
// and compiled partitions are cached per queue and shape (an image's patch count is its own shape: a new one builds
// once; a linear's build generates no kernel once vit_linear_prepare ran for its rows).
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <format>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "xenithium/kernels/encoder/vit.hpp"

namespace xenithium::kernels {

namespace {

using dt = dnnl::memory::data_type;
using tag = dnnl::memory::format_tag;
using md = dnnl::memory::desc;
namespace g = dnnl::graph;
using lt = g::logical_tensor;
using ldt = lt::data_type;
using lay = lt::layout_type;
using prop = lt::property_type;

void *dev_malloc(size_t size, size_t align, const void *dev, const void *ctx) {
  return sycl::aligned_alloc_device(align < 64 ? 64 : align, size, *static_cast<const sycl::device *>(dev), *static_cast<const sycl::context *>(ctx));
}
void dev_free(void *buf, const void *, const void *ctx, void *ev) {
  if (ev) static_cast<sycl::event *>(ev)->wait();
  sycl::free(buf, *static_cast<const sycl::context *>(ctx));
}

struct Attn {
  int rows = 0, seq = 0, heads = 0, hd = 0, q_row_words = 0, kv_row_words = 0;
  g::compiled_partition cp;
  lt q, k, v, scale, out;
};

// A linear's primitive for one row count. Where the inner dimension is wide (8,960 in Muse's MLP) oneDNN keeps an fp32
// buffer of the output's size inside the primitive, so primitives of every row count seen would fill the card.
struct Linear {
  std::tuple<int, int, int, int, int, int, int> key;
  dnnl::matmul prim;
};
constexpr size_t kLinearsKept = 16;  // two row counts of a tower's eight shapes
constexpr size_t kAttnKept = 32;     // a windowed tower has up to six shapes for one image size

struct Dev {
  sycl::queue q;
  dnnl::engine eng;    // primitives
  dnnl::engine geng;   // graph (with the allocator)
  dnnl::stream st, gst;
  std::list<Linear> mm;  // most recent first, kLinearsKept at most
  std::list<Attn> attn;  // most recent first
};
std::mutex g_mu;
std::vector<std::unique_ptr<Dev>> g_devs;
VitBuildTotals g_built;  // under g_mu

// Runs build() and charges its host time to g_built (the caller holds g_mu).
template <class Build>
auto timed_build(Build &&build) {
  const auto t0 = std::chrono::steady_clock::now();
  auto built = build();
  g_built.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ++g_built.builds;
  return built;
}

Dev &dev_of(sycl::queue &q) {
  for (auto &d : g_devs)
    if (d->q == q) return *d;
  auto d = std::make_unique<Dev>();
  d->q = q;
  d->eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
  d->st = dnnl::sycl_interop::make_stream(d->eng, q);
  static g::allocator alloc = g::sycl_interop::make_allocator(dev_malloc, dev_free);
  d->geng = g::sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
  d->gst = dnnl::sycl_interop::make_stream(d->geng, q);
  g_devs.push_back(std::move(d));
  return *g_devs.back();
}

dnnl::memory mem(Dev &d, const md &m, const void *p) {
  return dnnl::sycl_interop::make_memory(m, d.eng, dnnl::sycl_interop::memory_kind::usm, const_cast<void *>(p));
}

Attn build_attn(Dev &d, int rows, int seq, int heads, int hd, int q_row_words, int kv_row_words) {
  Attn a;
  a.rows = rows, a.seq = seq, a.heads = heads, a.hd = hd, a.q_row_words = q_row_words, a.kv_row_words = kv_row_words;
  const lt::dims qsz = {1, heads, rows, hd}, qst = {int64_t(rows) * q_row_words, hd, q_row_words, 1};
  const lt::dims kvsz = {1, heads, seq, hd}, kvst = {int64_t(seq) * kv_row_words, hd, kv_row_words, 1};
  const lt::dims osz = {1, heads, rows, hd}, ost = {int64_t(rows) * heads * hd, hd, int64_t(heads) * hd, 1};
  const lt::dims ssz = {1, heads, rows, seq};
  size_t id = 0;
  g::graph gr(dnnl::engine::kind::gpu);
  a.q = lt(id++, ldt::bf16, qsz, qst);
  a.k = lt(id++, ldt::bf16, kvsz, kvst);
  lt sc(id++, ldt::f32, ssz, lay::strided);
  g::op mm1(id++, g::op::kind::MatMul, "qk");
  mm1.set_attr<bool>(g::op::attr::transpose_b, true);
  mm1.add_inputs({a.q, a.k});
  mm1.add_outputs({sc});
  a.scale = lt(id++, ldt::f32, lt::dims{1}, lay::strided);  // the caller's device fp32 (vit.hpp)
  lt scaled(id++, ldt::f32, ssz, lay::strided);
  g::op mul(id++, g::op::kind::Multiply, "scale");
  mul.add_inputs({sc, a.scale});
  mul.add_outputs({scaled});
  lt probs(id++, ldt::bf16, ssz, lay::strided);
  g::op sm(id++, g::op::kind::SoftMax, "softmax");
  sm.set_attr<int64_t>(g::op::attr::axis, -1);
  sm.add_inputs({scaled});
  sm.add_outputs({probs});
  a.v = lt(id++, ldt::bf16, kvsz, kvst);
  a.out = lt(id++, ldt::bf16, osz, ost);
  g::op mm2(id++, g::op::kind::MatMul, "pv");
  mm2.add_inputs({probs, a.v});
  mm2.add_outputs({a.out});
  for (auto *o : {&mm1, &mul, &sm, &mm2}) gr.add_op(*o);
  gr.finalize();
  auto ps = gr.get_partitions();
  if (ps.size() != 1 || !ps[0].is_supported())
    throw std::runtime_error("vit_attention: oneDNN did not take the SDPA pattern as one partition (" + std::to_string(ps.size()) + ")");
  a.cp = ps[0].compile({a.q, a.k, a.scale, a.v}, {a.out}, d.geng);
  return a;
}

// Rows of a [m][cols] matrix whose row r starts at r x stride elements.
md rows_md(int64_t m, int cols, int stride, dt type = dt::bf16) { return md({m, cols}, type, dnnl::memory::dims{stride, 1}); }
md out_md(int64_t m, const VitLinearShape &s) { return rows_md(m, s.n, s.ldo, s.fp32_out ? dt::f32 : dt::bf16); }
md weights_md(const VitLinearShape &s) { return md({s.k, s.n}, dt::bf16, tag::ba); }
md bias_md(const VitLinearShape &s) { return md({1, s.n}, dt::bf16, tag::ab); }

// vit_linear's primitive for m rows of s; vit_linear_prepare builds the same ones, so it generates the kernels the
// calls pick.
dnnl::matmul linear_primitive(const dnnl::engine &eng, int64_t m, const VitLinearShape &s) {
  const md amd = rows_md(m, s.k, s.lda), omd = out_md(m, s);
  dnnl::primitive_attr attr;
  attr.set_deterministic(true);  // small-m calls (the merger's 1 / 4 rows) otherwise take split-k with atomic sums
  dnnl::post_ops po;
  if (s.act == VitAct::gelu_tanh) po.append_eltwise(dnnl::algorithm::eltwise_gelu_tanh, 0.f, 0.f);
  if (s.act == VitAct::gelu_erf) po.append_eltwise(dnnl::algorithm::eltwise_gelu_erf, 0.f, 0.f);
  if (s.residual) po.append_binary(dnnl::algorithm::binary_add, omd);
  attr.set_post_ops(po);
  const dnnl::matmul::primitive_desc pd = s.bias ? dnnl::matmul::primitive_desc(eng, amd, weights_md(s), bias_md(s), omd, attr)
                                                 : dnnl::matmul::primitive_desc(eng, amd, weights_md(s), omd, attr);
  return dnnl::matmul(pd);
}

// The row counts vit_linear_prepare builds up to max_rows. oneDNN (3.13 on a B70, every row count 1 .. 49,152 of the
// qwen38 tower's seven shapes built after this ladder: none generated a kernel) picks its GEMM kernel by ranges of row
// counts, narrow up to 64 rows and at least kLadderStepRows wide above.
constexpr int kLadderDenseRows = 64;
constexpr int kLadderStepRows = 32;
std::vector<int> prepare_ladder(int max_rows) {
  std::vector<int> rows;
  for (int m = 1; m <= std::min(kLadderDenseRows, max_rows); ++m) rows.push_back(m);
  for (int m = kLadderDenseRows + kLadderStepRows; m < max_rows; m += kLadderStepRows) rows.push_back(m);
  if (max_rows > kLadderDenseRows) rows.push_back(max_rows);
  return rows;
}

// res and out: bf16 or, with s.fp32_out, fp32.
sycl::event linear(sycl::queue &q, int m, const VitLinearShape &s, const vit_bf16 *a, const vit_bf16 *w, const vit_bf16 *bias, const void *res, void *out) {
  if ((bias != nullptr) != s.bias || (res != nullptr) != s.residual)
    throw std::invalid_argument(std::format("vit_linear {} x {}: bias {}, residual {} passed, the shape says bias {}, residual {}", s.n, s.k, bias != nullptr,
                                            res != nullptr, s.bias, s.residual));
  std::lock_guard<std::mutex> lk(g_mu);
  Dev &d = dev_of(q);
  const auto key = std::make_tuple(m, s.n, s.k, s.lda, s.ldo, static_cast<int>(s.act) | (s.bias ? 8 : 0), (s.residual ? 1 : 0) | (s.fp32_out ? 2 : 0));
  const auto it = std::find_if(d.mm.begin(), d.mm.end(), [&](const Linear &l) { return l.key == key; });
  if (it != d.mm.end()) {
    d.mm.splice(d.mm.begin(), d.mm, it);
  } else {
    if (d.mm.size() >= kLinearsKept) {
      q.wait();  // a call still running may use the buffer inside the primitive dropped here
      d.mm.pop_back();
    }
    d.mm.push_front({key, timed_build([&] { return linear_primitive(d.eng, m, s); })});
  }
  const md omd = out_md(m, s);
  std::unordered_map<int, dnnl::memory> args = {
      {DNNL_ARG_SRC, mem(d, rows_md(m, s.k, s.lda), a)}, {DNNL_ARG_WEIGHTS, mem(d, weights_md(s), w)}, {DNNL_ARG_DST, mem(d, omd, out)}};
  if (bias) args[DNNL_ARG_BIAS] = mem(d, bias_md(s), bias);
  if (res) args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(s.act == VitAct::none ? 0 : 1) | DNNL_ARG_SRC_1] = mem(d, omd, res);
  return dnnl::sycl_interop::execute(d.mm.front().prim, d.st, args);
}

void check_out(const VitLinearShape &s, bool fp32) {
  if (s.fp32_out != fp32)
    throw std::invalid_argument(std::format("vit_linear {} x {}: the shape's output is {}, the call's is {}", s.n, s.k, s.fp32_out ? "fp32" : "bf16", fp32 ? "fp32" : "bf16"));
}

}  // namespace

sycl::event vit_linear(sycl::queue &q, int m, const VitLinearShape &s, const vit_bf16 *a, const vit_bf16 *w, const vit_bf16 *bias, const vit_bf16 *res,
                       vit_bf16 *out) {
  check_out(s, false);
  return linear(q, m, s, a, w, bias, res, out);
}
sycl::event vit_linear(sycl::queue &q, int m, const VitLinearShape &s, const vit_bf16 *a, const vit_bf16 *w, const vit_bf16 *bias, const float *res, float *out) {
  check_out(s, true);
  return linear(q, m, s, a, w, bias, res, out);
}

double vit_linear_prepare(sycl::queue &q, std::span<const VitLinearShape> shapes, int max_rows) {
  const auto t0 = std::chrono::steady_clock::now();
  dnnl::engine eng;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    eng = dev_of(q).eng;  // the engine vit_linear builds on: oneDNN keeps the generated kernels per engine's card
  }
  // outside the lock: another card's queue prepares at the same time, and the calls on this one are not held
  for (const VitLinearShape &s : shapes)
    for (const int m : prepare_ladder(max_rows)) linear_primitive(eng, m, s);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

sycl::event vit_attention(sycl::queue &q, int rows, int seq, int heads, int hd, VitRows<const vit_bf16> qr, VitRows<const vit_bf16> kvr, const float *scale, vit_bf16 *o) {
  std::lock_guard<std::mutex> lk(g_mu);
  Dev &d = dev_of(q);
  Attn *a = nullptr;
  for (auto it = d.attn.begin(); it != d.attn.end(); ++it)
    if (it->rows == rows && it->seq == seq && it->heads == heads && it->hd == hd && it->q_row_words == qr.row_words && it->kv_row_words == kvr.row_words) {
      if (it != d.attn.begin()) d.attn.splice(d.attn.begin(), d.attn, it);
      a = &d.attn.front();
      break;
    }
  if (!a) {
    d.attn.push_front(timed_build([&] { return build_attn(d, rows, seq, heads, hd, qr.row_words, kvr.row_words); }));
    if (d.attn.size() > kAttnKept) d.attn.pop_back();
    a = &d.attn.front();
  }
  vit_bf16 *qp = const_cast<vit_bf16 *>(qr.data), *kp = const_cast<vit_bf16 *>(kvr.data);
  std::vector<g::tensor> in = {g::tensor(a->q, d.geng, qp), g::tensor(a->k, d.geng, kp), g::tensor(a->scale, d.geng, const_cast<float *>(scale)),
                               g::tensor(a->v, d.geng, kp + static_cast<size_t>(heads) * hd)};
  std::vector<g::tensor> out = {g::tensor(a->out, d.geng, o)};
  return g::sycl_interop::execute(a->cp, d.gst, in, out);
}

VitBuildTotals vit_build_totals() {
  std::lock_guard<std::mutex> lk(g_mu);
  return g_built;
}

}  // namespace xenithium::kernels
