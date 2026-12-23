// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#include "xenithium/kernels/moe/inkling2_ref.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "xenithium/arch/inkling2/walk.hpp"

namespace xenithium::kernels {
namespace {

// ---- the products' thread pool -----------------------------------------------------------------------------------------
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto &t : workers_) t.join();
  }
  int threads() const { return static_cast<int>(workers_.size()) + 1; }
  // fn(lo, hi) over chunks of [0, n); the caller's thread takes chunks too.
  void run(int n, int chunk, const std::function<void(int, int)> &fn) {
    {
      std::lock_guard<std::mutex> lk(m_);
      fn_ = &fn, n_ = n, chunk_ = chunk;
      next_.store(0);
      pending_ = static_cast<int>(workers_.size());
      ++gen_;
    }
    wake_.notify_all();
    drain();
    std::unique_lock<std::mutex> lk(m_);
    done_.wait(lk, [this] { return pending_ == 0; });
  }

 private:
  void drain() {
    for (;;) {
      const int lo = next_.fetch_add(chunk_);
      if (lo >= n_) return;
      (*fn_)(lo, std::min(n_, lo + chunk_));
    }
  }
  void work() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(m_);
        wake_.wait(lk, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
      }
      drain();
      {
        std::lock_guard<std::mutex> lk(m_);
        --pending_;
      }
      done_.notify_all();
    }
  }
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable wake_, done_;
  const std::function<void(int, int)> *fn_ = nullptr;
  int n_ = 0, chunk_ = 1, pending_ = 0;
  std::atomic<int> next_{0};
  uint64_t gen_ = 0;
  bool stop_ = false;
};

std::mutex g_pool_mutex;
std::unique_ptr<Pool> g_pool;
int g_threads = 0;

// Rows [0, n) of a product of `work` multiply-adds: inline when it is small, else over the pool. One product at a time.
void parallel_rows(int n, size_t work, const std::function<void(int, int)> &fn) {
  if (work < (size_t{1} << 18) || n < 2) {
    fn(0, n);
    return;
  }
  std::lock_guard<std::mutex> lk(g_pool_mutex);
  int want = g_threads > 0 ? g_threads : static_cast<int>(std::thread::hardware_concurrency());
  want = std::max(want, 1);
  if (!g_pool || g_pool->threads() != want) g_pool = std::make_unique<Pool>(want);
  if (want == 1) {
    fn(0, n);
    return;
  }
  g_pool->run(n, std::max(1, n / (want * 4)), fn);
}

struct Tables {
  float e4m3[256];
  float e2m1[16];
  std::vector<float> fp16;
  Tables() : fp16(65536) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int c = 0; c < 16; ++c) e2m1[c] = c & 8 ? -mag[c & 7] : mag[c & 7];
    for (int b = 0; b < 256; ++b) {
      const int e = (b >> 3) & 15, m = b & 7;
      float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
      if (e == 15 && m == 7) v = std::numeric_limits<float>::quiet_NaN();
      e4m3[b] = b & 0x80 ? -v : v;
    }
    for (uint32_t h = 0; h < 65536; ++h) {
      const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
      uint32_t u;
      if (e == 0) {
        const float f = static_cast<float>(m) * 0x1p-24f;
        std::memcpy(&u, &f, 4);
        u |= s;
      } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
      } else {
        u = s | ((e + 112) << 23) | (m << 13);
      }
      std::memcpy(&fp16[h], &u, 4);
    }
  }
};
const Tables &tables() {
  static const Tables t;
  return t;
}

double sum_sq(const float *x, int n) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  return ss;
}
float rms_factor(const float *x, int n, float eps) { return static_cast<float>(1.0 / std::sqrt(sum_sq(x, n) / n + static_cast<double>(eps))); }
float clip_factor(const float *z, int n, float c) {
  const float norm = static_cast<float>(std::sqrt(sum_sq(z, n)));
  return std::min(c / (norm + 1e-6f), 1.f);
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

template <bool NVFP4>
void gemv(const uint8_t *w, int rows, int cols, float outer, const float *x, float *y) {
  const size_t row_bytes = NVFP4 ? i2_nvfp4_row_bytes(cols) : i2_q8_0_row_bytes(cols);
  parallel_rows(rows, static_cast<size_t>(rows) * cols, [&](int lo, int hi) {
    std::vector<float> row(static_cast<size_t>(cols));
    for (int r = lo; r < hi; ++r) {
      if constexpr (NVFP4) {
        i2_nvfp4_decode_row(w + r * row_bytes, cols, row.data());
      } else {
        i2_q8_0_decode_row(w + r * row_bytes, cols, row.data());
      }
      y[r] = outer * i2_dot(row.data(), x, cols);
    }
  });
}

void typed_gemv(int type, const uint8_t *w, int rows, int cols, float outer, const float *x, float *y) {
  if (type == kI2TypeNvfp4) {
    gemv<true>(w, rows, cols, outer, x, y);
  } else {
    gemv<false>(w, rows, cols, 1.f, x, y);
  }
}

size_t typed_row_bytes(int type, int cols) {
  if (type == kI2TypeNvfp4) {
    if (cols % 64) throw std::runtime_error("inkling2 reference: an NVFP4 row needs a multiple of 64 columns");
    return i2_nvfp4_row_bytes(cols);
  }
  if (type == kI2TypeQ8_0) {
    if (cols % 32) throw std::runtime_error("inkling2 reference: a Q8_0 row needs a multiple of 32 columns");
    return i2_q8_0_row_bytes(cols);
  }
  throw std::runtime_error("inkling2 reference: expert matrix type " + std::to_string(type) + " is not NVFP4 (40) or Q8_0 (8)");
}

}  // namespace

// ---- number formats ----------------------------------------------------------------------------------------------------
float i2_e2m1(uint8_t code) { return tables().e2m1[code & 15]; }
float i2_ue4m3(uint8_t byte) { return tables().e4m3[byte]; }
float i2_fp16(uint16_t h) { return tables().fp16[h]; }

uint16_t i2_to_fp16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t s = (u >> 16) & 0x8000u;
  u &= 0x7FFFFFFFu;
  if (u > 0x7F800000u) return static_cast<uint16_t>(s | 0x7E00u);
  if (u >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7C00u);  // 65,520 and above round to infinity
  if (u < 0x38800000u) {                                            // below 2^-14: a half subnormal or zero
    if (u < 0x33000000u) return static_cast<uint16_t>(s);           // below 2^-25
    const int shift = 126 - static_cast<int>(u >> 23);
    const uint32_t m = (u & 0x7FFFFFu) | 0x800000u;
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;
    return static_cast<uint16_t>(s | r);
  }
  uint32_t r = (((u >> 23) - 112) << 10) | ((u >> 13) & 1023);
  const uint32_t rem = u & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
  return static_cast<uint16_t>(s | r);
}

// ---- native weight rows ------------------------------------------------------------------------------------------------
void i2_nvfp4_decode_row(const uint8_t *row, int cols, float *w) {
  const Tables &t = tables();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t *p = row + static_cast<size_t>(b) * 36;
    float *o = w + static_cast<size_t>(b) * 64;
    for (int s = 0; s < 4; ++s) {
      const float sc = t.e4m3[p[s]];
      for (int j = 0; j < 8; ++j) {
        const uint8_t code = p[4 + 8 * s + j];
        o[16 * s + j] = sc * t.e2m1[code & 15];
        o[16 * s + j + 8] = sc * t.e2m1[code >> 4];
      }
    }
  }
}

void i2_q8_0_decode_row(const uint8_t *row, int cols, float *w) {
  const Tables &t = tables();
  for (int b = 0; b < cols / 32; ++b) {
    const uint8_t *p = row + static_cast<size_t>(b) * 34;
    uint16_t h;
    std::memcpy(&h, p, 2);
    const float d = t.fp16[h];
    for (int i = 0; i < 32; ++i) w[static_cast<size_t>(b) * 32 + i] = d * static_cast<float>(static_cast<int8_t>(p[2 + i]));
  }
}

void i2_q8_0_quantize_row(const float *w, int cols, uint8_t *row) {
  for (int b = 0; b < cols / 32; ++b) {
    const float *x = w + static_cast<size_t>(b) * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    uint8_t *p = row + static_cast<size_t>(b) * 34;
    const uint16_t h = i2_to_fp16(d);
    std::memcpy(p, &h, 2);
    for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::round(x[i] * id)));
  }
}

float i2_dot(const float *a, const float *b, int n) {
  float acc[16] = {};
  int i = 0;
  for (; i + 16 <= n; i += 16)
    for (int l = 0; l < 16; ++l) acc[l] += a[i + l] * b[i + l];
  for (int l = 0; i < n; ++i, ++l) acc[l] += a[i] * b[i];
  for (int w = 8; w >= 1; w /= 2)
    for (int l = 0; l < w; ++l) acc[l] += acc[l + w];
  return acc[0];
}

void i2_nvfp4_gemv(const uint8_t *w, int rows, int cols, float outer, const float *x, float *y) { gemv<true>(w, rows, cols, outer, x, y); }
void i2_q8_0_gemv(const uint8_t *w, int rows, int cols, const float *x, float *y) { gemv<false>(w, rows, cols, 1.f, x, y); }

void i2_set_threads(int threads) {
  std::lock_guard<std::mutex> lk(g_pool_mutex);
  g_threads = threads;
}

// ---- primitives ----------------------------------------------------------------------------------------------------------
float i2_situ(float g, float u, float gate_cap, float up_cap) {
  return (gate_cap * std::tanh(g / gate_cap)) * sigmoid(g) * (up_cap * std::tanh(u / up_cap));
}

void i2_rms(const float *x, int n, float eps, float *y) {
  const float f = rms_factor(x, n, eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * f;
}

void i2_norm(const float *x, const float *w, int n, float eps, float *y) {
  const float f = rms_factor(x, n, eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * f * w[i];
}

void i2_clip(float *z, int n, float c) {
  const float f = clip_factor(z, n, c);
  for (int i = 0; i < n; ++i) z[i] *= f;
}

void i2_mix(const float *const *states, int n_states, const float *query, int E, float eps, float *out) {
  if (!query) {
    std::memcpy(out, states[n_states - 1], static_cast<size_t>(E) * sizeof(float));
    return;
  }
  std::vector<double> inv(static_cast<size_t>(n_states)), sc(static_cast<size_t>(n_states));
  double m = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < n_states; ++i) {
    double ss = 0, d = 0;
    for (int c = 0; c < E; ++c) {
      const double x = states[i][c];
      ss += x * x;
      d += static_cast<double>(query[c]) * x;
    }
    inv[i] = 1.0 / std::sqrt(ss / E + static_cast<double>(eps));
    sc[i] = d * inv[i] / std::sqrt(static_cast<double>(E));
    m = std::max(m, sc[i]);
  }
  double den = 0;
  for (double &v : sc) den += (v = std::exp(v - m));
  std::fill(out, out + E, 0.f);
  for (int i = 0; i < n_states; ++i) {
    const float cf = static_cast<float>(sc[i] / den * inv[i]);
    for (int c = 0; c < E; ++c) out[c] += cf * states[i][c];
  }
}

void i2_controller(const float *dest, const float *msg, const float *down, const float *gain, const float *forget, int E, int rank,
                   float eps, float *out) {
  std::vector<float> pair(static_cast<size_t>(2) * E), a(static_cast<size_t>(rank));
  i2_rms(dest, E, eps, pair.data());
  i2_rms(msg, E, eps, pair.data() + E);
  for (int r = 0; r < rank; ++r) a[r] = i2_dot(down + static_cast<size_t>(r) * 2 * E, pair.data(), 2 * E);
  for (int c = 0; c < E; ++c) {
    const float g = std::tanh(i2_dot(gain + static_cast<size_t>(c) * rank, a.data(), rank));
    const float f = std::tanh(i2_dot(forget + static_cast<size_t>(c) * rank, a.data(), rank));
    out[c] = (1.f - f) * dest[c] + g * msg[c];
  }
}

void i2_shortconv(const float *const x[kI2Conv], const float *taps, const float *dyn, int C, int head_dim, float *y) {
  const float inv = dyn ? 1.f / 3.f : 1.f / std::sqrt(static_cast<float>(kI2Conv) + 1.f);
  for (int c = 0; c < C; ++c) {
    float acc = 0.f;
    for (int j = 0; j < kI2Conv; ++j) {
      if (!x[j]) continue;
      float t = taps[static_cast<size_t>(c) * kI2Conv + (kI2Conv - 1 - j)];
      if (dyn) t += dyn[static_cast<size_t>(c / head_dim) * kI2Conv + j];
      acc += t * x[j][c];
    }
    y[c] = (acc + x[0][c]) * inv;
  }
}

void i2_route(const float *x, const float *router, const float *bias, int experts, int E, int k, float scale, int32_t *ids, float *w) {
  std::vector<float> s(static_cast<size_t>(experts)), b(static_cast<size_t>(experts));
  for (int e = 0; e < experts; ++e) {
    s[e] = sigmoid(i2_dot(router + static_cast<size_t>(e) * E, x, E));
    b[e] = s[e] + bias[e];
  }
  std::vector<int32_t> order(static_cast<size_t>(experts));
  for (int e = 0; e < experts; ++e) order[e] = e;
  std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t i, int32_t j) { return b[i] > b[j] || (b[i] == b[j] && i < j); });
  float sum = 0.f;
  for (int r = 0; r < k; ++r) sum += s[order[r]];
  const float denom = sum + 1e-20f;
  for (int r = 0; r < k; ++r) {
    ids[r] = order[r];
    w[r] = s[order[r]] / denom * scale;
  }
}

void i2_softcap(float *x, int n, float cap) {
  for (int i = 0; i < n; ++i) x[i] = cap * std::tanh(x[i] / cap);
}

I2ExpertLayout i2_expert_layout(int gu_type, int d_type, int E, int F) {
  I2ExpertLayout l;
  l.gu_type = gu_type, l.d_type = d_type, l.E = E, l.F = F;
  l.gu_row = typed_row_bytes(gu_type, E);
  l.d_row = typed_row_bytes(d_type, F);
  l.up_off = l.gu_row * F;
  l.down_off = 2 * l.gu_row * F;
  l.tail_off = l.down_off + l.d_row * E;
  l.bytes = l.tail_off + (gu_type == kI2TypeNvfp4 || d_type == kI2TypeNvfp4 ? 16 : 0);
  return l;
}

void i2_expert(const uint8_t *blob, const I2ExpertLayout &l, const float *x, float gate_cap, float up_cap, float *h, float *y) {
  float tail[4] = {1.f, 1.f, 1.f, 0.f};
  if (l.bytes != l.tail_off) std::memcpy(tail, blob + l.tail_off, 16);
  std::vector<float> g(static_cast<size_t>(l.F)), u(static_cast<size_t>(l.F));
  typed_gemv(l.gu_type, blob, l.F, l.E, tail[0], x, g.data());
  typed_gemv(l.gu_type, blob + l.up_off, l.F, l.E, tail[1], x, u.data());
  for (int f = 0; f < l.F; ++f) h[f] = i2_situ(g[f], u[f], gate_cap, up_cap);
  typed_gemv(l.d_type, blob + l.down_off, l.E, l.F, tail[2], h, y);
}

void i2_attention_row(const I2AttnRow &a, float *out) {
  const Tables &t = tables();
  const int group = a.Hq / a.Hkv;
  const float scale = 1.f / std::sqrt(static_cast<float>(a.D));
  const int64_t lo = a.window > 0 ? std::max<int64_t>(0, a.pos - a.window + 1) : 0;
  const int64_t keys = a.pos - lo + 1;
  parallel_rows(a.Hq, static_cast<size_t>(a.Hq) * static_cast<size_t>(keys) * a.D * 2, [&](int h0, int h1) {
    std::vector<float> kf(static_cast<size_t>(a.D)), score(static_cast<size_t>(keys));
    for (int h = h0; h < h1; ++h) {
      const int g = h / group;
      const float *q = a.q + static_cast<size_t>(h) * a.D;
      const float *r = a.r + static_cast<size_t>(h) * a.R;
      float m = a.sink[h];
      for (int64_t p = lo; p <= a.pos; ++p) {
        const uint16_t *k = a.k_cache + (static_cast<size_t>(p % a.cap) * a.Hkv + g) * a.D;
        for (int i = 0; i < a.D; ++i) kf[i] = t.fp16[k[i]];
        float s = i2_dot(q, kf.data(), a.D) * scale;
        const int64_t dist = a.pos - p;
        if (dist < a.rel) {
          float bias = 0.f;
          for (int i = 0; i < a.R; ++i) bias += r[i] * a.rel_table[static_cast<size_t>(i) * a.rel + dist];
          s += bias;
        }
        score[static_cast<size_t>(p - lo)] = s;
        m = std::max(m, s);
      }
      float *o = out + static_cast<size_t>(h) * a.D;
      std::fill(o, o + a.D, 0.f);
      float den = std::exp(a.sink[h] - m);
      for (int64_t p = lo; p <= a.pos; ++p) {
        const float e = std::exp(score[static_cast<size_t>(p - lo)] - m);
        den += e;
        const uint16_t *v = a.v_cache + (static_cast<size_t>(p % a.cap) * a.Hkv + g) * a.D;
        for (int i = 0; i < a.D; ++i) o[i] += e * t.fp16[v[i]];
      }
      for (int i = 0; i < a.D; ++i) {
        o[i] /= den;
        if (a.gate) o[i] *= sigmoid(a.gate[static_cast<size_t>(h) * a.D + i]);
      }
    }
  });
}

// ---- the model -----------------------------------------------------------------------------------------------------------
struct RefModel::Impl {
  struct Slot {
    bool global = false;
    int64_t cap = 0;              // cells of k and v
    std::vector<uint16_t> k, v;   // FP16 [cap][Hkv][D]
    std::vector<float> k_ring, v_ring;  // raw convolution inputs [kI2ConvRing][Hkv x D]
    std::vector<float> a_ring, m_ring;  // [kI2ConvRing][E]
  };

  RefDims d;
  RefWeights w;
  std::vector<arch::inkling2::Visit> visits;
  std::vector<Slot> slots;

  Impl(const RefDims &dims, const RefWeights &weights) : d(dims), w(weights) {
    if (d.Hq % d.Hkv || static_cast<int>(w.layers.size()) != d.layers || d.E % 32 || (d.Hq * d.D) % 32 || d.ring_margin < 1)
      throw std::runtime_error("inkling2 reference: the dims and the weights do not agree");
    visits = arch::inkling2::walk(d.layers, d.core_begin, d.core_end, d.passes, d.block);
    slots.resize(static_cast<size_t>(arch::inkling2::walk_slots(d.layers, d.core_begin, d.core_end, d.passes)));
    for (const auto &v : visits) slots[static_cast<size_t>(v.slot)].global = w.layers[static_cast<size_t>(v.layer)].global;
    reset();
  }

  void reset() {
    const size_t kv = static_cast<size_t>(d.Hkv) * d.D;
    for (Slot &s : slots) {
      s.cap = s.global ? 0 : d.window + d.ring_margin;
      s.k.assign(static_cast<size_t>(s.cap) * kv, 0);
      s.v.assign(static_cast<size_t>(s.cap) * kv, 0);
      s.k_ring.assign(kI2ConvRing * kv, 0.f);
      s.v_ring.assign(kI2ConvRing * kv, 0.f);
      s.a_ring.assign(static_cast<size_t>(kI2ConvRing) * d.E, 0.f);
      s.m_ring.assign(static_cast<size_t>(kI2ConvRing) * d.E, 0.f);
    }
  }

  // Stores the raw row at position pos in the history, then convolves it: y = C(x)[pos].
  void conv(std::vector<float> &ring, int C, const float *x, int64_t pos, const float *taps, const float *dyn, int head_dim, float *y) const {
    std::memcpy(&ring[static_cast<size_t>(pos % kI2ConvRing) * C], x, static_cast<size_t>(C) * sizeof(float));
    const float *hist[kI2Conv];
    for (int j = 0; j < kI2Conv; ++j) hist[j] = pos - j >= 0 ? &ring[static_cast<size_t>((pos - j) % kI2ConvRing) * C] : nullptr;
    i2_shortconv(hist, taps, dyn, C, head_dim, y);
  }

  // One layer visit of one row. `blocks`: the finished blocks before the visit. `msgs`: [4][E] or nullptr.
  void run_layer(const arch::inkling2::Visit &vis, const float *hid, const std::vector<const float *> &blocks, const float *msgs,
                 int64_t pos, float *out, int32_t *route_ids) {
    const RefLayerWeights &L = w.layers[static_cast<size_t>(vis.layer)];
    Slot &slot = slots[static_cast<size_t>(vis.slot)];
    const int E = d.E, KV = d.Hkv * d.D, QD = d.Hq * d.D, QR = d.Hq * d.R;
    const bool full = L.global;
    const int n_in = full ? 3 : 1;

    // the attention's inputs
    std::vector<const float *> states(blocks);
    states.push_back(hid);
    std::vector<float> mixes(static_cast<size_t>(n_in) * E), xin(static_cast<size_t>(3) * E), blend(static_cast<size_t>(E));
    for (int j = 0; j < n_in; ++j)
      i2_mix(states.data(), static_cast<int>(states.size()), L.attn_query ? L.attn_query + static_cast<size_t>(j) * E : nullptr, E, d.eps,
             &mixes[static_cast<size_t>(j) * E]);
    const float *x_in[3];
    if (!msgs) {
      for (int j = 0; j < n_in; ++j) i2_norm(&mixes[static_cast<size_t>(j) * E], L.attn_norm[j], E, d.eps, &xin[static_cast<size_t>(j) * E]);
      for (int s = 0; s < 3; ++s) x_in[s] = &xin[static_cast<size_t>(full ? s : 0) * E];
    } else {
      for (int s = 0; s < 3; ++s) {
        i2_controller(&mixes[static_cast<size_t>(full ? s : 0) * E], msgs + static_cast<size_t>(s) * E, L.ctrl_down[s], L.ctrl_gain[s],
                      L.ctrl_forget[s], E, d.rank, d.eps, blend.data());
        i2_norm(blend.data(), L.attn_norm[s], E, d.eps, &xin[static_cast<size_t>(s) * E]);
        x_in[s] = &xin[static_cast<size_t>(s) * E];
      }
    }

    // the projections
    std::vector<float> yq(static_cast<size_t>(QD)), yr(static_cast<size_t>(QR)), ygate(static_cast<size_t>(QD)), ysink(static_cast<size_t>(d.Hq));
    std::vector<float> yk(static_cast<size_t>(KV)), yv(static_cast<size_t>(KV)), ktaps(static_cast<size_t>(d.Hkv) * kI2Conv),
        vtaps(static_cast<size_t>(d.Hkv) * kI2Conv);
    i2_q8_0_gemv(L.wq, QD, E, x_in[0], yq.data());
    i2_q8_0_gemv(L.wrel, QR, E, x_in[0], yr.data());
    i2_q8_0_gemv(L.wgate, QD, E, x_in[0], ygate.data());
    i2_q8_0_gemv(L.wsink, d.Hq, E, x_in[0], ysink.data());
    i2_q8_0_gemv(L.wk, KV, E, x_in[1], yk.data());
    i2_q8_0_gemv(L.wv, KV, E, x_in[2], yv.data());
    if (full) {
      i2_q8_0_gemv(L.wk_taps, d.Hkv * kI2Conv, E, x_in[1], ktaps.data());
      i2_q8_0_gemv(L.wv_taps, d.Hkv * kI2Conv, E, x_in[2], vtaps.data());
    }

    // convolutions, clips, the cache
    std::vector<float> kc(static_cast<size_t>(KV)), vc(static_cast<size_t>(KV));
    conv(slot.k_ring, KV, yk.data(), pos, L.k_conv, full ? ktaps.data() : nullptr, d.D, kc.data());
    conv(slot.v_ring, KV, yv.data(), pos, L.v_conv, full ? vtaps.data() : nullptr, d.D, vc.data());
    if (slot.global && pos >= slot.cap) {
      slot.cap = std::max<int64_t>(pos + 1, slot.cap * 2);
      slot.k.resize(static_cast<size_t>(slot.cap) * KV, 0);
      slot.v.resize(static_cast<size_t>(slot.cap) * KV, 0);
    }
    uint16_t *kcell = &slot.k[static_cast<size_t>(pos % slot.cap) * KV], *vcell = &slot.v[static_cast<size_t>(pos % slot.cap) * KV];
    for (int g = 0; g < d.Hkv; ++g) {
      const float fk = clip_factor(&kc[static_cast<size_t>(g) * d.D], d.D, d.qk_clip);
      const float fv = rms_factor(&vc[static_cast<size_t>(g) * d.D], d.D, d.eps);
      for (int i = 0; i < d.D; ++i) {
        kcell[g * d.D + i] = i2_to_fp16(kc[static_cast<size_t>(g) * d.D + i] * fk);
        vcell[g * d.D + i] = i2_to_fp16(vc[static_cast<size_t>(g) * d.D + i] * fv);
      }
    }
    const float tau = full ? 1.f + d.log_alpha * std::log(std::max(static_cast<float>(pos + 1) / d.log_floor, 1.f)) : 1.f;
    for (int h = 0; h < d.Hq; ++h) {
      float *q = &yq[static_cast<size_t>(h) * d.D], *r = &yr[static_cast<size_t>(h) * d.R];
      for (int i = 0; i < d.D; ++i) q[i] *= L.q_clip[static_cast<size_t>(h) * d.D + i];
      const float fq = clip_factor(q, d.D, d.qk_clip) * tau;
      for (int i = 0; i < d.D; ++i) q[i] *= fq;
      for (int i = 0; i < d.R; ++i) r[i] *= L.rel_clip[static_cast<size_t>(h) * d.R + i];
      const float fr = clip_factor(r, d.R, d.rel_clip) * tau;
      for (int i = 0; i < d.R; ++i) r[i] *= fr;
    }

    // attention, its output projection and convolution, the residual
    std::vector<float> att(static_cast<size_t>(QD)), o(static_cast<size_t>(E)), resid(static_cast<size_t>(E));
    I2AttnRow a;
    a.q = yq.data(), a.r = yr.data(), a.sink = ysink.data(), a.gate = ygate.data(), a.rel_table = L.rel_table;
    a.k_cache = slot.k.data(), a.v_cache = slot.v.data(), a.cap = slot.cap, a.pos = pos, a.window = full ? 0 : d.window;
    a.Hq = d.Hq, a.Hkv = d.Hkv, a.D = d.D, a.R = d.R, a.rel = d.rel;
    i2_attention_row(a, att.data());
    i2_q8_0_gemv(L.wo, E, QD, att.data(), o.data());
    conv(slot.a_ring, E, o.data(), pos, L.attn_post_conv, nullptr, 1, resid.data());
    if (!vis.boundary)
      for (int c = 0; c < E; ++c) resid[c] += hid[c];

    // the MLP's input
    states = blocks;
    if (vis.boundary) states.push_back(hid);
    states.push_back(resid.data());
    std::vector<float> u(static_cast<size_t>(E)), x(static_cast<size_t>(E));
    i2_mix(states.data(), static_cast<int>(states.size()), L.ffn_query, E, d.eps, u.data());
    if (msgs) i2_controller(u.data(), msgs + static_cast<size_t>(3) * E, L.ctrl_down[3], L.ctrl_gain[3], L.ctrl_forget[3], E, d.rank, d.eps, u.data());
    i2_norm(u.data(), L.ffn_norm, E, d.eps, x.data());

    // the router and the experts, summed in rank order
    std::vector<int32_t> ids(static_cast<size_t>(d.topk));
    std::vector<float> rw(static_cast<size_t>(d.topk)), h(static_cast<size_t>(d.F)), y(static_cast<size_t>(E)), sum(static_cast<size_t>(E), 0.f);
    i2_route(x.data(), L.router, L.router_bias, d.experts, E, d.topk, d.expert_scale, ids.data(), rw.data());
    if (route_ids) std::copy(ids.begin(), ids.end(), route_ids);
    const I2ExpertLayout el = i2_expert_layout(L.gu_type, L.d_type, E, d.F);
    if (el.bytes != L.blob_bytes) throw std::runtime_error("inkling2 reference: layer " + std::to_string(vis.layer) + "'s expert blob size does not match its types");
    for (int r = 0; r < d.topk; ++r) {
      i2_expert(L.experts + static_cast<size_t>(ids[r]) * L.blob_bytes, el, x.data(), d.gate_cap, d.up_cap, h.data(), y.data());
      for (int c = 0; c < E; ++c) sum[c] += rw[r] * y[c];
    }
    conv(slot.m_ring, E, sum.data(), pos, L.ffn_post_conv, nullptr, 1, out);
    for (int c = 0; c < E; ++c) out[c] += resid[c];
  }

  void forward_row(int32_t id, int64_t pos, float *logits, RefTaps *taps, int row) {
    const int E = d.E;
    if (id < 0 || id >= d.vocab) throw std::runtime_error("inkling2 reference: token id " + std::to_string(id) + " is outside the vocabulary");
    const int core = d.core_end - d.core_begin, mid_layer = d.core_begin + d.block;
    std::vector<float> emb(static_cast<size_t>(E));
    for (int c = 0; c < E; ++c) emb[c] = i2_bf16(w.token_embd[static_cast<size_t>(id) * E + c]);
    // every visit's output, kept for the block list and the bank
    std::vector<std::vector<float>> outs(visits.size(), std::vector<float>(static_cast<size_t>(E)));
    std::vector<float> x0(static_cast<size_t>(E));
    i2_norm(emb.data(), w.token_embd_norm, E, d.eps, x0.data());
    std::vector<const float *> blocks, pre_blocks;
    const float *hid = x0.data(), *pre_hid = nullptr;
    std::vector<const float *> mid(static_cast<size_t>(d.passes), nullptr), bank_out(static_cast<size_t>(d.passes), nullptr);
    std::vector<float> msgs(static_cast<size_t>(core) * kI2Streams * E);
    for (size_t vi = 0; vi < visits.size(); ++vi) {
      const arch::inkling2::Visit &v = visits[vi];
      if (v.layer == d.core_begin) {
        if (v.pass == 0) {
          pre_blocks = blocks, pre_hid = hid;  // every pass starts from the prelude's output and its blocks
        } else {
          blocks = pre_blocks, hid = pre_hid;
          // the pass's messages: every core layer's four streams from the previous pass's bank
          const float *bank[2] = {mid[static_cast<size_t>(v.pass - 1)], bank_out[static_cast<size_t>(v.pass - 1)]};
          for (int c = 0; c < core; ++c)
            for (int s = 0; s < kI2Streams; ++s)
              i2_mix(bank, 2, w.layers[static_cast<size_t>(d.core_begin + c)].msg_query + static_cast<size_t>(s) * E, E, d.eps,
                     &msgs[(static_cast<size_t>(c) * kI2Streams + s) * E]);
        }
      }
      if (v.layer == mid_layer) mid[static_cast<size_t>(v.pass)] = hid;
      if (taps)
        for (int k = 0; k < 3; ++k)
          if (static_cast<int>(vi) == arch::inkling2::kTapVisits[k]) std::copy(hid, hid + E, &taps->visit_in[k][static_cast<size_t>(row) * E]);
      int32_t *route = taps && taps->dump_visits ? &taps->route_ids[(static_cast<size_t>(row) * visits.size() + vi) * d.topk] : nullptr;
      run_layer(v, hid, blocks, v.messages ? &msgs[static_cast<size_t>(v.core) * kI2Streams * E] : nullptr, pos, outs[vi].data(), route);
      if (taps && taps->dump_visits) std::copy(outs[vi].begin(), outs[vi].end(), &taps->visit_out[(static_cast<size_t>(row) * visits.size() + vi) * E]);
      if (v.boundary) blocks.push_back(hid);
      if (v.layer == d.core_end - 1) bank_out[static_cast<size_t>(v.pass)] = outs[vi].data();
      hid = outs[vi].data();
    }
    // the head
    std::vector<const float *> states(blocks);
    states.push_back(hid);
    std::vector<float> u(static_cast<size_t>(E)), fin(static_cast<size_t>(E));
    i2_mix(states.data(), static_cast<int>(states.size()), w.output_query, E, d.eps, u.data());
    i2_norm(u.data(), w.output_norm, E, d.eps, fin.data());
    if (taps) std::copy(fin.begin(), fin.end(), &taps->final_norm[static_cast<size_t>(row) * E]);
    if (logits) {
      i2_q8_0_gemv(w.head, d.vocab, E, fin.data(), logits);
      i2_softcap(logits, d.vocab, d.logit_cap);
    }
  }
};

RefModel::RefModel(const RefDims &dims, const RefWeights &weights) : impl_(std::make_unique<Impl>(dims, weights)) {}
RefModel::~RefModel() = default;
const RefDims &RefModel::dims() const { return impl_->d; }
void RefModel::reset() { impl_->reset(); }

void RefModel::forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, RefTaps *taps) {
  const RefDims &d = impl_->d;
  if (T < 1 || pos < 0 || n_out < 0 || n_out > T) throw std::runtime_error("inkling2 reference: forward takes 1 or more rows and at most T output rows");
  if (taps) {
    for (auto &v : taps->visit_in) v.assign(static_cast<size_t>(T) * d.E, 0.f);
    taps->final_norm.assign(static_cast<size_t>(T) * d.E, 0.f);
    if (taps->dump_visits) {
      taps->visit_out.assign(static_cast<size_t>(T) * impl_->visits.size() * d.E, 0.f);
      taps->route_ids.assign(static_cast<size_t>(T) * impl_->visits.size() * d.topk, 0);
    }
  }
  for (int r = 0; r < T; ++r) {
    float *out = r >= T - n_out ? logits + static_cast<size_t>(r - (T - n_out)) * d.vocab : nullptr;
    impl_->forward_row(ids[r], pos + r, out, taps, r);
  }
}

}  // namespace xenithium::kernels
