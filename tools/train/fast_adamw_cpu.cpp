// Fused AVX-512/OpenMP CPU AdamW with BF16/FP32 grad input and in-register
// stochastic rounding to BF16. Single memory pass over (master, m, v, grad) -> out_bf16.
// Compile: g++ -O3 -fopenmp -march=native -shared -fPIC fast_adamw_cpu.cpp -o fast_adamw_cpu.so

#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint32_t f32_to_u32(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

static inline uint32_t xorshift32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

extern "C" {

// First-touch NUMA-local zero initialization matching OpenMP static scheduling.
void zero_f32_omp(float *ptr, int64_t n) {
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    ptr[i] = 0.0f;
  }
}

// Fused AdamW step on n elements.
// grad_ptr: uint16_t* if grad_is_bf16==1, float* if grad_is_bf16==0, or nullptr (zero grad).
// out_bf16: uint16_t* destination for stochastic-rounded BF16 weights, or nullptr to skip.
void adamw_fused_step(float *__restrict__ master,
                      float *__restrict__ exp_avg,
                      float *__restrict__ exp_avg_sq,
                      const void *__restrict__ grad_ptr,
                      uint16_t *__restrict__ out_bf16,
                      int64_t n,
                      float lr,
                      float beta1,
                      float beta2,
                      float eps,
                      float wd,
                      float coef,
                      int64_t step,
                      int grad_is_bf16,
                      uint64_t seed) {
  const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(step));
  const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(step));
  const float step_size = static_cast<float>(lr / bc1);
  const float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));
  const float one_m_b1 = 1.0f - beta1;
  const float one_m_b2 = 1.0f - beta2;
  const float wd_scale = 1.0f - lr * wd;
  const bool do_wd = (wd != 0.0f);
  const auto *g_bf16 = static_cast<const uint16_t *>(grad_ptr);
  const auto *g_f32 = static_cast<const float *>(grad_ptr);

#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nthreads = omp_get_num_threads();
    const int64_t chunk = (n + nthreads - 1) / nthreads;
    const int64_t lo = static_cast<int64_t>(tid) * chunk;
    const int64_t hi = (lo + chunk < n) ? (lo + chunk) : n;
    uint32_t rng = static_cast<uint32_t>(seed ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL));
    if (rng == 0) rng = 0x12345678u;

    for (int64_t i = lo; i < hi; ++i) {
      float g = 0.0f;
      if (grad_ptr != nullptr) {
        g = grad_is_bf16 ? bf16_to_f32(g_bf16[i]) : g_f32[i];
        g *= coef;
      }
      float p = master[i];
      if (do_wd) p *= wd_scale;
      float m = beta1 * exp_avg[i] + one_m_b1 * g;
      float v = beta2 * exp_avg_sq[i] + one_m_b2 * g * g;
      float denom = std::sqrt(v) * inv_sqrt_bc2 + eps;
      p -= step_size * (m / denom);
      master[i] = p;
      exp_avg[i] = m;
      exp_avg_sq[i] = v;
      if (out_bf16 != nullptr) {
        uint32_t bits = f32_to_u32(p);
        uint32_t r = xorshift32(rng) & 0xFFFFu;
        out_bf16[i] = static_cast<uint16_t>((bits + r) >> 16);
      }
    }
  }
}

}  // extern "C"
