// Row compaction shared by the ESIMD router and the host tests. The caller supplies the
// division operation so the device retains div_ieee even under fast-math.
#pragma once

#include <cstdint>

namespace xenithium::kernels::splitmoe {

// Sort a scratch copy. If all experts survive, the caller retains the original order.
template <class Divide>
inline int aset_prefix(int32_t *ids, float *weights, int n, float mass, float p, Divide divide)
#ifdef SYCL_ESIMD_FUNCTION
    SYCL_ESIMD_FUNCTION
#endif
{
  if (!(p > 0.f && p < 1.f) || n <= 4) return n;
  for (int i = 1; i < n; ++i) {
    const float w = weights[i];
    const int32_t e = ids[i];
    int j = i;
    while (j > 0 && (weights[j - 1] < w || (weights[j - 1] == w && ids[j - 1] > e))) {
      weights[j] = weights[j - 1];
      ids[j] = ids[j - 1];
      --j;
    }
    weights[j] = w;
    ids[j] = e;
  }
  float kept = 0.f;
  int count = 0;
  while (count < n && (count < 4 || kept < p * mass)) kept += weights[count++];
  if (count < n && kept > 0.f) {
    const float scale = divide(mass, kept);
    for (int j = 0; j < count; ++j) weights[j] *= scale;
  }
  for (int j = count; j < n; ++j) weights[j] = 0.f;
  return count;
}

// 'keep' is the layer-wide set selected by the router, including every row-zero expert.
// A disjoint draft row retains the shared expert alone. Never divide by zero.
template <int Capacity, class Weights, class Keep, class Divide>
inline int compact_budget(int32_t (&ids)[Capacity], Weights &weights, int n, float mass, Keep keep, Divide divide)
#ifdef SYCL_ESIMD_FUNCTION
    SYCL_ESIMD_FUNCTION
#endif
{
  int32_t dropped[Capacity];
  int count = 0, removed = 0;
  float kept = 0.f;
  for (int j = 0; j < n; ++j) {
    const int32_t e = ids[j];
    if (keep(e)) {
      const float w = weights[j];
      ids[count] = e;
      weights[count++] = w;
      kept += w;
    } else {
      dropped[removed++] = e;
    }
  }
  if (removed && kept > 0.f) {
    const float scale = divide(mass, kept);
    for (int j = 0; j < count; ++j) weights[j] = static_cast<float>(weights[j]) * scale;
  }
  for (int j = 0; j < removed; ++j) {
    ids[count + j] = dropped[j];
    weights[count + j] = 0.f;
  }
  return count;
}

}  // namespace xenithium::kernels::splitmoe
