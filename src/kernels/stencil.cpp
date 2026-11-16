// ACPE - 2D 9-point Jacobi stencil kernels (row-major float, n x n).
#include <immintrin.h>

#include <cstring>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

constexpr float C0 = 0.5f, C1 = 0.125f, C2 = 0.0625f;

void stencil_row_scalar(const float* in, float* out, size_t n, size_t i) {
  const float* up = in + (i - 1) * n;
  const float* cur = in + i * n;
  const float* dn = in + (i + 1) * n;
  float* o = out + i * n;
  for (size_t j = 1; j + 1 < n; ++j) {
    o[j] = C0 * cur[j] + C1 * (up[j] + dn[j] + cur[j - 1] + cur[j + 1]) +
           C2 * (up[j - 1] + up[j + 1] + dn[j - 1] + dn[j + 1]);
  }
}

__attribute__((target("avx2,fma"))) void stencil_row_avx2(const float* in, float* out,
                                                          size_t n, size_t i) {
  const float* up = in + (i - 1) * n;
  const float* cur = in + i * n;
  const float* dn = in + (i + 1) * n;
  float* o = out + i * n;
  const __m256 c0 = _mm256_set1_ps(C0), c1 = _mm256_set1_ps(C1), c2 = _mm256_set1_ps(C2);
  size_t j = 1;
  for (; j + 8 <= n - 1; j += 8) {
    __m256 center = _mm256_loadu_ps(cur + j);
    __m256 cross = _mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(up + j), _mm256_loadu_ps(dn + j)),
        _mm256_add_ps(_mm256_loadu_ps(cur + j - 1), _mm256_loadu_ps(cur + j + 1)));
    __m256 diag = _mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(up + j - 1), _mm256_loadu_ps(up + j + 1)),
        _mm256_add_ps(_mm256_loadu_ps(dn + j - 1), _mm256_loadu_ps(dn + j + 1)));
    __m256 r = _mm256_fmadd_ps(c0, center, _mm256_mul_ps(c1, cross));
    r = _mm256_fmadd_ps(c2, diag, r);
    _mm256_storeu_ps(o + j, r);
  }
  for (; j + 1 < n; ++j) {
    o[j] = C0 * cur[j] + C1 * (up[j] + dn[j] + cur[j - 1] + cur[j + 1]) +
           C2 * (up[j - 1] + up[j + 1] + dn[j - 1] + dn[j + 1]);
  }
}

void stencil_naive(const float* in, float* out, size_t n) {
  std::memset(out, 0, n * n * sizeof(float));
  for (size_t i = 1; i + 1 < n; ++i) stencil_row_scalar(in, out, n, i);
}

void stencil_blocked(const float* in, float* out, size_t n, int tile) {
  std::memset(out, 0, n * n * sizeof(float));
  const size_t T = static_cast<size_t>(tile);
  for (size_t ib = 1; ib + 1 < n; ib += T) {
    const size_t ie = std::min(n - 1, ib + T);
    for (size_t jb = 1; jb + 1 < n; jb += T) {
      const size_t je = std::min(n - 1, jb + T);
      for (size_t i = ib; i < ie; ++i) {
        const float* up = in + (i - 1) * n;
        const float* cur = in + i * n;
        const float* dn = in + (i + 1) * n;
        float* o = out + i * n;
        for (size_t j = jb; j < je; ++j) {
          o[j] = C0 * cur[j] + C1 * (up[j] + dn[j] + cur[j - 1] + cur[j + 1]) +
                 C2 * (up[j - 1] + up[j + 1] + dn[j - 1] + dn[j + 1]);
        }
      }
    }
  }
}

void stencil_avx2(const float* in, float* out, size_t n, int threads) {
  std::memset(out, 0, n * n * sizeof(float));
  if (n < 3) return;
  parallel_for(threads, n - 2, [&](size_t b, size_t e) {
    for (size_t i = b + 1; i < e + 1; ++i) stencil_row_avx2(in, out, n, i);
  });
}

void st_scalar_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  stencil_naive(static_cast<const float*>(a), static_cast<float*>(c), p.n);
}
void st_blocked_k(const Problem& p, const void* a, const void*, void* c, int, int tile) {
  stencil_blocked(static_cast<const float*>(a), static_cast<float*>(c), p.n, tile);
}
void st_avx2_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  stencil_avx2(static_cast<const float*>(a), static_cast<float*>(c), p.n, 1);
}
void st_parallel_k(const Problem& p, const void* a, const void*, void* c, int threads,
                   int) {
  stencil_avx2(static_cast<const float*>(a), static_cast<float*>(c), p.n, threads);
}

}  // namespace

const std::vector<Kernel>& stencil_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"scalar", Workload::Stencil, 1, 0, false, false, false, st_scalar_k});
    for (int t : {16, 32, 64})
      v.push_back({"blocked_t" + std::to_string(t), Workload::Stencil, 1, t, false, true,
                   false, st_blocked_k});
    if (hw_info().avx2) {
      v.push_back({"avx2", Workload::Stencil, 1, 0, true, false, false, st_avx2_k});
      v.push_back({"par_avx2_2t", Workload::Stencil, 2, 0, true, false, true,
                   st_parallel_k});
      v.push_back({"par_avx2_4t", Workload::Stencil, 4, 0, true, false, true,
                   st_parallel_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
