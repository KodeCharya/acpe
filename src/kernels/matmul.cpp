// ACPE - matrix multiplication kernels (row-major float).
#include <immintrin.h>

#include <cstring>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

// ---- naive scalar ijk -----------------------------------------------------
void mm_naive(const float* A, const float* B, float* C, size_t n, size_t m, size_t k) {
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < k; ++j) {
      float s = 0.f;
      for (size_t p = 0; p < m; ++p) s += A[i * m + p] * B[p * k + j];
      C[i * k + j] = s;
    }
}

// ---- compiler-optimized ikj (auto-vectorized, baseline ISA) ---------------
void mm_ikj(const float* A, const float* B, float* C, size_t n, size_t m, size_t k) {
  std::memset(C, 0, n * k * sizeof(float));
  for (size_t i = 0; i < n; ++i) {
    for (size_t p = 0; p < m; ++p) {
      const float a = A[i * m + p];
      const float* brow = B + p * k;
      float* crow = C + i * k;
      for (size_t j = 0; j < k; ++j) crow[j] += a * brow[j];
    }
  }
}

// ---- cache-blocked scalar (j-tiles) --------------------------------------
void mm_blocked_scalar_range(const float* A, const float* B, float* C, size_t n, size_t m,
                             size_t k, int tile, size_t i0, size_t i1) {
  const size_t TJ = static_cast<size_t>(tile);
  size_t TI = 4096 / TJ;
  if (TI < 8) TI = 8;
  if (TI > 64) TI = 64;
  for (size_t jb = 0; jb < k; jb += TJ) {
    const size_t je = std::min(jb + TJ, k);
    for (size_t ib = i0; ib < i1; ib += TI) {
      const size_t ie = std::min(ib + TI, i1);
      for (size_t p = 0; p < m; ++p) {
        const float* brow = B + p * k;
        for (size_t i = ib; i < ie; ++i) {
          const float a = A[i * m + p];
          float* crow = C + i * k;
          for (size_t j = jb; j < je; ++j) crow[j] += a * brow[j];
        }
      }
    }
  }
  (void)n;
}

// ---- AVX2 ikj -------------------------------------------------------------
__attribute__((target("avx2,fma"))) void mm_avx2_ikj_impl(const float* A, const float* B,
                                                          float* C, size_t n, size_t m,
                                                          size_t k) {
  std::memset(C, 0, n * k * sizeof(float));
  for (size_t i = 0; i < n; ++i) {
    for (size_t p = 0; p < m; ++p) {
      const __m256 av = _mm256_set1_ps(A[i * m + p]);
      const float* brow = B + p * k;
      float* crow = C + i * k;
      size_t j = 0;
      for (; j + 8 <= k; j += 8) {
        __m256 c = _mm256_loadu_ps(crow + j);
        c = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + j), c);
        _mm256_storeu_ps(crow + j, c);
      }
      for (; j < k; ++j) crow[j] += A[i * m + p] * brow[j];
    }
  }
}

// ---- cache-blocked AVX2 (j-tiles, i-tiles) --------------------------------
__attribute__((target("avx2,fma"))) void mm_blocked_avx2_range_impl(
    const float* A, const float* B, float* C, size_t m, size_t k, int tile, size_t i0,
    size_t i1) {
  const size_t TJ = static_cast<size_t>(tile);
  size_t TI = 4096 / TJ;
  if (TI < 8) TI = 8;
  if (TI > 64) TI = 64;
  for (size_t jb = 0; jb < k; jb += TJ) {
    const size_t je = std::min(jb + TJ, k);
    for (size_t ib = i0; ib < i1; ib += TI) {
      const size_t ie = std::min(ib + TI, i1);
      for (size_t p = 0; p < m; ++p) {
        const float* brow = B + p * k;
        for (size_t i = ib; i < ie; ++i) {
          const __m256 av = _mm256_set1_ps(A[i * m + p]);
          float* crow = C + i * k;
          size_t j = jb;
          for (; j + 8 <= je; j += 8) {
            __m256 c = _mm256_loadu_ps(crow + j);
            c = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + j), c);
            _mm256_storeu_ps(crow + j, c);
          }
          for (; j < je; ++j) crow[j] += A[i * m + p] * brow[j];
        }
      }
    }
  }
}

void mm_naive_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  mm_naive(static_cast<const float*>(a), static_cast<const float*>(b),
           static_cast<float*>(c), p.n, p.m, p.k);
}
void mm_ikj_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  mm_ikj(static_cast<const float*>(a), static_cast<const float*>(b),
         static_cast<float*>(c), p.n, p.m, p.k);
}
void mm_blocked_scalar_k(const Problem& p, const void* a, const void* b, void* c, int,
                         int tile) {
  std::memset(c, 0, p.n * p.k * sizeof(float));
  mm_blocked_scalar_range(static_cast<const float*>(a), static_cast<const float*>(b),
                          static_cast<float*>(c), p.n, p.m, p.k, tile, 0, p.n);
}
void mm_avx2_ikj_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  mm_avx2_ikj_impl(static_cast<const float*>(a), static_cast<const float*>(b),
                   static_cast<float*>(c), p.n, p.m, p.k);
}
void mm_blocked_avx2_k(const Problem& p, const void* a, const void* b, void* c, int,
                       int tile) {
  std::memset(c, 0, p.n * p.k * sizeof(float));
  mm_blocked_avx2_range_impl(static_cast<const float*>(a), static_cast<const float*>(b),
                             static_cast<float*>(c), p.m, p.k, tile, 0, p.n);
}
void mm_parallel_avx2_k(const Problem& p, const void* a, const void* b, void* c,
                        int threads, int tile) {
  std::memset(c, 0, p.n * p.k * sizeof(float));
  parallel_for(threads, p.n, [&](size_t b0, size_t b1) {
    mm_blocked_avx2_range_impl(static_cast<const float*>(a), static_cast<const float*>(b),
                               static_cast<float*>(c), p.m, p.k, tile, b0, b1);
  });
}

}  // namespace

const std::vector<Kernel>& mm_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"scalar_naive", Workload::MatMul, 1, 0, false, false, false, mm_naive_k});
    v.push_back({"compiler_ikj", Workload::MatMul, 1, 0, false, false, false, mm_ikj_k});
    v.push_back({"blocked_scalar_t32", Workload::MatMul, 1, 32, false, true, false,
                 mm_blocked_scalar_k});
    v.push_back({"blocked_scalar_t64", Workload::MatMul, 1, 64, false, true, false,
                 mm_blocked_scalar_k});
    if (hw_info().avx2 && hw_info().fma) {
      v.push_back({"avx2_ikj", Workload::MatMul, 1, 0, true, false, false, mm_avx2_ikj_k});
      for (int t : {32, 64, 128, 256})
        v.push_back({"blocked_avx2_t" + std::to_string(t), Workload::MatMul, 1, t, true,
                     true, false, mm_blocked_avx2_k});
      for (int t : {64, 128, 256})
        v.push_back({"par_avx2_t" + std::to_string(t), Workload::MatMul, 4, t, true, true,
                     true, mm_parallel_avx2_k});
      for (int t : {64, 128})
        v.push_back({"par_avx2_t" + std::to_string(t) + "_2t", Workload::MatMul, 2, t,
                     true, true, true, mm_parallel_avx2_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
