// ACPE - vector reduction kernels (double precision sum).
#include <immintrin.h>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

double red_scalar_range(const double* a, size_t b, size_t e) {
  double s = 0.0;
  for (size_t i = b; i < e; ++i) s += a[i];
  return s;
}

double red_unroll4_range(const double* a, size_t b, size_t e) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t i = b;
  for (; i + 4 <= e; i += 4) {
    s0 += a[i];
    s1 += a[i + 1];
    s2 += a[i + 2];
    s3 += a[i + 3];
  }
  for (; i < e; ++i) s0 += a[i];
  return (s0 + s1) + (s2 + s3);
}

__attribute__((target("avx2,fma"))) double red_avx2_range(const double* a, size_t b,
                                                          size_t e) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
  size_t i = b;
  for (; i + 16 <= e; i += 16) {
    s0 = _mm256_add_pd(s0, _mm256_loadu_pd(a + i));
    s1 = _mm256_add_pd(s1, _mm256_loadu_pd(a + i + 4));
    s2 = _mm256_add_pd(s2, _mm256_loadu_pd(a + i + 8));
    s3 = _mm256_add_pd(s3, _mm256_loadu_pd(a + i + 12));
  }
  __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
  alignas(32) double tmp[4];
  _mm256_store_pd(tmp, s);
  double r = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  for (; i < e; ++i) r += a[i];
  return r;
}

double red_parallel_avx2(const double* a, size_t n, int threads) {
  double partial[16] = {0};
  int nt = threads > 16 ? 16 : threads;
  parallel_region(nt, [&](int tid, int tnt) {
    size_t chunk = (n + tnt - 1) / tnt;
    size_t b = static_cast<size_t>(tid) * chunk;
    size_t e = std::min(n, b + chunk);
    partial[tid] = b < e ? red_avx2_range(a, b, e) : 0.0;
  });
  double s = 0;
  for (int i = 0; i < nt; ++i) s += partial[i];
  return s;
}

void red_scalar_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  *static_cast<double*>(c) = red_scalar_range(static_cast<const double*>(a), 0, p.n);
}
void red_unroll4_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  *static_cast<double*>(c) = red_unroll4_range(static_cast<const double*>(a), 0, p.n);
}
void red_avx2_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  *static_cast<double*>(c) = red_avx2_range(static_cast<const double*>(a), 0, p.n);
}
void red_parallel_k(const Problem& p, const void* a, const void*, void* c, int threads,
                    int) {
  *static_cast<double*>(c) = red_parallel_avx2(static_cast<const double*>(a), p.n, threads);
}

}  // namespace

const std::vector<Kernel>& reduce_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"scalar", Workload::Reduce, 1, 0, false, false, false, red_scalar_k});
    v.push_back({"compiler_unroll4", Workload::Reduce, 1, 0, false, false, false,
                 red_unroll4_k});
    if (hw_info().avx2) {
      v.push_back({"avx2", Workload::Reduce, 1, 0, true, false, false, red_avx2_k});
      v.push_back({"par_avx2_2t", Workload::Reduce, 2, 0, true, false, true,
                   red_parallel_k});
      v.push_back({"par_avx2_4t", Workload::Reduce, 4, 0, true, false, true,
                   red_parallel_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
