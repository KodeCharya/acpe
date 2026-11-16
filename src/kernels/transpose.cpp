// ACPE - matrix transpose kernels (square, row-major float).
#include <immintrin.h>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

void tr_naive(const float* in, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) out[j * n + i] = in[i * n + j];
}

void tr_blocked_scalar_range(const float* in, float* out, size_t n, int tile, size_t i0,
                             size_t i1) {
  const size_t T = static_cast<size_t>(tile);
  for (size_t ib = i0; ib < i1; ib += T) {
    const size_t ie = std::min(ib + T, i1);
    for (size_t jb = 0; jb < n; jb += T) {
      const size_t je = std::min(jb + T, n);
      for (size_t j = jb; j < je; ++j)
        for (size_t i = ib; i < ie; ++i) out[j * n + i] = in[i * n + j];
    }
  }
}

__attribute__((target("avx2"))) inline void transpose8x8(const float* in, float* out,
                                                         size_t n) {
  __m256 r0 = _mm256_loadu_ps(in + 0 * n);
  __m256 r1 = _mm256_loadu_ps(in + 1 * n);
  __m256 r2 = _mm256_loadu_ps(in + 2 * n);
  __m256 r3 = _mm256_loadu_ps(in + 3 * n);
  __m256 r4 = _mm256_loadu_ps(in + 4 * n);
  __m256 r5 = _mm256_loadu_ps(in + 5 * n);
  __m256 r6 = _mm256_loadu_ps(in + 6 * n);
  __m256 r7 = _mm256_loadu_ps(in + 7 * n);
  __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  _mm256_storeu_ps(out + 0 * n, _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(out + 1 * n, _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(out + 2 * n, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(out + 3 * n, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(out + 4 * n, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(out + 5 * n, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(out + 6 * n, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(out + 7 * n, _mm256_permute2f128_ps(s3, s7, 0x31));
}

__attribute__((target("avx2"))) void tr_blocked_avx2_range(const float* in, float* out,
                                                           size_t n, int tile,
                                                           size_t i0, size_t i1) {
  const size_t T = static_cast<size_t>(tile);
  for (size_t ib = i0; ib < i1; ib += T) {
    const size_t ie = std::min(ib + T, i1);
    for (size_t jb = 0; jb < n; jb += T) {
      const size_t je = std::min(jb + T, n);
      const size_t i_main = ib + ((ie - ib) / 8) * 8;
      const size_t j_main = jb + ((je - jb) / 8) * 8;
      for (size_t i = ib; i < i_main; i += 8)
        for (size_t j = jb; j < j_main; j += 8)
          transpose8x8(in + i * n + j, out + j * n + i, n);
      for (size_t i = ib; i < i_main; ++i)
        for (size_t j = j_main; j < je; ++j) out[j * n + i] = in[i * n + j];
      for (size_t i = i_main; i < ie; ++i)
        for (size_t j = jb; j < je; ++j) out[j * n + i] = in[i * n + j];
    }
  }
}

void tr_naive_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  tr_naive(static_cast<const float*>(a), static_cast<float*>(c), p.n);
}
void tr_blocked_k(const Problem& p, const void* a, const void*, void* c, int, int tile) {
  tr_blocked_scalar_range(static_cast<const float*>(a), static_cast<float*>(c), p.n, tile,
                          0, p.n);
}
void tr_avx2_k(const Problem& p, const void* a, const void*, void* c, int, int tile) {
  tr_blocked_avx2_range(static_cast<const float*>(a), static_cast<float*>(c), p.n,
                        tile <= 0 ? 64 : tile, 0, p.n);
}
void tr_parallel_k(const Problem& p, const void* a, const void*, void* c, int threads,
                   int tile) {
  parallel_for(threads, p.n, [&](size_t b, size_t e) {
    tr_blocked_avx2_range(static_cast<const float*>(a), static_cast<float*>(c), p.n, tile,
                          b, e);
  });
}

}  // namespace

const std::vector<Kernel>& transpose_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"naive", Workload::Transpose, 1, 0, false, false, false, tr_naive_k});
    for (int t : {16, 32, 64})
      v.push_back({"blocked_t" + std::to_string(t), Workload::Transpose, 1, t, false, true,
                   false, tr_blocked_k});
    if (hw_info().avx2) {
      v.push_back({"avx2_8x8", Workload::Transpose, 1, 64, true, true, false, tr_avx2_k});
      for (int t : {16, 32, 64})
        v.push_back({"blocked_avx2_t" + std::to_string(t), Workload::Transpose, 1, t, true,
                     true, false, tr_avx2_k});
      v.push_back({"par_avx2_t32_2t", Workload::Transpose, 2, 32, true, true, true,
                   tr_parallel_k});
      v.push_back({"par_avx2_t32_4t", Workload::Transpose, 4, 32, true, true, true,
                   tr_parallel_k});
      v.push_back({"par_avx2_t64_4t", Workload::Transpose, 4, 64, true, true, true,
                   tr_parallel_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
