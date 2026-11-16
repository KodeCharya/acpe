// ACPE - memory copy kernels.
#include <immintrin.h>

#include <cstring>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

__attribute__((target("avx2"))) void copy_avx2_range(const unsigned char* src,
                                                     unsigned char* dst, size_t b,
                                                     size_t e) {
  size_t i = b;
  for (; i + 32 <= e; i += 32)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
  for (; i < e; ++i) dst[i] = src[i];
}

__attribute__((target("avx2"))) void copy_avx2_nt(const unsigned char* src,
                                                  unsigned char* dst, size_t n) {
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
  for (; i < n; ++i) dst[i] = src[i];
  _mm_sfence();
}

void cp_memcpy_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  std::memcpy(c, a, p.n);
}
void cp_avx2_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  copy_avx2_range(static_cast<const unsigned char*>(a), static_cast<unsigned char*>(c), 0,
                  p.n);
}
void cp_nt_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  copy_avx2_nt(static_cast<const unsigned char*>(a), static_cast<unsigned char*>(c), p.n);
}
void cp_parallel_k(const Problem& p, const void* a, const void*, void* c, int threads,
                   int) {
  parallel_for(threads, p.n, [&](size_t b, size_t e) {
    copy_avx2_range(static_cast<const unsigned char*>(a), static_cast<unsigned char*>(c),
                    b, e);
  });
}

}  // namespace

const std::vector<Kernel>& copy_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"memcpy", Workload::Copy, 1, 0, false, false, false, cp_memcpy_k});
    if (hw_info().avx2) {
      v.push_back({"avx2", Workload::Copy, 1, 0, true, false, false, cp_avx2_k});
      v.push_back({"avx2_nt", Workload::Copy, 1, 0, true, false, false, cp_nt_k});
      v.push_back({"par_avx2_2t", Workload::Copy, 2, 0, true, false, true, cp_parallel_k});
      v.push_back({"par_avx2_4t", Workload::Copy, 4, 0, true, false, true, cp_parallel_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
