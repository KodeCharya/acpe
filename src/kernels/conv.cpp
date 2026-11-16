// ACPE - 1D convolution kernels (15-tap, zero padded input).
#include <immintrin.h>

#include <cstring>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

constexpr int TAPS = 15;
constexpr int PAD = 7;

void conv_scalar(const float* in, const float* ker, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    float s = 0.f;
    for (int t = 0; t < TAPS; ++t) s += in[i + t] * ker[t];
    out[i] = s;
  }
}

void conv_gcc_auto(const float* in, const float* ker, float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = in[i] * ker[0];
  for (int t = 1; t < TAPS; ++t) {
    const float kt = ker[t];
    for (size_t i = 0; i < n; ++i) out[i] += in[i + t] * kt;
  }
}

void conv_blocked(const float* in, const float* ker, float* out, size_t n, size_t block) {
  for (size_t b = 0; b < n; b += block) {
    const size_t e = std::min(n, b + block);
    for (size_t i = b; i < e; ++i) out[i] = in[i] * ker[0];
    for (int t = 1; t < TAPS; ++t) {
      const float kt = ker[t];
      for (size_t i = b; i < e; ++i) out[i] = out[i] + in[i + t] * kt;
    }
  }
}

__attribute__((target("avx2,fma"))) void conv_avx2_range(const float* in, const float* ker,
                                                         float* out, size_t b, size_t e) {
  size_t i = b;
  for (; i + 8 <= e; i += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (int t = 0; t < TAPS; ++t)
      acc = _mm256_fmadd_ps(_mm256_set1_ps(ker[t]), _mm256_loadu_ps(in + i + t), acc);
    _mm256_storeu_ps(out + i, acc);
  }
  for (; i < e; ++i) {
    float s = 0.f;
    for (int t = 0; t < TAPS; ++t) s += in[i + t] * ker[t];
    out[i] = s;
  }
}

void conv_scalar_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  conv_scalar(static_cast<const float*>(a), static_cast<const float*>(b),
              static_cast<float*>(c), p.n);
}
void conv_gcc_auto_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  conv_gcc_auto(static_cast<const float*>(a), static_cast<const float*>(b),
                static_cast<float*>(c), p.n);
}
void conv_blocked_k(const Problem& p, const void* a, const void* b, void* c, int,
                    int tile) {
  conv_blocked(static_cast<const float*>(a), static_cast<const float*>(b),
               static_cast<float*>(c), p.n, tile <= 0 ? 4096 : static_cast<size_t>(tile));
}
void conv_avx2_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  conv_avx2_range(static_cast<const float*>(a), static_cast<const float*>(b),
                  static_cast<float*>(c), 0, p.n);
}
void conv_parallel_k(const Problem& p, const void* a, const void* b, void* c, int threads,
                     int) {
  parallel_for(threads, p.n, [&](size_t s, size_t e) {
    conv_avx2_range(static_cast<const float*>(a), static_cast<const float*>(b),
                    static_cast<float*>(c), s, e);
  });
}

}  // namespace

const std::vector<Kernel>& conv_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"scalar", Workload::Conv, 1, 0, false, false, false, conv_scalar_k});
    v.push_back({"compiler_auto", Workload::Conv, 1, 0, false, false, false,
                 conv_gcc_auto_k});
    v.push_back({"blocked_t1024", Workload::Conv, 1, 1024, false, true, false,
                 conv_blocked_k});
    v.push_back({"blocked_t4096", Workload::Conv, 1, 4096, false, true, false,
                 conv_blocked_k});
    if (hw_info().avx2 && hw_info().fma) {
      v.push_back({"avx2", Workload::Conv, 1, 0, true, false, false, conv_avx2_k});
      v.push_back({"par_avx2_2t", Workload::Conv, 2, 0, true, false, true,
                   conv_parallel_k});
      v.push_back({"par_avx2_4t", Workload::Conv, 4, 0, true, false, true,
                   conv_parallel_k});
    }
    return v;
  }();
  return list;
}

}  // namespace acpe
