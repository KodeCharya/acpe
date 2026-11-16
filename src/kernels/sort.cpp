// ACPE - uint32 sorting kernels: std::sort vs LSD radix vs parallel radix.
#include <array>
#include <barrier>
#include <cstring>
#include <memory>

#include "hardware.h"
#include "kernels.h"
#include "threadpool.h"

namespace acpe {
namespace {

void sort_std(const uint32_t* in, uint32_t* out, size_t n) {
  std::memcpy(out, in, n * sizeof(uint32_t));
  std::sort(out, out + n);
}

// Four 8-bit LSD passes: a->scratch, scratch->out, out->scratch, scratch->out.
void radix_serial(const uint32_t* in, uint32_t* scratch, uint32_t* out, size_t n) {
  std::array<uint64_t, 256> hist{};
  const uint32_t* src = in;
  uint32_t* dst = scratch;
  for (int pass = 0; pass < 4; ++pass) {
    hist.fill(0);
    const int shift = pass * 8;
    for (size_t i = 0; i < n; ++i) ++hist[(src[i] >> shift) & 0xff];
    size_t sum = 0;
    std::array<size_t, 256> off{};
    for (int d = 0; d < 256; ++d) {
      off[d] = sum;
      sum += hist[d];
    }
    for (size_t i = 0; i < n; ++i) {
      uint32_t v = src[i];
      dst[off[(v >> shift) & 0xff]++] = v;
    }
    src = dst;
    dst = (pass == 0) ? out : (pass == 1 ? scratch : (pass == 2 ? out : out));
  }
  // After pass 3 the sorted data is in `out`.
}

void radix_parallel(const uint32_t* in, uint32_t* scratch, uint32_t* out, size_t n,
                    int threads) {
  int nt = std::min(threads, pool_capacity());
  if (nt <= 1) {
    radix_serial(in, scratch, out, n);
    return;
  }
  std::vector<std::array<uint64_t, 256>> hist(static_cast<size_t>(nt));
  std::vector<std::array<size_t, 256>> off(static_cast<size_t>(nt));
  std::barrier bar(nt);
  const uint32_t* src = in;
  uint32_t* dst = scratch;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = pass * 8;
    parallel_region(nt, [&](int tid, int tnt) {
      size_t chunk = (n + tnt - 1) / tnt;
      size_t b = static_cast<size_t>(tid) * chunk;
      size_t e = std::min(n, b + chunk);
      hist[tid].fill(0);
      for (size_t i = b; i < e; ++i) ++hist[tid][(src[i] >> shift) & 0xff];
      bar.arrive_and_wait();
      // Global prefix plus preceding-thread counts gives this thread's cursor.
      size_t total = 0;
      std::array<size_t, 256> prefix{};
      for (int d = 0; d < 256; ++d) {
        prefix[d] = total;
        for (int t = 0; t < tnt; ++t) total += hist[t][d];
      }
      for (int d = 0; d < 256; ++d) {
        size_t o = prefix[d];
        for (int t = 0; t < tid; ++t) o += hist[t][d];
        off[tid][d] = o;
      }
      for (size_t i = b; i < e; ++i) {
        uint32_t v = src[i];
        dst[off[tid][(v >> shift) & 0xff]++] = v;
      }
      bar.arrive_and_wait();
    });
    src = dst;
    dst = (pass == 0) ? out : (pass == 1 ? scratch : (pass == 2 ? out : out));
  }
  // pass 0 -> scratch, pass 1 -> out, pass 2 -> scratch, pass 3 -> out
}

void sort_std_k(const Problem& p, const void* a, const void*, void* c, int, int) {
  sort_std(static_cast<const uint32_t*>(a), static_cast<uint32_t*>(c), p.n);
}
void radix_k(const Problem& p, const void* a, const void* b, void* c, int, int) {
  radix_serial(static_cast<const uint32_t*>(a), const_cast<uint32_t*>(static_cast<const uint32_t*>(b)),
               static_cast<uint32_t*>(c), p.n);
}
void radix_par_k(const Problem& p, const void* a, const void* b, void* c, int threads, int) {
  radix_parallel(static_cast<const uint32_t*>(a), const_cast<uint32_t*>(static_cast<const uint32_t*>(b)),
                 static_cast<uint32_t*>(c), p.n, threads);
}

}  // namespace

const std::vector<Kernel>& sort_kernel_list() {
  static const std::vector<Kernel> list = [] {
    std::vector<Kernel> v;
    v.push_back({"std_sort", Workload::Sort, 1, 0, false, false, false, sort_std_k});
    v.push_back({"radix", Workload::Sort, 1, 0, false, false, false, radix_k});
    v.push_back({"par_radix_2t", Workload::Sort, 2, 0, false, false, true, radix_par_k});
    v.push_back({"par_radix_4t", Workload::Sort, 4, 0, false, false, true, radix_par_k});
    return v;
  }();
  return list;
}

}  // namespace acpe
