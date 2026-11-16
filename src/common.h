// ACPE - common utilities: monotonic timing, RSS, RNG, aligned buffers.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace acpe {

// Monotonic high-resolution wall clock (CLOCK_MONOTONIC via steady_clock).
inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// ---- process memory (peak RSS, current RSS) -------------------------------
struct MemStat {
  long rss_kb = -1;
  long peak_kb = -1;
};

MemStat read_mem_stat();

// ---- reproducible RNG (splitmix64) ---------------------------------------
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

// ---- aligned allocation (64-byte) ---------------------------------------
inline void* aligned_alloc_bytes(size_t bytes, size_t align = 64) {
  if (bytes == 0) bytes = align;
  size_t rounded = ((bytes + align - 1) / align) * align;
  void* p = nullptr;
  if (posix_memalign(&p, align, rounded) != 0) return nullptr;
  return p;
}

struct AlignedBuffer {
  void* ptr = nullptr;
  size_t bytes = 0;
  AlignedBuffer() = default;
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
  AlignedBuffer(AlignedBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~AlignedBuffer() { reset(); }
  void reset() {
    if (ptr) std::free(ptr);
    ptr = nullptr;
    bytes = 0;
  }
  bool alloc(size_t b) {
    reset();
    ptr = aligned_alloc_bytes(b);
    bytes = ptr ? b : 0;
    return ptr != nullptr;
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

// Human-readable size.
inline std::string human_bytes(double b) {
  const char* u[] = {"B", "KiB", "MiB", "GiB"};
  int i = 0;
  while (b >= 1024.0 && i < 3) {
    b /= 1024.0;
    ++i;
  }
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.2f %s", b, u[i]);
  return buf;
}

inline double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  double pos = p * (sorted.size() - 1);
  size_t lo = static_cast<size_t>(pos);
  size_t hi = std::min(lo + 1, sorted.size() - 1);
  double frac = pos - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return percentile_sorted(v, 0.5);
}

inline double mean(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0;
  for (double x : v) s += x;
  return s / v.size();
}

inline double stdev(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  double m = mean(v), s = 0;
  for (double x : v) s += (x - m) * (x - m);
  return std::sqrt(s / (v.size() - 1));
}

std::string env_timestamp();
std::string read_file_trim(const std::string& path);

}  // namespace acpe
