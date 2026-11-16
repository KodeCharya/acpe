// ACPE - hardware capability profiler (CPUID + sysfs + /proc).
#pragma once

#include <cstddef>
#include <string>

namespace acpe {

struct CacheInfo {
  size_t l1d = 0;
  size_t l1i = 0;
  size_t l2 = 0;
  size_t l3 = 0;
  size_t line = 64;
};

struct HwInfo {
  std::string vendor;
  std::string model;
  int family = 0, model_id = 0, stepping = 0;
  int physical_cores = 0, logical_cores = 0;
  CacheInfo cache;
  bool sse2 = false, sse42 = false, avx = false, avx2 = false, fma = false;
  bool os_avx_state = false;
  long ram_total_kb = 0, ram_avail_kb = 0;
  size_t page_size = 4096;
  std::string compiler;
  std::string cxx_std;
  std::string build_flags;
  std::string build_type;
  std::string governor;
  double cpu_max_mhz = 0, cpu_cur_mhz = 0;
  std::string kernel;
  std::string timestamp;

  std::string json() const;
  std::string text() const;
};

// Detect once, cached.
const HwInfo& hw_info();

}  // namespace acpe
