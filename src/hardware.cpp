#include "hardware.h"

#include <cpuid.h>
#include <unistd.h>

#include "acpe_build_config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#include "common.h"

namespace acpe {

#ifndef ACPE_BUILD_FLAGS
#define ACPE_BUILD_FLAGS "unknown"
#endif
#ifndef ACPE_BUILD_TYPE
#define ACPE_BUILD_TYPE "unknown"
#endif
#ifndef ACPE_CXX_STD
#define ACPE_CXX_STD "unknown"
#endif

static std::string cpuinfo_field(const char* key) {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind(key, 0) == 0) {
      auto pos = line.find(':');
      if (pos != std::string::npos) {
        std::string v = line.substr(pos + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        return v;
      }
    }
  }
  return "";
}

static long meminfo_kb(const char* key) {
  std::ifstream f("/proc/meminfo");
  std::string line;
  size_t n = std::strlen(key);
  while (std::getline(f, line)) {
    if (line.rfind(key, 0) == 0) {
      return std::strtol(line.c_str() + n + 1, nullptr, 10);
    }
  }
  return 0;
}

static void cache_from_cpuid(CacheInfo& c) {
  unsigned eax, ebx, ecx, edx;
  for (unsigned leaf = 0; leaf < 16; ++leaf) {
    if (!__get_cpuid_count(4, leaf, &eax, &ebx, &ecx, &edx)) break;
    unsigned type = eax & 0x1f;
    if (type == 0) break;
    unsigned level = (eax >> 5) & 0x7;
    unsigned ways = ((ebx >> 22) & 0x3ff) + 1;
    unsigned parts = ((ebx >> 12) & 0x3ff) + 1;
    unsigned line = (ebx & 0xfff) + 1;
    unsigned sets = ecx + 1;
    size_t size = static_cast<size_t>(ways) * parts * line * sets;
    if (level == 1 && (type == 1)) c.l1d = size;
    if (level == 1 && (type == 2)) c.l1i = size;
    if (level == 2 && (type == 3)) c.l2 = size;
    if (level == 3 && (type == 3)) c.l3 = size;
    if (line) c.line = line;
  }
}

static size_t cache_sysfs_kb(int idx) {
  std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
  std::string lvl = read_file_trim(base + "/level");
  std::string typ = read_file_trim(base + "/type");
  std::string sz = read_file_trim(base + "/size");
  (void)lvl;
  (void)typ;
  if (sz.empty()) return 0;
  char* end = nullptr;
  double v = std::strtod(sz.c_str(), &end);
  if (end && (*end == 'K' || *end == 'k')) return static_cast<size_t>(v * 1024);
  if (end && (*end == 'M' || *end == 'm')) return static_cast<size_t>(v * 1024 * 1024);
  return static_cast<size_t>(v);
}

static int count_physical_cores() {
  // Unique (physical id, core id) pairs from /proc/cpuinfo.
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  std::vector<std::pair<int, int>> pairs;
  int phys = -1, core = -1;
  while (std::getline(f, line)) {
    if (line.rfind("physical id", 0) == 0) {
      auto p = line.find(':');
      if (p != std::string::npos) phys = std::atoi(line.c_str() + p + 1);
    } else if (line.rfind("core id", 0) == 0) {
      auto p = line.find(':');
      if (p != std::string::npos) core = std::atoi(line.c_str() + p + 1);
    } else if (line.empty()) {
      if (core >= 0) pairs.push_back({phys, core});
      phys = core = -1;
    }
  }
  if (core >= 0) pairs.push_back({phys, core});
  if (pairs.empty()) return 0;
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  return static_cast<int>(pairs.size());
}

static HwInfo detect() {
  HwInfo h;
  unsigned eax, ebx, ecx, edx;
  __cpuid(0, eax, ebx, ecx, edx);
  char vendor[13] = {0};
  std::memcpy(vendor, &ebx, 4);
  std::memcpy(vendor + 4, &edx, 4);
  std::memcpy(vendor + 8, &ecx, 4);
  h.vendor = vendor;

  __cpuid(1, eax, ebx, ecx, edx);
  h.family = (eax >> 8) & 0xf;
  if (h.family == 0xf) h.family += (eax >> 20) & 0xff;
  h.model_id = (eax >> 4) & 0xf;
  if (h.family >= 6) h.model_id += ((eax >> 16) & 0xf) << 4;
  h.stepping = eax & 0xf;
  h.sse2 = (edx >> 26) & 1;
  h.sse42 = (ecx >> 20) & 1;
  h.avx = (ecx >> 28) & 1;
  h.fma = (ecx >> 12) & 1;
  h.os_avx_state = (ecx >> 27) & 1;

  unsigned max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf >= 7) {
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    bool avx2 = (ebx >> 5) & 1;
    // OS must have enabled XSAVE for YMM state.
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    if (h.os_avx_state) {
      __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
      h.os_avx_state = (xcr0_lo & 0x6) == 0x6;
    }
    h.avx2 = avx2 && h.os_avx_state;
    h.fma = h.fma && h.os_avx_state;
    h.avx = h.avx && h.os_avx_state;
  }

  h.model = cpuinfo_field("model name");
  if (h.model.empty()) h.model = "unknown";
  h.logical_cores = static_cast<int>(std::thread::hardware_concurrency());
  h.physical_cores = count_physical_cores();
  if (h.physical_cores <= 0) h.physical_cores = h.logical_cores;

  cache_from_cpuid(h.cache);
  // sysfs is authoritative when present.
  size_t i0 = cache_sysfs_kb(0), i1 = cache_sysfs_kb(1), i2 = cache_sysfs_kb(2),
         i3 = cache_sysfs_kb(3);
  if (i0) h.cache.l1d = i0;
  if (i1) h.cache.l1i = i1;
  if (i2) h.cache.l2 = i2;
  if (i3) h.cache.l3 = i3;

  h.ram_total_kb = meminfo_kb("MemTotal");
  h.ram_avail_kb = meminfo_kb("MemAvailable");
  h.page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  h.kernel = read_file_trim("/proc/sys/kernel/osrelease");
  h.governor = read_file_trim(
      "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
  std::string maxf = read_file_trim("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
  std::string curf = read_file_trim("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
  if (!maxf.empty()) h.cpu_max_mhz = std::atof(maxf.c_str()) / 1000.0;
  if (!curf.empty()) h.cpu_cur_mhz = std::atof(curf.c_str()) / 1000.0;

#if defined(__clang__)
  h.compiler = std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
  h.compiler = std::string("GCC ") + __VERSION__;
#else
  h.compiler = "unknown";
#endif
  h.cxx_std = ACPE_CXX_STD;
  h.build_flags = ACPE_BUILD_FLAGS;
  h.build_type = ACPE_BUILD_TYPE;
  h.timestamp = env_timestamp();
  return h;
}

const HwInfo& hw_info() {
  static HwInfo h = detect();
  return h;
}

static std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

std::string HwInfo::json() const {
  std::ostringstream o;
  o << "{\n";
  o << "  \"vendor\": \"" << esc(vendor) << "\",\n";
  o << "  \"model\": \"" << esc(model) << "\",\n";
  o << "  \"family\": " << family << ", \"model_id\": " << model_id
    << ", \"stepping\": " << stepping << ",\n";
  o << "  \"physical_cores\": " << physical_cores << ", \"logical_cores\": "
    << logical_cores << ",\n";
  o << "  \"cache_bytes\": {\"l1d\": " << cache.l1d << ", \"l1i\": " << cache.l1i
    << ", \"l2\": " << cache.l2 << ", \"l3\": " << cache.l3 << ", \"line\": "
    << cache.line << "},\n";
  o << "  \"isa\": {\"sse2\": " << (sse2 ? "true" : "false")
    << ", \"sse4.2\": " << (sse42 ? "true" : "false") << ", \"avx\": "
    << (avx ? "true" : "false") << ", \"avx2\": " << (avx2 ? "true" : "false")
    << ", \"fma\": " << (fma ? "true" : "false") << ", \"os_avx_state\": "
    << (os_avx_state ? "true" : "false") << "},\n";
  o << "  \"ram_total_kb\": " << ram_total_kb << ", \"ram_available_kb\": "
    << ram_avail_kb << ", \"page_size\": " << page_size << ",\n";
  o << "  \"compiler\": \"" << esc(compiler) << "\", \"cxx_std\": \"" << esc(cxx_std)
    << "\",\n";
  o << "  \"build_type\": \"" << esc(build_type) << "\",\n";
  o << "  \"build_flags\": \"" << esc(build_flags) << "\",\n";
  o << "  \"governor\": \"" << esc(governor) << "\", \"cpu_max_mhz\": " << cpu_max_mhz
    << ", \"cpu_cur_mhz\": " << cpu_cur_mhz << ",\n";
  o << "  \"kernel\": \"" << esc(kernel) << "\", \"timestamp\": \"" << esc(timestamp)
    << "\",\n";
  o << "  \"perf_counters_available\": false\n";
  o << "}\n";
  return o.str();
}

std::string HwInfo::text() const {
  std::ostringstream o;
  o << "CPU vendor/model : " << vendor << " / " << model << "\n";
  o << "Family/Model/Step: " << family << "/" << model_id << "/" << stepping << "\n";
  o << "Cores            : " << physical_cores << " physical, " << logical_cores
    << " logical\n";
  o << "L1d/L1i/L2/L3    : " << human_bytes((double)cache.l1d) << " / "
    << human_bytes((double)cache.l1i) << " / " << human_bytes((double)cache.l2)
    << " / " << human_bytes((double)cache.l3) << " (line " << cache.line << "B)\n";
  o << "ISA              : sse2=" << sse2 << " sse4.2=" << sse42 << " avx=" << avx
    << " avx2=" << avx2 << " fma=" << fma << "\n";
  o << "RAM total/avail  : " << human_bytes(ram_total_kb * 1024.0) << " / "
    << human_bytes(ram_avail_kb * 1024.0) << "\n";
  o << "Compiler         : " << compiler << " (" << cxx_std << ")\n";
  o << "Build            : " << build_type << " [" << build_flags << "]\n";
  o << "Governor / MHz   : " << governor << " / max " << cpu_max_mhz << ", cur "
    << cpu_cur_mhz << "\n";
  o << "Kernel           : " << kernel << "\n";
  o << "Timestamp        : " << timestamp << "\n";
  return o.str();
}

}  // namespace acpe
