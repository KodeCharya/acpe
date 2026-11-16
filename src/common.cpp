#include "common.h"

#include <ctime>

namespace acpe {

static long parse_status_kb(const char* key) {
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  size_t klen = std::strlen(key);
  long val = -1;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, key, klen) == 0 && line[klen] == ':') {
      val = std::strtol(line + klen + 1, nullptr, 10);
      break;
    }
  }
  std::fclose(f);
  return val;
}

MemStat read_mem_stat() {
  MemStat m;
  m.rss_kb = parse_status_kb("VmRSS");
  m.peak_kb = parse_status_kb("VmHWM");
  return m;
}

std::string env_timestamp() {
  std::time_t t = std::time(nullptr);
  std::tm tmv{};
  localtime_r(&t, &tmv);
  char buf[64];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S%z", &tmv);
  return buf;
}

std::string read_file_trim(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return "";
  char buf[4096];
  std::string out;
  while (std::fgets(buf, sizeof buf, f)) out += buf;
  std::fclose(f);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
    out.pop_back();
  return out;
}

}  // namespace acpe
