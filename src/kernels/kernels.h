// ACPE - workload descriptions, kernel registry, instance preparation/verification.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common.h"

namespace acpe {

enum class Workload : int { MatMul = 0, Reduce, Transpose, Sort, Conv, Stencil, Copy, Count };
constexpr int WCOUNT = static_cast<int>(Workload::Count);

inline int wi(Workload w) { return static_cast<int>(w); }

struct Problem {
  Workload w = Workload::MatMul;
  size_t n = 0;  // primary dimension (rows / elements / bytes for Copy)
  size_t m = 0;  // matmul inner dim
  size_t k = 0;  // matmul cols / conv taps
  bool operator==(const Problem& o) const {
    return w == o.w && n == o.n && m == o.m && k == o.k;
  }
};

using KernelFn = void (*)(const Problem&, const void* a, const void* b, void* c,
                          int threads, int tile);

struct Kernel {
  std::string id;
  Workload w;
  int threads;
  int tile;
  bool simd;
  bool blocked;
  bool parallel;
  KernelFn fn;
};

const char* workload_name(Workload w);
const std::vector<Kernel>& kernel_list(Workload w);
const Kernel* find_kernel(Workload w, const std::string& id);
std::string problem_label(const Problem& p);

// ---- buffers / driver -----------------------------------------------------
struct Instance {
  Problem p;
  AlignedBuffer a, b, c, ref;
  float* af() const { return a.as<float>(); }
  float* bf() const { return b.as<float>(); }
  float* cf() const { return c.as<float>(); }
  float* rf() const { return ref.as<float>(); }
  double* ad() const { return a.as<double>(); }
  double* cd() const { return c.as<double>(); }
  uint32_t* au() const { return a.as<uint32_t>(); }
  uint32_t* bu() const { return b.as<uint32_t>(); }
  uint32_t* cu() const { return c.as<uint32_t>(); }
  uint32_t* ru() const { return ref.as<uint32_t>(); }
};

size_t footprint_bytes(const Problem& p);   // sum of all allocated buffers
double logical_bytes(const Problem& p);     // minimal unavoidable data traffic
double work_units(const Problem& p);        // flops for matmul/conv/stencil, elements otherwise
size_t output_bytes(const Problem& p);

void prepare(Instance& inst, uint64_t seed);
void release_instance(Instance& inst);
// Returns true on success. max_err is relative (or exact flag for integer kernels).
bool verify_instance(const Instance& inst, double* max_err, std::string* msg);

}  // namespace acpe
