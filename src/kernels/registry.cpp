// ACPE - kernel registry and workload drivers (allocation, reference, verification).
#include <cmath>
#include <cstring>
#include <limits>

#include "kernels.h"

namespace acpe {

const std::vector<Kernel>& mm_kernel_list();
const std::vector<Kernel>& reduce_kernel_list();
const std::vector<Kernel>& transpose_kernel_list();
const std::vector<Kernel>& sort_kernel_list();
const std::vector<Kernel>& conv_kernel_list();
const std::vector<Kernel>& stencil_kernel_list();
const std::vector<Kernel>& copy_kernel_list();

const char* workload_name(Workload w) {
  switch (w) {
    case Workload::MatMul: return "matmul";
    case Workload::Reduce: return "reduce";
    case Workload::Transpose: return "transpose";
    case Workload::Sort: return "sort";
    case Workload::Conv: return "conv";
    case Workload::Stencil: return "stencil";
    case Workload::Copy: return "copy";
    default: return "?";
  }
}

const std::vector<Kernel>& kernel_list(Workload w) {
  switch (w) {
    case Workload::MatMul: return mm_kernel_list();
    case Workload::Reduce: return reduce_kernel_list();
    case Workload::Transpose: return transpose_kernel_list();
    case Workload::Sort: return sort_kernel_list();
    case Workload::Conv: return conv_kernel_list();
    case Workload::Stencil: return stencil_kernel_list();
    case Workload::Copy: return copy_kernel_list();
    default: {
      static const std::vector<Kernel> empty;
      return empty;
    }
  }
}

const Kernel* find_kernel(Workload w, const std::string& id) {
  for (const auto& k : kernel_list(w))
    if (id == k.id) return &k;
  return nullptr;
}

std::string problem_label(const Problem& p) {
  switch (p.w) {
    case Workload::MatMul:
      return std::string("matmul_n") + std::to_string(p.n);
    case Workload::Reduce: return "reduce_n" + std::to_string(p.n);
    case Workload::Transpose: return "transpose_n" + std::to_string(p.n);
    case Workload::Sort: return "sort_n" + std::to_string(p.n);
    case Workload::Conv: return "conv_n" + std::to_string(p.n);
    case Workload::Stencil: return "stencil_n" + std::to_string(p.n);
    case Workload::Copy: return "copy_bytes" + std::to_string(p.n);
    default: return "unknown";
  }
}

size_t footprint_bytes(const Problem& p) {
  switch (p.w) {
    case Workload::MatMul: return 4 * (p.n * p.m + p.m * p.k + 2 * p.n * p.k);
    case Workload::Reduce: return 8 * p.n + 64;
    case Workload::Transpose: return 12 * p.n * p.n;
    case Workload::Sort: return 16 * p.n;
    case Workload::Conv: return 4 * (p.n + 16 + 2 * p.n);
    case Workload::Stencil: return 12 * p.n * p.n;
    case Workload::Copy: return 2 * p.n;
    default: return 0;
  }
}

double logical_bytes(const Problem& p) {
  switch (p.w) {
    case Workload::MatMul: return 4.0 * (p.n * p.m + p.m * p.k + p.n * p.k);
    case Workload::Reduce: return 8.0 * p.n;
    case Workload::Transpose: return 8.0 * p.n * p.n;
    case Workload::Sort: return 8.0 * p.n;
    case Workload::Conv: return 4.0 * (p.n + p.n);
    case Workload::Stencil: return 8.0 * p.n * p.n;
    case Workload::Copy: return 2.0 * p.n;
    default: return 0;
  }
}

double work_units(const Problem& p) {
  switch (p.w) {
    case Workload::MatMul: return 2.0 * p.n * p.m * p.k;
    case Workload::Reduce: return static_cast<double>(p.n);
    case Workload::Transpose: return static_cast<double>(p.n * p.n);
    case Workload::Sort: return static_cast<double>(p.n);
    case Workload::Conv: return 2.0 * 15.0 * p.n;
    case Workload::Stencil: return 9.0 * p.n * p.n;
    case Workload::Copy: return static_cast<double>(p.n);
    default: return 0;
  }
}

static void fill_floats(float* p, size_t n, Rng& rng, float lo, float hi) {
  for (size_t i = 0; i < n; ++i)
    p[i] = lo + (hi - lo) * static_cast<float>(rng.uniform01());
}

void prepare(Instance& inst, uint64_t seed) {
  Rng rng(seed);
  const Problem& p = inst.p;
  switch (p.w) {
    case Workload::MatMul: {
      inst.a.alloc(4 * p.n * p.m);
      inst.b.alloc(4 * p.m * p.k);
      inst.c.alloc(4 * p.n * p.k);
      inst.ref.alloc(4 * p.n * p.k);
      fill_floats(inst.af(), p.n * p.m, rng, -1.f, 1.f);
      fill_floats(inst.bf(), p.m * p.k, rng, -1.f, 1.f);
      std::memset(inst.cf(), 0, 4 * p.n * p.k);
      double* refd = static_cast<double*>(std::calloc(p.n * p.k, sizeof(double)));
      for (size_t i = 0; i < p.n; ++i)
        for (size_t kk = 0; kk < p.m; ++kk) {
          const double a = inst.af()[i * p.m + kk];
          const float* brow = inst.bf() + kk * p.k;
          double* rrow = refd + i * p.k;
          for (size_t j = 0; j < p.k; ++j) rrow[j] += a * brow[j];
        }
      for (size_t i = 0; i < p.n * p.k; ++i)
        inst.rf()[i] = static_cast<float>(refd[i]);
      std::free(refd);
      break;
    }
    case Workload::Reduce: {
      inst.a.alloc(8 * p.n);
      inst.c.alloc(8);
      inst.ref.alloc(8);
      double* a = inst.ad();
      for (size_t i = 0; i < p.n; ++i) a[i] = rng.uniform01();
      double s = 0;
      for (size_t i = 0; i < p.n; ++i) s += a[i];
      *inst.cd() = 0.0;
      *inst.ref.as<double>() = s;
      break;
    }
    case Workload::Transpose: {
      inst.a.alloc(4 * p.n * p.n);
      inst.c.alloc(4 * p.n * p.n);
      inst.ref.alloc(4 * p.n * p.n);
      fill_floats(inst.af(), p.n * p.n, rng, -1.f, 1.f);
      std::memset(inst.cf(), 0, 4 * p.n * p.n);
      for (size_t i = 0; i < p.n; ++i)
        for (size_t j = 0; j < p.n; ++j) inst.rf()[j * p.n + i] = inst.af()[i * p.n + j];
      break;
    }
    case Workload::Sort: {
      inst.a.alloc(4 * p.n);
      inst.b.alloc(4 * p.n);
      inst.c.alloc(4 * p.n);
      inst.ref.alloc(4 * p.n);
      uint32_t* a = inst.au();
      for (size_t i = 0; i < p.n; ++i) a[i] = static_cast<uint32_t>(rng.next());
      std::memset(inst.bu(), 0, 4 * p.n);
      std::memcpy(inst.cu(), a, 4 * p.n);
      std::memcpy(inst.ru(), a, 4 * p.n);
      std::sort(inst.ru(), inst.ru() + p.n);
      break;
    }
    case Workload::Conv: {
      inst.a.alloc(4 * (p.n + 16));
      inst.b.alloc(4 * 16);
      inst.c.alloc(4 * p.n);
      inst.ref.alloc(4 * p.n);
      float* a = inst.af();
      std::memset(a, 0, 4 * (p.n + 16));
      fill_floats(a + 7, p.n, rng, -1.f, 1.f);
      // Smooth 15-tap kernel, normalized.
      float* ker = inst.bf();
      double sum = 0;
      for (int t = 0; t < 15; ++t) {
        ker[t] = static_cast<float>(std::exp(-(t - 7.0) * (t - 7.0) / 8.0));
        sum += ker[t];
      }
      for (int t = 0; t < 15; ++t) ker[t] = static_cast<float>(ker[t] / sum);
      for (int t = 15; t < 16; ++t) ker[t] = 0.f;
      for (size_t i = 0; i < p.n; ++i) {
        double s = 0;
        for (int t = 0; t < 15; ++t) s += static_cast<double>(a[i + t]) * ker[t];
        inst.rf()[i] = static_cast<float>(s);
      }
      break;
    }
    case Workload::Stencil: {
      inst.a.alloc(4 * p.n * p.n);
      inst.c.alloc(4 * p.n * p.n);
      inst.ref.alloc(4 * p.n * p.n);
      fill_floats(inst.af(), p.n * p.n, rng, 0.f, 1.f);
      std::memset(inst.cf(), 0, 4 * p.n * p.n);
      float* r = inst.rf();
      std::memset(r, 0, 4 * p.n * p.n);
      const size_t n = p.n;
      for (size_t i = 1; i + 1 < n; ++i)
        for (size_t j = 1; j + 1 < n; ++j) {
          double v = 0.5 * inst.af()[i * n + j] +
                     0.125 * (inst.af()[(i - 1) * n + j] + inst.af()[(i + 1) * n + j] +
                              inst.af()[i * n + j - 1] + inst.af()[i * n + j + 1]) +
                     0.0625 * (inst.af()[(i - 1) * n + j - 1] + inst.af()[(i - 1) * n + j + 1] +
                               inst.af()[(i + 1) * n + j - 1] + inst.af()[(i + 1) * n + j + 1]);
          r[i * n + j] = static_cast<float>(v);
        }
      break;
    }
    case Workload::Copy: {
      inst.a.alloc(p.n);
      inst.c.alloc(p.n);
      unsigned char* a = static_cast<unsigned char*>(inst.a.ptr);
      for (size_t i = 0; i < p.n; i += 8) {
        uint64_t v = rng.next();
        size_t rem = std::min<size_t>(8, p.n - i);
        std::memcpy(a + i, &v, rem);
      }
      std::memset(inst.c.ptr, 0xff, p.n);
      break;
    }
    default: break;
  }
}

void release_instance(Instance& inst) {
  inst.a.reset();
  inst.b.reset();
  inst.c.reset();
  inst.ref.reset();
}

static bool float_close(const float* got, const float* ref, size_t n, double tol,
                        double* max_err, std::string* msg) {
  double max_abs_ref = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) {
      if (msg) *msg = "non-finite output at index " + std::to_string(i);
      return false;
    }
    double ar = std::fabs(static_cast<double>(ref[i]));
    if (ar > max_abs_ref) max_abs_ref = ar;
  }
  double scale = max_abs_ref > 1e-30 ? max_abs_ref : 1.0;
  double worst = 0;
  size_t worst_i = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    if (d > worst) {
      worst = d;
      worst_i = i;
    }
  }
  *max_err = worst / scale;
  if (*max_err > tol) {
    if (msg)
      *msg = "max relative error " + std::to_string(*max_err) + " > " + std::to_string(tol) +
             " at index " + std::to_string(worst_i);
    return false;
  }
  return true;
}

bool verify_instance(const Instance& inst, double* max_err, std::string* msg) {
  const Problem& p = inst.p;
  *max_err = 0;
  switch (p.w) {
    case Workload::MatMul:
      return float_close(inst.cf(), inst.rf(), p.n * p.k, 3e-4, max_err, msg);
    case Workload::Reduce: {
      double got = *inst.cd(), ref = *inst.ref.as<double>();
      if (!std::isfinite(got)) {
        if (msg) *msg = "non-finite reduction";
        return false;
      }
      *max_err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
      if (*max_err > 1e-9) {
        if (msg) *msg = "reduction error " + std::to_string(*max_err);
        return false;
      }
      return true;
    }
    case Workload::Transpose:
      return float_close(inst.cf(), inst.rf(), p.n * p.n, 0.0, max_err, msg);
    case Workload::Sort:
      if (std::memcmp(inst.cu(), inst.ru(), 4 * p.n) != 0) {
        if (msg) *msg = "sorted array mismatch";
        return false;
      }
      return true;
    case Workload::Conv:
      return float_close(inst.cf(), inst.rf(), p.n, 1e-4, max_err, msg);
    case Workload::Stencil:
      return float_close(inst.cf(), inst.rf(), p.n * p.n, 1e-5, max_err, msg);
    case Workload::Copy:
      if (std::memcmp(inst.a.ptr, inst.c.ptr, p.n) != 0) {
        if (msg) *msg = "copy mismatch";
        return false;
      }
      return true;
    default: return false;
  }
}

}  // namespace acpe
