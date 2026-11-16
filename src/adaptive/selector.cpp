#include "adaptive/selector.h"

#include <cmath>
#include <initializer_list>
#include <string>

namespace acpe {
namespace {

const Kernel* pick(Workload w, std::initializer_list<const char*> ids) {
  for (const char* id : ids)
    if (const Kernel* k = find_kernel(w, id)) return k;
  const auto& list = kernel_list(w);
  return list.empty() ? nullptr : &list.front();
}

class RuleSelector final : public Selector {
 public:
  Choice choose(const Problem& p) const override {
    const HwInfo& hw = hw_info();
    Choice ch;
    switch (p.w) {
      case Workload::MatMul: {
        const double flops = 2.0 * p.n * p.m * p.k;
        if (hw.avx2 && hw.fma) {
          if (p.n <= 64 || flops < 5e6) {
            ch.kernel = pick(p.w, {"avx2_ikj", "compiler_ikj"});
          } else {
            const bool t128 = p.k >= 64 && p.n >= 128;
            if (flops >= 2e8 && p.n >= 4) {
              ch.kernel = t128 ? pick(p.w, {"par_avx2_t128", "par_avx2_t64"})
                               : pick(p.w, {"par_avx2_t64"});
            } else if (flops >= 2e7 && p.n >= 2) {
              ch.kernel = t128 ? pick(p.w, {"par_avx2_t128_2t", "par_avx2_t64_2t"})
                               : pick(p.w, {"par_avx2_t64_2t"});
            } else {
              ch.kernel = t128 ? pick(p.w, {"blocked_avx2_t128", "blocked_avx2_t64"})
                               : pick(p.w, {"blocked_avx2_t64"});
            }
          }
        } else {
          ch.kernel = flops >= 2e7 ? pick(p.w, {"blocked_scalar_t64", "compiler_ikj"})
                                   : pick(p.w, {"compiler_ikj"});
        }
        break;
      }
      case Workload::Reduce: {
        if (hw.avx2) {
          if (p.n >= 2000000)
            ch.kernel = pick(p.w, {"par_avx2_4t", "avx2"});
          else
            ch.kernel = pick(p.w, {"avx2", "compiler_unroll4"});
        } else {
          ch.kernel = pick(p.w, {"compiler_unroll4", "scalar"});
        }
        break;
      }
      case Workload::Transpose: {
        if (hw.avx2) {
          if (p.n >= 1024)
            ch.kernel = pick(p.w, {"par_avx2_t32_4t", "blocked_avx2_t32"});
          else if (p.n >= 512)
            ch.kernel = pick(p.w, {"par_avx2_t32_2t", "blocked_avx2_t32"});
          else
            ch.kernel = pick(p.w, {"blocked_avx2_t32", "blocked_t32"});
        } else {
          ch.kernel = pick(p.w, {"blocked_t32", "naive"});
        }
        break;
      }
      case Workload::Sort: {
        if (p.n >= 2000000)
          ch.kernel = pick(p.w, {"par_radix_4t", "radix"});
        else if (p.n >= 300000)
          ch.kernel = pick(p.w, {"par_radix_2t", "radix"});
        else
          ch.kernel = pick(p.w, {"radix", "std_sort"});
        break;
      }
      case Workload::Conv: {
        if (hw.avx2 && hw.fma) {
          if (p.n >= 1000000)
            ch.kernel = pick(p.w, {"par_avx2_4t", "avx2"});
          else if (p.n >= 250000)
            ch.kernel = pick(p.w, {"par_avx2_2t", "avx2"});
          else
            ch.kernel = pick(p.w, {"avx2", "compiler_auto"});
        } else {
          ch.kernel = p.n >= 200000 ? pick(p.w, {"blocked_t1024", "compiler_auto"})
                                    : pick(p.w, {"compiler_auto", "scalar"});
        }
        break;
      }
      case Workload::Stencil: {
        if (hw.avx2) {
          if (p.n >= 1024)
            ch.kernel = pick(p.w, {"par_avx2_4t", "avx2"});
          else if (p.n >= 512)
            ch.kernel = pick(p.w, {"par_avx2_2t", "avx2"});
          else
            ch.kernel = pick(p.w, {"avx2", "blocked_t32"});
        } else {
          ch.kernel = p.n >= 512 ? pick(p.w, {"blocked_t32", "scalar"})
                                 : pick(p.w, {"scalar"});
        }
        break;
      }
      case Workload::Copy: {
        if (hw.avx2) {
          if (p.n >= 32u * 1024 * 1024)
            ch.kernel = pick(p.w, {"par_avx2_4t", "avx2"});
          else if (p.n >= hw.cache.l3)
            ch.kernel = pick(p.w, {"avx2_nt", "avx2"});
          else
            ch.kernel = pick(p.w, {"avx2", "memcpy"});
        } else {
          ch.kernel = pick(p.w, {"memcpy"});
        }
        break;
      }
      default: break;
    }
    return ch;
  }
  const char* name() const override { return "rule"; }
};

class ModelSelector final : public Selector {
 public:
  ModelSelector(const ModelSet& m, ModelKind kind) : models_(m), kind_(kind) {}
  Choice choose(const Problem& p) const override {
    Choice best;
    const auto& wm = models_.get(p.w);
    best.predicted_ns = 1e300;
    if (!wm.present) return best;
    const HwInfo& hw = hw_info();
    for (const auto& k : kernel_list(p.w)) {
      double f[NFEATURES];
      compute_features(p, k, hw, f);
      double logns = (kind_ == ModelKind::Linreg) ? wm.lin.predict(f) : wm.tree.predict(f);
      if (logns < -12) logns = -12;
      if (logns > 12) logns = 12;
      double ns = std::pow(10.0, logns);
      if (ns < best.predicted_ns) {
        best.predicted_ns = ns;
        best.kernel = &k;
      }
    }
    return best;
  }
  const char* name() const override {
    return kind_ == ModelKind::Linreg ? "linreg" : "tree";
  }

 private:
  const ModelSet& models_;
  ModelKind kind_;
};

}  // namespace

std::unique_ptr<Selector> make_rule_selector() {
  return std::make_unique<RuleSelector>();
}

std::unique_ptr<Selector> make_model_selector(const ModelSet& models, ModelKind kind) {
  return std::make_unique<ModelSelector>(models, kind);
}

}  // namespace acpe
