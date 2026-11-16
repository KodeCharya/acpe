// ACPE - selector/model tests: round-trip, determinism, valid candidate choice.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "adaptive/model.h"
#include "adaptive/selector.h"
#include "kernels/kernels.h"

using namespace acpe;

int main() {
  const HwInfo& hw = hw_info();
  std::vector<TrainingSample> samples;
  struct PW {
    Workload w;
    size_t n;
  };
  std::vector<PW> problems;
  for (size_t n : {64, 128, 256, 512}) problems.push_back({Workload::MatMul, n});
  for (size_t n : {100000, 500000, 2000000, 8000000}) problems.push_back({Workload::Reduce, n});
  for (size_t n : {128, 256, 512, 1024}) problems.push_back({Workload::Transpose, n});
  for (size_t n : {100000, 500000, 2000000, 8000000}) problems.push_back({Workload::Sort, n});
  for (size_t n : {100000, 500000, 2000000, 8000000}) problems.push_back({Workload::Conv, n});
  for (size_t n : {128, 256, 512, 1024}) problems.push_back({Workload::Stencil, n});
  for (size_t n : {1u << 20, 8u << 20, 32u << 20, 64u << 20}) problems.push_back({Workload::Copy, n});

  for (const auto& pw : problems) {
    Problem p;
    p.w = pw.w;
    p.n = pw.n;
    p.m = p.k = pw.n;
    for (const auto& k : kernel_list(pw.w)) {
      TrainingSample s;
      s.p = p;
      s.kernel_id = k.id;
      s.threads = k.threads;
      s.tile = k.tile;
      s.simd = k.simd;
      s.blocked = k.blocked;
      s.parallel = k.parallel;
      double base = 1000.0 + work_units(p) * 0.001;
      s.time_ns = base * (k.threads > 1 ? 0.6 : 1.0) * (k.simd ? 0.5 : 1.0);
      samples.push_back(s);
    }
  }

  ModelSet ms = ModelSet::train(samples, hw);
  if (!ms.save("/tmp/opencode/acpe_model_test.txt")) {
    std::printf("FAIL: save\n");
    return 1;
  }
  ModelSet loaded;
  if (!loaded.load("/tmp/opencode/acpe_model_test.txt")) {
    std::printf("FAIL: load\n");
    return 1;
  }

  int fails = 0, checks = 0;
  Problem probe;
  probe.w = Workload::MatMul;
  probe.n = 200;
  probe.m = probe.k = 200;
  for (const auto& k : kernel_list(Workload::MatMul)) {
    double f1[NFEATURES], f2[NFEATURES];
    compute_features(probe, k, hw, f1);
    compute_features(probe, k, hw, f2);
    for (int i = 0; i < NFEATURES; ++i) {
      ++checks;
      if (!std::isfinite(f1[i])) {
        ++fails;
        std::printf("FAIL: non-finite feature %d\n", i);
      }
      if (f1[i] != f2[i]) {
        ++fails;
        std::printf("FAIL: non-deterministic feature\n");
      }
    }
    double a = ms.get(probe.w).lin.predict(f1);
    double b = loaded.get(probe.w).lin.predict(f2);
    ++checks;
    if (std::fabs(a - b) > 1e-9) {
      ++fails;
      std::printf("FAIL: model roundtrip %g vs %g\n", a, b);
    }
    ++checks;
    if (!std::isfinite(ms.get(probe.w).tree.predict(f1))) {
      ++fails;
      std::printf("FAIL: non-finite tree prediction\n");
    }
  }

  auto rule = make_rule_selector();
  auto lin = make_model_selector(loaded, ModelKind::Linreg);
  auto tree = make_model_selector(loaded, ModelKind::Tree);
  for (const auto& pw : problems) {
    Problem p;
    p.w = pw.w;
    p.n = pw.n;
    p.m = p.k = pw.n;
    for (Selector* s : {rule.get(), lin.get(), tree.get()}) {
      Choice c1 = s->choose(p);
      Choice c2 = s->choose(p);
      ++checks;
      if (!c1.kernel) {
        ++fails;
        std::printf("FAIL: %s null choice for %s\n", s->name(), problem_label(p).c_str());
        continue;
      }
      ++checks;
      if (c1.kernel->id != c2.kernel->id) {
        ++fails;
        std::printf("FAIL: non-deterministic choice %s\n", s->name());
      }
      ++checks;
      if (c1.kernel->w != p.w) {
        ++fails;
        std::printf("FAIL: wrong workload kernel %s\n", s->name());
      }
    }
  }
  std::printf("selector checks: %d checks, %d failures\n", checks, fails);
  return fails == 0 ? 0 : 1;
}
