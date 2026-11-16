// ACPE - lightweight cost models: ridge linear regression and small CART tree.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "hardware.h"
#include "kernels/kernels.h"

namespace acpe {

constexpr int NFEATURES = 15;

void compute_features(const Problem& p, const Kernel& k, const HwInfo& hw, double* f);

struct TrainingSample {
  Problem p;
  std::string kernel_id;
  int threads = 1, tile = 0;
  int simd = 0, blocked = 0, parallel = 0;
  double time_ns = 0;
};

struct LinearModel {
  double ridge = 0.1;
  std::vector<double> mean, std, w;  // w has NFEATURES+1 entries (bias first)
  double predict(const double* f) const;
};

struct TreeNode {
  int left = -1, right = -1, feat = -1;
  double thr = 0, value = 0;
};

struct TreeModel {
  std::vector<TreeNode> nodes;
  double predict(const double* f) const;
};

struct WorkloadModel {
  bool present = false;
  LinearModel lin;
  TreeModel tree;
};

class ModelSet {
 public:
  static ModelSet train(const std::vector<TrainingSample>& samples, const HwInfo& hw);
  bool save(const std::string& path) const;
  bool load(const std::string& path);
  const WorkloadModel& get(Workload w) const { return models_[wi(w)]; }

 private:
  std::array<WorkloadModel, WCOUNT> models_{};
};

}  // namespace acpe
