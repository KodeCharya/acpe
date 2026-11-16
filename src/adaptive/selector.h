// ACPE - strategy selectors: deterministic hardware rules and trained cost models.
#pragma once

#include <memory>

#include "adaptive/model.h"

namespace acpe {

struct Choice {
  const Kernel* kernel = nullptr;
  double predicted_ns = 0;
};

class Selector {
 public:
  virtual ~Selector() = default;
  virtual Choice choose(const Problem& p) const = 0;
  virtual const char* name() const = 0;
};

enum class ModelKind { Linreg, Tree };

std::unique_ptr<Selector> make_rule_selector();
std::unique_ptr<Selector> make_model_selector(const ModelSet& models, ModelKind kind);

}  // namespace acpe
