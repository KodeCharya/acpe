// ACPE - measurement harness: warm-up, repeated reps, randomized order, raw CSV.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "kernels/kernels.h"

namespace acpe {

struct MeasureOptions {
  int reps = 21;
  int warmup = 3;
  double target_ns_per_rep = 1.5e6;
  int max_inner = 256;
  bool validate = true;
  uint64_t seed = 12345;
};

struct RawRow {
  std::string experiment;
  std::string session;
  Problem p;
  int pid = 0;
  std::string candidate;
  int threads = 0;
  int tile = 0;
  int simd = 0, blocked = 0, parallel = 0;
  int round = 0;
  int inner = 1;
  double time_ns = 0;
  double selection_ns = 0;
  double total_ns = 0;
  double predicted_ns = 0;
  long rss_kb = -1;
  long peak_kb = -1;
  int valid = 0;
  int post_valid = 0;
  double max_err = 0;
};

class RawSink {
 public:
  bool open(const std::string& path);
  void write(const RawRow& r);
  void close();
  bool is_open() const { return f_ != nullptr; }
  ~RawSink() { close(); }

 private:
  FILE* f_ = nullptr;
};

std::string csv_header();

struct MatrixRun {
  std::vector<RawRow> rows;
  int invalid_cases = 0;
};

// Runs every (problem, kernel) pair. Caller supplies per-problem kernel lists;
// kernel metadata (threads/tile) is used to invoke the implementation.
MatrixRun run_matrix(const std::string& experiment, const std::string& session,
                     const std::vector<Problem>& problems,
                     const std::vector<std::vector<Kernel>>& kernels,  // same length
                     const MeasureOptions& opt, RawSink* sink,
                     const std::string& notes);

class Selector;  // fwd

struct AdaptiveStrategy {
  std::string name;
  const Selector* selector = nullptr;
  int instance = 0;  // 0 = trained model instance, 1 = second instance (leak test)
};

struct AdaptiveRun {
  std::vector<RawRow> rows;
  int invalid_cases = 0;
};

AdaptiveRun run_adaptive(const std::string& experiment, const std::string& session,
                         const std::vector<Problem>& problems,
                         const std::vector<AdaptiveStrategy>& strategies,
                         const MeasureOptions& opt, RawSink* sink);

struct OverheadRow {
  std::string experiment, session;
  Problem p;
  std::string strategy, candidate;
  int calls = 0;
  double median_ns = 0, p95_ns = 0, mean_ns = 0, min_ns = 0;
};

// Measures selector decision latency only (no kernel execution).
std::vector<OverheadRow> measure_selection_overhead(
    const std::string& experiment, const std::string& session,
    const std::vector<Problem>& problems,
    const std::vector<AdaptiveStrategy>& strategies, int calls = 3000);

std::string overhead_header();

// Calibrate repetitions so each raw measurement is ~target_ns.
int calibrate_inner(const Instance& inst, const Kernel& k, double target_ns, int max_inner);

}  // namespace acpe
