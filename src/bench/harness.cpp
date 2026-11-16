#include "bench/harness.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "adaptive/selector.h"
#include "common.h"

namespace acpe {

std::string csv_header() {
  return "experiment,session,workload,problem,pid,n,m,k,candidate,threads,tile,simd,"
         "blocked,parallel,round,inner,time_ns,selection_ns,total_ns,predicted_ns,rss_kb,"
         "peak_kb,valid,post_valid,max_err\n";
}

std::string overhead_header() {
  return "experiment,session,workload,problem,strategy,candidate,calls,median_ns,p95_ns,"
         "mean_ns,min_ns\n";
}

bool RawSink::open(const std::string& path) {
  close();
  f_ = std::fopen(path.c_str(), "w");
  if (!f_) return false;
  std::fputs(csv_header().c_str(), f_);
  return true;
}

void RawSink::write(const RawRow& r) {
  if (!f_) return;
  std::fprintf(f_,
               "%s,%s,%s,%s,%d,%zu,%zu,%zu,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%ld,"
               "%ld,%d,%d,%.6e\n",
               r.experiment.c_str(), r.session.c_str(), workload_name(r.p.w),
               problem_label(r.p).c_str(), r.pid, r.p.n, r.p.m, r.p.k,
               r.candidate.c_str(), r.threads, r.tile, r.simd, r.blocked, r.parallel,
               r.round, r.inner, r.time_ns, r.selection_ns, r.total_ns, r.predicted_ns,
               r.rss_kb, r.peak_kb, r.valid, r.post_valid, r.max_err);
}

void RawSink::close() {
  if (f_) std::fclose(f_);
  f_ = nullptr;
}

int calibrate_inner(const Instance& inst, const Kernel& k, double target_ns, int max_inner) {
  double best = 1e18;
  for (int t = 0; t < 2; ++t) {
    uint64_t a = now_ns();
    k.fn(inst.p, inst.a.ptr, inst.b.ptr, inst.c.ptr, k.threads, k.tile);
    uint64_t b = now_ns();
    best = std::min(best, static_cast<double>(b - a));
  }
  if (best < 1) best = 1;
  int inner = static_cast<int>(target_ns / best);
  if (inner < 1) inner = 1;
  if (inner > max_inner) inner = max_inner;
  return inner;
}

MatrixRun run_matrix(const std::string& experiment, const std::string& session,
                     const std::vector<Problem>& problems,
                     const std::vector<std::vector<Kernel>>& kernels,
                     const MeasureOptions& opt, RawSink* sink, const std::string& notes) {
  MatrixRun out;
  if (problems.size() != kernels.size()) return out;
  Rng root(opt.seed ^ 0x9e3779b97f4a7c15ULL);
  std::vector<size_t> porder(problems.size());
  std::iota(porder.begin(), porder.end(), 0);
  for (size_t i = porder.size(); i > 1; --i) std::swap(porder[i - 1], porder[root.below(i)]);

  for (size_t pi : porder) {
    const Problem& p = problems[pi];
    const size_t row_start = out.rows.size();
    Instance inst;
    inst.p = p;
    prepare(inst, opt.seed + 0xabc000 + pi * 7919);
    if (notes.size()) {
      // notes are carried in the manifest; no per-row noise.
    }
    struct Case {
      Kernel k;
      int inner = 1;
      bool valid = false;
      double max_err = 0;
      std::string msg;
    };
    std::vector<Case> cases;
    cases.reserve(kernels[pi].size());
    for (const auto& k : kernels[pi]) {
      Case c;
      c.k = k;
      if (opt.validate) {
        std::memset(inst.c.ptr, 0, inst.c.bytes);
        k.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, k.threads, k.tile);
        c.valid = verify_instance(inst, &c.max_err, &c.msg);
      } else {
        c.valid = true;
      }
      for (int w = 0; w < opt.warmup; ++w)
        k.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, k.threads, k.tile);
      c.inner = calibrate_inner(inst, k, opt.target_ns_per_rep, opt.max_inner);
      cases.push_back(std::move(c));
    }

    for (int round = 0; round < opt.reps; ++round) {
      std::vector<size_t> order(cases.size());
      std::iota(order.begin(), order.end(), 0);
      Rng rng(opt.seed ^ (0x51ed2701ULL * (pi + 1)) ^ (0x9e3779b9ULL * (round + 1)));
      for (size_t i = order.size(); i > 1; --i)
        std::swap(order[i - 1], order[rng.below(i)]);
      for (size_t idx : order) {
        Case& c = cases[idx];
        const uint64_t t0 = now_ns();
        for (int it = 0; it < c.inner; ++it)
          c.k.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, c.k.threads, c.k.tile);
        const uint64_t t1 = now_ns();
        MemStat ms = read_mem_stat();
        RawRow r;
        r.experiment = experiment;
        r.session = session;
        r.p = p;
        r.pid = static_cast<int>(pi);
        r.candidate = c.k.id;
        r.threads = c.k.threads;
        r.tile = c.k.tile;
        r.simd = c.k.simd ? 1 : 0;
        r.blocked = c.k.blocked ? 1 : 0;
        r.parallel = c.k.parallel ? 1 : 0;
        r.round = round;
        r.inner = c.inner;
        r.time_ns = static_cast<double>(t1 - t0) / c.inner;
        r.rss_kb = ms.rss_kb;
        r.peak_kb = ms.peak_kb;
        r.valid = c.valid ? 1 : 0;
        r.max_err = c.max_err;
        out.rows.push_back(r);
      }
    }

    // Post-run re-verification catches accumulation / corruption bugs.
    for (auto& c : cases) {
      std::memset(inst.c.ptr, 0, inst.c.bytes);
      c.k.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, c.k.threads, c.k.tile);
      double err = 0;
      std::string msg;
      bool ok = verify_instance(inst, &err, &msg);
      for (size_t ri = row_start; ri < out.rows.size(); ++ri) {
        auto& r = out.rows[ri];
        if (r.candidate != c.k.id) continue;
        r.post_valid = ok ? 1 : 0;
      }
      if (!ok) {
        ++out.invalid_cases;
        std::printf("POST-VERIFY FAIL %s %s: %s\n", problem_label(p).c_str(), c.k.id.c_str(),
                    msg.c_str());
      }
    }
    if (sink)
      for (size_t ri = row_start; ri < out.rows.size(); ++ri) sink->write(out.rows[ri]);
    release_instance(inst);
  }
  return out;
}

AdaptiveRun run_adaptive(const std::string& experiment, const std::string& session,
                         const std::vector<Problem>& problems,
                         const std::vector<AdaptiveStrategy>& strategies,
                         const MeasureOptions& opt, RawSink* sink) {
  AdaptiveRun out;
  for (size_t pi = 0; pi < problems.size(); ++pi) {
    const Problem& p = problems[pi];
    const size_t row_start = out.rows.size();
    Instance inst;
    inst.p = p;
    prepare(inst, opt.seed + 0xabc000 + pi * 7919);
    struct ACase {
      const AdaptiveStrategy* s;
      Choice choice;
      int inner = 1;
      bool valid = false;
      double max_err = 0;
    };
    std::vector<ACase> cases;
    for (const auto& s : strategies) {
      ACase c;
      c.s = &s;
      c.choice = s.selector->choose(p);
      if (!c.choice.kernel) {
        std::printf("ERROR: selector %s returned null for %s\n", s.name.c_str(),
                    problem_label(p).c_str());
        continue;
      }
      if (opt.validate) {
        std::memset(inst.c.ptr, 0, inst.c.bytes);
        c.choice.kernel->fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr,
                            c.choice.kernel->threads, c.choice.kernel->tile);
        c.valid = verify_instance(inst, &c.max_err, nullptr);
      } else {
        c.valid = true;
      }
      for (int w = 0; w < opt.warmup; ++w)
        c.choice.kernel->fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr,
                            c.choice.kernel->threads, c.choice.kernel->tile);
      c.inner = calibrate_inner(inst, *c.choice.kernel, opt.target_ns_per_rep, opt.max_inner);
      cases.push_back(c);
    }
    for (int round = 0; round < opt.reps; ++round) {
      std::vector<size_t> order(cases.size());
      std::iota(order.begin(), order.end(), 0);
      Rng rng(opt.seed ^ (0x2545f491ULL * (pi + 3)) ^ (0x9e3779b9ULL * (round + 1)));
      for (size_t i = order.size(); i > 1; --i)
        std::swap(order[i - 1], order[rng.below(i)]);
      for (size_t idx : order) {
        ACase& c = cases[idx];
        const uint64_t t0 = now_ns();
        Choice ch = c.s->selector->choose(p);
        const uint64_t t1 = now_ns();
        for (int it = 0; it < c.inner; ++it)
          c.choice.kernel->fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr,
                              c.choice.kernel->threads, c.choice.kernel->tile);
        const uint64_t t2 = now_ns();
        MemStat ms = read_mem_stat();
        RawRow r;
        r.experiment = experiment;
        r.session = session;
        r.p = p;
        r.pid = static_cast<int>(pi);
        r.candidate = c.choice.kernel->id;
        r.threads = c.choice.kernel->threads;
        r.tile = c.choice.kernel->tile;
        r.simd = c.choice.kernel->simd ? 1 : 0;
        r.blocked = c.choice.kernel->blocked ? 1 : 0;
        r.parallel = c.choice.kernel->parallel ? 1 : 0;
        r.round = round;
        r.inner = c.inner;
        r.selection_ns = static_cast<double>(t1 - t0);
        r.time_ns = static_cast<double>(t2 - t1) / c.inner;
        r.total_ns = r.time_ns + r.selection_ns;
        r.predicted_ns = ch.predicted_ns;
        r.rss_kb = ms.rss_kb;
        r.peak_kb = ms.peak_kb;
        r.valid = c.valid ? 1 : 0;
        r.post_valid = c.valid ? 1 : 0;
        r.max_err = c.max_err;
        r.experiment = experiment + "/" + c.s->name;
        out.rows.push_back(r);
      }
    }
    for (auto& c : cases) {
      double err = 0;
      std::memset(inst.c.ptr, 0, inst.c.bytes);
      c.choice.kernel->fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr,
                          c.choice.kernel->threads, c.choice.kernel->tile);
      bool ok = verify_instance(inst, &err, nullptr);
      const std::string expname = experiment + "/" + c.s->name;
      for (size_t ri = row_start; ri < out.rows.size(); ++ri) {
        auto& r = out.rows[ri];
        if (r.experiment == expname) r.post_valid = ok ? 1 : 0;
      }
      if (!ok) ++out.invalid_cases;
    }
    if (sink)
      for (size_t ri = row_start; ri < out.rows.size(); ++ri) sink->write(out.rows[ri]);
    release_instance(inst);
  }
  return out;
}

std::vector<OverheadRow> measure_selection_overhead(
    const std::string& experiment, const std::string& session,
    const std::vector<Problem>& problems,
    const std::vector<AdaptiveStrategy>& strategies, int calls) {
  std::vector<OverheadRow> rows;
  for (const auto& p : problems) {
    for (const auto& s : strategies) {
      std::vector<double> lat;
      lat.reserve(calls);
      volatile double sink = 0;
      Choice chosen = s.selector->choose(p);
      for (int i = 0; i < calls; ++i) {
        uint64_t t0 = now_ns();
        Choice c = s.selector->choose(p);
        uint64_t t1 = now_ns();
        lat.push_back(static_cast<double>(t1 - t0));
        sink += c.predicted_ns;
      }
      (void)sink;
      std::sort(lat.begin(), lat.end());
      OverheadRow r;
      r.experiment = experiment;
      r.session = session;
      r.p = p;
      r.strategy = s.name;
      r.candidate = chosen.kernel ? chosen.kernel->id : "?";
      r.calls = calls;
      r.median_ns = percentile_sorted(lat, 0.5);
      r.p95_ns = percentile_sorted(lat, 0.95);
      r.mean_ns = mean(lat);
      r.min_ns = lat.empty() ? 0 : lat.front();
      rows.push_back(r);
    }
  }
  return rows;
}

}  // namespace acpe
