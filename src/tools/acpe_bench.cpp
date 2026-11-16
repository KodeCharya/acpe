// ACPE - benchmark driver: hardware profile, training, evaluation, experiments E1-E10.
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "adaptive/model.h"
#include "adaptive/selector.h"
#include "bench/harness.h"
#include "common.h"
#include "hardware.h"
#include "kernels/kernels.h"

using namespace acpe;

namespace {

struct Args {
  std::string cmd;
  std::string out_dir = "results";
  std::string raw_dir = "results/raw";
  std::string session = "A";
  std::string model = "results/model.txt";
  std::string best_fixed = "results/best_fixed.txt";
  int reps = 21;
  int seed = 20261116;
};

std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::string cur;
  std::istringstream in(s);
  while (std::getline(in, cur, c)) out.push_back(cur);
  return out;
}

void ensure_dir(const std::string& path) {
  std::string cmd = "mkdir -p '" + path + "'";
  if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "warn: mkdir failed %s\n", path.c_str());
}

std::string read_loadavg() {
  std::string s = read_file_trim("/proc/loadavg");
  return s.empty() ? "unknown" : s;
}

long mem_available_kb() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, "MemAvailable:", 13) == 0) {
      v = std::strtol(line + 13, nullptr, 10);
      break;
    }
  }
  std::fclose(f);
  return v;
}

Problem P(Workload w, size_t n) {
  Problem p;
  p.w = w;
  p.n = n;
  p.m = n;
  p.k = n;
  return p;
}

std::vector<Problem> train_problems() {
  return {
      P(Workload::MatMul, 64),      P(Workload::MatMul, 128),
      P(Workload::MatMul, 256),     P(Workload::MatMul, 384),
      P(Workload::Reduce, 100000),  P(Workload::Reduce, 1000000),
      P(Workload::Reduce, 4000000), P(Workload::Reduce, 12000000),
      P(Workload::Transpose, 128),  P(Workload::Transpose, 256),
      P(Workload::Transpose, 512),  P(Workload::Transpose, 1024),
      P(Workload::Sort, 100000),    P(Workload::Sort, 1000000),
      P(Workload::Sort, 4000000),   P(Workload::Sort, 7000000),
      P(Workload::Conv, 100000),    P(Workload::Conv, 1000000),
      P(Workload::Conv, 5000000),   P(Workload::Conv, 12000000),
      P(Workload::Stencil, 128),    P(Workload::Stencil, 256),
      P(Workload::Stencil, 512),    P(Workload::Stencil, 1024),
      P(Workload::Copy, 1u << 20),  P(Workload::Copy, 8u << 20),
      P(Workload::Copy, 32u << 20), P(Workload::Copy, 64u << 20),
  };
}

std::vector<Problem> eval_problems() {
  return {
      P(Workload::MatMul, 96),       P(Workload::MatMul, 192),
      P(Workload::MatMul, 320),      P(Workload::MatMul, 512),
      P(Workload::Reduce, 250000),   P(Workload::Reduce, 2500000),
      P(Workload::Reduce, 8000000),  P(Workload::Reduce, 16000000),
      P(Workload::Transpose, 192),   P(Workload::Transpose, 384),
      P(Workload::Transpose, 768),   P(Workload::Transpose, 1536),
      P(Workload::Sort, 150000),     P(Workload::Sort, 1500000),
      P(Workload::Sort, 5000000),    P(Workload::Sort, 9000000),
      P(Workload::Conv, 150000),     P(Workload::Conv, 1500000),
      P(Workload::Conv, 6000000),    P(Workload::Conv, 14000000),
      P(Workload::Stencil, 192),     P(Workload::Stencil, 384),
      P(Workload::Stencil, 768),     P(Workload::Stencil, 1536),
      P(Workload::Copy, 3u << 19),   P(Workload::Copy, 12u << 20),
      P(Workload::Copy, 48u << 20),  P(Workload::Copy, 100u << 20),
  };
}

std::vector<std::vector<Kernel>> all_kernels(const std::vector<Problem>& ps) {
  std::vector<std::vector<Kernel>> out;
  for (const auto& p : ps) out.push_back(kernel_list(p.w));
  return out;
}

void write_manifest(const std::string& path, const std::string& experiment,
                    const std::string& description, const std::string& session,
                    const MeasureOptions& opt, const std::vector<Problem>& problems,
                    const std::vector<std::vector<Kernel>>& kernels,
                    const std::string& extra_json) {
  std::ofstream o(path);
  if (!o) return;
  const HwInfo& hw = hw_info();
  o << "{\n";
  o << "  \"experiment\": \"" << experiment << "\",\n";
  o << "  \"description\": \"" << description << "\",\n";
  o << "  \"session\": \"" << session << "\",\n";
  o << "  \"timestamp\": \"" << env_timestamp() << "\",\n";
  o << "  \"seed\": " << opt.seed << ", \"reps\": " << opt.reps
    << ", \"warmup\": " << opt.warmup << ", \"target_ns_per_rep\": "
    << opt.target_ns_per_rep << ", \"max_inner\": " << opt.max_inner << ",\n";
  o << "  \"hardware\": {\"model\": \"" << hw.model << "\", \"physical_cores\": "
    << hw.physical_cores << ", \"logical_cores\": " << hw.logical_cores
    << ", \"l1d\": " << hw.cache.l1d << ", \"l2\": " << hw.cache.l2 << ", \"l3\": "
    << hw.cache.l3 << ", \"avx2\": " << (hw.avx2 ? "true" : "false")
    << ", \"compiler\": \"" << hw.compiler << "\", \"build_flags\": \""
    << hw.build_flags << "\"},\n";
  o << "  \"environment\": {\"loadavg\": \"" << read_loadavg() << "\", \"cpu_cur_mhz\": "
    << hw.cpu_cur_mhz << ", \"ram_available_kb\": " << mem_available_kb() << "},\n";
  o << "  \"independent_variables\": [\"workload\", \"input_size\", \"kernel_variant\", "
       "\"thread_count\", \"tile_size\", \"memory_pressure\"],\n";
  o << "  \"dependent_variables\": [\"wall_time_ns\", \"median_ns\", \"p95_ns\", "
       "\"stddev_ns\", \"throughput\", \"peak_rss_kb\", \"max_rel_error\", "
       "\"selection_ns\"],\n";
  o << "  \"problems\": [\n";
  for (size_t i = 0; i < problems.size(); ++i) {
    const auto& p = problems[i];
    o << "    {\"label\": \"" << problem_label(p) << "\", \"workload\": \""
      << workload_name(p.w) << "\", \"n\": " << p.n << ", \"m\": " << p.m
      << ", \"k\": " << p.k << "}" << (i + 1 < problems.size() ? "," : "") << "\n";
  }
  o << "  ],\n  \"candidates\": [\n";
  std::set<std::string> seen;
  std::vector<std::string> cand_lines;
  for (size_t i = 0; i < kernels.size(); ++i)
    for (const auto& k : kernels[i]) {
      std::string key = std::string(workload_name(problems[i].w)) + ":" + k.id;
      if (!seen.insert(key).second) continue;
      std::ostringstream line;
      line << "    {\"workload\": \"" << workload_name(problems[i].w) << "\", \"id\": \""
           << k.id << "\", \"threads\": " << k.threads << ", \"tile\": " << k.tile
           << ", \"simd\": " << (k.simd ? "true" : "false") << ", \"blocked\": "
           << (k.blocked ? "true" : "false") << ", \"parallel\": "
           << (k.parallel ? "true" : "false") << "}";
      cand_lines.push_back(line.str());
    }
  for (size_t i = 0; i < cand_lines.size(); ++i)
    o << cand_lines[i] << (i + 1 < cand_lines.size() ? "," : "") << "\n";
  o << "  ],\n";
  if (!extra_json.empty()) o << "  \"notes\": {" << extra_json << "},\n";
  o << "  \"perf_counters\": \"unavailable (perf not installed, "
       "perf_event_paranoid=4)\"\n";
  o << "}\n";
}

// Median per (problem, candidate), used for model fitting and fixed baselines.
struct CaseStat {
  double median_ns = 0;
  int valid = 1;
};

std::map<std::string, CaseStat> aggregate(const std::vector<RawRow>& rows) {
  std::map<std::string, std::vector<double>> acc;
  std::map<std::string, int> valid;
  for (const auto& r : rows) {
    if (!r.valid || !r.post_valid) {
      valid[r.candidate + "|" + problem_label(r.p)] = 0;
      continue;
    }
    acc[r.candidate + "|" + problem_label(r.p)].push_back(r.time_ns);
    valid[r.candidate + "|" + problem_label(r.p)] = 1;
  }
  std::map<std::string, CaseStat> out;
  for (auto& [k, v] : acc) {
    CaseStat s;
    s.median_ns = median(v);
    s.valid = valid[k];
    out[k] = s;
  }
  return out;
}

struct BestFixed {
  std::string id;
  int threads = 1;
  int tile = 0;
  double score = 0;
};

std::map<int, BestFixed> choose_best_fixed(const std::vector<RawRow>& rows,
                                           const std::string& path,
                                           const std::string& by_size_path) {
  std::map<int, BestFixed> best;
  for (int w = 0; w < WCOUNT; ++w) {
    std::vector<size_t> sizes;
    std::map<std::string, std::pair<int, int>> meta;
    std::map<std::string, std::vector<double>> case_med;
    for (const auto& r : rows) {
      if (wi(r.p.w) != w || !r.valid || !r.post_valid) continue;
      sizes.push_back(r.p.n);
      case_med[r.candidate + "|" + problem_label(r.p)].push_back(r.time_ns);
      meta[r.candidate] = {r.threads, r.tile};
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    std::map<std::string, std::map<size_t, double>> per_size;
    for (auto& [key, v] : case_med)
      if (!v.empty()) {
        auto bar = key.find('|');
        std::string cand = key.substr(0, bar);
        std::string prob = key.substr(bar + 1);
        // Problem labels end in the input size (matmul_n512, copy_bytes1048576, ...).
        size_t end = prob.size();
        while (end > 0 && (prob[end - 1] < '0' || prob[end - 1] > '9')) --end;
        size_t begin = end;
        while (begin > 0 && prob[begin - 1] >= '0' && prob[begin - 1] <= '9') --begin;
        size_t n = begin < end ? std::strtoull(prob.c_str() + begin, nullptr, 10) : 0;
        per_size[cand][n] = median(v);
      }
    double best_score = 1e300;
    std::string best_id;
    for (const auto& [cand, bysz] : per_size) {
      // Score = geometric mean of per-size medians (absolute, equal weight per size).
      double logsum = 0;
      int cnt = 0;
      bool complete = true;
      for (size_t s : sizes) {
        auto it = bysz.find(s);
        if (it == bysz.end()) {
          complete = false;
          break;
        }
        logsum += std::log(std::max(1.0, it->second));
        ++cnt;
      }
      if (!complete || cnt == 0) continue;
      double score = std::exp(logsum / cnt);
      if (score < best_score) {
        best_score = score;
        best_id = cand;
      }
    }
    if (!best_id.empty()) {
      BestFixed bf;
      bf.id = best_id;
      bf.threads = meta[best_id].first;
      bf.tile = meta[best_id].second;
      bf.score = best_score;
      best[w] = bf;
    }
  }
  std::ofstream o(path);
  if (o) {
    o << "# workload candidate threads tile geometric_mean_ns\n";
    for (int w = 0; w < WCOUNT; ++w) {
      auto it = best.find(w);
      if (it == best.end()) continue;
      o << workload_name(static_cast<Workload>(w)) << " " << it->second.id << " "
        << it->second.threads << " " << it->second.tile << " " << it->second.score << "\n";
    }
  }
  std::ofstream o2(by_size_path);
  if (o2) {
    o2 << "# workload n candidate threads tile median_ns\n";
    for (int w = 0; w < WCOUNT; ++w) {
      std::map<std::string, std::pair<int, int>> meta;
      for (const auto& r : rows) {
        if (wi(r.p.w) != w || !r.valid || !r.post_valid) continue;
        meta[r.candidate] = {r.threads, r.tile};
      }
      // Recompute per-size best from case medians.
      std::map<std::pair<size_t, std::string>, std::vector<double>> med;
      for (const auto& r : rows) {
        if (wi(r.p.w) != w || !r.valid || !r.post_valid) continue;
        med[{r.p.n, r.candidate}].push_back(r.time_ns);
      }
      std::map<size_t, std::pair<double, std::string>> bestn;
      for (auto& [key, v] : med) {
        double m = median(v);
        auto it = bestn.find(key.first);
        if (it == bestn.end() || m < it->second.first) bestn[key.first] = {m, key.second};
      }
      for (auto& [n, win] : bestn) {
        o2 << workload_name(static_cast<Workload>(w)) << " " << n << " " << win.second
           << " " << meta[win.second].first << " " << meta[win.second].second << " "
           << win.first << "\n";
      }
    }
  }
  return best;
}

std::vector<TrainingSample> to_samples(const std::vector<RawRow>& rows) {
  // One sample per (problem, candidate) = median over repetitions.
  std::map<std::string, std::vector<double>> acc;
  std::map<std::string, RawRow> meta;
  for (const auto& r : rows) {
    if (!r.valid || !r.post_valid) continue;
    std::string key = r.candidate + "|" + problem_label(r.p);
    acc[key].push_back(r.time_ns);
    meta[key] = r;
  }
  std::vector<TrainingSample> out;
  for (auto& [key, v] : acc) {
    const RawRow& r = meta[key];
    TrainingSample s;
    s.p = r.p;
    s.kernel_id = r.candidate;
    s.threads = r.threads;
    s.tile = r.tile;
    s.simd = r.simd;
    s.blocked = r.blocked;
    s.parallel = r.parallel;
    s.time_ns = median(v);
    out.push_back(s);
  }
  return out;
}

Kernel with_tile(const Kernel& base, int tile, const std::string& id,
                 int threads = -1) {
  Kernel k = base;
  k.tile = tile;
  k.id = id;
  if (threads > 0) k.threads = threads;
  return k;
}

bool kernel_available(const std::string& id) {
  for (int w = 0; w < WCOUNT; ++w)
    if (find_kernel(static_cast<Workload>(w), id)) return true;
  return false;
}

void cmd_hardware(const Args& a) {
  ensure_dir(a.out_dir);
  const HwInfo& hw = hw_info();
  std::ofstream(a.out_dir + "/hardware.json") << hw.json();
  std::ofstream(a.out_dir + "/hardware.txt") << hw.text();
  std::cout << hw.text();
}

void cmd_train(const Args& a) {
  ensure_dir(a.out_dir);
  ensure_dir(a.raw_dir);
  auto problems = train_problems();
  auto kernels = all_kernels(problems);
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.warmup = 3;
  opt.seed = a.seed;
  std::string path = a.raw_dir + "/train_raw.csv";
  RawSink sink;
  if (!sink.open(path)) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return;
  }
  auto run = run_matrix("TRAIN", "train", problems, kernels, opt, &sink,
                        "training measurement set");
  sink.close();
  write_manifest(a.raw_dir + "/train_manifest.json", "TRAIN",
                 "Training data for selection models (training sizes only).", "train", opt,
                 problems, kernels,
                 "\"leakage_control\":\"eval sizes are disjoint from these sizes\"");
  ModelSet ms = ModelSet::train(to_samples(run.rows), hw_info());
  if (!ms.save(a.out_dir + "/model.txt")) std::fprintf(stderr, "model save failed\n");
  choose_best_fixed(run.rows, a.out_dir + "/best_fixed.txt",
                    a.out_dir + "/best_fixed_by_size.txt");
  std::printf("TRAIN: %zu rows, %zu invalid cases, model=%s\n", run.rows.size(),
              (size_t)run.invalid_cases, (a.out_dir + "/model.txt").c_str());
}

void cmd_eval(const Args& a) {
  ensure_dir(a.out_dir);
  ensure_dir(a.raw_dir);
  auto problems = eval_problems();
  auto kernels = all_kernels(problems);
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.warmup = 3;
  opt.seed = a.seed;
  const std::string suffix = "_" + a.session;
  RawSink sink;
  std::string epath = a.raw_dir + "/eval" + suffix + "_raw.csv";
  if (!sink.open(epath)) {
    std::fprintf(stderr, "cannot write %s\n", epath.c_str());
    return;
  }
  auto run = run_matrix("E5", a.session, problems, kernels, opt, &sink,
                        "held-out evaluation of all fixed candidates");
  sink.close();
  write_manifest(a.raw_dir + "/eval" + suffix + "_manifest.json", "E5",
                 "Held-out evaluation: all candidates plus adaptive selectors.", a.session,
                 opt, problems, kernels,
                 "\"train_sizes_are_disjoint\":true");

  ModelSet ms;
  if (!ms.load(a.model)) {
    std::fprintf(stderr, "cannot load model %s (run train first)\n", a.model.c_str());
    return;
  }
  auto rule = make_rule_selector();
  auto lin = make_model_selector(ms, ModelKind::Linreg);
  auto tree = make_model_selector(ms, ModelKind::Tree);
  std::vector<AdaptiveStrategy> strategies{
      {"rule", rule.get(), 0}, {"linreg", lin.get(), 0}, {"tree", tree.get(), 0}};

  RawSink asink;
  std::string apath = a.raw_dir + "/adaptive" + suffix + "_raw.csv";
  if (!asink.open(apath)) return;
  auto arun = run_adaptive("E5", a.session, problems, strategies, opt, &asink);
  asink.close();
  write_manifest(a.raw_dir + "/adaptive" + suffix + "_manifest.json", "E5",
                 "Adaptive end-to-end: selector decision + chosen kernel.", a.session, opt,
                 problems, kernels,
                 "\"adaptive_strategies\":[\"rule\",\"linreg\",\"tree\"]");

  int calls = 3000;
  auto oh = measure_selection_overhead("E6", a.session, problems, strategies, calls);
  std::ofstream ohs(a.raw_dir + "/overhead" + suffix + ".csv");
  ohs << overhead_header();
  for (const auto& r : oh)
    ohs << r.experiment << "," << r.session << "," << workload_name(r.p.w) << ","
        << problem_label(r.p) << "," << r.strategy << "," << r.candidate << ","
        << r.calls << "," << r.median_ns << "," << r.p95_ns << "," << r.mean_ns << ","
        << r.min_ns << "\n";
  std::printf("EVAL %s: %zu fixed rows, %zu adaptive rows, %zu overhead rows, %d invalid\n",
              a.session.c_str(), run.rows.size(), arun.rows.size(), oh.size(),
              arun.invalid_cases);
}

void cmd_e1(const Args& a) {
  ensure_dir(a.raw_dir);
  std::vector<Problem> problems;
  for (size_t n : {64, 128, 256, 384, 512}) problems.push_back(P(Workload::MatMul, n));
  for (size_t n : {100000, 1000000, 4000000, 16000000})
    problems.push_back(P(Workload::Reduce, n));
  for (size_t n : {100000, 1000000, 5000000, 14000000})
    problems.push_back(P(Workload::Conv, n));
  for (size_t n : {256, 512, 1024, 1536}) problems.push_back(P(Workload::Transpose, n));
  for (size_t n : {256, 512, 1024, 1536}) problems.push_back(P(Workload::Stencil, n));
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& p : problems) {
    std::vector<Kernel> v;
    if (p.w == Workload::MatMul) {
      v.push_back(*find_kernel(p.w, "scalar_naive"));
      v.push_back(*find_kernel(p.w, "compiler_ikj"));
      v.push_back(*find_kernel(p.w, "blocked_scalar_t64"));
    } else if (p.w == Workload::Reduce) {
      v.push_back(*find_kernel(p.w, "scalar"));
      v.push_back(*find_kernel(p.w, "compiler_unroll4"));
    } else if (p.w == Workload::Conv) {
      v.push_back(*find_kernel(p.w, "scalar"));
      v.push_back(*find_kernel(p.w, "compiler_auto"));
      v.push_back(*find_kernel(p.w, "blocked_t1024"));
    } else if (p.w == Workload::Transpose) {
      v.push_back(*find_kernel(p.w, "naive"));
      v.push_back(*find_kernel(p.w, "blocked_t32"));
    } else {
      v.push_back(*find_kernel(p.w, "scalar"));
      v.push_back(*find_kernel(p.w, "blocked_t32"));
    }
    kernels.push_back(v);
  }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E1_raw.csv");
  auto run = run_matrix("E1", a.session, problems, kernels, opt, &sink,
                        "naive scalar vs compiler-optimized vs cache-blocked scalar");
  sink.close();
  write_manifest(a.raw_dir + "/E1_manifest.json", "E1",
                 "Scalar naive vs compiler-optimized and cache-blocked scalar code (same -O3 flags).",
                 a.session, opt, problems, kernels,
                 "\"treatments\":[\"naive_scalar\",\"compiler_optimized\",\"cache_blocked_scalar\"]");
  std::printf("E1: %zu rows\n", run.rows.size());
}

void cmd_e2(const Args& a) {
  ensure_dir(a.raw_dir);
  std::vector<Problem> problems;
  for (size_t n : {128, 256, 384, 512}) problems.push_back(P(Workload::MatMul, n));
  for (size_t n : {256, 512, 1024, 1536}) problems.push_back(P(Workload::Transpose, n));
  for (size_t n : {256, 512, 1024}) problems.push_back(P(Workload::Stencil, n));
  for (size_t n : {1000000, 4000000, 14000000}) problems.push_back(P(Workload::Conv, n));
  std::deque<std::string> pool;
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& p : problems) {
    std::vector<Kernel> v;
    if (p.w == Workload::MatMul) {
      const Kernel* base = find_kernel(p.w, "blocked_avx2_t64");
      if (!base) base = find_kernel(p.w, "blocked_scalar_t64");
      for (int t : {16, 32, 48, 64, 96, 128, 256, 384})
        v.push_back(with_tile(*base, t, "blk_tile_" + std::to_string(t)));
    } else if (p.w == Workload::Transpose) {
      const Kernel* base = find_kernel(p.w, "blocked_avx2_t32");
      if (!base) base = find_kernel(p.w, "blocked_t32");
      for (int t : {8, 16, 32, 64, 128})
        v.push_back(with_tile(*base, t, "blk_tile_" + std::to_string(t)));
    } else if (p.w == Workload::Stencil) {
      const Kernel* base = find_kernel(p.w, "blocked_t32");
      for (int t : {8, 16, 32, 64, 128})
        v.push_back(with_tile(*base, t, "blk_tile_" + std::to_string(t)));
    } else {
      const Kernel* base = find_kernel(p.w, "blocked_t1024");
      for (int t : {256, 512, 1024, 4096, 16384})
        v.push_back(with_tile(*base, t, "blk_tile_" + std::to_string(t)));
    }
    kernels.push_back(v);
  }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E2_raw.csv");
  auto run = run_matrix("E2", a.session, problems, kernels, opt, &sink,
                        "tile-size sensitivity at fixed thread count");
  sink.close();
  write_manifest(a.raw_dir + "/E2_manifest.json", "E2",
                 "Cache-block tile sensitivity (single thread).", a.session, opt, problems,
                 kernels, "\"tile_levels\":\"see candidate ids\"");
  std::printf("E2: %zu rows\n", run.rows.size());
}

void cmd_e3(const Args& a) {
  ensure_dir(a.raw_dir);
  struct Pair {
    Workload w;
    std::vector<size_t> sizes;
    std::string scalar_id, simd_id;
  };
  std::vector<Pair> pairs = {
      {Workload::MatMul, {64, 128, 256, 384, 512}, "blocked_scalar_t64",
       "blocked_avx2_t64"},
      {Workload::Reduce, {100000, 1000000, 4000000, 16000000}, "compiler_unroll4",
       "avx2"},
      {Workload::Transpose, {128, 384, 768, 1536}, "blocked_t32", "blocked_avx2_t32"},
      {Workload::Conv, {100000, 1000000, 4000000, 14000000}, "compiler_auto", "avx2"},
      {Workload::Stencil, {128, 384, 768, 1536}, "blocked_t32", "avx2"},
      {Workload::Copy, {1u << 20, 8u << 20, 32u << 20, 100u << 20}, "memcpy", "avx2"},
  };
  std::vector<Problem> problems;
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& pr : pairs) {
    for (size_t n : pr.sizes) {
      Problem p = P(pr.w, n);
      auto sc = find_kernel(pr.w, pr.scalar_id);
      auto si = find_kernel(pr.w, pr.simd_id);
      if (!sc || !si) continue;
      problems.push_back(p);
      kernels.push_back({*sc, *si});
    }
  }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E3_raw.csv");
  auto run = run_matrix("E3", a.session, problems, kernels, opt, &sink,
                        "scalar (SSE2 baseline) vs AVX2/FMA at same blocking/threads");
  sink.close();
  write_manifest(a.raw_dir + "/E3_manifest.json", "E3",
                 "Scalar vs AVX2 SIMD on matched blocking/thread configurations.",
                 a.session, opt, problems, kernels,
                 "\"treatments\":[\"no_avx2_code\",\"avx2_fma_code\"]");
  std::printf("E3: %zu rows\n", run.rows.size());
}

void cmd_e4(const Args& a) {
  ensure_dir(a.raw_dir);
  struct Series {
    Workload w;
    std::vector<size_t> sizes;
    std::vector<std::string> ids;
  };
  std::vector<Series> series = {
      {Workload::MatMul, {96, 160, 256, 384, 512},
       {"blocked_avx2_t128", "par_avx2_t128_2t", "par_avx2_t128"}},
      {Workload::Reduce, {100000, 1000000, 4000000, 16000000},
       {"avx2", "par_avx2_2t", "par_avx2_4t"}},
      {Workload::Transpose, {256, 512, 768, 1536},
       {"blocked_avx2_t32", "par_avx2_t32_2t", "par_avx2_t32_4t"}},
      {Workload::Conv, {100000, 1000000, 4000000, 14000000},
       {"avx2", "par_avx2_2t", "par_avx2_4t"}},
      {Workload::Stencil, {256, 512, 1024, 1536}, {"avx2", "par_avx2_2t", "par_avx2_4t"}},
      {Workload::Copy, {1u << 20, 8u << 20, 32u << 20, 100u << 20},
       {"avx2", "par_avx2_2t", "par_avx2_4t"}},
      {Workload::Sort, {100000, 1000000, 5000000, 9000000},
       {"radix", "par_radix_2t", "par_radix_4t"}},
  };
  std::vector<Problem> problems;
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& s : series)
    for (size_t n : s.sizes) {
      std::vector<Kernel> v;
      for (const auto& id : s.ids)
        if (auto k = find_kernel(s.w, id)) v.push_back(*k);
      if (v.size() < 2) continue;
      problems.push_back(P(s.w, n));
      kernels.push_back(v);
    }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E4_raw.csv");
  auto run = run_matrix("E4", a.session, problems, kernels, opt, &sink,
                        "1 vs 2 vs 4 threads with fixed variant and tile");
  sink.close();
  write_manifest(a.raw_dir + "/E4_manifest.json", "E4",
                 "Thread-count scaling and crossover points.", a.session, opt, problems,
                 kernels, "\"thread_levels\":[1,2,4]");
  std::printf("E4: %zu rows\n", run.rows.size());
}

void cmd_e7(const Args& a) {
  ensure_dir(a.raw_dir);
  std::vector<Problem> problems;
  for (size_t n : {32, 48, 64, 96, 128, 192, 256, 384, 512})
    problems.push_back(P(Workload::MatMul, n));
  for (size_t n : {32000, 100000, 500000, 2000000, 8000000, 16000000})
    problems.push_back(P(Workload::Reduce, n));
  for (size_t n : {64, 128, 192, 256, 384, 512, 768, 1024, 1536})
    problems.push_back(P(Workload::Transpose, n));
  for (size_t n : {10000, 100000, 500000, 2000000, 5000000, 9000000})
    problems.push_back(P(Workload::Sort, n));
  for (size_t n : {256u << 10, 1u << 20, 4u << 20, 16u << 20, 64u << 20, 128u << 20})
    problems.push_back(P(Workload::Copy, n));
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& p : problems) {
    std::vector<Kernel> v;
    if (p.w == Workload::MatMul) {
      for (const char* id : {"scalar_naive", "compiler_ikj", "blocked_avx2_t64",
                             "par_avx2_t64_2t", "par_avx2_t64", "par_avx2_t128"})
        if (auto k = find_kernel(p.w, id)) v.push_back(*k);
    } else if (p.w == Workload::Reduce) {
      for (const char* id : {"scalar", "avx2", "par_avx2_4t"})
        if (auto k = find_kernel(p.w, id)) v.push_back(*k);
    } else if (p.w == Workload::Transpose) {
      for (const char* id : {"naive", "blocked_t32", "blocked_avx2_t32",
                             "par_avx2_t32_4t"})
        if (auto k = find_kernel(p.w, id)) v.push_back(*k);
    } else if (p.w == Workload::Sort) {
      for (const char* id : {"std_sort", "radix", "par_radix_4t"})
        if (auto k = find_kernel(p.w, id)) v.push_back(*k);
    } else {
      for (const char* id : {"memcpy", "avx2", "avx2_nt", "par_avx2_4t"})
        if (auto k = find_kernel(p.w, id)) v.push_back(*k);
    }
    kernels.push_back(v);
  }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E7_raw.csv");
  auto run = run_matrix("E7", a.session, problems, kernels, opt, &sink,
                        "latency scaling across input sizes");
  sink.close();
  write_manifest(a.raw_dir + "/E7_manifest.json", "E7",
                 "Input-size scaling of representative fixed strategies.", a.session, opt,
                 problems, kernels, "");
  std::printf("E7: %zu rows\n", run.rows.size());
}

std::map<int, BestFixed> load_best_fixed(const std::string& path) {
  std::map<int, BestFixed> out;
  std::ifstream in(path);
  if (!in) return out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line);
    std::string wname, id;
    int th = 0, tile = 0;
    double score = 0;
    ls >> wname >> id >> th >> tile >> score;
    for (int w = 0; w < WCOUNT; ++w)
      if (wname == workload_name(static_cast<Workload>(w))) {
        out[w] = {id, th, tile, score};
      }
  }
  return out;
}

void cmd_e8(const Args& a) {
  ensure_dir(a.raw_dir);
  auto best = load_best_fixed(a.best_fixed);
  if (best.empty())
    std::fprintf(stderr, "E8: best_fixed missing, falling back to rule choices only\n");
  const std::vector<Problem> problems = {
      P(Workload::MatMul, 512),  P(Workload::Transpose, 1536),
      P(Workload::Conv, 14000000), P(Workload::Reduce, 16000000),
      P(Workload::Copy, 100u << 20),
  };
  auto rule = make_rule_selector();
  std::vector<std::vector<Kernel>> kernels;
  for (const auto& p : problems) {
    std::vector<Kernel> v;
    auto it = best.find(wi(p.w));
    if (it != best.end()) {
      if (auto k = find_kernel(p.w, it->second.id)) {
        Kernel kk = *k;
        kk.threads = it->second.threads;
        kk.tile = it->second.tile;
        kk.id = "fixed/" + kk.id;
        v.push_back(kk);
      }
    }
    Choice ch = rule->choose(p);
    if (ch.kernel) {
      Kernel rk = *ch.kernel;
      rk.id = "rule/" + rk.id;
      v.push_back(rk);
    }
    kernels.push_back(v);
  }
  MeasureOptions opt;
  opt.reps = a.reps;
  opt.seed = a.seed;
  RawSink sink;
  sink.open(a.raw_dir + "/E8_raw.csv");
  std::ostringstream levels_json;
  levels_json << "[";
  bool first_level = true;
  // Ballast levels keep total process RSS below the 1 GB engine budget.
  for (int level_mb : {0, 256, 512}) {
    const long need_kb = static_cast<long>(level_mb) * 1024 + 700 * 1024;
    if (level_mb > 0 && mem_available_kb() < need_kb) {
      std::printf("E8: skipping %d MB pressure level (only %ld KB available)\n", level_mb,
                  mem_available_kb());
      continue;
    }
    std::vector<unsigned char*> ballast;
    if (level_mb > 0) {
      unsigned char* b = static_cast<unsigned char*>(std::malloc(size_t(level_mb) * 1024 * 1024));
      if (!b) continue;
      std::memset(b, 0x5a, size_t(level_mb) * 1024 * 1024);
      ballast.push_back(b);
    }
    std::atomic<bool> stop{false};
    std::thread pressure;
    std::vector<uint64_t> pbuf;
    if (level_mb > 0) {
      pbuf.assign((32u << 20) / 8, 1);
      pressure = std::thread([&] {
        volatile uint64_t s = 0;
        while (!stop.load(std::memory_order_relaxed)) {
          for (size_t i = 0; i < pbuf.size(); i += 8) s += pbuf[i];
        }
      });
    }
    std::string exp = "E8/p" + std::to_string(level_mb);
    auto run = run_matrix(exp, a.session, problems, kernels, opt, &sink,
                          "memory pressure level " + std::to_string(level_mb) + " MB");
    std::printf("E8 level %d MB: %zu rows\n", level_mb, run.rows.size());
    if (pressure.joinable()) {
      stop = true;
      pressure.join();
    }
    for (auto* b : ballast) std::free(b);
    if (!first_level) levels_json << ",";
    first_level = false;
    levels_json << "{\"level_mb\":" << level_mb
                << ",\"ballast_mb\":" << level_mb
                << ",\"pressure_thread\":true,\"rows\":" << run.rows.size() << "}";
  }
  levels_json << "]";
  sink.close();
  write_manifest(a.raw_dir + "/E8_manifest.json", "E8",
                 "Controlled memory pressure: ballast allocation + one streaming reader thread.",
                 a.session, opt, problems, kernels,
                 "\"pressure_levels\":" + levels_json.str());
  std::printf("E8 complete\n");
}

int parse_int(const std::string& s) { return std::atoi(s.c_str()); }

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  if (argc < 2) {
    std::printf("usage: %s <hardware|train|eval|e1|e2|e3|e4|e7|e8> [options]\n", argv[0]);
    return 1;
  }
  Args a;
  a.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    auto value = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (arg == "--out-dir") a.out_dir = value();
    else if (arg == "--raw-dir") a.raw_dir = value();
    else if (arg == "--session") a.session = value();
    else if (arg == "--model") a.model = value();
    else if (arg == "--best-fixed") a.best_fixed = value();
    else if (arg == "--reps") a.reps = parse_int(value());
    else if (arg == "--seed") a.seed = parse_int(value());
    else {
      std::fprintf(stderr, "unknown option %s\n", arg.c_str());
      return 1;
    }
  }
  try {
    if (a.cmd == "hardware") cmd_hardware(a);
    else if (a.cmd == "train") cmd_train(a);
    else if (a.cmd == "eval") cmd_eval(a);
    else if (a.cmd == "e1") cmd_e1(a);
    else if (a.cmd == "e2") cmd_e2(a);
    else if (a.cmd == "e3") cmd_e3(a);
    else if (a.cmd == "e4") cmd_e4(a);
    else if (a.cmd == "e7") cmd_e7(a);
    else if (a.cmd == "e8") cmd_e8(a);
    else {
      std::fprintf(stderr, "unknown command %s\n", a.cmd.c_str());
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 2;
  }
  return 0;
}
