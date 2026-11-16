// ACPE - correctness tests for every registered kernel variant.
#include <cstdio>
#include <string>
#include <vector>

#include "kernels/kernels.h"

using namespace acpe;

namespace {

struct Case {
  Workload w;
  size_t n, m, k;
};

int failures = 0;
int checks = 0;

void run_case(const Case& c) {
  Problem p{c.w, c.n, c.m, c.k};
  Instance inst;
  inst.p = p;
  prepare(inst, 0x1234567ULL ^ (c.n * 1315423911ULL) ^ (c.m << 17) ^ c.k);
  for (const auto& kern : kernel_list(c.w)) {
    std::memset(inst.c.ptr, 0, inst.c.bytes);
    if (c.w == Workload::MatMul) std::memset(inst.c.ptr, 0, inst.c.bytes);
    kern.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, kern.threads, kern.tile);
    double err = 0;
    std::string msg;
    ++checks;
    if (!verify_instance(inst, &err, &msg)) {
      ++failures;
      std::printf("FAIL %-9s %-22s %-22s err=%.3e %s\n", workload_name(c.w), kern.id,
                  problem_label(p).c_str(), err, msg.c_str());
    }
    // Run a second time onto a dirty output buffer to catch accumulator bugs.
    std::memset(inst.c.ptr, 0x7f, inst.c.bytes);
    kern.fn(p, inst.a.ptr, inst.b.ptr, inst.c.ptr, kern.threads, kern.tile);
    ++checks;
    if (!verify_instance(inst, &err, &msg)) {
      ++failures;
      std::printf("FAIL(dirty) %-9s %-18s %-18s err=%.3e %s\n", workload_name(c.w),
                  kern.id, problem_label(p).c_str(), err, msg.c_str());
    }
  }
  release_instance(inst);
}

}  // namespace

int main() {
  std::printf("ACPE kernel correctness: %d workloads\n", WCOUNT);
  std::vector<Case> cases;
  for (auto [n, m, k] : std::vector<std::tuple<size_t, size_t, size_t>>{
           {1, 1, 1}, {2, 3, 4}, {7, 8, 9}, {15, 17, 19}, {33, 31, 30}, {64, 64, 64},
           {96, 50, 70}, {127, 129, 65}, {256, 256, 256}})
    cases.push_back({Workload::MatMul, n, m, k});
  for (size_t n : {1, 2, 7, 8, 9, 1000, 100000, 1000003})
    cases.push_back({Workload::Reduce, n, 0, 0});
  for (size_t n : {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 129})
    cases.push_back({Workload::Transpose, n, 0, 0});
  for (size_t n : {1, 2, 15, 16, 255, 256, 257, 1000, 65537})
    cases.push_back({Workload::Sort, n, 0, 0});
  for (size_t n : {1, 7, 8, 9, 15, 16, 17, 100, 1000, 1007})
    cases.push_back({Workload::Conv, n, 0, 0});
  for (size_t n : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 64, 129})
    cases.push_back({Workload::Stencil, n, 0, 0});
  for (size_t n : {1, 7, 8, 31, 32, 33, 1000, 1048576})
    cases.push_back({Workload::Copy, n, 0, 0});

  for (const auto& c : cases) run_case(c);
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
