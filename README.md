# ACPE - Adaptive CPU Performance Engine

CPU-only research engine for a 4-core Skylake-class desktop. It implements seven
workloads with scalar, compiler-optimized, cache-blocked, AVX2/FMA and
multithreaded variants, then compares rule-based and lightweight trained selectors
against the tuned best fixed configuration on held-out input sizes.

Measured results are in `results/report.md`; every number is recomputed from raw
per-iteration CSVs by `analysis/analyze.py` and independently rechecked by
`verify/verify.py`.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

Optional memory-safety build:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DACPE_SANITIZE=ON
cmake --build build-asan -j4
./build-asan/acpe_tests
```

The baseline is compiled with `-O3 -DNDEBUG` and the generic x86-64 ISA (SSE2).
AVX2/FMA functions use GCC target attributes and are only registered after
runtime CPUID/XGETBV detection; the scalar fallback remains available.

## Reproduce the experiments

```bash
./experiments/run_all.sh
```

This profiles hardware, collects training measurements, fits the models, evaluates
two independent held-out sessions, runs E1-E8, computes statistics/charts, and runs
the verifier. If the machine is busy, set `REPS_MAIN`, `REPS_TRAIN`, `REPS_EXP` to
smaller values; reported numbers then have wider CIs.

## Layout

| Path | Purpose |
|---|---|
| `src/hardware.*` | CPUID + sysfs + /proc hardware profiler |
| `src/threadpool.*` | bounded 4-thread pool, `parallel_for`/`parallel_region` |
| `src/kernels/` | matmul, reduce, transpose, sort, conv, stencil, copy variants |
| `src/bench/harness.*` | warm-up, randomized repeated measurements, raw CSV |
| `src/adaptive/` | 15-feature ridge regression, small CART tree, rule selector |
| `src/tools/acpe_bench.cpp` | experiment driver (`hardware/train/eval/e1..e8`) |
| `tests/` | reference-checked kernel tests, model round-trip/determinism tests |
| `analysis/analyze.py` | statistics, charts, hypothesis verdicts, report |
| `verify/verify.py` | independent recomputation and validity checks |
| `results/` | hardware profile, raw data, model, charts, report |

## Measurement protocol

- Each case is calibrated to ~1.5 ms per repetition (bounded inner loop).
- 3 warm-up calls, then repeated outer rounds; all candidates for a problem are
  measured in randomized order every round.
- Raw rows store per-repetition time, inner count, RSS/peak RSS, validity and
  numerical error. Aggregation uses medians, p95, sample stddev, and seeded
  bootstrap 95% CIs.
- Training sizes and evaluation sizes are disjoint by construction; no model
  updates occur during evaluation.
- `perf` is not available (`perf_event_paranoid=4`), so no IPC/cache-miss/energy
  measurements are claimed.

## Design boundaries

- No root, no system-wide CPU/BIOS/kernel changes.
- Thread count is bounded to physical cores (4).
- Peak process RSS stays below 1 GB; the largest per-case working sets are capped
  around 256 MB.
- Models are deliberately small (one ridge + one depth-5 tree per workload).
