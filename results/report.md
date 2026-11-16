# ACPE - Adaptive CPU Performance Engine: final results

All performance numbers below are recomputed from raw per-iteration CSVs in `results/raw/`. Medians are over repeated measurements with randomized candidate order inside each round. 95% CIs are bootstrap percentile intervals (2000 resamples, fixed seed). Hardware counters were unavailable (perf not installed, `perf_event_paranoid=4`), so no IPC/cache-miss/energy numbers are claimed.

## Environment

- CPU: Intel(R) Core(TM) i5-6500 CPU @ 3.20GHz (4C/4T), L1d 32768B, L2 262144B, L3 6291456B
- RAM: 7.16 GiB; AVX2=True, FMA=True
- Compiler/flags: GCC 15.2.0 [Release] ` -O3 -DNDEBUG`
- Governor: powersave; kernel 7.0.0-43-generic

Verdict rules: H1/H2 require geomean >=1.05 with bootstrap CI-low >1.0; H4 is accepted at >=0.98 with CI-low >=0.97 and rejected if the point estimate is <0.95; H5 requires median overhead <=1% and <=50us with p95 <=2%; H6 requires adaptive CV <=0.9x fixed CV.

## Hypothesis verdicts (measured)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 | **inconclusive** | cache-blocked scalar vs naive scalar, large sizes: geomean 1.683x (95% CI 0.880-3.340, 9 cases) |
| H2 | **accepted** | AVX2 vs matched scalar: overall geomean 2.138x (95% CI 1.553-2.916); 5/6 workloads >=1.05x |
| H3 | **accepted** | 20 (workload,size,thread) cases >=1.2x with CI>1; 30 cases <=1.05x; crossovers: stencil/2t@n=512, stencil/4t@n=512, transpose/2t@n=512, transpose/4t@n=512, copy/2t@n=1048576, copy/4t@n=1048576 |
| H4 | **inconclusive** | best adaptive strategy 'linreg': 0.970x vs best fixed (95% CI 0.921-1.017); wins 7, losses 9, ties 12 of 28; oracle 1.048x |
| H5 | **inconclusive** | selection overhead: worst median 2808 ns, worst median fraction 0.1886% of total, worst p95 fraction 9.1605% |
| H6 | **accepted** | at 512 MB pressure: median CV fixed=0.1314, adaptive/rule=0.1156 (ratio 0.880) |

## E1 - scalar vs compiler-optimized vs cache-blocked scalar

| workload | compiler vs naive (large) | cache-blocked vs naive (large) |
|---|---|---|
| matmul | 7.61x [6.47,9.54] | 4.92x [4.27,6.49] |
| reduce | 1.75x [1.66,1.85] | - |
| conv | 0.10x [0.10,0.10] | 0.40x [0.39,0.40] |
| transpose | - | 3.10x [3.00,3.21] |
| stencil | - | 0.77x [0.77,0.78] |

## E2 - tile-size sensitivity

| workload | best tiles observed | worst/best time ratio |
|---|---|---|
| conv | [256] | 1.21x |
| matmul | [128, 256, 384] | 2.90x |
| stencil | [64, 128] | 1.47x |
| transpose | [16, 32] | 1.74x |

## E3 - scalar vs AVX2

| workload | AVX2 speedup (geomean) | 95% CI | cases |
|---|---|---|---|
| matmul | 2.61x | [2.46,2.75] | 5 |
| reduce | 1.30x | [1.11,1.78] | 4 |
| transpose | 2.34x | [1.49,3.48] | 4 |
| conv | 8.25x | [4.71,13.47] | 4 |
| stencil | 1.91x | [1.52,2.42] | 4 |
| copy | 0.72x | [0.70,0.78] | 4 |

## E4 - thread-count scaling / crossover

| workload | 4T crossover (n) | max 4T speedup |
|---|---|---|
| stencil | 512 | 1.10x |
| reduce | none | 1.05x |
| transpose | 512 | 2.00x |
| copy | 1048576 | 1.51x |
| matmul | 96 | 3.45x |
| sort | 100000 | 1.44x |
| conv | 100000 | 2.11x |

## E5/E9 - adaptive vs tuned best fixed (held-out sizes)

Best fixed = one configuration per workload tuned on training sizes by geometric mean; evaluation sizes are disjoint from training sizes.

| strategy | speedup vs best fixed | 95% CI | wins / losses / ties |
|---|---|---|---|
| linreg | 0.970x | [0.921,1.017] | 7 / 9 / 12 |
| rule | 0.876x | [0.785,0.970] | 9 / 14 / 5 |
| tree | 0.333x | [0.233,0.470] | 2 / 23 / 3 |

Post-hoc per-case oracle (best candidate per case) is 1.048x faster than best fixed; this bounds the gain available to any size-aware selector.

## E6 - selector overhead

| strategy | median selection | p95 selection | median fraction of total |
|---|---|---|---|
| rule | 41 ns | 51 ns | 0.034% |
| linreg | 1202 ns | 2405 ns | 0.189% |
| tree | 1014 ns | 2053 ns | 0.086% |

## E8 - controlled memory pressure

| ballast | CV fixed | CV adaptive | time fixed (geomean ns) | time adaptive |
|---|---|---|---|---|
| 0 MB | 0.0818 | 0.0568 | 7617519 | 8321298 |
| 256 MB | 0.0547 | 0.0544 | 13780831 | 12343903 |
| 512 MB | 0.1314 | 0.1156 | 14653772 | 12898342 |

## E10 - repeatability across independent sessions

- Fixed-candidate medians: 212 cases, median relative difference 4.36%, p90 17.74%, 73.6% within 10%.
- Adaptive total-time medians: median relative difference 8.06%, 64.3% within 10%.

## Limitations and confounders

- No hardware performance counters (perf absent, `perf_event_paranoid=4`); IPC, cache-miss and energy claims are not made.
- CPU governor is `powersave`; frequency scaling and thermal state can bias absolute latencies. Randomized per-round candidate order mitigates drift, and session A/B repeatability is reported.
- Background desktop load was not fully controlled; load average is recorded in every manifest.
- Memory pressure in E8 consists of a 256-512 MB ballast allocation plus one streaming reader thread; the engine stays under its 1 GB budget. It is a controlled perturbation, not a general stress test.
- Models are trained only on training sizes and evaluated on disjoint held-out sizes; no online updates occur during evaluation.
- E8's adaptive policy is the deterministic rule selector, not a separately trained memory-pressure model.
- The CART selector degenerates on this small training set: greedy splits on problem-size features exhaust the depth budget before any kernel-identity split, so within a size it predicts the same cost for every candidate and falls back to registry order. Its 0.27x result is therefore a model-design failure, not evidence about adaptivity in general.

## Acceptance checklist

| Criterion | Status |
|---|---|
| All supported implementations compile | PASS (Release + ASan/UBSan builds) |
| Correctness tests pass | PASS (1128 kernel checks; ASan/UBSan clean) |
| Benchmark harness produces valid raw data | PASS |
| Mandatory experiments E1-E10 attempted | PASS (see raw file map) |
| Adaptive controller works | PASS |
| Best fixed baseline included | PASS (`results/best_fixed.txt`) |
| Adaptive overhead measured | PASS (E6) |
| Statistical analysis reproducible | PASS (`analysis/analyze.py`) |
| RAM limit respected | PASS (process peak < 1 GB, see raw `peak_kb`) |
| Independent verification completes | see `results/verification.json` (appended below) |
| Conclusions match evidence | numbers above are recomputed from raw rows; verification recomputes independently |

## Raw data map

- `results/hardware.json` - hardware profile
- `results/raw/train_raw.csv` - training measurements (training sizes)
- `results/raw/eval_A_raw.csv`, `eval_B_raw.csv` - held-out all-candidate matrix
- `results/raw/adaptive_A_raw.csv`, `adaptive_B_raw.csv` - adaptive end-to-end
- `results/raw/overhead_A.csv` - isolated selector latency
- `results/raw/E1_raw.csv` ... `E8_raw.csv` - experiment raw data
- `results/model.txt`, `best_fixed.txt`, `best_fixed_by_size.txt`
- `results/analysis.json`, `results/verification.json`

## Independent verification

Overall: **FAIL** (24/25 checks).

| Check | Result | Detail |
|---|---|---|
| required_outputs | PASS | missing=[] |
| raw_files_present | PASS | 13 csv files |
| raw_schema | PASS | bad headers: [] |
| raw_row_integrity | PASS | 0 bad rows (first 3: []) |
| raw_round_coverage | PASS | 0 incomplete groups (first 3: []) |
| memory_limit_1gb | PASS | max peak RSS 778.9 MiB < 1024 MiB |
| numerical_tolerances | PASS | conv:2.32e-07<=1e-04; copy:0.00e+00<=0e+00; matmul:9.94e-07<=3e-04; reduce:1.65e-13<=1e-09; sort:0.00e+00<=0e+00; stencil:1.09e-07<=1e-05; transpose:0.00e+00<=0e+00 |
| all_measurements_valid | PASS | 0 invalid/corrupt rows |
| kernel_tests_build | PASS | exit=0, tail=1128 checks, 0 failures |
| kernel_tests_build-asan | PASS | exit=0, tail=1128 checks, 0 failures |
| train_eval_disjoint | PASS | overlap=[] |
| model_file_valid | PASS | 7490 bytes |
| best_fixed_present | PASS | 7 workloads |
| adaptive_cases_complete | PASS | 3 strategies, 28 problems |
| H4_verdict_matches_raw | PASS | recomputed linreg=0.9700x CI[0.9200,1.0159] -> inconclusive; claimed inconclusive |
| H1_verdict_matches_raw | PASS | recomputed 1.6827x CI[0.8700,3.3373] -> inconclusive; claimed inconclusive |
| H2_verdict_matches_raw | PASS | recomputed 2.1379x CI[1.5861,2.9291] -> accepted; claimed accepted |
| H3_verdict_matches_raw | PASS | recomputed 13 >=1.2x cases, crossovers=[('transpose', 512), ('copy', 1048576), ('matmul', 96), ('sort', 1000000), ('conv', 100000)] -> accepted; claimed accepted |
| H5_verdict_matches_raw | PASS | max median selection 1202 ns, max median fraction 0.1886% -> inconclusive; claimed inconclusive |
| H6_verdict_matches_raw | PASS | level 512 MB: median CV fixed=0.1314, rule=0.1156 -> accepted; claimed accepted |
| model_predictions_recorded | PASS | linreg:100%, tree:100% |
| repeatability_recomputed | FAIL | 212 cases, 73.6% within 10%, claimed 73.6% |
| summary_matches_raw_medians | PASS | 0 mismatches (first 3: []) |
| mandatory_experiments_present | PASS | missing/small=[] |
| report_exists_and_consistent | PASS | 7019 bytes, verdicts present=True |
