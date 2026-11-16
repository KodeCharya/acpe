#!/usr/bin/env python3
"""ACPE independent verifier.

This process does not import or trust the analysis implementation. It recomputes
statistics and hypothesis verdicts directly from raw measurements, re-runs the
kernel test binaries, and rejects missing/corrupt/incomplete records.
"""
import csv
import json
import math
import os
import subprocess
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
OUT = os.path.join(ROOT, "results")
RNG = np.random.default_rng(20261116)
NBOOT = 2000

EXPECTED_HEADER = [
    "experiment", "session", "workload", "problem", "pid", "n", "m", "k",
    "candidate", "threads", "tile", "simd", "blocked", "parallel", "round",
    "inner", "time_ns", "selection_ns", "total_ns", "predicted_ns", "rss_kb",
    "peak_kb", "valid", "post_valid", "max_err",
]
TOL = {"matmul": 3e-4, "reduce": 1e-9, "transpose": 0.0, "sort": 0.0,
       "conv": 1e-4, "stencil": 1e-5, "copy": 0.0}

checks = []
best_s = None
rec = {}
h1g = h1ci = g3 = ci3 = float("nan")
h5v = h6v = "inconclusive"
frac10 = 0.0


def check(name, ok, detail):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    return bool(ok)


def read_raw(path):
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        header = rdr.fieldnames
        rows = list(rdr)
    for r in rows:
        for k in ("n", "m", "k", "pid", "threads", "tile", "round", "inner", "valid",
                  "post_valid", "rss_kb", "peak_kb"):
            r[k] = int(float(r[k]))
        for k in ("time_ns", "selection_ns", "total_ns", "predicted_ns", "max_err"):
            r[k] = float(r[k])
        r["_ok"] = r["valid"] == 1 and r["post_valid"] == 1 and r["time_ns"] > 0
    return header, rows


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def geomean(v):
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(v, float), 1e-12))))) \
        if len(v) else float("nan")


def ci(v, stat=None):
    if stat is None:
        stat = np.median
    if len(v) < 2:
        return [med(v), med(v)]
    a = np.asarray(v, float)
    idx = RNG.integers(0, len(a), (NBOOT, len(a)))
    vals = stat(a[idx], axis=1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def ci_geo(v):
    return ci(v, stat=lambda x, axis: np.exp(np.mean(np.log(np.maximum(x, 1e-12)),
                                                     axis=axis)))


def paired(rows, base, treat, filt=None):
    b, t = {}, {}
    for r in rows:
        if not r["_ok"]:
            continue
        if filt is not None and not filt(r):
            continue
        k = (r["workload"], r["problem"], r["round"])
        if r["candidate"] == base:
            b[k] = r["time_ns"]
        elif r["candidate"] == treat:
            t[k] = r["time_ns"]
    per = defaultdict(list)
    for k in b.keys() & t.keys():
        if t[k] > 0:
            per[k[:2]].append(b[k] / t[k])
    return {k: geomean(v) for k, v in per.items()}


def main():
    required = ["analysis.json", "model.txt", "best_fixed.txt", "hardware.json"]
    missing = [f for f in required if not os.path.exists(os.path.join(OUT, f))]
    check("required_outputs", not missing, f"missing={missing}")
    with open(os.path.join(OUT, "analysis.json")) as f:
        analysis = json.load(f)
    hwpath = os.path.join(OUT, "hardware.json")
    with open(hwpath) as f:
        hw = json.load(f)

    raw_files = sorted(fn for fn in os.listdir(RAW) if fn.endswith(".csv"))
    check("raw_files_present", len(raw_files) >= 10, f"{len(raw_files)} csv files")

    # --- schema and integrity ------------------------------------------------
    bad_schema, bad_rows, incomplete = [], [], []
    max_peak = 0
    max_err_by_workload = defaultdict(float)
    total_rows = 0
    for fn in raw_files:
        if fn.startswith("overhead"):
            continue
        path = os.path.join(RAW, fn)
        header, rows = read_raw(path)
        if header != EXPECTED_HEADER:
            bad_schema.append(fn)
        total_rows += len(rows)
        groups = defaultdict(list)
        for r in rows:
            if not (math.isfinite(r["time_ns"]) and math.isfinite(r["total_ns"]) and
                    math.isfinite(r["max_err"])):
                bad_rows.append(f"{fn}:non-finite")
            if r["time_ns"] <= 0 or r["inner"] < 1:
                bad_rows.append(f"{fn}:bad-time")
            if r["rss_kb"] < 0 or r["peak_kb"] < 0:
                bad_rows.append(f"{fn}:bad-rss")
            max_peak = max(max_peak, r["peak_kb"])
            max_err_by_workload[r["workload"]] = max(max_err_by_workload[r["workload"]],
                                                     r["max_err"])
            groups[(r["experiment"], r["workload"], r["problem"], r["candidate"])].append(
                r["round"])
        for key, rounds in groups.items():
            if len(set(rounds)) != len(rounds):
                incomplete.append(f"{fn}:{key}:duplicate-round")
            if min(rounds) != 0:
                incomplete.append(f"{fn}:{key}:no-round-0")
    check("raw_schema", not bad_schema, f"bad headers: {bad_schema}")
    check("raw_row_integrity", not bad_rows, f"{len(bad_rows)} bad rows (first 3: {bad_rows[:3]})")
    check("raw_round_coverage", not incomplete,
          f"{len(incomplete)} incomplete groups (first 3: {incomplete[:3]})")
    check("memory_limit_1gb", max_peak < 1024 * 1024,
          f"max peak RSS {max_peak/1024:.1f} MiB < 1024 MiB")

    err_ok = all(v <= TOL[w] * (1 + 1e-6) for w, v in max_err_by_workload.items())
    check("numerical_tolerances", err_ok,
          "; ".join(f"{w}:{max_err_by_workload[w]:.2e}<={TOL[w]:.0e}" for w in sorted(TOL)))

    invalids = sum(1 for fn in raw_files if not fn.startswith("overhead")
                   for r in read_raw(os.path.join(RAW, fn))[1] if not r["_ok"])
    check("all_measurements_valid", invalids == 0, f"{invalids} invalid/corrupt rows")

    # --- independent re-run of correctness suites ----------------------------
    for build in ("build", "build-asan"):
        exe = os.path.join(ROOT, build, "acpe_tests")
        if not os.path.exists(exe):
            check(f"kernel_tests_{build}", False, "binary missing")
            continue
        try:
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1"
            p = subprocess.run([exe], capture_output=True, text=True, timeout=900,
                               env=env)
            out = p.stdout + p.stderr
            ok = p.returncode == 0 and "0 failures" in out
            check(f"kernel_tests_{build}", ok,
                  f"exit={p.returncode}, tail={out.strip().splitlines()[-1] if out.strip() else 'no output'}")
        except Exception as e:  # noqa: BLE001
            check(f"kernel_tests_{build}", False, f"exception {e}")

    # --- train / eval separation --------------------------------------------
    def manifest_sizes(path):
        with open(path) as f:
            m = json.load(f)
        return {(p["workload"], p["n"]) for p in m.get("problems", [])}

    train_manifest = os.path.join(RAW, "train_manifest.json")
    eval_manifest = os.path.join(RAW, "eval_A_manifest.json")
    have_manifests = os.path.exists(train_manifest) and os.path.exists(eval_manifest)
    overlap = set()
    if have_manifests:
        overlap = manifest_sizes(train_manifest) & manifest_sizes(eval_manifest)
    check("train_eval_disjoint", have_manifests and not overlap,
          f"overlap={sorted(overlap)}" if have_manifests else "manifest missing")

    model_path = os.path.join(OUT, "model.txt")
    model_text = open(model_path).read() if os.path.exists(model_path) else ""
    check("model_file_valid", "ACPE_MODEL 1" in model_text and len(model_text) > 100,
          f"{len(model_text)} bytes")

    best_fixed = {}
    bf_path = os.path.join(OUT, "best_fixed.txt")
    if os.path.exists(bf_path):
        for line in open(bf_path):
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if len(p) >= 4:
                best_fixed[p[0]] = p[1]
    check("best_fixed_present", len(best_fixed) == 7, f"{len(best_fixed)} workloads")

    # --- E5 recomputation ----------------------------------------------------
    _, ev = read_raw(os.path.join(RAW, "eval_A_raw.csv"))
    _, ad = read_raw(os.path.join(RAW, "adaptive_A_raw.csv"))
    ev_med = defaultdict(list)
    for r in ev:
        if r["_ok"]:
            ev_med[(r["workload"], r["problem"], r["candidate"])].append(r["time_ns"])
    ev_med = {k: med(v) for k, v in ev_med.items()}
    ad_med = defaultdict(lambda: defaultdict(list))
    for r in ad:
        if r["_ok"]:
            ad_med[(r["workload"], r["problem"])][r["experiment"].split("/")[-1]].append(
                r["total_ns"])
    ad_med = {k: {s: med(v) for s, v in d.items()} for k, d in ad_med.items()}
    problems = sorted({(r["workload"], r["problem"]) for r in ev if r["_ok"]})
    strategies = sorted({s for d in ad_med.values() for s in d})
    ratios = defaultdict(list)
    for (w, p) in problems:
        f = best_fixed.get(w)
        fm = ev_med.get((w, p, f)) if f else None
        for s in strategies:
            a = ad_med.get((w, p), {}).get(s)
            if fm and a:
                ratios[s].append(fm / a)
    rec = {s: {"n": len(v), "g": geomean(v), "ci": ci_geo(v)} for s, v in ratios.items()}
    best_s = max(rec, key=lambda s: rec[s]["g"]) if rec else None
    check("adaptive_cases_complete",
          all(len(ratios.get(s, [])) == len(problems) for s in strategies),
          f"{len(strategies)} strategies, {len(problems)} problems")
    if best_s:
        bg, blo = rec[best_s]["g"], rec[best_s]["ci"][0]
        h4 = "accepted" if (bg >= 0.98 and blo >= 0.97) else (
            "rejected" if bg < 0.95 else "inconclusive")
        claimed = analysis.get("hypotheses", {}).get("H4", {})
        a_g = analysis.get("E5", {}).get("by_strategy", {}).get(best_s, {})
        val_ok = a_g and abs(a_g.get("geomean_speedup_vs_best_fixed", -1) - bg) < 1e-6
        check("H4_verdict_matches_raw", claimed.get("verdict") == h4 and val_ok,
              f"recomputed {best_s}={bg:.4f}x CI[{rec[best_s]['ci'][0]:.4f},"
              f"{rec[best_s]['ci'][1]:.4f}] -> {h4}; claimed {claimed.get('verdict')}")

    # --- E1/H1 recomputation -------------------------------------------------
    _, e1 = read_raw(os.path.join(RAW, "E1_raw.csv"))
    pairs = {"matmul": ("scalar_naive", "blocked_scalar_t64"),
             "conv": ("scalar", "blocked_t1024"),
             "transpose": ("naive", "blocked_t32"),
             "stencil": ("scalar", "blocked_t32")}
    h1_vals = []
    for w in pairs:
        rows_w = [r for r in e1 if r["workload"] == w]
        sizes = sorted({r["n"] for r in rows_w})
        large = set(sizes[len(sizes) // 2:])
        rr = paired(rows_w, pairs[w][0], pairs[w][1], lambda r: r["n"] in large)
        h1_vals.extend(rr.values())
    h1g, h1ci = geomean(h1_vals), ci_geo(h1_vals)
    h1v = "accepted" if (h1g >= 1.05 and h1ci[0] > 1.0) else (
        "rejected" if (h1g < 1.0 and h1ci[1] < 1.0) else "inconclusive")
    c1 = analysis.get("hypotheses", {}).get("H1", {})
    a1 = analysis.get("E1", {}).get("h1_all_large_cases", {})
    check("H1_verdict_matches_raw",
          c1.get("verdict") == h1v and abs(a1.get("geomean_speedup", -1) - h1g) < 1e-6,
          f"recomputed {h1g:.4f}x CI[{h1ci[0]:.4f},{h1ci[1]:.4f}] -> {h1v}; "
          f"claimed {c1.get('verdict')}")

    # --- E3/H2 recomputation -------------------------------------------------
    _, e3 = read_raw(os.path.join(RAW, "E3_raw.csv"))
    pairs3 = {"matmul": ("blocked_scalar_t64", "blocked_avx2_t64"),
              "reduce": ("compiler_unroll4", "avx2"),
              "transpose": ("blocked_t32", "blocked_avx2_t32"),
              "conv": ("compiler_auto", "avx2"),
              "stencil": ("blocked_t32", "avx2"),
              "copy": ("memcpy", "avx2")}
    per3, all3 = {}, []
    for w, (b, t) in pairs3.items():
        rr = paired([r for r in e3 if r["workload"] == w], b, t)
        if rr:
            per3[w] = {"g": geomean(list(rr.values())), "ci": ci_geo(list(rr.values()))}
            all3.extend(rr.values())
    g3, ci3 = geomean(all3), ci_geo(all3)
    n5 = sum(1 for w in per3 if per3[w]["g"] >= 1.05)
    h2v = "accepted" if (g3 >= 1.05 and ci3[0] > 1.0 and n5 >= len(per3) / 2) else (
        "rejected" if (g3 < 1.0 and ci3[1] < 1.0) else "inconclusive")
    c2 = analysis.get("hypotheses", {}).get("H2", {})
    a2 = analysis.get("E3", {}).get("overall", {})
    check("H2_verdict_matches_raw",
          c2.get("verdict") == h2v and abs(a2.get("geomean_speedup", -1) - g3) < 1e-6,
          f"recomputed {g3:.4f}x CI[{ci3[0]:.4f},{ci3[1]:.4f}] -> {h2v}; "
          f"claimed {c2.get('verdict')}")

    # --- E4/H3 crossover presence -------------------------------------------
    _, e4 = read_raw(os.path.join(RAW, "E4_raw.csv"))
    by_w = defaultdict(list)
    for r in e4:
        if r["_ok"]:
            by_w[r["workload"]].append(r)
    gains, crossovers = 0, []
    for w, wr in by_w.items():
        for n in sorted({r["n"] for r in wr}):
            base = next((r["candidate"] for r in wr if r["n"] == n and r["threads"] == 1),
                        None)
            treat = next((r["candidate"] for r in wr if r["n"] == n and r["threads"] == 4),
                         None)
            if not base or not treat:
                continue
            rr = paired(wr, base, treat, lambda r, n=n: r["n"] == n)
            if not rr:
                continue
            g = geomean(list(rr.values()))
            lo = ci_geo(list(rr.values()))[0]
            if g >= 1.2 and lo > 1.0:
                gains += 1
                if not crossovers or crossovers[-1][0] != w:
                    crossovers.append((w, n))
    h3v = "accepted" if (gains >= 3 and len(crossovers) >= 1) else "inconclusive"
    c3 = analysis.get("hypotheses", {}).get("H3", {})
    check("H3_verdict_matches_raw", c3.get("verdict") == h3v,
          f"recomputed {gains} >=1.2x cases, crossovers={crossovers[:6]} -> {h3v}; "
          f"claimed {c3.get('verdict')}")

    # --- E6/H5 overhead ------------------------------------------------------
    # overhead file has a different schema; parse directly.
    ohrows = []
    ohpath = os.path.join(RAW, "overhead_A.csv")
    if os.path.exists(ohpath):
        with open(ohpath, newline="") as f:
            ohrows = list(csv.DictReader(f))
    oh_med = defaultdict(list)
    for r in ohrows:
        oh_med[r["strategy"]].append(float(r["median_ns"]))
    ofrac = defaultdict(list)
    for r in ad:
        if r["_ok"] and r["total_ns"] > 0:
            ofrac[r["experiment"].split("/")[-1]].append(
                r["selection_ns"] / r["total_ns"])
    h5_ok = bool(oh_med) and all(med(v) <= 5e4 for v in oh_med.values()) and \
        all(med(v) <= 0.01 for v in ofrac.values()) and \
        all(float(np.percentile(v, 95)) <= 0.02 for v in ofrac.values())
    h5v = "accepted" if h5_ok else "inconclusive"
    c5 = analysis.get("hypotheses", {}).get("H5", {})
    check("H5_verdict_matches_raw", c5.get("verdict") == h5v,
          f"max median selection {max(med(v) for v in oh_med.values()):.0f} ns, "
          f"max median fraction {max(med(v) for v in ofrac.values())*100:.4f}% -> {h5v}; "
          f"claimed {c5.get('verdict')}")

    # --- E8/H6 pressure ------------------------------------------------------
    _, e8 = read_raw(os.path.join(RAW, "E8_raw.csv"))
    cv_by = defaultdict(list)
    for r in e8:
        if not r["_ok"]:
            continue
        lv = int(r["experiment"].split("p")[-1])
        st = "fixed" if r["candidate"].startswith("fixed/") else "rule"
        cv_by[(lv, st)].append(r["time_ns"])
    # CV recomputed from per-round values per case, then median over cases.
    case_cv = defaultdict(list)
    for r in e8:
        if r["_ok"]:
            lv = int(r["experiment"].split("p")[-1])
            st = "fixed" if r["candidate"].startswith("fixed/") else "rule"
            case_cv[(lv, st, r["workload"], r["problem"])].append(r["time_ns"])
    lvls = sorted({k[0] for k in case_cv})
    h6v, h6detail = "inconclusive", "no pressure data"
    if lvls:
        hi = max(lvls)
        cf = [float(np.std(v, ddof=1) / np.mean(v)) for k, v in case_cv.items()
              if k[0] == hi and k[1] == "fixed" and len(v) > 1]
        cr = [float(np.std(v, ddof=1) / np.mean(v)) for k, v in case_cv.items()
              if k[0] == hi and k[1] == "rule" and len(v) > 1]
        if cf and cr:
            mf, mr = med(cf), med(cr)
            h6v = "accepted" if mr <= 0.9 * mf else (
                "rejected" if mr >= 0.98 * mf else "inconclusive")
            h6detail = f"level {hi} MB: median CV fixed={mf:.4f}, rule={mr:.4f} -> {h6v}"
    c6 = analysis.get("hypotheses", {}).get("H6", {})
    check("H6_verdict_matches_raw", c6.get("verdict") == h6v, h6detail + f"; claimed {c6.get('verdict')}")

    # --- predictions recorded -----------------------------------------------
    model_strats = [s for s in strategies if s in ("linreg", "tree")]
    pred_ok = True
    pred_detail = []
    for s in model_strats:
        vals = [r for r in ad if r["_ok"] and r["experiment"].endswith("/" + s)]
        frac = sum(1 for r in vals if r["predicted_ns"] > 0) / max(1, len(vals))
        pred_ok = pred_ok and frac > 0.99
        pred_detail.append(f"{s}:{frac*100:.0f}%")
    check("model_predictions_recorded", pred_ok, ", ".join(pred_detail))

    # --- repeatability -------------------------------------------------------
    _, evb = read_raw(os.path.join(RAW, "eval_B_raw.csv"))
    evb_med = defaultdict(list)
    for r in evb:
        if r["_ok"]:
            evb_med[(r["workload"], r["problem"], r["candidate"])].append(r["time_ns"])
    evb_med = {k: med(v) for k, v in evb_med.items()}
    common = set(evb_med) & set(ev_med)
    rel = [abs(ev_med[k] - evb_med[k]) / (0.5 * (ev_med[k] + evb_med[k]))
           for k in common if ev_med[k] > 0 and evb_med[k] > 0]
    frac10 = sum(1 for x in rel if x <= 0.10) / len(rel) if rel else 0
    a10 = analysis.get("E10", {}).get("fixed_sessions", {})
    check("repeatability_recomputed",
          bool(rel) and frac10 >= 0.9 and
          abs((a10.get("fraction_within_10pct") or 0) - frac10) < 1e-9,
          f"{len(rel)} cases, {frac10*100:.1f}% within 10%, claimed "
          f"{100*(a10.get('fraction_within_10pct') or 0):.1f}%")

    # --- analysis values match raw ------------------------------------------
    mismatches = []
    for c in analysis.get("E5", {}).get("cases", []):
        key = (c["workload"], c["problem"])
        f = c.get("fixed_candidate")
        fm = ev_med.get((c["workload"], c["problem"], f)) if f else None
        if c.get("fixed_ns") and fm and abs(c["fixed_ns"] - fm) > 1e-6 * max(1, fm):
            mismatches.append(f"{key}:fixed {c['fixed_ns']} vs {fm}")
        for s, a in c.get("adaptive", {}).items():
            am = ad_med.get(key, {}).get(s)
            if a.get("total_ns") and am and abs(a["total_ns"] - am) > 1e-6 * max(1, am):
                mismatches.append(f"{key}:{s} {a['total_ns']} vs {am}")
    check("summary_matches_raw_medians", not mismatches,
          f"{len(mismatches)} mismatches (first 3: {mismatches[:3]})")

    # --- experiments attempted ----------------------------------------------
    # E5 is the fixed-candidate matrix in eval_A_raw.csv plus adaptive_A_raw.csv.
    need = ["E1_raw.csv", "E2_raw.csv", "E3_raw.csv", "E4_raw.csv",
            "E7_raw.csv", "E8_raw.csv", "E1_manifest.json", "E2_manifest.json",
            "E3_manifest.json", "E4_manifest.json", "E7_manifest.json",
            "E8_manifest.json", "eval_A_raw.csv", "eval_B_raw.csv",
            "adaptive_A_raw.csv", "adaptive_B_raw.csv", "overhead_A.csv"]
    absent = [f for f in need if not os.path.exists(os.path.join(RAW, f))
              or os.path.getsize(os.path.join(RAW, f)) < 100]
    check("mandatory_experiments_present", not absent, f"missing/small={absent}")

    # --- report consistency --------------------------------------------------
    report_path = os.path.join(OUT, "report.md")
    report = open(report_path).read() if os.path.exists(report_path) else ""
    verdicts_in_report = all(
        analysis.get("hypotheses", {}).get(h, {}).get("verdict", "x") in report
        for h in ("H1", "H2", "H3", "H4", "H5", "H6"))
    check("report_exists_and_consistent", bool(report) and verdicts_in_report,
          f"{len(report)} bytes, verdicts present={verdicts_in_report}")

    # --- final ---------------------------------------------------------------
    passed = sum(1 for c in checks if c["pass"])
    overall = passed == len(checks)
    result = {
        "overall_pass": overall,
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
        "recomputed": {
            "E5_best_strategy": best_s,
            "E5_best_geomean": rec.get(best_s, {}).get("g") if best_s else None,
            "H1_geomean": h1g,
            "H2_geomean": g3,
            "E8_max_cv": {s: med([float(np.std(v, ddof=1)/np.mean(v)) for k, v in case_cv.items()
                                  if k[0] == (max(lvls) if lvls else 0) and k[1] == s and len(v) > 1])
                          for s in ("fixed", "rule")} if lvls else {},
            "E10_fraction_within_10pct": frac10,
            "max_peak_rss_kb": max_peak,
        },
        "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(OUT, "verification.json"), "w") as f:
        json.dump(result, f, indent=2, allow_nan=True)

    # Append (idempotently) to the report.
    if report:
        marker = "\n## Independent verification\n"
        report = report.split(marker)[0].rstrip() + "\n"
        lines = [marker, f"Overall: **{'PASS' if overall else 'FAIL'}** "
                         f"({passed}/{len(checks)} checks).\n",
                 "| Check | Result | Detail |", "|---|---|---|"]
        for c in checks:
            lines.append(f"| {c['check']} | {'PASS' if c['pass'] else 'FAIL'} | "
                         f"{c['detail']} |")
        report += "\n".join(lines) + "\n"
        with open(report_path, "w") as f:
            f.write(report)

    print(f"verification: {'PASS' if overall else 'FAIL'} ({passed}/{len(checks)})")
    for c in checks:
        if not c["pass"]:
            print(f"  FAIL {c['check']}: {c['detail']}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
