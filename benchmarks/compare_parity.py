#!/usr/bin/env python3
"""Compare Rust (coxph-cli --release) vs independent Python oracle on parity.csv and scale.csv.

Verifies exact numerical parity (target max_abs_diff <= 1e-8) across:
  - Cox PH Efron (unstratified): betas, model SEs, Lin-Wei robust SEs, logLik, null logLik, LRT, Wald, Score, C-index
  - Cox PH Breslow (unstratified): betas, model SEs, logLik, null logLik
  - Cox PH Efron (stratified): betas, model SEs, Lin-Wei robust SEs, logLik, null logLik
  - Schoenfeld / Grambsch-Therneau PH tests (KM transform): global & per-covariate chi2, rho, p-values
  - Kaplan-Meier survival curve, Greenwood SE, log CI, Nelson-Aalen cumulative hazard & SE
  - RMST (one-sample & two-sample comparison) with Greenwood variance
  - Aalen-Johansen CIF & Aalen (1978) SE
  - Fine & Gray (1999) subdistribution hazards: betas, FG sandwich SEs, naive SEs, pseudo-logLik

Also measures Rust peak RSS via os.wait4(RUSAGE_CHILDREN) and prints a JSON summary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TOL = 1e-8


def find_rust_bin(repo_root: Path) -> list[str]:
    """Locate compiled release coxph-cli binary or fall back to cargo run --release."""
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(repo_root / "target")))
    bin_path = target_dir / "release" / "coxph-cli"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return [str(bin_path)]
    return ["cargo", "run", "--release", "--quiet", "--bin", "coxph-cli", "--"]


def run_with_rss(cmd: list[str], cwd: Path) -> tuple[str, float]:
    """Run subprocess and measure its peak RSS in MiB using os.wait4 without pipe deadlock."""
    with tempfile.TemporaryFile(mode="w+") as out_f, tempfile.TemporaryFile(mode="w+") as err_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
            text=True,
        )
        _, status, rusage = os.wait4(proc.pid, 0)
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    exit_code = os.waitstatus_to_exitcode(status)
    if exit_code != 0:
        raise RuntimeError(f"Command failed ({exit_code}): {' '.join(cmd)}\nSTDERR:\n{stderr}")
    rss_raw = rusage.ru_maxrss
    rss_mb = float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    return stdout, rss_mb


def diff_metric(rust_val: Any, py_val: Any, tol: float = TOL) -> dict[str, Any]:
    """Compute max_abs_diff, max_rel_diff, and pass flag for scalar or array values."""
    r = np.asarray(rust_val, dtype=np.float64)
    p = np.asarray(py_val, dtype=np.float64)
    if r.shape != p.shape:
        return {
            "shape_rust": list(r.shape),
            "shape_python": list(p.shape),
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
            "pass": False,
        }
    abs_diff = np.abs(r - p)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    denom = np.maximum(np.abs(p), 1e-15)
    max_rel = float(np.max(abs_diff / denom)) if abs_diff.size else 0.0
    return {
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "tol": tol,
        "pass": bool(np.isfinite(max_abs) and max_abs <= tol),
    }


def compare_suite(rust_data: dict[str, Any], py_data: dict[str, Any], tol: float = TOL) -> dict[str, Any]:
    """Compare every numerical field between Rust parity output and Python oracle."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Cox PH Efron (unstratified).
    re = rust_data["cox_efron"]
    pe = py_data["cox_efron"]
    checks["cox_efron.coefficients"] = diff_metric(re["coefficients"], pe["coefficients"], tol)
    checks["cox_efron.std_errors"] = diff_metric(re["std_errors"], pe["std_errors"], tol)
    checks["cox_efron.robust_std_errors"] = diff_metric(re["robust_std_errors"], pe["robust_std_errors"], tol)
    checks["cox_efron.log_likelihood_null"] = diff_metric(re["log_likelihood_null"], pe["log_likelihood_null"], tol)
    checks["cox_efron.log_likelihood"] = diff_metric(re["log_likelihood"], pe["log_likelihood"], tol)
    checks["cox_efron.lrt.statistic"] = diff_metric(re["lrt"]["statistic"], pe["lrt"]["statistic"], tol)
    checks["cox_efron.wald.statistic"] = diff_metric(re["wald"]["statistic"], pe["wald"]["statistic"], tol)
    checks["cox_efron.score.statistic"] = diff_metric(re["score"]["statistic"], pe["score"]["statistic"], tol)
    checks["cox_efron.concordance"] = diff_metric(re["concordance"], pe["concordance"], tol)

    # 2. Cox PH Breslow (unstratified).
    rb = rust_data["cox_breslow"]
    pb = py_data["cox_breslow"]
    checks["cox_breslow.coefficients"] = diff_metric(rb["coefficients"], pb["coefficients"], tol)
    checks["cox_breslow.std_errors"] = diff_metric(rb["std_errors"], pb["std_errors"], tol)
    checks["cox_breslow.log_likelihood_null"] = diff_metric(rb["log_likelihood_null"], pb["log_likelihood_null"], tol)
    checks["cox_breslow.log_likelihood"] = diff_metric(rb["log_likelihood"], pb["log_likelihood"], tol)

    # 3. Cox PH Efron (stratified).
    if "cox_stratified" in rust_data and "cox_stratified" in py_data:
        rs = rust_data["cox_stratified"]
        ps = py_data["cox_stratified"]
        checks["cox_stratified.coefficients"] = diff_metric(rs["coefficients"], ps["coefficients"], tol)
        checks["cox_stratified.std_errors"] = diff_metric(rs["std_errors"], ps["std_errors"], tol)
        checks["cox_stratified.robust_std_errors"] = diff_metric(rs["robust_std_errors"], ps["robust_std_errors"], tol)
        checks["cox_stratified.log_likelihood_null"] = diff_metric(rs["log_likelihood_null"], ps["log_likelihood_null"], tol)
        checks["cox_stratified.log_likelihood"] = diff_metric(rs["log_likelihood"], ps["log_likelihood"], tol)
        checks["cox_stratified.lrt.statistic"] = diff_metric(rs["lrt"]["statistic"], ps["lrt"]["statistic"], tol)
        checks["cox_stratified.wald.statistic"] = diff_metric(rs["wald"]["statistic"], ps["wald"]["statistic"], tol)

    # 4. Schoenfeld PH test.
    rz = rust_data["schoenfeld"]
    pz = py_data["schoenfeld"]
    checks["schoenfeld.global.statistic"] = diff_metric(rz["global_test"]["statistic"], pz["global_test"]["statistic"], tol)
    checks["schoenfeld.global.p_value"] = diff_metric(rz["global_test"]["p_value"], pz["global_test"]["p_value"], tol)
    checks["schoenfeld.cov.rho"] = diff_metric(
        [c["rho"] for c in rz["covariate_tests"]],
        [c["rho"] for c in pz["covariate_tests"]],
        tol,
    )
    checks["schoenfeld.cov.chi2"] = diff_metric(
        [c["chi2"] for c in rz["covariate_tests"]],
        [c["chi2"] for c in pz["covariate_tests"]],
        tol,
    )
    checks["schoenfeld.cov.p_value"] = diff_metric(
        [c["p_value"] for c in rz["covariate_tests"]],
        [c["p_value"] for c in pz["covariate_tests"]],
        tol,
    )

    # 5. Kaplan-Meier & Nelson-Aalen.
    rk = rust_data["kaplan_meier"]
    pk = py_data["kaplan_meier"]
    checks["km.times"] = diff_metric(rk["times"], pk["times"], tol)
    checks["km.survival"] = diff_metric(rk["survival"], pk["survival"], tol)
    checks["km.eval_survival"] = diff_metric(rk["eval_survival"], pk["eval_survival"], tol)
    checks["km.std_err"] = diff_metric(rk["std_err"], pk["std_err"], tol)
    checks["km.lower_ci"] = diff_metric(rk["lower_ci"], pk["lower_ci"], tol)
    checks["km.upper_ci"] = diff_metric(rk["upper_ci"], pk["upper_ci"], tol)
    checks["nelson_aalen.cum_hazard"] = diff_metric(rk["nelson_aalen_cum_hazard"], pk["nelson_aalen_cum_hazard"], tol)
    checks["nelson_aalen.std_err"] = diff_metric(rk["nelson_aalen_std_err"], pk["nelson_aalen_std_err"], tol)

    # 6. RMST.
    rr = rust_data["rmst"]
    pr = py_data["rmst"]
    for field in ("tau", "rmst", "variance", "std_err", "lower_ci", "upper_ci", "rmtl"):
        checks[f"rmst.{field}"] = diff_metric(rr[field], pr[field], tol)

    if "rmst_compare" in rust_data and "rmst_compare" in py_data:
        rrc = rust_data["rmst_compare"]
        prc = py_data["rmst_compare"]
        for field in ("tau", "arm0_rmst", "arm0_se", "arm1_rmst", "arm1_se", "diff", "diff_se", "ratio", "diff_p_value", "ratio_p_value"):
            checks[f"rmst_compare.{field}"] = diff_metric(rrc[field], prc[field], tol)

    # 7. Aalen-Johansen CIF & Fine-Gray.
    if "aalen_johansen_cif" in rust_data and "aalen_johansen_cif" in py_data:
        ra = rust_data["aalen_johansen_cif"]
        pa = py_data["aalen_johansen_cif"]
        checks["aj_cif.times"] = diff_metric(ra["times"], pa["times"], tol)
        checks["aj_cif.cif"] = diff_metric(ra["cif"], pa["cif"], tol)
        checks["aj_cif.eval_cif"] = diff_metric(ra["eval_cif"], pa["eval_cif"], tol)
        checks["aj_cif.std_err"] = diff_metric(ra["std_err"], pa["std_err"], tol)
        checks["aj_cif.lower_ci"] = diff_metric(ra["lower_ci"], pa["lower_ci"], tol)
        checks["aj_cif.upper_ci"] = diff_metric(ra["upper_ci"], pa["upper_ci"], tol)

    if "fine_gray" in rust_data and "fine_gray" in py_data:
        rf = rust_data["fine_gray"]
        pf = py_data["fine_gray"]
        checks["fine_gray.coefficients"] = diff_metric(rf["coefficients"], pf["coefficients"], tol)
        checks["fine_gray.std_errors"] = diff_metric(rf["std_errors"], pf["std_errors"], tol)
        checks["fine_gray.naive_std_errors"] = diff_metric(rf["naive_std_errors"], pf["naive_std_errors"], tol)
        checks["fine_gray.log_likelihood_null"] = diff_metric(rf["log_likelihood_null"], pf["log_likelihood_null"], tol)
        checks["fine_gray.log_likelihood"] = diff_metric(rf["log_likelihood"], pf["log_likelihood"], tol)

    failed = {k: v for k, v in checks.items() if not v["pass"]}
    worst = max((v["max_abs_diff"] for v in checks.values()), default=0.0)
    return {
        "all_pass": len(failed) == 0,
        "num_checks": len(checks),
        "num_passed": len(checks) - len(failed),
        "num_failed": len(failed),
        "worst_max_abs_diff": worst,
        "failed_checks": failed,
        "checks": checks,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bench_py = os.environ.get("BENCH_PY", sys.executable)
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    scale_csv = repo_root / "benchmarks" / "data" / "scale.csv"
    py_json_path = repo_root / "benchmarks" / "python_results.json"

    if not parity_csv.is_file() or not scale_csv.is_file():
        raise FileNotFoundError("Missing benchmarks/data/*.csv; run benchmarks/generate_data.py first.")

    # Run independent Python benchmark & parity oracle fresh.
    subprocess.run([bench_py, str(repo_root / "benchmarks" / "bench_python.py")], cwd=str(repo_root), check=True)
    py_results = json.loads(py_json_path.read_text(encoding="utf-8"))

    rust_cmd = find_rust_bin(repo_root)
    with tempfile.TemporaryDirectory(prefix="coxph_parity_") as td:
        td_path = Path(td)
        p_out = td_path / "rust_parity.json"
        s_out = td_path / "rust_scale_parity.json"
        b_out = td_path / "rust_scale_bench.json"

        _, rust_parity_rss = run_with_rss(
            [*rust_cmd, "parity", "--input", str(parity_csv), "--output", str(p_out)],
            repo_root,
        )
        rust_parity = json.loads(p_out.read_text(encoding="utf-8"))

        _, rust_scale_parity_rss = run_with_rss(
            [*rust_cmd, "parity", "--input", str(scale_csv), "--output", str(s_out)],
            repo_root,
        )
        rust_scale_parity = json.loads(s_out.read_text(encoding="utf-8"))

        _, rust_scale_bench_rss = run_with_rss(
            [*rust_cmd, "bench", "--input", str(scale_csv), "--runs", "3", "--output", str(b_out)],
            repo_root,
        )
        rust_scale_bench = json.loads(b_out.read_text(encoding="utf-8"))

    cmp_parity = compare_suite(rust_parity, py_results["parity"], TOL)
    cmp_scale = compare_suite(rust_scale_parity, py_results["scale"], TOL)

    py_scale = py_results["scale"]
    speedup_summary = {
        "cox_warm_median_ms": {
            "rust": rust_scale_bench["median_ms"],
            "python": py_scale["median_ms"],
            "speedup_x": py_scale["median_ms"] / rust_scale_bench["median_ms"],
        },
        "cox_e2e_ms": {
            "rust": rust_scale_bench["median_e2e_ms"],
            "python": py_scale["median_e2e_ms"],
            "speedup_x": py_scale["median_e2e_ms"] / rust_scale_bench["median_e2e_ms"],
        },
        "km_ms": {
            "rust": rust_scale_bench["km_ms"],
            "python": py_scale["km_ms"],
            "speedup_x": py_scale["km_ms"] / rust_scale_bench["km_ms"],
        },
        "rmst_ms": {
            "rust": rust_scale_bench["rmst_ms"],
            "python": py_scale["rmst_ms"],
            "speedup_x": py_scale["rmst_ms"] / rust_scale_bench["rmst_ms"],
        },
        "fine_gray_ms": {
            "rust": rust_scale_bench.get("fine_gray_ms"),
            "python": py_scale.get("fine_gray_ms"),
            "speedup_x": (
                py_scale["fine_gray_ms"] / rust_scale_bench["fine_gray_ms"]
                if rust_scale_bench.get("fine_gray_ms") and py_scale.get("fine_gray_ms")
                else None
            ),
        },
        "peak_rss_mb": {
            "rust_bench": rust_scale_bench_rss,
            "rust_parity": rust_scale_parity_rss,
            "rust_small_parity": rust_parity_rss,
            "python": py_scale["peak_rss_mb"],
            "rss_ratio_py_over_rust": py_scale["peak_rss_mb"] / rust_scale_bench_rss,
        },
    }

    report = {
        "tolerance": TOL,
        "overall_pass": cmp_parity["all_pass"] and cmp_scale["all_pass"],
        "rust_binary": " ".join(rust_cmd),
        "rust_threads": rust_scale_bench["threads"],
        "parity_dataset": {
            "n_obs": rust_parity["n_obs"],
            "n_events": rust_parity["n_events"],
            "n_covariates": rust_parity["n_covariates"],
            "all_pass": cmp_parity["all_pass"],
            "num_passed": cmp_parity["num_passed"],
            "num_failed": cmp_parity["num_failed"],
            "worst_max_abs_diff": cmp_parity["worst_max_abs_diff"],
            "failed_checks": cmp_parity["failed_checks"],
            "aj_lifelines_max_abs_diff": py_results["parity"]["aalen_johansen_cif"]["lifelines_max_abs_diff"],
            "lifelines_robust_se_max_abs_diff": py_results["parity"]["cox_efron"].get("lifelines_robust_se_max_abs_diff"),
        },
        "scale_dataset": {
            "n_obs": rust_scale_parity["n_obs"],
            "n_events": rust_scale_parity["n_events"],
            "n_covariates": rust_scale_parity["n_covariates"],
            "all_pass": cmp_scale["all_pass"],
            "num_passed": cmp_scale["num_passed"],
            "num_failed": cmp_scale["num_failed"],
            "worst_max_abs_diff": cmp_scale["worst_max_abs_diff"],
            "failed_checks": cmp_scale["failed_checks"],
        },
        "speedup_scale": speedup_summary,
    }

    print(json.dumps(report, indent=2))
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
