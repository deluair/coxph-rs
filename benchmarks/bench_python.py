#!/usr/bin/env python3
"""Independent Python benchmark and numerical parity oracle for coxph-rs.

Uses lifelines (CoxPHFitter, KaplanMeierFitter, NelsonAalenFitter,
AalenJohansenFitter, restricted_mean_survival_time), statsmodels PHReg
(Breslow Cox tie verification), and vectorized NumPy/SciPy routines for:
  - Exact Greenwood variance of RMST and two-sample RMST comparison
  - Exact Grambsch & Therneau (1994) Schoenfeld PH test (KM transform)
  - Exact Aalen (1978) variance for Aalen-Johansen CIF
  - Fine & Gray (1999) IPCW subdistribution hazards regression & sandwich SE

Writes results to benchmarks/python_results.json.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lifelines import (
    AalenJohansenFitter,
    CoxPHFitter,
    KaplanMeierFitter,
    NelsonAalenFitter,
)
from lifelines.utils import restricted_mean_survival_time
from scipy.stats import chi2, norm
from statsmodels.duration.hazard_regression import PHReg

ALPHA = 0.05
TARGET_CAUSE = 1
META_COLS = {"id", "patient_id", "subject_id", "row_id", "index", "obs_id", "time", "event", "status", "stratum", "strata"}


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (platform-aware ru_maxrss units)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def default_rmst_tau(times: np.ndarray) -> float:
    """Match coxph-cli default_rmst_tau: sorted[((n - 1) * 3) // 4]."""
    sorted_t = np.sort(times)
    idx = ((len(sorted_t) - 1) * 3) // 4
    cand = float(sorted_t[idx])
    return cand if cand > 0.0 else max(float(sorted_t[-1]), 1e-6)


def eval_quantile_times(times: np.ndarray) -> np.ndarray:
    """Match coxph-cli parity eval_times at q in [0.10, 0.25, 0.50, 0.75, 0.90]."""
    sorted_t = np.sort(times)
    n_t = len(sorted_t)
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    idxs = [min(round(q * (n_t - 1)), n_t - 1) for q in qs]
    return sorted_t[idxs]


def step_lookup(curve_times: np.ndarray, curve_vals: np.ndarray, query_times: np.ndarray, default_val: float) -> np.ndarray:
    """Evaluate right-continuous step function at query_times."""
    idxs = np.searchsorted(curve_times, query_times, side="right")
    out = np.full(len(query_times), default_val, dtype=np.float64)
    valid = idxs > 0
    out[valid] = curve_vals[idxs[valid] - 1]
    return out


def step_left_lookup(curve_times: np.ndarray, curve_vals: np.ndarray, query_times: np.ndarray, default_val: float) -> np.ndarray:
    """Evaluate left-limit of right-continuous step function at query_times."""
    idxs = np.searchsorted(curve_times, query_times, side="left")
    out = np.full(len(query_times), default_val, dtype=np.float64)
    valid = idxs > 0
    out[valid] = curve_vals[idxs[valid] - 1]
    return out


def detect_columns(df: pd.DataFrame) -> tuple[list[str], bool, bool]:
    """Identify covariate columns, strata presence, and competing-risks presence."""
    covs = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    has_strata = "stratum" in df.columns
    has_cr = "status" in df.columns and int(df["status"].max()) >= 2
    return covs, has_strata, has_cr


def km_and_na_oracle(times: np.ndarray, events: np.ndarray, alpha: float = ALPHA) -> dict[str, Any]:
    """Compute KM and Nelson-Aalen via lifelines plus exact Greenwood SE and log CI."""
    z = float(norm.ppf(1.0 - 0.5 * alpha))

    t_km0 = time.perf_counter()
    kmf = KaplanMeierFitter(alpha=alpha)
    kmf.fit(times, event_observed=events)
    et = kmf.event_table
    ev_mask = et["observed"].to_numpy(dtype=np.float64) > 0.0
    km_times = et.index.to_numpy(dtype=np.float64)[ev_mask]
    n_risk = et["at_risk"].to_numpy(dtype=np.float64)[ev_mask]
    n_event = et["observed"].to_numpy(dtype=np.float64)[ev_mask]
    surv = kmf.survival_function_.to_numpy(dtype=np.float64).ravel()[ev_mask]

    # Exact Greenwood cumulative variance (setting increment 0 once n_risk == n_event).
    alive = n_risk > n_event
    gw_inc = np.zeros_like(n_risk)
    gw_inc[alive] = n_event[alive] / (n_risk[alive] * (n_risk[alive] - n_event[alive]))
    hit_zero = np.maximum.accumulate(~alive)
    gw_cum = np.cumsum(gw_inc)
    gw_cum[hit_zero] = 0.0
    sigma_log = np.sqrt(np.maximum(gw_cum, 0.0))
    se = np.where(hit_zero, 0.0, surv * sigma_log)
    lower_ci = np.where(hit_zero | (surv <= 0.0), 0.0, np.clip(surv * np.exp(-z * sigma_log), 0.0, 1.0))
    upper_ci = np.where(hit_zero | (surv <= 0.0), 0.0, np.clip(surv * np.exp(z * sigma_log), 0.0, 1.0))
    km_only_ms = (time.perf_counter() - t_km0) * 1e3

    naf = NelsonAalenFitter(nelson_aalen_smoothing=False)
    naf.fit(times, event_observed=events)
    na_et = naf.event_table
    na_mask = na_et["observed"].to_numpy(dtype=np.float64) > 0.0
    na_h = naf.cumulative_hazard_.to_numpy(dtype=np.float64).ravel()[na_mask]
    na_v = np.cumsum(n_event / (n_risk * n_risk))
    na_se = np.sqrt(np.maximum(na_v, 0.0))

    eval_t = eval_quantile_times(times)
    eval_s = step_lookup(km_times, surv, eval_t, 1.0)

    return {
        "kmf": kmf,
        "km_ms": km_only_ms,
        "times": km_times,
        "n_risk": n_risk,
        "n_event": n_event,
        "survival": surv,
        "std_err": se,
        "lower_ci": lower_ci,
        "upper_ci": upper_ci,
        "eval_times": eval_t,
        "eval_survival": eval_s,
        "nelson_aalen_cum_hazard": na_h,
        "nelson_aalen_std_err": na_se,
    }


def rmst_oracle(
    km_times: np.ndarray,
    n_risk: np.ndarray,
    n_event: np.ndarray,
    surv: np.ndarray,
    kmf: KaplanMeierFitter,
    tau: float,
    alpha: float = ALPHA,
) -> tuple[dict[str, float], float]:
    """RMST point estimate + exact Greenwood variance in vectorized NumPy, cross-checked against lifelines."""
    t_rmst0 = time.perf_counter()
    z = float(norm.ppf(1.0 - 0.5 * alpha))

    # Exact tail areas A_k = \int_{t_k}^{tau} S(t) dt over event times in (0, tau).
    start_idx = int(np.searchsorted(km_times, 0.0, side="right"))
    end_idx = int(np.searchsorted(km_times, tau, side="left"))
    t_sub = km_times[start_idx:end_idx]
    s_sub = surv[start_idx:end_idx]
    s0 = float(step_lookup(km_times, surv, np.array([0.0]), 1.0)[0])

    edges = np.concatenate([[0.0], t_sub, [tau]])
    levels = np.concatenate([[s0], s_sub])
    step_areas = levels * np.diff(edges)
    tail_areas = np.cumsum(step_areas[::-1])[::-1]
    rmst_np = float(tail_areas[0])

    y_sub = n_risk[start_idx:end_idx]
    d_sub = n_event[start_idx:end_idx]
    alive = y_sub > d_sub
    a_k = tail_areas[1:]
    var_terms = np.zeros_like(y_sub)
    var_terms[alive] = (d_sub[alive] / (y_sub[alive] * (y_sub[alive] - d_sub[alive]))) * (a_k[alive] ** 2)
    variance = float(np.sum(var_terms))
    if start_idx > 0:
        y0 = n_risk[:start_idx]
        d0 = n_event[:start_idx]
        a0 = y0 > d0
        variance += float(np.sum((d0[a0] / (y0[a0] * (y0[a0] - d0[a0]))) * (rmst_np**2)))
    se = float(np.sqrt(max(variance, 0.0)))
    rmtl = float(tau - rmst_np)
    rmst_ms = (time.perf_counter() - t_rmst0) * 1e3

    # Cross-check against lifelines restricted_mean_survival_time outside timing window.
    rmst_ll = float(restricted_mean_survival_time(kmf, t=tau))
    if abs(rmst_ll - rmst_np) > 1e-10:
        raise RuntimeError(f"RMST lifelines vs NumPy mismatch: {rmst_ll} vs {rmst_np}")

    return (
        {
            "tau": float(tau),
            "rmst": rmst_np,
            "variance": variance,
            "std_err": se,
            "lower_ci": float(rmst_np - z * se),
            "upper_ci": float(rmst_np + z * se),
            "rmtl": rmtl,
            "rmtl_lower_ci": float(rmtl - z * se),
            "rmtl_upper_ci": float(rmtl + z * se),
        },
        rmst_ms,
    )


def rmst_compare_oracle(times: np.ndarray, events: np.ndarray, arm: np.ndarray, tau: float, alpha: float = ALPHA) -> dict[str, float]:
    """Two-sample RMST comparison (arm1 vs arm0) at common horizon tau."""
    z = float(norm.ppf(1.0 - 0.5 * alpha))
    m0 = arm == 0
    m1 = arm == 1
    tau_cmp = min(float(tau), float(times[m0].max()), float(times[m1].max()))
    km0 = km_and_na_oracle(times[m0], events[m0], alpha)
    km1 = km_and_na_oracle(times[m1], events[m1], alpha)
    r0, _ = rmst_oracle(km0["times"], km0["n_risk"], km0["n_event"], km0["survival"], km0["kmf"], tau_cmp, alpha)
    r1, _ = rmst_oracle(km1["times"], km1["n_risk"], km1["n_event"], km1["survival"], km1["kmf"], tau_cmp, alpha)

    diff = r1["rmst"] - r0["rmst"]
    diff_se = float(np.sqrt(r1["variance"] + r0["variance"]))
    diff_p = float(2.0 * norm.sf(abs(diff / diff_se))) if diff_se > 0.0 else (1.0 if diff == 0.0 else 0.0)
    ratio = r1["rmst"] / r0["rmst"]
    log_ratio_se = float(np.sqrt(r1["variance"] / (r1["rmst"] ** 2) + r0["variance"] / (r0["rmst"] ** 2)))
    ratio_p = float(2.0 * norm.sf(abs(np.log(ratio) / log_ratio_se))) if log_ratio_se > 0.0 else (1.0 if ratio == 1.0 else 0.0)

    return {
        "tau": tau_cmp,
        "arm0_rmst": r0["rmst"],
        "arm0_se": r0["std_err"],
        "arm1_rmst": r1["rmst"],
        "arm1_se": r1["std_err"],
        "diff": diff,
        "diff_se": diff_se,
        "diff_lower_ci": float(diff - z * diff_se),
        "diff_upper_ci": float(diff + z * diff_se),
        "diff_p_value": diff_p,
        "ratio": ratio,
        "ratio_lower_ci": float(ratio * np.exp(-z * log_ratio_se)),
        "ratio_upper_ci": float(ratio * np.exp(z * log_ratio_se)),
        "ratio_p_value": ratio_p,
    }


def _pack_cox_lifelines(
    cph: CoxPHFitter,
    covs: list[str],
    robust_cov: np.ndarray | None = None,
    compute_c: bool = True,
) -> dict[str, Any]:
    """Extract Cox PH fields from fitted lifelines CoxPHFitter."""
    coefs = cph.params_.reindex(covs).to_numpy(dtype=np.float64)
    ses = cph.standard_errors_.reindex(covs).to_numpy(dtype=np.float64)
    cov = cph.variance_matrix_.reindex(index=covs, columns=covs).to_numpy(dtype=np.float64)
    ll = float(cph.log_likelihood_)
    llr = float(cph.log_likelihood_ratio_test().test_statistic)
    ll_null = float(ll - 0.5 * llr)
    wald_cov = robust_cov if robust_cov is not None else cov
    wald_stat = float(coefs @ np.linalg.solve(wald_cov, coefs))
    p = len(covs)
    out: dict[str, Any] = {
        "coefficients": coefs.tolist(),
        "std_errors": ses.tolist(),
        "hazard_ratios": np.exp(coefs).tolist(),
        "log_likelihood_null": ll_null,
        "log_likelihood": ll,
        "lrt": {
            "statistic": llr,
            "df": p,
            "p_value": float(chi2.sf(llr, p)),
        },
        "wald": {
            "statistic": wald_stat,
            "df": p,
            "p_value": float(chi2.sf(wald_stat, p)),
        },
    }
    if robust_cov is not None:
        out["robust_std_errors"] = np.sqrt(np.maximum(np.diag(robust_cov), 0.0)).tolist()
    if compute_c:
        out["concordance"] = float(cph.concordance_index_)
    return out


def _lin_wei_robust_cov_efron(
    times: np.ndarray,
    events: np.ndarray,
    x: np.ndarray,
    beta: np.ndarray,
    cov_model: np.ndarray,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(N log N) Therneau & Grambsch (2000) Efron Lin-Wei sandwich covariance.

    Matches R survival::coxph(..., ties="efron", robust=TRUE). Note lifelines 0.30
    _compute_score_within_strata has an O(N^2) loop marked "# TODO: doesn't handle ties."
    """
    p = x.shape[1]
    meat = np.zeros((p, p), dtype=np.float64)
    if strata is None:
        groups = [np.arange(len(times))]
    else:
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]

    for idxs in groups:
        t_g = times[idxs]
        e_g = events[idxs].astype(np.int64)
        x_g = x[idxs]
        lp = x_g @ beta
        max_eta = float(np.max(lp))
        r_g = np.exp(lp - max_eta)

        # Sort descending by time, then censored (0) before event (1).
        order = np.lexsort((e_g, -t_g))
        t_d = t_g[order]
        e_d = e_g[order]
        x_d = x_g[order]
        r_d = r_g[order]
        n_g = len(t_d)

        chg = np.empty(n_g, dtype=bool)
        chg[0] = True
        chg[1:] = t_d[1:] != t_d[:-1]
        starts = np.flatnonzero(chg)
        ends = np.append(starts[1:], n_g)
        n_blk = len(starts)

        s0_all = np.cumsum(r_d)
        s1_all = np.cumsum(r_d[:, None] * x_d, axis=0)
        ev_counts = np.add.reduceat(e_d, starts)

        u_mat = np.zeros((n_g, p), dtype=np.float64)
        h_full = np.zeros(n_blk, dtype=np.float64)
        g_full = np.zeros((n_blk, p), dtype=np.float64)

        for b in np.flatnonzero(ev_counts > 0):
            lo = int(starts[b])
            hi = int(ends[b])
            d = int(ev_counts[b])
            s0 = float(s0_all[hi - 1])
            s1 = s1_all[hi - 1]
            ev_sl = slice(hi - d, hi)
            r_ev = r_d[ev_sl]
            x_ev = x_d[ev_sl]
            d0 = float(np.sum(r_ev))
            d1 = np.sum(r_ev[:, None] * x_ev, axis=0)

            if d == 1:
                xb = s1 / s0
                hf = 1.0 / s0
                gf = hf * xb
                he = hf
                ge = gf
            else:
                phis = np.arange(d, dtype=np.float64) / d
                a0 = s0 - phis * d0
                a1 = s1[None, :] - phis[:, None] * d1[None, :]
                xbl = a1 / a0[:, None]
                xb = np.mean(xbl, axis=0)
                hl = 1.0 / a0
                hf = float(np.sum(hl))
                gf = np.sum(hl[:, None] * xbl, axis=0)
                ev_w = (1.0 - phis) * hl
                he = float(np.sum(ev_w))
                ge = np.sum(ev_w[:, None] * xbl, axis=0)

            h_full[b] = hf
            g_full[b] = gf
            u_mat[ev_sl] += (x_ev - xb[None, :]) - r_ev[:, None] * (x_ev * he - ge[None, :])
            if hi - d > lo:
                r_c = r_d[lo : hi - d]
                x_c = x_d[lo : hi - d]
                u_mat[lo : hi - d] += -r_c[:, None] * (x_c * hf - gf[None, :])

        # Strictly earlier event times t_k < t_b correspond to indices k > b (descending order).
        cum_h = np.cumsum(h_full[::-1])[::-1]
        cum_g = np.cumsum(g_full[::-1], axis=0)[::-1]
        cum_h_lt = np.append(cum_h[1:], 0.0)
        cum_g_lt = np.vstack([cum_g[1:], np.zeros((1, p), dtype=np.float64)])

        blk_idx = np.repeat(np.arange(n_blk), ends - starts)
        u_mat += -r_d[:, None] * (x_d * cum_h_lt[blk_idx, None] - cum_g_lt[blk_idx])
        meat += u_mat.T @ u_mat

    rcov = cov_model @ meat @ cov_model
    return 0.5 * (rcov + rcov.T)


def _score_test_cox_efron(times: np.ndarray, events: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Vectorized score test at beta = 0 under Efron tie handling."""
    p = x.shape[1]
    order = np.argsort(-times, kind="mergesort")
    t_s = times[order]
    e_s = events[order].astype(np.int64)
    x_s = x[order]

    # Unique descending times with events placed AFTER censored at same t for prefix sums.
    # Sort descending by time, then censored (0) before event (1).
    sort_key = np.lexsort((e_s, -t_s))
    t_d = t_s[sort_key]
    e_d = e_s[sort_key]
    x_d = x_s[sort_key]

    # Risk-set prefix sums over all observations.
    n = len(t_d)
    # Identify block starts for distinct times.
    chg = np.empty(n, dtype=bool)
    chg[0] = True
    chg[1:] = t_d[1:] != t_d[:-1]
    starts = np.flatnonzero(chg)
    ends = np.append(starts[1:], n)

    # Prefix sums of 1, x, x x^T in descending time order (inclusive of block end).
    s1_all = np.cumsum(x_d, axis=0)
    xx_flat = (x_d[:, :, None] * x_d[:, None, :]).reshape(n, p * p)
    s2_all = np.cumsum(xx_flat, axis=0)

    ev_mask = e_d == 1
    u = np.zeros(p, dtype=np.float64)
    info = np.zeros((p, p), dtype=np.float64)

    # Reduce across distinct times with events.
    ev_count_per_block = np.add.reduceat(ev_mask.astype(np.int64), starts)
    for b_idx in np.flatnonzero(ev_count_per_block > 0):
        hi = ends[b_idx]
        d = int(ev_count_per_block[b_idx])
        s0 = float(hi)
        s1 = s1_all[hi - 1]
        s2 = s2_all[hi - 1].reshape(p, p)
        ev_slice = slice(hi - d, hi)
        x_ev = x_d[ev_slice]
        d0 = float(d)
        d1 = np.sum(x_ev, axis=0)
        d2 = x_ev.T @ x_ev
        u += d1
        phis = np.arange(d, dtype=np.float64) / d
        a0 = s0 - phis * d0
        a1 = s1[None, :] - phis[:, None] * d1[None, :]
        xbar = a1 / a0[:, None]
        u -= np.sum(xbar, axis=0)
        a2 = s2[None, :, :] - phis[:, None, None] * d2[None, :, :]
        covs = a2 / a0[:, None, None] - xbar[:, :, None] * xbar[:, None, :]
        info += np.sum(covs, axis=0)

    stat = float(u @ np.linalg.solve(info, u))
    return {"statistic": stat, "df": p, "p_value": float(chi2.sf(stat, p))}


def schoenfeld_oracle(
    times: np.ndarray,
    events: np.ndarray,
    x: np.ndarray,
    beta: np.ndarray,
    cov_beta: np.ndarray,
    cov_names: list[str],
    km_times: np.ndarray,
    km_surv: np.ndarray,
) -> dict[str, Any]:
    """Vectorized Grambsch & Therneau (1994) exact score PH test (Efron, KM transform)."""
    n, p = x.shape
    lp = x @ beta
    max_eta = float(np.max(lp))
    r = np.exp(lp - max_eta)

    # Sort descending by time, then censored (0) before event (1).
    order = np.lexsort((events.astype(np.int64), -times))
    t_d = times[order]
    e_d = events[order].astype(np.int64)
    x_d = x[order]
    r_d = r[order]

    chg = np.empty(n, dtype=bool)
    chg[0] = True
    chg[1:] = t_d[1:] != t_d[:-1]
    starts = np.flatnonzero(chg)
    ends = np.append(starts[1:], n)

    s0_all = np.cumsum(r_d)
    rx = r_d[:, None] * x_d
    s1_all = np.cumsum(rx, axis=0)
    rxx = (rx[:, :, None] * x_d[:, None, :]).reshape(n, p * p)
    s2_all = np.cumsum(rxx, axis=0)

    ev_counts = np.add.reduceat(e_d, starts)
    ev_blocks = np.flatnonzero(ev_counts > 0)

    ev_t_list = []
    u_res_list = []
    v_blk_list = []

    for b_idx in ev_blocks:
        hi = ends[b_idx]
        d = int(ev_counts[b_idx])
        s0 = float(s0_all[hi - 1])
        s1 = s1_all[hi - 1]
        s2 = s2_all[hi - 1].reshape(p, p)

        ev_slice = slice(hi - d, hi)
        x_ev = x_d[ev_slice]
        r_ev = r_d[ev_slice]
        d0 = float(np.sum(r_ev))
        rx_ev = r_ev[:, None] * x_ev
        d1 = np.sum(rx_ev, axis=0)
        d2 = rx_ev.T @ x_ev

        if d == 1:
            xbar = s1 / s0
            v_blk = s2 / s0 - np.outer(xbar, xbar)
        else:
            phis = np.arange(d, dtype=np.float64) / d
            a0 = s0 - phis * d0
            a1 = s1[None, :] - phis[:, None] * d1[None, :]
            xbar_l = a1 / a0[:, None]
            xbar = np.mean(xbar_l, axis=0)
            a2 = s2[None, :, :] - phis[:, None, None] * d2[None, :, :]
            v_l = a2 / a0[:, None, None] - xbar_l[:, :, None] * xbar_l[:, None, :]
            v_blk = np.mean(v_l, axis=0)

        ev_t_list.append(np.full(d, t_d[hi - 1], dtype=np.float64))
        u_res_list.append(x_ev - xbar[None, :])
        v_blk_list.append(np.broadcast_to(v_blk[None, :, :], (d, p, p)).copy())

    # Reverse to ascending event time order.
    ev_times = np.concatenate(ev_t_list[::-1])
    u_res = np.vstack(u_res_list[::-1])
    v_ev = np.concatenate(v_blk_list[::-1], axis=0)
    d_total = len(ev_times)

    # Left-continuous KM transform matching R survival::cox.zph(transform = "km").
    g = 1.0 - step_left_lookup(km_times, km_surv, ev_times, 1.0)
    g_c = g - float(np.mean(g))

    scaled = beta[None, :] + d_total * (u_res @ cov_beta.T)
    u_g = g_c @ u_res
    a_mat = np.einsum("k,kij->ij", g_c * g_c, v_ev)
    b_mat = np.einsum("k,kij->ij", g_c, v_ev)
    i_g = a_mat - b_mat @ cov_beta @ b_mat
    i_g = 0.5 * (i_g + i_g.T)

    global_stat = max(float(u_g @ np.linalg.solve(i_g, u_g)), 0.0)
    cov_tests = []
    for j, name in enumerate(cov_names):
        col = scaled[:, j]
        rho = float(np.corrcoef(g_c, col)[0, 1])
        diag_j = float(i_g[j, j])
        chi2_j = max(float(u_g[j] ** 2 / diag_j), 0.0) if diag_j > 1e-15 else 0.0
        cov_tests.append({
            "name": name,
            "rho": rho,
            "chi2": chi2_j,
            "p_value": float(chi2.sf(chi2_j, 1)),
        })

    return {
        "n_events": d_total,
        "global_test": {
            "statistic": global_stat,
            "df": p,
            "p_value": float(chi2.sf(global_stat, p)),
        },
        "covariate_tests": cov_tests,
    }


def aalen_johansen_oracle(times: np.ndarray, status: np.ndarray, target_cause: int = TARGET_CAUSE, alpha: float = ALPHA) -> dict[str, Any]:
    """Aalen-Johansen CIF (cross-checked against lifelines) + exact Aalen (1978) variance."""
    z = float(norm.ppf(1.0 - 0.5 * alpha))

    # Cross-check point estimates against lifelines AalenJohansenFitter (no jitter for exact ties).
    u_times, inv = np.unique(times, return_inverse=True)
    counts_all = np.bincount(inv, minlength=len(u_times)).astype(np.float64)
    d_cause = np.bincount(inv, weights=(status == target_cause).astype(np.float64), minlength=len(u_times))
    d_any = np.bincount(inv, weights=(status >= 1).astype(np.float64), minlength=len(u_times))
    n_risk = np.cumsum(counts_all[::-1])[::-1]

    ev_mask = d_any > 0.0
    t_ev = u_times[ev_mask]
    y = n_risk[ev_mask]
    dc = d_cause[ev_mask]
    da = d_any[ev_mask]

    # Overall event-free survival S_all(t) and left-limit S_all(t^-).
    ratio = np.where(da < y, 1.0 - da / y, 0.0)
    hit_zero = np.maximum.accumulate(da >= y)
    log_s = np.zeros_like(ratio)
    alive_s = ~hit_zero
    log_s[alive_s] = np.log1p(-da[alive_s] / y[alive_s])
    s_all = np.where(hit_zero, 0.0, np.exp(np.cumsum(log_s)))
    s_left = np.concatenate([[1.0], s_all[:-1]])

    cif_inc = s_left * (dc / y)
    cif = np.cumsum(cif_inc)

    # Exact Aalen (1978) variance via O(M) prefix sums (matches MATH_SPEC.md Section 2.3).
    a_m = np.where(y > da, da / (y * (y - da)), 0.0)
    b_m = (s_left**2) * dc * (y - dc) / (y**3)
    c_m = s_left * dc / (y**2)

    p0 = np.cumsum(a_m)
    p1 = np.cumsum(cif * a_m)
    p2 = np.cumsum((cif**2) * a_m)
    q0 = np.cumsum(b_m)
    r0 = np.cumsum(c_m)
    r1 = np.cumsum(cif * c_m)

    var = np.maximum((cif**2) * p0 - 2.0 * cif * p1 + p2 + q0 - 2.0 * cif * r0 + 2.0 * r1, 0.0)
    se = np.sqrt(var)

    # Sanity-check against lifelines AalenJohansenFitter (lifelines requires jitter_level > 0 on tied times).
    if len(times) <= 5_000:
        ajf = AalenJohansenFitter(jitter_level=1e-9, seed=42, calculate_variance=False)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ajf.fit(times, status, event_of_interest=target_cause)
        # Evaluate just after each distinct event time so tiny jitter stays within the same bin.
        ll_cif = step_lookup(
            ajf.cumulative_density_.index.to_numpy(dtype=np.float64),
            ajf.cumulative_density_.to_numpy(dtype=np.float64).ravel(),
            t_ev + 1e-6,
            0.0,
        )
        ll_diff = float(np.max(np.abs(ll_cif - cif)))
    else:
        ll_diff = float("nan")

    eval_t = eval_quantile_times(times)
    eval_cif = step_lookup(t_ev, cif, eval_t, 0.0)

    # Choudhury (2002) log-log confidence intervals on F_k(t) bounded in [0, 1] (matches coxph-core).
    lower_ci = np.zeros_like(cif)
    upper_ci = np.zeros_like(cif)
    for idx_m in range(len(cif)):
        f_val = float(cif[idx_m])
        se_val = float(se[idx_m])
        if f_val <= 0.0:
            lower_ci[idx_m] = 0.0
            upper_ci[idx_m] = 0.0
        elif f_val >= 1.0 or se_val <= 0.0:
            lower_ci[idx_m] = min(max(f_val, 0.0), 1.0)
            upper_ci[idx_m] = min(max(f_val, 0.0), 1.0)
        else:
            denom = f_val * (-np.log(f_val))
            if denom > 0.0:
                arg = z * se_val / denom
                if arg > 700.0:
                    lower_ci[idx_m] = 0.0
                    upper_ci[idx_m] = 1.0
                else:
                    w = float(np.exp(arg))
                    lower_ci[idx_m] = float(np.clip(f_val**w, 0.0, 1.0))
                    upper_ci[idx_m] = float(np.clip(f_val ** (1.0 / w), 0.0, 1.0))
            else:
                lower_ci[idx_m] = float(np.clip(f_val - z * se_val, 0.0, 1.0))
                upper_ci[idx_m] = float(np.clip(f_val + z * se_val, 0.0, 1.0))

    return {
        "times": t_ev,
        "cif": cif,
        "std_err": se,
        "lower_ci": lower_ci,
        "upper_ci": upper_ci,
        "eval_times": eval_t,
        "eval_cif": eval_cif,
        "lifelines_max_abs_diff": ll_diff,
    }


def fine_gray_oracle(
    times: np.ndarray,
    status: np.ndarray,
    x_raw: np.ndarray,
    target_cause: int = TARGET_CAUSE,
    max_iter: int = 50,
    rel_tol: float = 1e-11,
    beta_tol: float = 1e-10,
    grad_tol: float = 1e-9,
) -> dict[str, Any]:
    """Independent vectorized O(N log N + N p^2) Fine & Gray (1999) IPCW estimator."""
    n, p = x_raw.shape
    mu = x_raw.mean(axis=0)
    sd = x_raw.std(axis=0, ddof=0)
    x = (x_raw - mu) / sd

    # Estimate censoring survival distribution G(t) via KM on (T, status == 0).
    censor_ev = (status == 0).astype(np.int64)
    km_c = km_and_na_oracle(times, censor_ev)
    g_times = km_c["times"]
    g_surv = km_c["survival"]

    # Sort ascending by unique time blocks.
    u_times, inv = np.unique(times, return_inverse=True)
    m = len(u_times)
    g_left = step_left_lookup(g_times, g_surv, u_times, 1.0)
    inv_g_left = np.where(g_left > 0.0, 1.0 / g_left, 0.0)

    is_prim = status == target_cause
    is_comp = (status != 0) & (status != target_cause)
    is_cens = status == 0

    d_prim = np.bincount(inv, weights=is_prim.astype(np.float64), minlength=m)
    pm_blocks = np.flatnonzero(d_prim > 0.0)
    d_pm = d_prim[pm_blocks]
    g_pm = g_left[pm_blocks]
    d_prim_sum_x = np.zeros((len(pm_blocks), p), dtype=np.float64)
    prim_idx_map = np.full(m, -1, dtype=np.int64)
    prim_idx_map[pm_blocks] = np.arange(len(pm_blocks))

    prim_obs = np.flatnonzero(is_prim)
    np.add.at(d_prim_sum_x, prim_idx_map[inv[prim_obs]], x[prim_obs])
    total_prim_x = np.sum(d_prim_sum_x, axis=0)

    obs_inv_g = inv_g_left[inv]
    comp_obs = np.flatnonzero(is_comp & (obs_inv_g > 0.0))

    # Precompute upper-triangular indices for symmetric outer-product accumulations.
    iu, ju = np.triu_indices(p)
    tri_len = len(iu)
    x_outer_flat = x[:, iu] * x[:, ju]

    def eval_ll_score_info(beta_s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lp = x @ beta_s
        max_eta = float(np.max(lp))
        r = np.exp(lp - max_eta)
        rx = r[:, None] * x
        rxx = r[:, None] * x_outer_flat

        # Active risk set: sum over T_j >= t_b (descending block suffix sum).
        act_b0 = np.bincount(inv, weights=r, minlength=m)
        act_b1 = np.zeros((m, p), dtype=np.float64)
        act_b2 = np.zeros((m, tri_len), dtype=np.float64)
        np.add.at(act_b1, inv, rx)
        np.add.at(act_b2, inv, rxx)
        act_s0 = np.cumsum(act_b0[::-1])[::-1]
        act_s1 = np.cumsum(act_b1[::-1], axis=0)[::-1]
        act_s2 = np.cumsum(act_b2[::-1], axis=0)[::-1]

        # Prior competing-event set: sum over T_j < t_b, competing (strict ascending prefix sum).
        r_comp = r[comp_obs] * obs_inv_g[comp_obs]
        comp_b0 = np.bincount(inv[comp_obs], weights=r_comp, minlength=m)
        comp_b1 = np.zeros((m, p), dtype=np.float64)
        comp_b2 = np.zeros((m, tri_len), dtype=np.float64)
        np.add.at(comp_b1, inv[comp_obs], r_comp[:, None] * x[comp_obs])
        np.add.at(comp_b2, inv[comp_obs], r_comp[:, None] * x_outer_flat[comp_obs])

        comp_s0 = np.concatenate([[0.0], np.cumsum(comp_b0[:-1])])
        comp_s1 = np.vstack([np.zeros((1, p)), np.cumsum(comp_b1[:-1], axis=0)])
        comp_s2 = np.vstack([np.zeros((1, tri_len)), np.cumsum(comp_b2[:-1], axis=0)])

        s0_t = act_s0[pm_blocks] + g_pm * comp_s0[pm_blocks]
        s1_t = act_s1[pm_blocks] + g_pm[:, None] * comp_s1[pm_blocks]
        s2_t = act_s2[pm_blocks] + g_pm[:, None] * comp_s2[pm_blocks]

        # Exact log-likelihood (accounting for shift max_eta).
        ll = float(np.sum(lp[prim_obs] - max_eta) - np.sum(d_pm * np.log(s0_t)))
        xbar = s1_t / s0_t[:, None]
        score = total_prim_x - np.sum(d_pm[:, None] * xbar, axis=0)

        xbar_outer = xbar[:, iu] * xbar[:, ju]
        omega_tri = np.sum(d_pm[:, None] * (s2_t / s0_t[:, None] - xbar_outer), axis=0)
        omega = np.zeros((p, p), dtype=np.float64)
        omega[iu, ju] = omega_tri
        omega[ju, iu] = omega_tri
        return ll, score, omega, s0_t, xbar

    beta = np.zeros(p, dtype=np.float64)
    ll_null, score, omega, s0_t, xbar = eval_ll_score_info(beta)
    ll = ll_null
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        step = np.linalg.solve(omega, score)
        max_step = float(np.max(np.abs(step)))
        alpha_step = 1.0
        accepted = False
        for _ in range(20):
            cand = beta + alpha_step * step
            ll_c, sc_c, om_c, s0_c, xb_c = eval_ll_score_info(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12 * (1.0 + abs(ll)):
                d_ll = abs(ll_c - ll)
                beta, ll, score, omega, s0_t, xbar = cand, ll_c, sc_c, om_c, s0_c, xb_c
                accepted = True
                if (
                    d_ll <= rel_tol * (1.0 + abs(ll))
                    and max_step * alpha_step <= beta_tol
                    and float(np.max(np.abs(score))) <= grad_tol
                ):
                    converged = True
                break
            alpha_step *= 0.5
        if converged or not accepted:
            break

    # Naive inverse information on original scale.
    omega_inv_s = np.linalg.inv(omega)
    inv_sd = 1.0 / sd
    beta_orig = beta * inv_sd
    cov_naive = omega_inv_s * np.outer(inv_sd, inv_sd)
    naive_se = np.sqrt(np.maximum(np.diag(cov_naive), 0.0))

    # Fine & Gray (1999) O(N p) asymptotic sandwich variance: eta_i + psi_i.
    lp = x @ beta
    max_eta = float(np.max(lp))
    r = np.exp(lp - max_eta)
    h_pm = d_pm / s0_t
    h_pm_xb = h_pm[:, None] * xbar

    # Prefix sums over primary-event blocks for active term (t_m <= T_i).
    pref_h = np.zeros(m, dtype=np.float64)
    pref_h_xb = np.zeros((m, p), dtype=np.float64)
    pref_h[pm_blocks] = h_pm
    pref_h_xb[pm_blocks] = h_pm_xb
    cum_h = np.cumsum(pref_h)
    cum_h_xb = np.cumsum(pref_h_xb, axis=0)

    # Suffix sums over primary-event blocks for competing term (t_m > T_i).
    gh_pm = g_pm * h_pm
    gh_pm_xb = g_pm[:, None] * h_pm_xb
    suff_gh_inc = np.zeros(m, dtype=np.float64)
    suff_gh_xb_inc = np.zeros((m, p), dtype=np.float64)
    suff_gh_inc[pm_blocks] = gh_pm
    suff_gh_xb_inc[pm_blocks] = gh_pm_xb
    # Strictly greater than block b: shift right by 1 from inclusive suffix sum.
    suff_gh = np.concatenate([np.cumsum(suff_gh_inc[::-1])[::-1][1:], [0.0]])
    suff_gh_xb = np.vstack([np.cumsum(suff_gh_xb_inc[::-1], axis=0)[::-1][1:], np.zeros((1, p))])

    # Event-score influence vector eta_i (vectorized O(N p)).
    eta = -(r * cum_h[inv])[:, None] * x + r[:, None] * cum_h_xb[inv]
    eta[prim_obs] += x[prim_obs] - xbar[prim_idx_map[inv[prim_obs]]]
    r_c = r[comp_obs] * obs_inv_g[comp_obs]
    inv_c = inv[comp_obs]
    eta[comp_obs] -= (r_c * suff_gh[inv_c])[:, None] * x[comp_obs] - r_c[:, None] * suff_gh_xb[inv_c]

    # Censoring-martingale influence vector psi_i (vectorized O(N p)).
    # Exact discrete-tie derivative of ln[G(t_m^-) / G(T_j^-)] w.r.t. -h_r^C is I(T_j <= c_r < t_m).
    comp_all_b0 = np.bincount(inv[comp_obs], weights=r_c, minlength=m)
    comp_all_b1 = np.zeros((m, p), dtype=np.float64)
    np.add.at(comp_all_b1, inv[comp_obs], r_c[:, None] * x[comp_obs])
    comp_pref_0 = np.cumsum(comp_all_b0)
    comp_pref_1 = np.cumsum(comp_all_b1, axis=0)

    d_cens = np.bincount(inv, weights=is_cens.astype(np.float64), minlength=m)
    pi_u = np.cumsum(np.bincount(inv, minlength=m).astype(np.float64)[::-1])[::-1]
    c_blocks = np.flatnonzero(d_cens > 0.0)
    # Exact Fine & Gray (1999, eq. 9) sign: +(c1 * suff_gh - c0 * suff_gh_xb).
    q_c = comp_pref_1[c_blocks] * suff_gh[c_blocks, None] - comp_pref_0[c_blocks, None] * suff_gh_xb[c_blocks]
    q_over_pi = q_c / pi_u[c_blocks, None]

    c_haz_term = np.zeros((m, p), dtype=np.float64)
    c_haz_term[c_blocks] = q_over_pi * (d_cens[c_blocks] / pi_u[c_blocks])[:, None]
    cum_c_haz = np.cumsum(c_haz_term, axis=0)

    q_over_pi_full = np.zeros((m, p), dtype=np.float64)
    q_over_pi_full[c_blocks] = q_over_pi
    psi = -cum_c_haz[inv]
    cens_obs = np.flatnonzero(is_cens)
    psi[cens_obs] += q_over_pi_full[inv[cens_obs]]

    infl = eta + psi
    meat = infl.T @ infl
    cov_fg_s = omega_inv_s @ meat @ omega_inv_s
    cov_fg = cov_fg_s * np.outer(inv_sd, inv_sd)
    fg_se = np.sqrt(np.maximum(np.diag(cov_fg), 0.0))

    return {
        "target_cause": target_cause,
        "n_obs": n,
        "n_events_primary": int(is_prim.sum()),
        "n_events_competing": int(is_comp.sum()),
        "n_censored": int(is_cens.sum()),
        "iterations": iters,
        "converged": converged,
        "log_likelihood_null": ll_null,
        "log_likelihood": ll,
        "coefficients": beta_orig.tolist(),
        "std_errors": fg_se.tolist(),
        "naive_std_errors": naive_se.tolist(),
        "sub_hazard_ratios": np.exp(beta_orig).tolist(),
    }


def run_dataset(csv_path: Path, warm_runs: int = 1, include_full_parity: bool = True) -> dict[str, Any]:
    """Run all Python estimators and timings on one survival CSV dataset."""
    t_io0 = time.perf_counter()
    df = pd.read_csv(csv_path)
    io_ms = (time.perf_counter() - t_io0) * 1e3

    covs, has_strata, has_cr = detect_columns(df)
    times = df["time"].to_numpy(dtype=np.float64)
    events = df["event"].to_numpy(dtype=np.int64)
    x = df[covs].to_numpy(dtype=np.float64)
    tau = default_rmst_tau(times)

    # Match Rust/R/Stata convergence accuracy (same 6 Newton iterations on both parity.csv and scale.csv).
    # lifelines checks newton_decrement < precision and rel_ll < r_precision BEFORE applying delta;
    # precision=1e-18, r_precision=0.0 prevents premature 5-iter exit on parity.csv without adding steps on scale.csv.
    fit_opts = {"step_size": 1.0, "precision": 1e-18, "r_precision": 0.0, "max_steps": 50}
    cols_unstrat = [*covs, "time", "event"]
    df_unstrat = df[cols_unstrat]

    # 1. Cox PH Efron (unstratified) via lifelines.
    t0 = time.perf_counter()
    cph_efron = CoxPHFitter(baseline_estimation_method="breslow")
    cph_efron.fit(df_unstrat, duration_col="time", event_col="event", fit_options=fit_opts)
    cox_efron_ms = (time.perf_counter() - t0) * 1e3

    # Warm timing runs for primary benchmark model (stratified if stratum present, matching coxph-cli bench).
    df_bench = df[[*covs, "time", "event", "stratum"]] if has_strata else df_unstrat
    bench_runs_ms = []
    cph_bench = None
    for _ in range(warm_runs):
        tb = time.perf_counter()
        cph_b = CoxPHFitter(baseline_estimation_method="breslow")
        cph_b.fit(
            df_bench,
            duration_col="time",
            event_col="event",
            strata="stratum" if has_strata else None,
            fit_options=fit_opts,
        )
        bench_runs_ms.append((time.perf_counter() - tb) * 1e3)
        cph_bench = cph_b
    median_cox_ms = float(np.median(bench_runs_ms))

    # Full parity suite details.
    result: dict[str, Any] = {
        "input": str(csv_path),
        "n_obs": len(df),
        "n_events": int(events.sum()),
        "n_covariates": len(covs),
        "covariates": covs,
        "has_strata": has_strata,
        "has_competing_risks": has_cr,
        "io_ms": io_ms,
        "cox_unstrat_efron_ms": cox_efron_ms,
        "bench_runs_ms": bench_runs_ms,
        "median_ms": median_cox_ms,
        "median_e2e_ms": io_ms + median_cox_ms,
    }

    if include_full_parity:
        # Exact Efron Lin-Wei robust sandwich covariance (unstratified).
        beta_e = cph_efron.params_.reindex(covs).to_numpy(dtype=np.float64)
        cov_e = cph_efron.variance_matrix_.reindex(index=covs, columns=covs).to_numpy(dtype=np.float64)
        rcov_e = _lin_wei_robust_cov_efron(times, events, x, beta_e, cov_e, strata=None)
        cox_efron_dict = _pack_cox_lifelines(cph_efron, covs, robust_cov=rcov_e, compute_c=True)
        cox_efron_dict["score"] = _score_test_cox_efron(times, events, x)
        if len(df) <= 5_000:
            # Informational comparison vs lifelines built-in robust SE (known tie TODO in lifelines 0.30).
            cph_efron_rob = CoxPHFitter(baseline_estimation_method="breslow")
            cph_efron_rob.fit(df_unstrat, duration_col="time", event_col="event", robust=True, fit_options=fit_opts)
            ll_rse = cph_efron_rob.standard_errors_.reindex(covs).to_numpy(dtype=np.float64)
            cox_efron_dict["lifelines_robust_se_max_abs_diff"] = float(
                np.max(np.abs(ll_rse - np.asarray(cox_efron_dict["robust_std_errors"])))
            )
        result["cox_efron"] = cox_efron_dict

        # Breslow Cox PH via statsmodels PHReg.
        t_br = time.perf_counter()
        ph_b = PHReg(times, x, status=events, ties="breslow")
        res_b = ph_b.fit(tol=1e-12, maxiter=200)
        breslow_ms = (time.perf_counter() - t_br) * 1e3
        ll_null_b = float(ph_b.loglike(np.zeros(len(covs))))
        result["cox_breslow_ms"] = breslow_ms
        result["cox_breslow"] = {
            "coefficients": np.asarray(res_b.params, dtype=np.float64).tolist(),
            "std_errors": np.asarray(res_b.bse, dtype=np.float64).tolist(),
            "hazard_ratios": np.exp(np.asarray(res_b.params, dtype=np.float64)).tolist(),
            "log_likelihood_null": ll_null_b,
            "log_likelihood": float(res_b.llf),
        }

        # Stratified Cox PH Efron via lifelines + exact Efron Lin-Wei robust covariance.
        if has_strata and cph_bench is not None:
            beta_s = cph_bench.params_.reindex(covs).to_numpy(dtype=np.float64)
            cov_s = cph_bench.variance_matrix_.reindex(index=covs, columns=covs).to_numpy(dtype=np.float64)
            strata_arr = df["stratum"].to_numpy(dtype=np.int64)
            rcov_s = _lin_wei_robust_cov_efron(times, events, x, beta_s, cov_s, strata=strata_arr)
            result["cox_stratified"] = _pack_cox_lifelines(cph_bench, covs, robust_cov=rcov_s, compute_c=False)

        # Kaplan-Meier & Nelson-Aalen (time KM-only fairly against Rust kaplan_meier).
        km = km_and_na_oracle(times, events, ALPHA)
        result["km_ms"] = km["km_ms"]
        result["kaplan_meier"] = {
            "times": km["times"].tolist(),
            "n_risk": km["n_risk"].tolist(),
            "n_event": km["n_event"].tolist(),
            "survival": km["survival"].tolist(),
            "std_err": km["std_err"].tolist(),
            "lower_ci": km["lower_ci"].tolist(),
            "upper_ci": km["upper_ci"].tolist(),
            "eval_times": km["eval_times"].tolist(),
            "eval_survival": km["eval_survival"].tolist(),
            "nelson_aalen_cum_hazard": km["nelson_aalen_cum_hazard"].tolist(),
            "nelson_aalen_std_err": km["nelson_aalen_std_err"].tolist(),
        }

        # Schoenfeld PH test (unstratified Efron, KM transform).
        t_zph = time.perf_counter()
        beta_e = cph_efron.params_.reindex(covs).to_numpy(dtype=np.float64)
        cov_e = cph_efron.variance_matrix_.reindex(index=covs, columns=covs).to_numpy(dtype=np.float64)
        zph = schoenfeld_oracle(times, events, x, beta_e, cov_e, covs, km["times"], km["survival"])
        result["schoenfeld_ms"] = (time.perf_counter() - t_zph) * 1e3
        result["schoenfeld"] = zph

        # RMST one-sample + two-sample comparison if treatment column present.
        rmst_res, rmst_ms = rmst_oracle(km["times"], km["n_risk"], km["n_event"], km["survival"], km["kmf"], tau, ALPHA)
        result["rmst_ms"] = rmst_ms
        result["rmst"] = rmst_res

        if "treatment" in df.columns:
            arm = df["treatment"].to_numpy(dtype=np.int64)
            if set(np.unique(arm).tolist()) == {0, 1}:
                result["rmst_compare"] = rmst_compare_oracle(times, events, arm, tau, ALPHA)

        # Competing risks: Aalen-Johansen CIF + Fine-Gray.
        if has_cr:
            status = df["status"].to_numpy(dtype=np.int64)
            t_aj = time.perf_counter()
            aj = aalen_johansen_oracle(times, status, TARGET_CAUSE, ALPHA)
            result["aj_cif_ms"] = (time.perf_counter() - t_aj) * 1e3
            result["aalen_johansen_cif"] = {
                "target_cause": TARGET_CAUSE,
                "times": aj["times"].tolist(),
                "cif": aj["cif"].tolist(),
                "std_err": aj["std_err"].tolist(),
                "lower_ci": aj["lower_ci"].tolist(),
                "upper_ci": aj["upper_ci"].tolist(),
                "eval_times": aj["eval_times"].tolist(),
                "eval_cif": aj["eval_cif"].tolist(),
                "lifelines_max_abs_diff": aj["lifelines_max_abs_diff"],
            }

            t_fg = time.perf_counter()
            fg = fine_gray_oracle(times, status, x, TARGET_CAUSE)
            result["fine_gray_ms"] = (time.perf_counter() - t_fg) * 1e3
            result["fine_gray"] = fg

    return result


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "benchmarks" / "data"
    parity_csv = data_dir / "parity.csv"
    scale_csv = data_dir / "scale.csv"

    if not parity_csv.is_file() or not scale_csv.is_file():
        raise FileNotFoundError(f"Missing CSVs in {data_dir}; run benchmarks/generate_data.py first.")

    parity_res = run_dataset(parity_csv, warm_runs=1, include_full_parity=True)
    parity_rss = peak_rss_mb()

    scale_res = run_dataset(scale_csv, warm_runs=3, include_full_parity=True)
    scale_rss = peak_rss_mb()

    payload = {
        "engine": "python",
        "packages": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "scale_ms_median": float(scale_res["median_ms"]),
        "parity": {**parity_res, "peak_rss_mb": parity_rss},
        "scale": {**scale_res, "peak_rss_mb": scale_rss},
    }

    out_path = repo_root / "benchmarks" / "python_results.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    summary = {
        "output": str(out_path),
        "scale_ms_median": round(float(scale_res["median_ms"]), 2),
        "parity_n": parity_res["n_obs"],
        "parity_cox_ms": round(parity_res["median_ms"], 3),
        "parity_fg_ms": round(parity_res.get("fine_gray_ms", 0.0), 3),
        "parity_peak_rss_mb": round(parity_rss, 2),
        "scale_n": scale_res["n_obs"],
        "scale_cox_runs_ms": [round(v, 2) for v in scale_res["bench_runs_ms"]],
        "scale_cox_median_ms": round(scale_res["median_ms"], 2),
        "scale_cox_e2e_ms": round(scale_res["median_e2e_ms"], 2),
        "scale_km_ms": round(scale_res.get("km_ms", 0.0), 2),
        "scale_rmst_ms": round(scale_res.get("rmst_ms", 0.0), 2),
        "scale_fg_ms": round(scale_res.get("fine_gray_ms", 0.0), 2),
        "scale_peak_rss_mb": round(scale_rss, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
