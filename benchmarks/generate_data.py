#!/usr/bin/env python3
"""Deterministic clinical survival cohort generator for coxph-rs benchmarks.

Generates two CSV datasets in benchmarks/data/ using fixed seed = 42, anchored
directly to real CDC NCHS USALEEP census-tract life expectancy estimates
(cdc_usaleep_real.csv) and CMS FY2024 Medicare SNF provider utilization records
(cms_hrrp_real.csv) across the 14 overlapping states:

  - benchmarks/data/parity.csv : N = 2,000,   p = 12, ~35% censoring, competing death
  - benchmarks/data/scale.csv  : N = 100,000, p = 12, ~35% censoring, competing death

Also writes benchmarks/data/metadata.json with exact empirical counts and summary
statistics. Patient-level event times, censoring times, and care-transition
treatment assignment are simulated conditional on the real empirical covariates
because neither public aggregate CSV contains patient-level microdata.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
N_PARITY = 2_000
N_SCALE = 100_000
TARGET_CENSOR_RATE = 0.35

FIPS_TO_STATE = {
    "01": "AL",
    "02": "AK",
    "04": "AZ",
    "05": "AR",
    "06": "CA",
    "08": "CO",
    "09": "CT",
    "10": "DE",
    "11": "DC",
    "12": "FL",
    "13": "GA",
    "15": "HI",
    "16": "ID",
    "17": "IL",
}

COVARIATE_COLS = [
    "le_birth_yr",
    "se_le_birth_yr",
    "bene_avg_age",
    "bene_avg_risk_scre",
    "avg_los_days",
    "stays_per_bene",
    "log_bene_cnt",
    "pymt_per_day_100",
    "allowed_charge_ratio",
    "cost_share_ratio",
    "dual_pct",
    "treatment",
]

# True log-hazard effects on standardized real covariates (primary readmission vs competing death).
BETA_READMIT_STD = np.array(
    [
        -0.14,  # le_birth_yr: higher tract LE -> lower readmission hazard
        0.04,   # se_le_birth_yr
        0.16,   # bene_avg_age
        0.26,   # bene_avg_risk_scre: strongest clinical severity driver
        0.11,   # avg_los_days
        0.22,   # stays_per_bene: historical repeat-stay intensity
        -0.06,  # log_bene_cnt: modest volume protective effect
        -0.05,  # pymt_per_day_100
        -0.04,  # allowed_charge_ratio
        0.08,   # cost_share_ratio
        0.13,   # dual_pct: dual-eligible social risk
        -0.38,  # treatment: binary care-transition intervention (0/1, applied unstandardized)
    ],
    dtype=np.float64,
)

BETA_DEATH_STD = np.array(
    [
        -0.28,  # le_birth_yr: strong mortality gradient anchored to USALEEP
        0.05,   # se_le_birth_yr
        0.34,   # bene_avg_age: strong mortality gradient
        0.30,   # bene_avg_risk_scre
        0.14,   # avg_los_days
        0.12,   # stays_per_bene
        -0.04,  # log_bene_cnt
        -0.03,  # pymt_per_day_100
        -0.03,  # allowed_charge_ratio
        0.07,   # cost_share_ratio
        0.15,   # dual_pct
        -0.12,  # treatment
    ],
    dtype=np.float64,
)


def load_real_pools(real_data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load real CDC USALEEP tracts and CMS FY2024 SNF providers for the 14 shared states."""
    usaleep_path = real_data_dir / "cdc_usaleep_real.csv"
    hrrp_path = real_data_dir / "cms_hrrp_real.csv"
    if not usaleep_path.is_file():
        raise FileNotFoundError(f"Missing real data file: {usaleep_path}")
    if not hrrp_path.is_file():
        raise FileNotFoundError(f"Missing real data file: {hrrp_path}")

    u = pd.read_csv(usaleep_path, dtype={"state_fips": str, "tract_fips_10": str})
    h = pd.read_csv(hrrp_path, dtype={"prvdr_id": str, "prvdr_zip": str})

    u["state"] = u["state_fips"].map(FIPS_TO_STATE)
    if u["state"].isna().any():
        unknown = sorted(u.loc[u["state"].isna(), "state_fips"].unique().tolist())
        raise ValueError(f"Unmapped state_fips values in USALEEP: {unknown}")

    hp = h[(h["smry_ctgry"] == "PROVIDER") & (h["state"].isin(FIPS_TO_STATE.values()))].copy()
    hp["avg_los_days"] = hp["tot_srvc_days"] / hp["tot_epsd_stay_cnt"]
    hp["stays_per_bene"] = hp["tot_epsd_stay_cnt"] / hp["bene_dstnct_cnt"]
    hp["log_bene_cnt"] = np.log(hp["bene_dstnct_cnt"])
    hp["pymt_per_day_100"] = hp["tot_mdcr_stdzd_pymt_amt"] / hp["tot_srvc_days"] / 100.0
    hp["allowed_charge_ratio"] = hp["tot_alowd_amt"] / hp["tot_chrg_amt"]
    hp["cost_share_ratio"] = (hp["tot_alowd_amt"] - hp["tot_mdcr_pymt_amt"]) / hp["tot_alowd_amt"]

    dual_missing = int(hp["bene_dual_pct"].isna().sum())
    state_med = hp.groupby("state")["bene_dual_pct"].median()
    glob_med = float(hp["bene_dual_pct"].median())
    hp["dual_pct"] = hp["bene_dual_pct"].fillna(hp["state"].map(state_med)).fillna(glob_med) / 100.0

    # Verify strict finiteness on all selected real columns.
    u_cols = ["le_birth_yr", "se_le_birth_yr"]
    h_cols = COVARIATE_COLS[2:-1]
    if not np.isfinite(u[u_cols].to_numpy()).all():
        raise ValueError("Non-finite value in selected USALEEP columns")
    if not np.isfinite(hp[h_cols].to_numpy()).all():
        raise ValueError("Non-finite value in selected CMS SNF columns")

    info = {
        "usaleep_rows": len(u),
        "usaleep_states": int(u["state"].nunique()),
        "usaleep_period": sorted(u["usaleep_period"].unique().tolist()),
        "usaleep_le_mean": float(u["le_birth_yr"].mean()),
        "usaleep_le_std": float(u["le_birth_yr"].std(ddof=0)),
        "hrrp_total_rows": len(h),
        "hrrp_provider_rows_all_states": int((h["smry_ctgry"] == "PROVIDER").sum()),
        "hrrp_provider_rows_matched_14_states": len(hp),
        "hrrp_data_year": sorted(int(y) for y in hp["data_year"].unique()),
        "hrrp_srvc_ctgry": sorted(hp["srvc_ctgry"].unique().tolist()),
        "hrrp_dual_pct_missing_imputed": dual_missing,
        "hrrp_dual_pct_global_median": glob_med,
        "hrrp_rrl_pct_missing_omitted": int(hp["bene_rrl_pct"].isna().sum()),
    }
    return u, hp, info


def calibrate_censor_rate(
    t_event_raw: np.ndarray,
    u_censor: np.ndarray,
    target_censor_rate: float,
) -> float:
    """Solve for exponential censoring rate lambda_c so P(T_c < T_event) = target."""
    # For T_c = -log(U) / lambda_c, T_c < T_event <=> -log(U) / T_event < lambda_c.
    ratios = -np.log(u_censor) / np.maximum(t_event_raw, 1e-12)
    return float(np.quantile(ratios, target_censor_rate))


def build_cohort(
    n: int,
    rng: np.random.Generator,
    u_df: pd.DataFrame,
    h_df: pd.DataFrame,
    le_quartiles: np.ndarray,
    real_means: np.ndarray,
    real_stds: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample real state-matched tract/provider covariates and simulate survival outcomes."""
    states = sorted(u_df["state"].unique().tolist())

    # Index CMS providers by state for fast state-matched resampling.
    u_cols = ["le_birth_yr", "se_le_birth_yr"]
    h_cols = COVARIATE_COLS[2:-1]
    h_by_state = {s: h_df.loc[h_df["state"] == s, h_cols].to_numpy(dtype=np.float64) for s in states}

    # Draw tracts uniformly from the 20,000 real CDC USALEEP rows (preserving natural state weights).
    u_all = u_df[u_cols].to_numpy(dtype=np.float64)
    u_states = u_df["state"].to_numpy()
    tract_idx = rng.integers(0, len(u_df), size=n)
    x_u = u_all[tract_idx]
    sampled_states = u_states[tract_idx]

    # Match each patient to a real CMS SNF provider in the exact same state.
    x_h = np.empty((n, len(h_cols)), dtype=np.float64)
    for s in states:
        mask = sampled_states == s
        count = int(mask.sum())
        if count > 0:
            pool = h_by_state[s]
            x_h[mask] = pool[rng.integers(0, len(pool), size=count)]

    treatment = rng.integers(0, 2, size=n).astype(np.float64)
    x_real = np.hstack([x_u, x_h])
    x_full = np.column_stack([x_real, treatment])

    # Strata 0..3 = quartiles of real USALEEP tract life expectancy at birth.
    le_vals = x_u[:, 0]
    stratum = np.searchsorted(le_quartiles, le_vals, side="right").astype(np.int64)
    stratum = np.clip(stratum, 0, 3)

    # Standardize continuous covariates using full real-pool means/stds for true DGP linear predictor.
    x_std = (x_real - real_means) / real_stds
    lp1 = x_std @ BETA_READMIT_STD[:-1] + treatment * BETA_READMIT_STD[-1]
    lp2 = x_std @ BETA_DEATH_STD[:-1] + treatment * BETA_DEATH_STD[-1]

    # Stratum-specific baseline annual hazards anchored to real USALEEP mortality tiers
    # (lower life expectancy tier => higher baseline readmission and death hazard).
    base_h1_by_stratum = np.array([0.21, 0.18, 0.155, 0.135], dtype=np.float64)
    base_h2_by_stratum = np.array([0.11, 0.09, 0.072, 0.058], dtype=np.float64)

    # Daily-scale competing risks with exponential latent failure times.
    # Use common random numbers decoupled across risk 1, risk 2, and censoring.
    u1 = rng.uniform(1e-12, 1.0, size=n)
    u2 = rng.uniform(1e-12, 1.0, size=n)
    uc = rng.uniform(1e-12, 1.0, size=n)

    t1 = -np.log(u1) / (base_h1_by_stratum[stratum] * np.exp(lp1))
    t2 = -np.log(u2) / (base_h2_by_stratum[stratum] * np.exp(lp2))
    t_event_raw = np.minimum(t1, t2)

    lam_c = calibrate_censor_rate(t_event_raw, uc, TARGET_CENSOR_RATE)
    tc = -np.log(uc) / lam_c

    t_min = np.minimum(t_event_raw, tc)
    # Daily clinical follow-up granularity (years = ceil(days) / 365), generating realistic ties.
    time_obs = np.maximum(np.ceil(t_min * 365.0) / 365.0, 1.0 / 365.0)

    is_censored = tc < t_event_raw
    is_primary = (~is_censored) & (t1 <= t2)
    status = np.where(is_censored, 0, np.where(is_primary, 1, 2)).astype(np.int64)
    event = (status == 1).astype(np.int64)

    # Check design conditioning on standardized covariates.
    x_full_std = (x_full - x_full.mean(axis=0)) / x_full.std(axis=0)
    cond_num = float(np.linalg.cond(x_full_std))

    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1, dtype=np.int64),
            "time": time_obs,
            "event": event,
            "status": status,
            "stratum": stratum,
        }
    )
    for j, col in enumerate(COVARIATE_COLS):
        df[col] = x_full[:, j]

    summary = {
        "n_obs": n,
        "p_covariates": len(COVARIATE_COLS),
        "n_primary": int((status == 1).sum()),
        "n_competing": int((status == 2).sum()),
        "n_censored": int((status == 0).sum()),
        "primary_pct": float(100.0 * (status == 1).mean()),
        "competing_pct": float(100.0 * (status == 2).mean()),
        "censor_pct": float(100.0 * (status == 0).mean()),
        "calibrated_censor_rate": lam_c,
        "unique_times": int(df["time"].nunique()),
        "unique_primary_event_times": int(df.loc[df["status"] == 1, "time"].nunique()),
        "time_min": float(df["time"].min()),
        "time_median": float(df["time"].median()),
        "time_q75": float(df["time"].quantile(0.75)),
        "time_max": float(df["time"].max()),
        "stratum_counts": {str(k): int(v) for k, v in df["stratum"].value_counts().sort_index().items()},
        "condition_number_std": cond_num,
    }
    return df, summary


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV with exact float precision suitable for 1e-8 cross-language parity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.10g")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    real_data_dir = Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data"))
    out_dir = repo_root / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    u_df, h_df, real_info = load_real_pools(real_data_dir)
    le_quartiles = np.quantile(u_df["le_birth_yr"].to_numpy(dtype=np.float64), [0.25, 0.50, 0.75])

    # Reference means/stds from the real empirical pools (matching state-weighted tract & provider draws).
    u_cols = ["le_birth_yr", "se_le_birth_yr"]
    h_cols = COVARIATE_COLS[2:-1]
    u_means = u_df[u_cols].mean().to_numpy(dtype=np.float64)
    u_stds = u_df[u_cols].std(ddof=0).to_numpy(dtype=np.float64)
    h_means = h_df[h_cols].mean().to_numpy(dtype=np.float64)
    h_stds = h_df[h_cols].std(ddof=0).to_numpy(dtype=np.float64)
    real_means = np.concatenate([u_means, h_means])
    real_stds = np.concatenate([u_stds, h_stds])

    # Use independent child streams derived deterministically from SEED = 42.
    rng_parity = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    rng_scale = np.random.default_rng(np.random.SeedSequence([SEED, 2]))

    parity_df, parity_summary = build_cohort(
        N_PARITY, rng_parity, u_df, h_df, le_quartiles, real_means, real_stds
    )
    scale_df, scale_summary = build_cohort(
        N_SCALE, rng_scale, u_df, h_df, le_quartiles, real_means, real_stds
    )

    parity_path = out_dir / "parity.csv"
    scale_path = out_dir / "scale.csv"
    write_csv(parity_df, parity_path)
    write_csv(scale_df, scale_path)

    metadata = {
        "seed": SEED,
        "target_censor_rate": TARGET_CENSOR_RATE,
        "covariates": COVARIATE_COLS,
        "le_birth_yr_quartiles": [float(q) for q in le_quartiles],
        "beta_readmit_std": [float(b) for b in BETA_READMIT_STD],
        "beta_death_std": [float(b) for b in BETA_DEATH_STD],
        "real_data_anchor": real_info,
        "parity": {**parity_summary, "path": str(parity_path), "bytes": parity_path.stat().st_size},
        "scale": {**scale_summary, "path": str(scale_path), "bytes": scale_path.stat().st_size},
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
