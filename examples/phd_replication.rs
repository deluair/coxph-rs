//! Worked PhD empirical replication and Monte Carlo finite-sample power study for `coxph-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! 1. Monte Carlo finite-sample size, power, bias, RMSE, and 95% CI coverage study:
//!    - Panel A: Cox (1972) PH Weibull DGP with confounded binary treatment (`N = 100..1000`,
//!      400 replications per cell), comparing Null (`beta_1 = 0.00`) and Alternative
//!      (`beta_1 = -0.35`), model vs. Lin-Wei robust SEs, and Schoenfeld global PH size.
//!    - Panel B: Fine & Gray (1999, eq. 14) proportional subdistribution hazards competing-risks
//!      DGP (`N = 250..1000`, 200 replications per cell), comparing exact IPCW sandwich SEs
//!      against naive inverse-information SEs.
//! 2. Self-contained synthetic policy cohort (`N = 4,000`, seed `20261229`) anchored to CDC USALEEP
//!    and CMS FY2024 SNF covariate scales (not raw patient microdata):
//!    - 4-specification econometric table (Unadjusted Cox, Full Cox, Stratified Cox w/ Lin-Wei
//!      robust SE, Fine-Gray cause 1).
//!    - Grambsch-Therneau Schoenfeld PH diagnostics (`km` transform).
//!    - Kaplan-Meier & two-sample RMST comparison at `tau = 2.0` years.
//!    - Aalen-Johansen CIF vs. naive `1 - KM(t)` competing-risks bias check at `t = 1.0, 2.0`.
//!    - Parallel 200-replicate nonparametric pairs bootstrap SE & 95% percentile CI comparison.
//! 3. Publication-ready `booktabs` LaTeX tables printed directly to stdout.

#![forbid(unsafe_code)]

use std::time::Instant;

use coxph_core::stats::{normal_quantile, normal_two_sided_p};
use coxph_core::{
    aalen_johansen_cif, bootstrap_coxph, fit_coxph, fit_fine_gray, kaplan_meier, rmst_compare,
    schoenfeld_test, BootstrapConfig, CompetingRisksData, CoxConfig, CoxFit, CoxphError,
    FineGrayConfig, FineGrayFit, Matrix, NonparametricConfig, Result, RmstConfig, Rng,
    SchoenfeldTransform, SurvivalData, TieHandling,
};

const BASE_SEED_COX_NULL: u64 = 0xC040_2026_0001_0001;
const BASE_SEED_COX_ALT: u64 = 0xC040_2026_0002_0001;
const BASE_SEED_FG: u64 = 0xF19E_2026_0003_0001;
const POLICY_COHORT_SEED: u64 = 2026_1229;

const COX_SAMPLE_SIZES: [usize; 4] = [100, 250, 500, 1000];
const N_REPS_COX: usize = 400;

const FG_SAMPLE_SIZES: [usize; 3] = [250, 500, 1000];
const N_REPS_FG: usize = 200;

const ALPHA: f64 = 0.05;

#[inline]
fn mix_seed(base: u64, idx: u64) -> u64 {
    let mut z = base.wrapping_add(idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "^{***}"
    } else if p < 0.05 {
        "^{**}"
    } else if p < 0.10 {
        "^{*}"
    } else {
        ""
    }
}

fn stars_plain(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn latex_escape(s: &str) -> String {
    s.replace('_', "\\_")
}

#[derive(Debug, Clone, Copy)]
struct CoxRepOutcome {
    beta_hat: f64,
    model_se: f64,
    robust_se: f64,
    censor_rate: f64,
    zph_global_p: f64,
}

#[derive(Debug, Clone)]
struct CoxMcSummary {
    label: &'static str,
    n_obs: usize,
    n_reps: usize,
    n_converged: usize,
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_model_se: f64,
    mean_robust_se: f64,
    cov_model: f64,
    cov_robust: f64,
    rej_model: f64,
    rej_robust: f64,
    zph_rej_rate: f64,
    mean_censor_rate: f64,
}

fn simulate_cox_dataset(rng: &mut Rng, n: usize, beta: [f64; 3]) -> Result<(SurvivalData, f64)> {
    const WEIBULL_SHAPE: f64 = 1.5;
    const BASELINE_RATE: f64 = 0.25;
    const CENSOR_RATE: f64 = 0.18;
    let rho_comp = (1.0_f64 - 0.4_f64 * 0.4_f64).sqrt();

    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 3);
    let mut n_censored = 0usize;

    for _ in 0..n {
        let x2 = rng.next_standard_normal();
        let z3 = rng.next_standard_normal();
        let x3 = 0.4 * x2 + rho_comp * z3;
        let d = if rng.next_f64() < sigmoid(0.3 * x2) {
            1.0
        } else {
            0.0
        };

        let eta = beta[0] * d + beta[1] * x2 + beta[2] * x3;
        let u = rng.next_open01();
        let t_event = (-u.ln() / (BASELINE_RATE * eta.exp())).powf(1.0 / WEIBULL_SHAPE);
        let t_censor = rng.next_exp(CENSOR_RATE);
        let is_event = t_event <= t_censor;
        if !is_event {
            n_censored += 1;
        }
        times.push(t_event.min(t_censor));
        events.push(is_event);
        x_data.push(d);
        x_data.push(x2);
        x_data.push(x3);
    }

    let x = Matrix::from_row_major(n, 3, x_data)?;
    let names = vec!["D".to_string(), "x2".to_string(), "x3".to_string()];
    let data = SurvivalData::with_covariates(times, events, x, Some(names))?;
    Ok((data, (n_censored as f64) / (n as f64)))
}

fn run_cox_mc_cell(
    label: &'static str,
    n_obs: usize,
    beta: [f64; 3],
    n_reps: usize,
    base_seed: u64,
    z_crit: f64,
    n_threads: usize,
) -> Result<CoxMcSummary> {
    let cox_cfg = CoxConfig {
        ties: TieHandling::Efron,
        compute_robust_se: true,
        compute_concordance: false,
        compute_baseline_hazard: false,
        n_threads: 1,
        ..CoxConfig::default()
    };

    let n_workers = n_threads.min(n_reps).max(1);
    let chunk_size = n_reps.div_ceil(n_workers);
    let mut results: Vec<Option<CoxRepOutcome>> = vec![None; n_reps];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for (worker_idx, chunk) in results.chunks_mut(chunk_size).enumerate() {
            let start_rep = worker_idx * chunk_size;
            let cfg_ref = &cox_cfg;
            handles.push(scope.spawn(move || {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let seed = mix_seed(base_seed ^ (n_obs as u64).rotate_left(17), rep as u64);
                    let mut rng = Rng::from_seed(seed);
                    if let Ok((data, censor_rate)) = simulate_cox_dataset(&mut rng, n_obs, beta) {
                        if let Ok(fit) = fit_coxph(&data, cfg_ref) {
                            if fit.converged {
                                if let Some(ref robust_ses) = fit.robust_std_errors {
                                    let b = fit.coefficients[0];
                                    let se_m = fit.std_errors[0];
                                    let se_r = robust_ses[0];
                                    let zph_p =
                                        schoenfeld_test(&data, &fit, SchoenfeldTransform::Km)
                                            .map(|z| z.global_test.p_value)
                                            .unwrap_or(f64::NAN);
                                    if b.is_finite()
                                        && se_m.is_finite()
                                        && se_m > 0.0
                                        && se_r.is_finite()
                                        && se_r > 0.0
                                        && zph_p.is_finite()
                                    {
                                        *slot = Some(CoxRepOutcome {
                                            beta_hat: b,
                                            model_se: se_m,
                                            robust_se: se_r,
                                            censor_rate,
                                            zph_global_p: zph_p,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
    });

    let valid: Vec<CoxRepOutcome> = results.into_iter().flatten().collect();
    let m = valid.len();
    if m < 2 {
        return Err(CoxphError::InvalidParameter {
            name: "cox_mc".to_string(),
            reason: format!("fewer than 2 converged replications for N={n_obs} ({label})"),
        });
    }

    let mf = m as f64;
    let b_true = beta[0];
    let mean_b = valid.iter().map(|r| r.beta_hat).sum::<f64>() / mf;
    let bias = mean_b - b_true;
    let mse = valid
        .iter()
        .map(|r| (r.beta_hat - b_true).powi(2))
        .sum::<f64>()
        / mf;
    let rmse = mse.sqrt();
    let emp_var = valid
        .iter()
        .map(|r| (r.beta_hat - mean_b).powi(2))
        .sum::<f64>()
        / (mf - 1.0);
    let emp_sd = emp_var.sqrt();
    let mean_model_se = valid.iter().map(|r| r.model_se).sum::<f64>() / mf;
    let mean_robust_se = valid.iter().map(|r| r.robust_se).sum::<f64>() / mf;
    let cov_model = valid
        .iter()
        .filter(|r| (r.beta_hat - b_true).abs() <= z_crit * r.model_se)
        .count() as f64
        / mf;
    let cov_robust = valid
        .iter()
        .filter(|r| (r.beta_hat - b_true).abs() <= z_crit * r.robust_se)
        .count() as f64
        / mf;
    let rej_model = valid
        .iter()
        .filter(|r| (r.beta_hat / r.model_se).abs() > z_crit)
        .count() as f64
        / mf;
    let rej_robust = valid
        .iter()
        .filter(|r| (r.beta_hat / r.robust_se).abs() > z_crit)
        .count() as f64
        / mf;
    let zph_rej_rate = valid.iter().filter(|r| r.zph_global_p < ALPHA).count() as f64 / mf;
    let mean_censor_rate = valid.iter().map(|r| r.censor_rate).sum::<f64>() / mf;

    Ok(CoxMcSummary {
        label,
        n_obs,
        n_reps,
        n_converged: m,
        bias,
        rmse,
        emp_sd,
        mean_model_se,
        mean_robust_se,
        cov_model,
        cov_robust,
        rej_model,
        rej_robust,
        zph_rej_rate,
        mean_censor_rate,
    })
}

#[derive(Debug, Clone, Copy)]
struct FgRepOutcome {
    beta_hat: f64,
    sandwich_se: f64,
    naive_se: f64,
    primary_share: f64,
    competing_share: f64,
    censor_share: f64,
}

#[derive(Debug, Clone)]
struct FgMcSummary {
    n_obs: usize,
    n_reps: usize,
    n_converged: usize,
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_sandwich_se: f64,
    mean_naive_se: f64,
    cov_sandwich: f64,
    cov_naive: f64,
    power_sandwich: f64,
    mean_primary_share: f64,
    mean_competing_share: f64,
    mean_censor_share: f64,
}

/// Exact Fine & Gray (1999, Section 5, eq. 14) proportional subdistribution hazards DGP.
fn simulate_fg_dataset(
    rng: &mut Rng,
    n: usize,
    beta_fg: [f64; 2],
) -> Result<(CompetingRisksData, f64, f64, f64)> {
    const P0: f64 = 0.65;
    const CENSOR_RATE: f64 = 0.20;

    let mut times = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut n_prim = 0usize;
    let mut n_comp = 0usize;
    let mut n_cens = 0usize;

    for _ in 0..n {
        let x1 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let x2 = rng.next_standard_normal();
        let eta1 = beta_fg[0] * x1 + beta_fg[1] * x2;
        let exp_eta1 = eta1.exp();
        let p_cause1 = 1.0 - (1.0 - P0).powf(exp_eta1);
        let u = rng.next_open01();

        let (t_event, cause_latent) = if u < p_cause1 {
            // Exact inverse of F_1(t | X) = 1 - [1 - p0 * (1 - exp(-t))]^exp(eta1).
            let inner = 1.0 - (1.0 - (1.0 - u).powf((-eta1).exp())) / P0;
            let t = -inner.max(f64::MIN_POSITIVE).ln();
            (t, 1u8)
        } else {
            let rate2 = (0.35 * x1 + 0.25 * x2).exp();
            (rng.next_exp(rate2), 2u8)
        };

        let t_censor = rng.next_exp(CENSOR_RATE);
        let (obs_t, obs_s) = if t_event <= t_censor {
            if cause_latent == 1 {
                n_prim += 1;
            } else {
                n_comp += 1;
            }
            (t_event, cause_latent)
        } else {
            n_cens += 1;
            (t_censor, 0u8)
        };

        times.push(obs_t);
        status.push(obs_s);
        x_data.push(x1);
        x_data.push(x2);
    }

    let x = Matrix::from_row_major(n, 2, x_data)?;
    let names = vec!["X1".to_string(), "X2".to_string()];
    let data = CompetingRisksData::with_covariates(times, status, x, Some(names))?;
    let nf = n as f64;
    Ok((
        data,
        (n_prim as f64) / nf,
        (n_comp as f64) / nf,
        (n_cens as f64) / nf,
    ))
}

fn run_fg_mc_cell(
    n_obs: usize,
    beta_fg: [f64; 2],
    n_reps: usize,
    base_seed: u64,
    z_crit: f64,
    n_threads: usize,
) -> Result<FgMcSummary> {
    let fg_cfg = FineGrayConfig {
        target_cause: 1,
        ties: TieHandling::Breslow,
        n_threads: 1,
        ..FineGrayConfig::default()
    };

    let n_workers = n_threads.min(n_reps).max(1);
    let chunk_size = n_reps.div_ceil(n_workers);
    let mut results: Vec<Option<FgRepOutcome>> = vec![None; n_reps];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for (worker_idx, chunk) in results.chunks_mut(chunk_size).enumerate() {
            let start_rep = worker_idx * chunk_size;
            let cfg_ref = &fg_cfg;
            handles.push(scope.spawn(move || {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let seed = mix_seed(base_seed ^ (n_obs as u64).rotate_left(13), rep as u64);
                    let mut rng = Rng::from_seed(seed);
                    if let Ok((data, p_share, c_share, cens_share)) =
                        simulate_fg_dataset(&mut rng, n_obs, beta_fg)
                    {
                        if let Ok(fit) = fit_fine_gray(&data, cfg_ref) {
                            if fit.converged {
                                let b = fit.coefficients[0];
                                let se_s = fit.std_errors[0];
                                let se_n = fit.naive_std_errors[0];
                                if b.is_finite()
                                    && se_s.is_finite()
                                    && se_s > 0.0
                                    && se_n.is_finite()
                                    && se_n > 0.0
                                {
                                    *slot = Some(FgRepOutcome {
                                        beta_hat: b,
                                        sandwich_se: se_s,
                                        naive_se: se_n,
                                        primary_share: p_share,
                                        competing_share: c_share,
                                        censor_share: cens_share,
                                    });
                                }
                            }
                        }
                    }
                }
            }));
        }
        for handle in handles {
            let _ = handle.join();
        }
    });

    let valid: Vec<FgRepOutcome> = results.into_iter().flatten().collect();
    let m = valid.len();
    if m < 2 {
        return Err(CoxphError::InvalidParameter {
            name: "fg_mc".to_string(),
            reason: format!("fewer than 2 converged Fine-Gray replications for N={n_obs}"),
        });
    }

    let mf = m as f64;
    let b_true = beta_fg[0];
    let mean_b = valid.iter().map(|r| r.beta_hat).sum::<f64>() / mf;
    let bias = mean_b - b_true;
    let rmse = (valid
        .iter()
        .map(|r| (r.beta_hat - b_true).powi(2))
        .sum::<f64>()
        / mf)
        .sqrt();
    let emp_sd = (valid
        .iter()
        .map(|r| (r.beta_hat - mean_b).powi(2))
        .sum::<f64>()
        / (mf - 1.0))
        .sqrt();
    let mean_sandwich_se = valid.iter().map(|r| r.sandwich_se).sum::<f64>() / mf;
    let mean_naive_se = valid.iter().map(|r| r.naive_se).sum::<f64>() / mf;
    let cov_sandwich = valid
        .iter()
        .filter(|r| (r.beta_hat - b_true).abs() <= z_crit * r.sandwich_se)
        .count() as f64
        / mf;
    let cov_naive = valid
        .iter()
        .filter(|r| (r.beta_hat - b_true).abs() <= z_crit * r.naive_se)
        .count() as f64
        / mf;
    let power_sandwich = valid
        .iter()
        .filter(|r| (r.beta_hat / r.sandwich_se).abs() > z_crit)
        .count() as f64
        / mf;

    Ok(FgMcSummary {
        n_obs,
        n_reps,
        n_converged: m,
        bias,
        rmse,
        emp_sd,
        mean_sandwich_se,
        mean_naive_se,
        cov_sandwich,
        cov_naive,
        power_sandwich,
        mean_primary_share: valid.iter().map(|r| r.primary_share).sum::<f64>() / mf,
        mean_competing_share: valid.iter().map(|r| r.competing_share).sum::<f64>() / mf,
        mean_censor_share: valid.iter().map(|r| r.censor_share).sum::<f64>() / mf,
    })
}

struct PolicyCohort {
    n_obs: usize,
    times: Vec<f64>,
    status: Vec<u8>,
    strata: Vec<usize>,
    covariates: Vec<f64>,
    names: Vec<String>,
    n_primary: usize,
    n_competing: usize,
    n_censored: usize,
}

/// Self-contained synthetic post-acute care transition cohort (`N = 4,000`, seed `20261229`)
/// anchored to CDC USALEEP regional life-expectancy quartiles and CMS FY2024 SNF covariate scales.
/// NOT raw patient microdata.
fn generate_policy_cohort() -> PolicyCohort {
    const N: usize = 4000;
    const ADMIN_CENSOR_YR: f64 = 5.0;
    const LOSS_CENSOR_RATE: f64 = 0.08;
    const STRATUM_BASE_READMIT: [f64; 4] = [0.30, 0.24, 0.19, 0.14];
    const STRATUM_BASE_DEATH: [f64; 4] = [0.16, 0.12, 0.09, 0.07];
    const BETA_READMIT: [f64; 6] = [-0.32, 0.18, 0.29, 0.22, 0.16, 0.14];
    const BETA_DEATH: [f64; 6] = [-0.10, 0.36, 0.34, 0.10, 0.18, 0.12];

    let mut rng = Rng::from_seed(POLICY_COHORT_SEED);
    let mut times = Vec::with_capacity(N);
    let mut status = Vec::with_capacity(N);
    let mut strata = Vec::with_capacity(N);
    let mut covariates = Vec::with_capacity(N * 6);
    let mut n_primary = 0usize;
    let mut n_competing = 0usize;
    let mut n_censored = 0usize;

    for _ in 0..N {
        // 4 regional life-expectancy quartiles (0 = lowest LE, 3 = highest LE).
        let s = (rng.next_f64() * 4.0).floor().min(3.0) as usize;
        let s_center = (s as f64) - 1.5;

        // Covariates scaled to realistic CMS FY2024 SNF beneficiary ranges.
        let age_10yr = 0.30 + 0.75 * rng.next_standard_normal();
        let hcc_risk = -0.18 * s_center + rng.next_standard_normal();
        let raw_prior = 1.2 + 0.55 * hcc_risk + 0.9 * rng.next_standard_normal();
        let prior_stays = raw_prior.round().clamp(0.0, 4.0);
        let p_dual = sigmoid(-0.25 - 0.35 * s_center + 0.45 * hcc_risk);
        let dual_eligible = if rng.next_f64() < p_dual { 1.0 } else { 0.0 };
        let log_los = 2.80 + 0.55 * rng.next_standard_normal() + 0.12 * hcc_risk;

        // Confounded observational assignment of care transition program:
        // higher-risk beneficiaries in lower-LE regions are more likely to be enrolled.
        let p_treat = sigmoid(-0.15 + 0.55 * hcc_risk - 0.35 * s_center + 0.18 * prior_stays);
        let care_transition = if rng.next_f64() < p_treat { 1.0 } else { 0.0 };

        let x = [
            care_transition,
            age_10yr,
            hcc_risk,
            prior_stays,
            dual_eligible,
            log_los,
        ];
        let mut eta_r = 0.0;
        let mut eta_d = 0.0;
        for j in 0..6 {
            eta_r += BETA_READMIT[j] * x[j];
            eta_d += BETA_DEATH[j] * x[j];
        }

        let t_readmit = rng.next_exp(STRATUM_BASE_READMIT[s] * eta_r.exp());
        let t_death = rng.next_exp(STRATUM_BASE_DEATH[s] * eta_d.exp());
        let t_loss = rng.next_exp(LOSS_CENSOR_RATE);
        let t_censor = t_loss.min(ADMIN_CENSOR_YR);

        let (t_raw, st) = if t_readmit <= t_death && t_readmit <= t_censor {
            n_primary += 1;
            (t_readmit, 1u8)
        } else if t_death < t_readmit && t_death <= t_censor {
            n_competing += 1;
            (t_death, 2u8)
        } else {
            n_censored += 1;
            (t_censor, 0u8)
        };

        // Daily clinical discretization producing realistic tied event times.
        let t_day = (t_raw * 365.0).ceil().max(1.0) / 365.0;
        times.push(t_day);
        status.push(st);
        strata.push(s);
        covariates.extend_from_slice(&x);
    }

    PolicyCohort {
        n_obs: N,
        times,
        status,
        strata,
        covariates,
        names: vec![
            "care_transition".to_string(),
            "age_10yr".to_string(),
            "hcc_risk".to_string(),
            "prior_stays".to_string(),
            "dual_eligible".to_string(),
            "log_los".to_string(),
        ],
        n_primary,
        n_competing,
        n_censored,
    }
}

fn format_cox_cell(fit: &CoxFit, row_idx: usize, robust: bool) -> (String, String, String) {
    let b = fit.coefficients[row_idx];
    let se = if robust {
        fit.robust_std_errors
            .as_ref()
            .map(|v| v[row_idx])
            .unwrap_or(fit.std_errors[row_idx])
    } else {
        fit.std_errors[row_idx]
    };
    let p = normal_two_sided_p(b / se);
    let hr = b.exp();
    (
        format!("${b:.3}{}$", stars(p)),
        format!("({se:.3})"),
        format!("[{hr:.3}]"),
    )
}

fn format_fg_cell(fit: &FineGrayFit, row_idx: usize) -> (String, String, String) {
    let b = fit.coefficients[row_idx];
    let se = fit.std_errors[row_idx];
    let p = fit.p_values[row_idx];
    let shr = fit.sub_hazard_ratios[row_idx];
    (
        format!("${b:.3}{}$", stars(p)),
        format!("({se:.3})"),
        format!("[{shr:.3}]"),
    )
}

fn print_mc_results(cox_null: &[CoxMcSummary], cox_alt: &[CoxMcSummary], fg_alt: &[FgMcSummary]) {
    println!("==========================================================================================");
    println!("PART 1: MONTE CARLO FINITE-SAMPLE SIZE, POWER, BIAS, RMSE & 95% CI COVERAGE");
    println!("==========================================================================================");
    println!();
    println!(
        "Panel A1: Cox PH Null (H0: beta_1 = 0.00, 400 reps/cell, Weibull shape=1.5, Efron ties)"
    );
    println!(
        "{:>6} {:>7} {:>9} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "N",
        "Conv",
        "Bias",
        "RMSE",
        "EmpSD",
        "ModSE",
        "RobSE",
        "CovMod",
        "CovRob",
        "SizeMod",
        "SizeRob",
        "ZphRej"
    );
    for r in cox_null {
        println!(
            "{:>6} {:>7} {:>+9.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3}",
            r.n_obs,
            format!("{}/{}", r.n_converged, r.n_reps),
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_model_se,
            r.mean_robust_se,
            r.cov_model,
            r.cov_robust,
            r.rej_model,
            r.rej_robust,
            r.zph_rej_rate
        );
    }

    println!();
    println!(
        "Panel A2: Cox PH Alternative (H1: beta_1 = -0.35, HR = 0.7047, 400 reps/cell, Efron ties)"
    );
    println!(
        "{:>6} {:>7} {:>9} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "N",
        "Conv",
        "Bias",
        "RMSE",
        "EmpSD",
        "ModSE",
        "RobSE",
        "CovMod",
        "CovRob",
        "PwrMod",
        "PwrRob",
        "Cens%"
    );
    for r in cox_alt {
        println!(
            "{:>6} {:>7} {:>+9.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>6.1}%",
            r.n_obs,
            format!("{}/{}", r.n_converged, r.n_reps),
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_model_se,
            r.mean_robust_se,
            r.cov_model,
            r.cov_robust,
            r.rej_model,
            r.rej_robust,
            r.mean_censor_rate * 100.0
        );
    }

    println!();
    println!(
        "Panel B: Fine & Gray (1999, eq. 14) Competing Risks (beta_FG,1 = -0.40, 200 reps/cell, Breslow)"
    );
    println!(
        "{:>6} {:>7} {:>9} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6}",
        "N",
        "Conv",
        "Bias",
        "RMSE",
        "EmpSD",
        "FGSE",
        "NaivSE",
        "CovFG",
        "CovNaiv",
        "PwrFG",
        "Prim%",
        "Comp%",
        "Cens%"
    );
    for r in fg_alt {
        println!(
            "{:>6} {:>7} {:>+9.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.3} {:>7.3} {:>7.3} {:>5.1}% {:>5.1}% {:>5.1}%",
            r.n_obs,
            format!("{}/{}", r.n_converged, r.n_reps),
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_sandwich_se,
            r.mean_naive_se,
            r.cov_sandwich,
            r.cov_naive,
            r.power_sandwich,
            r.mean_primary_share * 100.0,
            r.mean_competing_share * 100.0,
            r.mean_censor_share * 100.0
        );
    }
    println!();
}

fn print_latex_mc_table(
    cox_null: &[CoxMcSummary],
    cox_alt: &[CoxMcSummary],
    fg_alt: &[FgMcSummary],
) {
    println!("% ---- LaTeX Table 1: Monte Carlo Finite-Sample Performance ----");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!(
        "\\caption{{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\\% CI Coverage}}"
    );
    println!("\\label{{tab:mc_finite_sample}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{rrrrrrrrrr}}");
    println!("\\toprule");
    println!("$N$ & Reps & Bias & RMSE & Emp. SD & Mean SE & Rob./FG SE & Cov. (Mod./Naiv.) & Cov. (Rob./FG) & Size / Power \\\\");
    println!("\\midrule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel A1: Cox PH Null ($\\beta_1 = 0.00$, Efron ties, Weibull shape $= 1.5$)}}}} \\\\");
    for r in cox_null {
        println!(
            "{} & {}/{} & ${:+.4}$ & {:.4} & {:.4} & {:.4} & {:.4} & {:.3} & {:.3} & {:.3} \\\\",
            r.n_obs,
            r.n_converged,
            r.n_reps,
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_model_se,
            r.mean_robust_se,
            r.cov_model,
            r.cov_robust,
            r.rej_model
        );
    }
    println!("\\addlinespace");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel A2: Cox PH Alternative ($\\beta_1 = -0.35$, HR $= 0.705$, Efron ties)}}}} \\\\");
    for r in cox_alt {
        println!(
            "{} & {}/{} & ${:+.4}$ & {:.4} & {:.4} & {:.4} & {:.4} & {:.3} & {:.3} & {:.3} \\\\",
            r.n_obs,
            r.n_converged,
            r.n_reps,
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_model_se,
            r.mean_robust_se,
            r.cov_model,
            r.cov_robust,
            r.rej_model
        );
    }
    println!("\\addlinespace");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel B: Fine--Gray (1999) Competing Risks ($\\beta_{{\\mathrm{{FG}},1}} = -0.40$, sHR $= 0.670$, Breslow)}}}} \\\\");
    for r in fg_alt {
        println!(
            "{} & {}/{} & ${:+.4}$ & {:.4} & {:.4} & {:.4} & {:.4} & {:.3} & {:.3} & {:.3} \\\\",
            r.n_obs,
            r.n_converged,
            r.n_reps,
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_naive_se,
            r.mean_sandwich_se,
            r.cov_naive,
            r.cov_sandwich,
            r.power_sandwich
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}\\footnotesize");
    println!("\\vspace{{4pt}}\\textit{{Notes:}} All replications use deterministic per-replicate SplitMix64/Xoshiro256** seeds inside \\texttt{{coxph-rs}} (pure base Rust, zero external crates). Size/Power denotes empirical two-sided Wald rejection rate at $\\alpha = 0.05$ using model-based SEs in Panel A and IPCW sandwich SEs in Panel B. In Panel B, ``Mean SE'' reports naive inverse-information SEs ($\\sqrt{{(\\Omega^{{-1}})_{{11}}}}$) and ``Rob./FG SE'' reports exact Fine--Gray asymptotic sandwich SEs accounting for $\\hat{{G}}(t)$ estimation uncertainty.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!();
}

#[allow(clippy::too_many_arguments)]
fn print_latex_empirical_table(
    cohort: &PolicyCohort,
    m1: &CoxFit,
    m2: &CoxFit,
    m3: &CoxFit,
    m4: &FineGrayFit,
    zph_global_p: f64,
    rmst_diff: f64,
    rmst_diff_se: f64,
) {
    println!("% ---- LaTeX Table 2: Worked Empirical-Style Policy Replication ----");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!(
        "\\caption{{Post-Acute Care Transition Program: Hospital Readmission and Competing Mortality (Synthetic Cohort, $N = {}$) }}",
        cohort.n_obs
    );
    println!("\\label{{tab:empirical_policy}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lcccc}}");
    println!("\\toprule");
    println!("& (1) & (2) & (3) & (4) \\\\");
    println!("& Unadj. Cox & Full Cox & Strat. Cox (Robust) & Fine--Gray (Cause 1) \\\\");
    println!("\\midrule");

    for (j, name) in cohort.names.iter().enumerate() {
        let escaped = latex_escape(name);
        let (c2, s2, h2) = format_cox_cell(m2, j, false);
        let (c3, s3, h3) = format_cox_cell(m3, j, true);
        let (c4, s4, h4) = format_fg_cell(m4, j);
        if j == 0 {
            let (c1, s1, h1) = format_cox_cell(m1, 0, false);
            println!("\\texttt{{{escaped}}} & {c1} & {c2} & {c3} & {c4} \\\\");
            println!("& {s1} & {s2} & {s3} & {s4} \\\\");
            println!("& {h1} & {h2} & {h3} & {h4} \\\\");
        } else {
            println!("\\texttt{{{escaped}}} & & {c2} & {c3} & {c4} \\\\");
            println!("& & {s2} & {s3} & {s4} \\\\");
            println!("& & {h2} & {h3} & {h4} \\\\");
        }
        println!("\\addlinespace[2pt]");
    }

    println!("\\midrule");
    println!(
        "Observations ($N$) & {} & {} & {} & {} \\\\",
        m1.n_obs, m2.n_obs, m3.n_obs, m4.n_obs
    );
    println!(
        "Primary events (readmission) & {} & {} & {} & {} \\\\",
        m1.n_events, m2.n_events, m3.n_events, m4.n_events_primary
    );
    println!(
        "Competing events (death) & --- & --- & --- & {} \\\\",
        m4.n_events_competing
    );
    println!(
        "Regional strata & {} & {} & {} & 1 \\\\",
        m1.n_strata, m2.n_strata, m3.n_strata
    );
    println!(
        "Log partial-likelihood & {:.2} & {:.2} & {:.2} & {:.2} \\\\",
        m1.log_likelihood, m2.log_likelihood, m3.log_likelihood, m4.log_likelihood
    );
    println!(
        "Harrell's $C$-index & {:.4} & {:.4} & {:.4} & --- \\\\",
        m1.concordance.unwrap_or(f64::NAN),
        m2.concordance.unwrap_or(f64::NAN),
        m3.concordance.unwrap_or(f64::NAN)
    );
    println!(
        "Global Schoenfeld PH $p$-value & --- & --- & {:.4} & --- \\\\",
        zph_global_p
    );
    println!(
        "2-year RMST gain $\\hat{{\\Delta}}(2.0)$ (yrs) & \\multicolumn{{4}}{{c}}{{${rmst_diff:+.4}$ (SE $= {rmst_diff_se:.4}$)}} \\\\"
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}\\footnotesize");
    println!("\\vspace{{4pt}}\\textit{{Notes:}} Self-contained synthetic cohort ($N = {}$, seed 20261229) anchored to CDC NCHS USALEEP regional life-expectancy quartiles and CMS FY2024 SNF covariate scales; \\emph{{not}} raw patient microdata. Coefficients report log hazard ratios (Models 1--3, Efron ties) or log subdistribution hazard ratios (Model 4, Breslow ties). Standard errors in parentheses (Lin--Wei robust in Model 3; Fine--Gray IPCW sandwich in Model 4); hazard / subdistribution hazard ratios in brackets. Significance: $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.", cohort.n_obs);
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
}

fn validate_mc_convergence(
    cox_null: &[CoxMcSummary],
    cox_alt: &[CoxMcSummary],
    fg_alt: &[FgMcSummary],
) -> Result<()> {
    for r in cox_null.iter().chain(cox_alt.iter()) {
        if (r.n_converged as f64) / (r.n_reps as f64) <= 0.95 {
            return Err(CoxphError::InvalidParameter {
                name: "cox_mc_convergence".to_string(),
                reason: format!(
                    "convergence rate <= 95% for {} N={}: {}/{}",
                    r.label, r.n_obs, r.n_converged, r.n_reps
                ),
            });
        }
    }
    for r in fg_alt {
        if (r.n_converged as f64) / (r.n_reps as f64) <= 0.95 {
            return Err(CoxphError::InvalidParameter {
                name: "fg_mc_convergence".to_string(),
                reason: format!(
                    "convergence rate <= 95% for Fine-Gray N={}: {}/{}",
                    r.n_obs, r.n_converged, r.n_reps
                ),
            });
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let n_threads = worker_count();
    let z_crit = normal_quantile(1.0 - 0.5 * ALPHA)?;

    println!(
        "coxph-rs PhD Empirical Replication & Monte Carlo Study (threads={n_threads}, zero external crates)"
    );
    println!();

    // -------------------------------------------------------------------------
    // PART 1: Monte Carlo Finite-Sample Size, Power, Bias, RMSE & Coverage
    // -------------------------------------------------------------------------
    let mc_start = Instant::now();
    let mut cox_null = Vec::with_capacity(COX_SAMPLE_SIZES.len());
    let mut cox_alt = Vec::with_capacity(COX_SAMPLE_SIZES.len());
    for &n_obs in &COX_SAMPLE_SIZES {
        cox_null.push(run_cox_mc_cell(
            "Cox-Null",
            n_obs,
            [0.00, 0.50, -0.35],
            N_REPS_COX,
            BASE_SEED_COX_NULL,
            z_crit,
            n_threads,
        )?);
        cox_alt.push(run_cox_mc_cell(
            "Cox-Alt",
            n_obs,
            [-0.35, 0.50, -0.35],
            N_REPS_COX,
            BASE_SEED_COX_ALT,
            z_crit,
            n_threads,
        )?);
    }

    let mut fg_alt = Vec::with_capacity(FG_SAMPLE_SIZES.len());
    for &n_obs in &FG_SAMPLE_SIZES {
        fg_alt.push(run_fg_mc_cell(
            n_obs,
            [-0.40, 0.50],
            N_REPS_FG,
            BASE_SEED_FG,
            z_crit,
            n_threads,
        )?);
    }
    validate_mc_convergence(&cox_null, &cox_alt, &fg_alt)?;
    let mc_elapsed = mc_start.elapsed().as_secs_f64();

    print_mc_results(&cox_null, &cox_alt, &fg_alt);
    println!("Monte Carlo wall-clock time: {mc_elapsed:.3} s");
    println!();

    // -------------------------------------------------------------------------
    // PART 2: Worked Empirical-Style Policy Exercise (Self-Contained Synthetic)
    // -------------------------------------------------------------------------
    let cohort = generate_policy_cohort();
    let events_primary: Vec<bool> = cohort.status.iter().map(|&s| s == 1).collect();

    println!("==========================================================================================");
    println!(
        "PART 2: WORKED EMPIRICAL-STYLE POLICY EXERCISE (SYNTHETIC COHORT, NOT PATIENT MICRODATA)"
    );
    println!("==========================================================================================");
    println!(
        "Cohort: N = {}, Primary (readmission) = {} ({:.1}%), Competing (death) = {} ({:.1}%), Censored = {} ({:.1}%)",
        cohort.n_obs,
        cohort.n_primary,
        100.0 * (cohort.n_primary as f64) / (cohort.n_obs as f64),
        cohort.n_competing,
        100.0 * (cohort.n_competing as f64) / (cohort.n_obs as f64),
        cohort.n_censored,
        100.0 * (cohort.n_censored as f64) / (cohort.n_obs as f64),
    );
    println!();

    // Model (1): Unadjusted Cox PH (care_transition only).
    let x_unadj_data: Vec<f64> = (0..cohort.n_obs)
        .map(|i| cohort.covariates[i * 6])
        .collect();
    let x_unadj = Matrix::from_row_major(cohort.n_obs, 1, x_unadj_data)?;
    let data_unadj = SurvivalData::with_covariates(
        cohort.times.clone(),
        events_primary.clone(),
        x_unadj,
        Some(vec!["care_transition".to_string()]),
    )?;
    let cfg_model = CoxConfig {
        ties: TieHandling::Efron,
        compute_robust_se: false,
        compute_concordance: true,
        compute_baseline_hazard: false,
        n_threads: 0,
        ..CoxConfig::default()
    };
    let model1 = fit_coxph(&data_unadj, &cfg_model)?;

    // Model (2): Full Cox PH (all 6 covariates, unstratified).
    let x_full = Matrix::from_row_major(cohort.n_obs, 6, cohort.covariates.clone())?;
    let data_full = SurvivalData::with_covariates(
        cohort.times.clone(),
        events_primary.clone(),
        x_full.clone(),
        Some(cohort.names.clone()),
    )?;
    let model2 = fit_coxph(&data_full, &cfg_model)?;

    // Model (3): Stratified Cox PH (4 regional strata, Lin-Wei robust SE).
    let data_strat = data_full.with_strata(cohort.strata.clone())?;
    let cfg_strat = CoxConfig {
        ties: TieHandling::Efron,
        compute_robust_se: true,
        compute_concordance: true,
        compute_baseline_hazard: false,
        n_threads: 0,
        ..CoxConfig::default()
    };
    let model3 = fit_coxph(&data_strat, &cfg_strat)?;

    // Model (4): Fine & Gray (1999) Competing Risks (cause 1, Breslow ties, exact IPCW SE).
    let cr_data = CompetingRisksData::with_covariates(
        cohort.times.clone(),
        cohort.status.clone(),
        x_full,
        Some(cohort.names.clone()),
    )?;
    let model4 = fit_fine_gray(&cr_data, &FineGrayConfig::default())?;

    if !model1.converged || !model2.converged || !model3.converged || !model4.converged {
        return Err(CoxphError::InvalidParameter {
            name: "empirical_models".to_string(),
            reason: "one or more empirical policy models failed to converge".to_string(),
        });
    }

    println!("Regression Summary (log HR for Models 1-3; log sHR for Model 4):");
    println!(
        "{:<18} {:>16} {:>16} {:>18} {:>18}",
        "Covariate", "M1 Unadj Cox", "M2 Full Cox", "M3 Strat (Rob)", "M4 Fine-Gray"
    );
    for (j, name) in cohort.names.iter().enumerate() {
        let s1 = if j == 0 {
            let p = normal_two_sided_p(model1.coefficients[0] / model1.std_errors[0]);
            format!(
                "{:+.3}{} ({:.3})",
                model1.coefficients[0],
                stars_plain(p),
                model1.std_errors[0]
            )
        } else {
            "---".to_string()
        };
        let p2 = normal_two_sided_p(model2.coefficients[j] / model2.std_errors[j]);
        let s2 = format!(
            "{:+.3}{} ({:.3})",
            model2.coefficients[j],
            stars_plain(p2),
            model2.std_errors[j]
        );
        let rse3 = model3
            .robust_std_errors
            .as_ref()
            .map(|v| v[j])
            .unwrap_or(model3.std_errors[j]);
        let p3 = normal_two_sided_p(model3.coefficients[j] / rse3);
        let s3 = format!(
            "{:+.3}{} ({:.3})",
            model3.coefficients[j],
            stars_plain(p3),
            rse3
        );
        let s4 = format!(
            "{:+.3}{} ({:.3})",
            model4.coefficients[j],
            stars_plain(model4.p_values[j]),
            model4.std_errors[j]
        );
        println!("{name:<18} {s1:>16} {s2:>16} {s3:>18} {s4:>18}");
    }
    println!(
        "Log-Likelihood     {:>16.2} {:>16.2} {:>18.2} {:>18.2}",
        model1.log_likelihood, model2.log_likelihood, model3.log_likelihood, model4.log_likelihood
    );
    println!(
        "Harrell C-index    {:>16.4} {:>16.4} {:>18.4} {:>18}",
        model1.concordance.unwrap_or(f64::NAN),
        model2.concordance.unwrap_or(f64::NAN),
        model3.concordance.unwrap_or(f64::NAN),
        "---"
    );
    println!();

    // Schoenfeld PH Diagnostics on Model (3).
    let zph = schoenfeld_test(&data_strat, &model3, SchoenfeldTransform::Km)?;
    println!("Schoenfeld Proportional Hazards Diagnostics (Model 3, transform=km):");
    println!(
        "{:<18} {:>10} {:>10} {:>10}",
        "Covariate", "rho", "chi2", "p-value"
    );
    for ct in &zph.covariate_tests {
        println!(
            "{:<18} {:>+10.4} {:>10.4} {:>10.4}",
            ct.name, ct.rho, ct.chi2, ct.p_value
        );
    }
    println!(
        "{:<18} {:>10} {:>10.4} {:>10.4} (df={})",
        "GLOBAL", "---", zph.global_test.statistic, zph.global_test.p_value, zph.global_test.df
    );
    println!();

    // Split by treatment arm for KM, RMST, and Aalen-Johansen CIF vs naive 1 - KM.
    let mut t0 = Vec::new();
    let mut e0 = Vec::new();
    let mut s0 = Vec::new();
    let mut t1 = Vec::new();
    let mut e1 = Vec::new();
    let mut s1 = Vec::new();
    for i in 0..cohort.n_obs {
        let treated = cohort.covariates[i * 6] > 0.5;
        if treated {
            t1.push(cohort.times[i]);
            e1.push(events_primary[i]);
            s1.push(cohort.status[i]);
        } else {
            t0.push(cohort.times[i]);
            e0.push(events_primary[i]);
            s0.push(cohort.status[i]);
        }
    }
    let arm0_surv = SurvivalData::new(t0.clone(), e0.clone())?;
    let arm1_surv = SurvivalData::new(t1.clone(), e1.clone())?;
    let rmst_cmp = rmst_compare(&arm0_surv, &arm1_surv, &RmstConfig::new(2.0))?;
    println!("Two-Sample Restricted Mean Survival Time (tau = 2.00 years, readmission-free):");
    println!(
        "  Control (arm 0):   RMST = {:.4} yrs (SE {:.4}, 95% CI [{:.4}, {:.4}])",
        rmst_cmp.arm0.rmst, rmst_cmp.arm0.std_err, rmst_cmp.arm0.lower_ci, rmst_cmp.arm0.upper_ci
    );
    println!(
        "  Treated (arm 1):   RMST = {:.4} yrs (SE {:.4}, 95% CI [{:.4}, {:.4}])",
        rmst_cmp.arm1.rmst, rmst_cmp.arm1.std_err, rmst_cmp.arm1.lower_ci, rmst_cmp.arm1.upper_ci
    );
    println!(
        "  Diff (1 - 0):      {:+.4} yrs (SE {:.4}, 95% CI [{:+.4}, {:+.4}], p = {:.4})",
        rmst_cmp.diff,
        rmst_cmp.diff_se,
        rmst_cmp.diff_lower_ci,
        rmst_cmp.diff_upper_ci,
        rmst_cmp.diff_p_value
    );
    println!(
        "  Ratio (1 / 0):     {:.4} (95% CI [{:.4}, {:.4}], p = {:.4})",
        rmst_cmp.ratio, rmst_cmp.ratio_lower_ci, rmst_cmp.ratio_upper_ci, rmst_cmp.ratio_p_value
    );
    println!();

    // Aalen-Johansen CIF vs naive 1 - KM(t) bias quantification.
    let km0 = kaplan_meier(&arm0_surv, &NonparametricConfig::default())?;
    let km1 = kaplan_meier(&arm1_surv, &NonparametricConfig::default())?;
    let cr0 = CompetingRisksData::new(t0, s0)?;
    let cr1 = CompetingRisksData::new(t1, s1)?;
    let cif0_c1 = aalen_johansen_cif(&cr0, 1, ALPHA)?;
    let cif0_c2 = aalen_johansen_cif(&cr0, 2, ALPHA)?;
    let cif1_c1 = aalen_johansen_cif(&cr1, 1, ALPHA)?;
    let cif1_c2 = aalen_johansen_cif(&cr1, 2, ALPHA)?;

    println!("Competing-Risks Bias Check: Aalen-Johansen CIF vs. Naive 1 - KM(t):");
    println!(
        "{:<10} {:>6} {:>11} {:>12} {:>11} {:>11}",
        "Arm", "t(yr)", "AJ CIF(c1)", "Naive 1-KM", "UpwardBias", "AJ CIF(c2)"
    );
    for &t_eval in &[1.0_f64, 2.0_f64] {
        let aj0 = cif0_c1.cif_at(t_eval);
        let nk0 = 1.0 - km0.survival_at(t_eval);
        println!(
            "{:<10} {:>6.1} {:>11.4} {:>12.4} {:>+11.4} {:>11.4}",
            "Control",
            t_eval,
            aj0,
            nk0,
            nk0 - aj0,
            cif0_c2.cif_at(t_eval)
        );
        let aj1 = cif1_c1.cif_at(t_eval);
        let nk1 = 1.0 - km1.survival_at(t_eval);
        println!(
            "{:<10} {:>6.1} {:>11.4} {:>12.4} {:>+11.4} {:>11.4}",
            "Treated",
            t_eval,
            aj1,
            nk1,
            nk1 - aj1,
            cif1_c2.cif_at(t_eval)
        );
    }
    println!();

    // Parallel nonparametric bootstrap for Model (3).
    let boot_cfg = BootstrapConfig {
        n_replicates: 200,
        seed: POLICY_COHORT_SEED,
        alpha: ALPHA,
        n_threads: 0,
    };
    let boot_cfg_cox = CoxConfig {
        compute_robust_se: false,
        compute_concordance: false,
        compute_baseline_hazard: false,
        n_threads: 1,
        ..cfg_strat
    };
    let boot = bootstrap_coxph(&data_strat, &boot_cfg_cox, &boot_cfg)?;
    println!(
        "Parallel Nonparametric Pairs Bootstrap (Model 3, {}/{} converged):",
        boot.n_converged, boot.n_replicates
    );
    println!(
        "{:<18} {:>9} {:>9} {:>9} {:>9} {:>21}",
        "Covariate", "BetaHat", "ModelSE", "RobustSE", "BootSE", "95% Boot Pct CI"
    );
    let robust_ses = model3
        .robust_std_errors
        .as_ref()
        .unwrap_or(&model3.std_errors);
    for (j, name) in cohort.names.iter().enumerate() {
        println!(
            "{:<18} {:>+9.4} {:>9.4} {:>9.4} {:>9.4} [{:>+8.4}, {:>+8.4}]",
            name,
            boot.coefficients[j],
            model3.std_errors[j],
            robust_ses[j],
            boot.bootstrap_std_errors[j],
            boot.ci_lower[j],
            boot.ci_upper[j]
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // PART 3: Publication-Ready LaTeX Tables
    // -------------------------------------------------------------------------
    println!("==========================================================================================");
    println!("PART 3: PUBLICATION-READY BOOKTABS LATEX TABLES");
    println!("==========================================================================================");
    println!();
    print_latex_mc_table(&cox_null, &cox_alt, &fg_alt);
    print_latex_empirical_table(
        &cohort,
        &model1,
        &model2,
        &model3,
        &model4,
        zph.global_test.p_value,
        rmst_cmp.diff,
        rmst_cmp.diff_se,
    );
    println!();
    println!(
        "Total elapsed wall-clock time: {:.3} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}
