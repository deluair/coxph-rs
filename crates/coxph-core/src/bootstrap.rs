//! Multi-threaded nonparametric bootstrap inference via `std::thread::scope`.
//!
//! Uses per-replicate deterministic SplitMix64/Xoshiro256** seeding and per-worker
//! workspace buffer reuse so bootstrap standard errors and percentile confidence
//! intervals are bit-for-bit invariant to the worker thread count (`n_threads`).

use crate::cox::{fit_coxph, resolve_threads, CoxConfig};
use crate::data::SurvivalData;
use crate::error::{CoxphError, Result};
use crate::linalg::Matrix;
use crate::rmst::{rmst, RmstConfig};
use crate::rng::Rng;
use crate::stats::Welford;

/// Configuration for parallel nonparametric bootstrap resampling.
#[derive(Debug, Clone, Copy)]
pub struct BootstrapConfig {
    /// Number of bootstrap resamples $B \ge 2$ (default `200`).
    pub n_replicates: usize,
    /// Base 64-bit PRNG seed for deterministic per-replicate streams (default `20261229`).
    pub seed: u64,
    /// Two-sided significance level $\alpha \in (0, 1)$ for percentile CIs (default `0.05`).
    pub alpha: f64,
    /// Number of worker threads (`0` = `std::thread::available_parallelism`).
    pub n_threads: usize,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            n_replicates: 200,
            seed: 2026_1229,
            alpha: 0.05,
            n_threads: 0,
        }
    }
}

/// Nonparametric bootstrap summary for Cox PH log-hazard coefficients.
#[derive(Debug, Clone)]
pub struct CoxBootstrapResult {
    /// Full-sample MLE point estimates $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Bootstrap standard errors across converged resamples (length $p$).
    pub bootstrap_std_errors: Vec<f64>,
    /// Lower $1 - \alpha$ percentile bootstrap confidence bounds for $\beta$ (length $p$).
    pub ci_lower: Vec<f64>,
    /// Upper $1 - \alpha$ percentile bootstrap confidence bounds for $\beta$ (length $p$).
    pub ci_upper: Vec<f64>,
    /// Number of converged bootstrap replicates.
    pub n_converged: usize,
    /// Total requested bootstrap replicates $B$.
    pub n_replicates: usize,
}

/// Nonparametric bootstrap summary for Restricted Mean Survival Time.
#[derive(Debug, Clone, Copy)]
pub struct RmstBootstrapResult {
    /// Truncation horizon $\tau$.
    pub tau: f64,
    /// Full-sample point estimate $\widehat{\operatorname{RMST}}(\tau)$.
    pub rmst: f64,
    /// Bootstrap standard error across converged resamples.
    pub bootstrap_std_err: f64,
    /// Lower $1 - \alpha$ percentile bootstrap confidence bound.
    pub ci_lower: f64,
    /// Upper $1 - \alpha$ percentile bootstrap confidence bound.
    pub ci_upper: f64,
    /// Number of valid bootstrap replicates.
    pub n_valid: usize,
    /// Total requested bootstrap replicates $B$.
    pub n_replicates: usize,
}

#[inline]
fn replicate_seed(base_seed: u64, rep: usize) -> u64 {
    let mut z = base_seed.wrapping_add(
        (rep as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn empirical_quantile(sorted: &[f64], q: f64) -> f64 {
    let m = sorted.len();
    if m == 0 {
        return f64::NAN;
    }
    if m == 1 {
        return sorted[0];
    }
    let pos = (q.clamp(0.0, 1.0)) * ((m - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Runs multi-threaded nonparametric pairs bootstrap for Cox PH regression via `std::thread::scope`.
pub fn bootstrap_coxph(
    data: &SurvivalData,
    cox_config: &CoxConfig,
    boot_config: &BootstrapConfig,
) -> Result<CoxBootstrapResult> {
    data.validate()?;
    if boot_config.n_replicates < 2 {
        return Err(CoxphError::InvalidParameter {
            name: "n_replicates".to_string(),
            reason: "bootstrap requires at least 2 replicates".to_string(),
        });
    }
    if !boot_config.alpha.is_finite() || boot_config.alpha <= 0.0 || boot_config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }

    let base_fit = fit_coxph(data, cox_config)?;
    let n = data.n_obs();
    let p = base_fit.coefficients.len();
    let x_mat = data
        .covariates
        .as_ref()
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "bootstrap_coxph requires covariates".to_string(),
        })?;
    let x_slice = x_mat.as_slice();

    // Inner replicate fits run single-threaded with warm start from full-sample MLE
    // while outer std::thread::scope saturates available cores.
    let mut rep_cfg = cox_config.clone();
    rep_cfg.n_threads = 1;
    rep_cfg.compute_robust_se = false;
    rep_cfg.compute_concordance = false;
    rep_cfg.compute_baseline_hazard = false;
    rep_cfg.init_beta = Some(base_fit.coefficients.clone());

    let b_total = boot_config.n_replicates;
    let workers = resolve_threads(boot_config.n_threads).min(b_total).max(1);
    let chunk_reps = b_total.div_ceil(workers);

    let mut flat_draws = vec![0.0_f64; b_total * p];
    let mut valid_flags = vec![false; b_total];

    std::thread::scope(|scope| {
        let mut draw_rest = flat_draws.as_mut_slice();
        let mut flag_rest = valid_flags.as_mut_slice();
        let mut rep_start = 0usize;

        while rep_start < b_total {
            let count = chunk_reps.min(b_total - rep_start);
            let (draw_chunk, next_draws) = draw_rest.split_at_mut(count * p);
            let (flag_chunk, next_flags) = flag_rest.split_at_mut(count);
            draw_rest = next_draws;
            flag_rest = next_flags;

            let rep_cfg_ref = &rep_cfg;
            let base_seed = boot_config.seed;

            scope.spawn(move || {
                // Thread-local SurvivalData buffers reused in place across all replicates
                // (zero per-replicate heap allocations for times/events/covariates).
                let mut resample = SurvivalData {
                    times: vec![0.0; n],
                    events: vec![false; n],
                    covariates: Some(Matrix::zeros(n, p)),
                    covariate_names: data.covariate_names.clone(),
                    strata: data.strata.as_ref().map(|_| vec![0usize; n]),
                    weights: data.weights.as_ref().map(|_| vec![0.0; n]),
                    offsets: data.offsets.as_ref().map(|_| vec![0.0; n]),
                };

                for local_idx in 0..count {
                    let rep = rep_start + local_idx;
                    let mut rng = Rng::from_seed(replicate_seed(base_seed, rep));
                    if let Some(ref mut x_dst_mat) = resample.covariates {
                        let x_dst = x_dst_mat.as_mut_slice();
                        for pos in 0..n {
                            let src = rng.next_usize(n);
                            resample.times[pos] = data.times[src];
                            resample.events[pos] = data.events[src];
                            x_dst[pos * p..(pos + 1) * p]
                                .copy_from_slice(&x_slice[src * p..(src + 1) * p]);
                            if let (Some(dst_s), Some(src_s)) = (&mut resample.strata, &data.strata)
                            {
                                dst_s[pos] = src_s[src];
                            }
                            if let (Some(dst_w), Some(src_w)) =
                                (&mut resample.weights, &data.weights)
                            {
                                dst_w[pos] = src_w[src];
                            }
                            if let (Some(dst_o), Some(src_o)) =
                                (&mut resample.offsets, &data.offsets)
                            {
                                dst_o[pos] = src_o[src];
                            }
                        }
                    }

                    if let Ok(fit_b) = fit_coxph(&resample, rep_cfg_ref) {
                        if fit_b.converged && fit_b.coefficients.iter().all(|v| v.is_finite()) {
                            draw_chunk[local_idx * p..(local_idx + 1) * p]
                                .copy_from_slice(&fit_b.coefficients);
                            flag_chunk[local_idx] = true;
                        }
                    }
                }
            });

            rep_start += count;
        }
    });

    let n_converged = valid_flags.iter().filter(|&&ok| ok).count();
    if n_converged < 2 {
        return Err(CoxphError::ConvergenceFailed {
            method: "bootstrap_coxph".to_string(),
            iterations: b_total,
            last_delta: f64::NAN,
        });
    }

    let q_lo = 0.5 * boot_config.alpha;
    let q_hi = 1.0 - 0.5 * boot_config.alpha;
    let mut bootstrap_std_errors = Vec::with_capacity(p);
    let mut ci_lower = Vec::with_capacity(p);
    let mut ci_upper = Vec::with_capacity(p);
    let mut col_vals = Vec::with_capacity(n_converged);

    for j in 0..p {
        col_vals.clear();
        let mut wf = Welford::new();
        for rep in 0..b_total {
            if valid_flags[rep] {
                let v = flat_draws[rep * p + j];
                wf.push(v);
                col_vals.push(v);
            }
        }
        bootstrap_std_errors.push(wf.sample_variance().sqrt());
        col_vals.sort_by(f64::total_cmp);
        ci_lower.push(empirical_quantile(&col_vals, q_lo));
        ci_upper.push(empirical_quantile(&col_vals, q_hi));
    }

    Ok(CoxBootstrapResult {
        coefficients: base_fit.coefficients,
        bootstrap_std_errors,
        ci_lower,
        ci_upper,
        n_converged,
        n_replicates: b_total,
    })
}

/// Runs multi-threaded nonparametric bootstrap for RMST via `std::thread::scope`.
pub fn bootstrap_rmst(
    data: &SurvivalData,
    rmst_config: &RmstConfig,
    boot_config: &BootstrapConfig,
) -> Result<RmstBootstrapResult> {
    data.validate()?;
    if boot_config.n_replicates < 2 {
        return Err(CoxphError::InvalidParameter {
            name: "n_replicates".to_string(),
            reason: "bootstrap requires at least 2 replicates".to_string(),
        });
    }
    if !boot_config.alpha.is_finite() || boot_config.alpha <= 0.0 || boot_config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }

    let base_res = rmst(data, rmst_config)?;
    let n = data.n_obs();
    let b_total = boot_config.n_replicates;
    let workers = resolve_threads(boot_config.n_threads).min(b_total).max(1);
    let chunk_reps = b_total.div_ceil(workers);

    let mut draws = vec![f64::NAN; b_total];
    let mut rep_rmst_cfg = *rmst_config;
    rep_rmst_cfg.allow_extrapolation = true;

    std::thread::scope(|scope| {
        let mut draw_rest = draws.as_mut_slice();
        let mut rep_start = 0usize;

        while rep_start < b_total {
            let count = chunk_reps.min(b_total - rep_start);
            let (draw_chunk, next_draws) = draw_rest.split_at_mut(count);
            draw_rest = next_draws;
            let base_seed = boot_config.seed;

            scope.spawn(move || {
                let mut resample = SurvivalData {
                    times: vec![0.0; n],
                    events: vec![false; n],
                    covariates: None,
                    covariate_names: Vec::new(),
                    strata: None,
                    weights: data.weights.as_ref().map(|_| vec![0.0; n]),
                    offsets: None,
                };

                for (local_idx, out_slot) in draw_chunk.iter_mut().enumerate() {
                    let rep = rep_start + local_idx;
                    let mut rng = Rng::from_seed(replicate_seed(base_seed, rep));
                    for pos in 0..n {
                        let src = rng.next_usize(n);
                        resample.times[pos] = data.times[src];
                        resample.events[pos] = data.events[src];
                        if let (Some(dw), Some(sw)) = (&mut resample.weights, &data.weights) {
                            dw[pos] = sw[src];
                        }
                    }
                    if let Ok(r_b) = rmst(&resample, &rep_rmst_cfg) {
                        if r_b.rmst.is_finite() {
                            *out_slot = r_b.rmst;
                        }
                    }
                }
            });

            rep_start += count;
        }
    });

    let mut valid_vals = Vec::with_capacity(b_total);
    let mut wf = Welford::new();
    for &v in &draws {
        if v.is_finite() {
            wf.push(v);
            valid_vals.push(v);
        }
    }
    if valid_vals.len() < 2 {
        return Err(CoxphError::ConvergenceFailed {
            method: "bootstrap_rmst".to_string(),
            iterations: b_total,
            last_delta: f64::NAN,
        });
    }
    valid_vals.sort_by(f64::total_cmp);

    Ok(RmstBootstrapResult {
        tau: rmst_config.tau,
        rmst: base_res.rmst,
        bootstrap_std_err: wf.sample_variance().sqrt(),
        ci_lower: empirical_quantile(&valid_vals, 0.5 * boot_config.alpha),
        ci_upper: empirical_quantile(&valid_vals, 1.0 - 0.5 * boot_config.alpha),
        n_valid: valid_vals.len(),
        n_replicates: b_total,
    })
}
