//! Fine & Gray (1999) subdistribution hazards competing-risks regression with IPCW weights.
//!
//! Uses exact algebraic factorization of IPCW weights $w_j(t) = \hat{G}(t^-) / \hat{G}(T_j^-)$
//! with fused standardize-and-pack ascending-time storage, 4-row register-tiled symmetric
//! rank-k kernels, single-pass primary-interval bucketed risk-set aggregation (eliminating
//! redundant $O(N p^2)$ passes), persistent `std::sync::Barrier` worker pools via
//! `std::thread::scope`, zero-allocation Newton workspaces, and $O(N p)$ Fine-Gray
//! asymptotic sandwich variance.

use std::sync::{Barrier, Mutex};

use crate::cox::{resolve_threads, ChiSquareTest, TieHandling};
use crate::data::{CompetingRisksData, SurvivalData};
use crate::error::{CoxphError, Result};
use crate::linalg::{
    accum_batch_s0_s1, accum_batch_s0_s1_s2_upper, accum_batch_s1_s2_upper_tiled,
    accum_batch_s2_upper, axpy_unrolled4, column_stats_strict_parallel, dot_unrolled4,
    invert_symmetric, solve_spd_damped, solve_spd_or_pivoted, Matrix,
};
use crate::nonparametric::{kaplan_meier, NonparametricConfig};
use crate::stats::{chi2_sf, normal_quantile, normal_two_sided_p, NeumaierSum};

/// Memory budget (bytes) for single-pass primary-interval bucket caches.
const MAX_FG_BUCKET_BYTES: usize = 32 * 1024 * 1024;

/// Configuration for Fine-Gray subdistribution hazards regression.
#[derive(Debug, Clone)]
pub struct FineGrayConfig {
    /// Target cause of interest $k^* \ge 1$ (default `1`).
    pub target_cause: u8,
    /// Tie handling for primary-cause events (default `Breslow`, matching `cmprsk::crr`).
    pub ties: TieHandling,
    /// Maximum Newton-Raphson iterations (default `50`).
    pub max_iter: usize,
    /// Relative pseudo-log-likelihood tolerance (default `1e-11`).
    pub rel_tol: f64,
    /// Infinity-norm step tolerance (default `1e-10`).
    pub beta_tol: f64,
    /// Infinity-norm gradient tolerance (default `1e-9`).
    pub grad_tol: f64,
    /// Maximum step-halving attempts per iteration (default `20`).
    pub max_step_halvings: usize,
    /// Minimum pivot threshold for singularity checks (default `1e-12`).
    pub singular_tol: f64,
    /// Two-sided significance level $\alpha$ for subdistribution hazard ratio CIs (default `0.05`).
    pub alpha: f64,
    /// Optional starting parameter vector $\beta^{(0)} \in \mathbb{R}^p$.
    pub init_beta: Option<Vec<f64>>,
    /// Number of worker threads (`0` = `std::thread::available_parallelism`).
    pub n_threads: usize,
}

impl Default for FineGrayConfig {
    fn default() -> Self {
        Self {
            target_cause: 1,
            ties: TieHandling::Breslow,
            max_iter: 50,
            rel_tol: 1e-11,
            beta_tol: 1e-10,
            grad_tol: 1e-9,
            max_step_halvings: 20,
            singular_tol: 1e-12,
            alpha: 0.05,
            init_beta: None,
            n_threads: 0,
        }
    }
}

/// Fitted Fine & Gray (1999) subdistribution hazards competing-risks model.
#[derive(Debug, Clone)]
pub struct FineGrayFit {
    /// Target cause code $k^*$.
    pub target_cause: u8,
    /// Covariate names (length $p$).
    pub covariate_names: Vec<String>,
    /// Estimated subdistribution log-hazard ratios $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Fine-Gray asymptotic sandwich standard errors $\widehat{\operatorname{SE}}_{\text{FG}}(\hat{\beta}_j)$.
    pub std_errors: Vec<f64>,
    /// Naive inverse-information standard errors $\sqrt{(\Omega^{-1})_{jj}}$.
    pub naive_std_errors: Vec<f64>,
    /// Subdistribution hazard ratios $\exp(\hat{\beta}_j)$.
    pub sub_hazard_ratios: Vec<f64>,
    /// Lower $1-\alpha$ confidence bounds for subdistribution hazard ratios.
    pub shr_lower_ci: Vec<f64>,
    /// Upper $1-\alpha$ confidence bounds for subdistribution hazard ratios.
    pub shr_upper_ci: Vec<f64>,
    /// Wald $z$-statistics using Fine-Gray asymptotic standard errors.
    pub z_scores: Vec<f64>,
    /// Two-sided Wald $p$-values.
    pub p_values: Vec<f64>,
    /// Fine-Gray asymptotic covariance $\Omega^{-1} \Sigma \Omega^{-1} \in \mathbb{R}^{p \times p}$.
    pub covariance: Matrix,
    /// Naive inverse-information matrix $\Omega(\hat{\beta})^{-1} \in \mathbb{R}^{p \times p}$.
    pub naive_covariance: Matrix,
    /// Pseudo-partial log-likelihood at $\beta = 0$.
    pub log_likelihood_null: f64,
    /// Pseudo-partial log-likelihood at MLE $\hat{\beta}$.
    pub log_likelihood: f64,
    /// Global Wald test using Fine-Gray asymptotic covariance.
    pub wald_test: ChiSquareTest,
    /// Distinct primary-cause failure times $t_1 < \dots < t_{M_{k^*}}$.
    pub baseline_times: Vec<f64>,
    /// Baseline cumulative subdistribution hazard $\hat{\bar{\Lambda}}_{0, k^*}(t_m)$ at $x = 0$.
    pub baseline_cum_subhazard: Vec<f64>,
    /// Total observations $N$.
    pub n_obs: usize,
    /// Number of primary-cause events ($\varepsilon_i = k^*$).
    pub n_events_primary: usize,
    /// Number of competing-cause events ($\varepsilon_i \notin \{0, k^*\}$).
    pub n_events_competing: usize,
    /// Number of right-censored observations ($\varepsilon_i = 0$).
    pub n_censored: usize,
    /// Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerances were satisfied.
    pub converged: bool,
}

impl FineGrayFit {
    /// Predicts the cumulative incidence curve $\hat{F}_{k^*}(t \mid x)$ at all baseline times
    /// for a given covariate vector $x \in \mathbb{R}^p$.
    pub fn predict_cif(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.coefficients.len() {
            return Err(CoxphError::DimensionMismatch {
                context: "FineGrayFit::predict_cif".to_string(),
                expected: self.coefficients.len(),
                actual: x.len(),
            });
        }
        for (idx, &xj) in x.iter().enumerate() {
            if !xj.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "x".to_string(),
                    index: idx,
                });
            }
        }
        let lp = dot_unrolled4(x, &self.coefficients);
        let factor = lp.exp();
        Ok(self
            .baseline_cum_subhazard
            .iter()
            .map(|&h0| {
                if h0 <= 0.0 {
                    0.0
                } else if !factor.is_finite() {
                    1.0
                } else {
                    -(-h0 * factor).exp_m1()
                }
            })
            .collect())
    }
}

#[derive(Clone, Copy)]
struct FgSortItem {
    time: f64,
    status: u8,
    idx: usize,
}

#[derive(Clone, Copy)]
struct TimeBlock {
    time: f64,
    g_left: f64,
    inv_g_left: f64,
    start: usize,
    end: usize,
    primary_idx: Option<usize>,
    act_bucket: usize,
    comp_bucket: usize,
}

#[derive(Clone, Copy)]
struct FgChunk {
    b_start: usize,
    b_end: usize,
    obs_start: usize,
    obs_end: usize,
    pm_start: usize,
    pm_end: usize,
    n_tie_pm: usize,
}

/// Compact per-chunk primary-interval bucket buffers for $O(p)$ Abel-summation Fine-Gray
/// (8x smaller than storing `act_b2`/`comp_b2`/`ev_d2` matrices).
struct FgBucketCache {
    pm_count: usize,
    act_b0: Vec<f64>,
    act_b1: Vec<f64>,
    comp_b0: Vec<f64>,
    comp_b1: Vec<f64>,
    spill_comp0: f64,
    spill_comp1: Vec<f64>,
    spill_act0: f64,
    spill_act1: Vec<f64>,
    g_pm: Vec<f64>,
    ev_w: Vec<f64>,
    ev_eta: Vec<f64>,
    ev_d_count: Vec<usize>,
    ev_tie_idx: Vec<usize>,
    ev_d0: Vec<f64>,
    ev_d1: Vec<f64>,
    pref_h_act: Vec<f64>,
    suff_h_comp: Vec<f64>,
}

impl FgBucketCache {
    fn new(pm_count: usize, n_tie_pm: usize, p: usize, ties: TieHandling) -> Self {
        let tie_cap = if ties == TieHandling::Efron {
            n_tie_pm
        } else {
            0
        };
        Self {
            pm_count,
            act_b0: vec![0.0; pm_count],
            act_b1: vec![0.0; pm_count * p],
            comp_b0: vec![0.0; pm_count],
            comp_b1: vec![0.0; pm_count * p],
            spill_comp0: 0.0,
            spill_comp1: vec![0.0; p],
            spill_act0: 0.0,
            spill_act1: vec![0.0; p],
            g_pm: vec![0.0; pm_count],
            ev_w: vec![0.0; pm_count],
            ev_eta: vec![0.0; pm_count],
            ev_d_count: vec![0usize; pm_count],
            ev_tie_idx: vec![usize::MAX; pm_count],
            ev_d0: vec![0.0; tie_cap],
            ev_d1: vec![0.0; tie_cap * p],
            pref_h_act: vec![0.0; pm_count + 1],
            suff_h_comp: vec![0.0; pm_count + 1],
        }
    }
}

struct FgChunkState {
    etas: Vec<f64>,
    r_vals: Vec<f64>,
    w_tilde: Vec<f64>,
    max_eta: f64,
    chunk_comp_s0: f64,
    chunk_comp_s1: Vec<f64>,
    chunk_comp_s2: Vec<f64>,
    spill_comp0: f64,
    spill_comp1: Vec<f64>,
    spill_comp2: Vec<f64>,
    chunk_act_s0: f64,
    chunk_act_s1: Vec<f64>,
    chunk_act_s2: Vec<f64>,
    init_comp_s0: f64,
    init_comp_s1: Vec<f64>,
    init_comp_s2: Vec<f64>,
    init_act_s0: f64,
    init_act_s1: Vec<f64>,
    init_act_s2: Vec<f64>,
    comp_s0_fb: Vec<f64>,
    comp_s1_fb: Vec<f64>,
    comp_s2_fb: Vec<f64>,
    comp_s1: Vec<NeumaierSum>,
    comp_s2: Vec<NeumaierSum>,
    act_s1: Vec<NeumaierSum>,
    act_s2: Vec<NeumaierSum>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    a1: Vec<f64>,
    a2: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    sum_w_x: Vec<f64>,
    xbar: Vec<f64>,
    delta_x: Vec<f64>,
    s1_t: Vec<f64>,
    s2_t: Vec<f64>,
    neg_vecs: Vec<f64>,
    neg_ws: Vec<f64>,
    pos_s1: Vec<f64>,
    pos_s2: Vec<f64>,
    neg_s2: Vec<f64>,
    score_acc: Vec<NeumaierSum>,
    omega_acc: Vec<NeumaierSum>,
    ll_out: f64,
    score_out: Vec<f64>,
    omega_out: Vec<f64>,
    pos_omega_out: Vec<f64>,
    neg_omega_out: Vec<f64>,
    buckets: Option<FgBucketCache>,
}

impl FgChunkState {
    fn new(obs_count: usize, pm_count: usize, p: usize, buckets: Option<FgBucketCache>) -> Self {
        let tri_len = p * (p + 1) / 2;
        let use_fb = buckets.is_none();
        Self {
            etas: vec![0.0; obs_count],
            r_vals: vec![0.0; obs_count],
            w_tilde: vec![0.0; obs_count],
            max_eta: f64::NEG_INFINITY,
            chunk_comp_s0: 0.0,
            chunk_comp_s1: vec![0.0; p],
            chunk_comp_s2: vec![0.0; tri_len],
            spill_comp0: 0.0,
            spill_comp1: vec![0.0; p],
            spill_comp2: vec![0.0; tri_len],
            chunk_act_s0: 0.0,
            chunk_act_s1: vec![0.0; p],
            chunk_act_s2: vec![0.0; tri_len],
            init_comp_s0: 0.0,
            init_comp_s1: vec![0.0; p],
            init_comp_s2: vec![0.0; tri_len],
            init_act_s0: 0.0,
            init_act_s1: vec![0.0; p],
            init_act_s2: vec![0.0; tri_len],
            comp_s0_fb: if use_fb {
                vec![0.0; pm_count]
            } else {
                Vec::new()
            },
            comp_s1_fb: if use_fb {
                vec![0.0; pm_count * p]
            } else {
                Vec::new()
            },
            comp_s2_fb: if use_fb {
                vec![0.0; pm_count * tri_len]
            } else {
                Vec::new()
            },
            comp_s1: vec![NeumaierSum::new(); p],
            comp_s2: vec![NeumaierSum::new(); tri_len],
            act_s1: vec![NeumaierSum::new(); p],
            act_s2: vec![NeumaierSum::new(); tri_len],
            c1: vec![0.0; p],
            c2: vec![0.0; tri_len],
            a1: vec![0.0; p],
            a2: vec![0.0; tri_len],
            d1: vec![0.0; p],
            d2: vec![0.0; tri_len],
            sum_w_x: vec![0.0; p],
            xbar: vec![0.0; p],
            delta_x: vec![0.0; p],
            s1_t: vec![0.0; p],
            s2_t: vec![0.0; tri_len],
            neg_vecs: vec![0.0; 64 * p],
            neg_ws: vec![0.0; 64],
            pos_s1: vec![0.0; p],
            pos_s2: vec![0.0; tri_len],
            neg_s2: vec![0.0; tri_len],
            score_acc: vec![NeumaierSum::new(); p],
            omega_acc: vec![NeumaierSum::new(); tri_len],
            ll_out: 0.0,
            score_out: vec![0.0; p],
            omega_out: vec![0.0; tri_len],
            pos_omega_out: vec![0.0; tri_len],
            neg_omega_out: vec![0.0; tri_len],
            buckets,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn add_fg_primary_contribution(
    ties: TieHandling,
    d_count: usize,
    w_ev: f64,
    sum_w_eta_shifted: f64,
    sum_w_x: &[f64],
    s0_tilde: f64,
    s1_t: &[f64],
    s2_t: &[f64],
    d0: f64,
    d1: &[f64],
    d2: &[f64],
    p: usize,
    xbar: &mut [f64],
    delta_x: &mut [f64],
    ll: &mut NeumaierSum,
    score_acc: &mut [NeumaierSum],
    omega_acc: &mut [NeumaierSum],
) -> bool {
    if !s0_tilde.is_finite() || s0_tilde <= 0.0 {
        return false;
    }

    if ties == TieHandling::Breslow || d_count == 1 {
        ll.add(sum_w_eta_shifted - w_ev * s0_tilde.ln());
        let inv_s0 = 1.0 / s0_tilde;
        for j in 0..p {
            let xbj = s1_t[j] * inv_s0;
            xbar[j] = xbj;
            score_acc[j].add(sum_w_x[j] - w_ev * xbj);
        }
        let mut t_idx = 0usize;
        for j in 0..p {
            let xbj = xbar[j];
            for &xbk in &xbar[j..p] {
                omega_acc[t_idx].add(w_ev * (s2_t[t_idx] * inv_s0 - xbj * xbk));
                t_idx += 1;
            }
        }
        return true;
    }

    let inv_d = 1.0 / (d_count as f64);
    let w_bar = w_ev * inv_d;
    ll.add(sum_w_eta_shifted);
    for j in 0..p {
        score_acc[j].add(sum_w_x[j]);
    }

    let rho = d0 / s0_tilde;
    if d_count >= 3 && rho <= 0.5 {
        let inv_s0 = 1.0 / s0_tilde;
        let mut a0_sum = 0.0;
        let mut a1_sum = 0.0;
        let mut a2_sum = 0.0;
        let mut ll_tie_corr = 0.0;
        let ln_s0 = s0_tilde.ln();
        for l in 0..d_count {
            let phi = (l as f64) * inv_d;
            let prod = phi * rho;
            let denom_rel = 1.0 - prod;
            if !denom_rel.is_finite() || denom_rel <= 0.0 {
                return false;
            }
            let inv_rel = 1.0 / denom_rel;
            let psi = phi * inv_rel;
            ll_tie_corr += (-prod).ln_1p();
            a0_sum += inv_rel;
            a1_sum += psi;
            a2_sum += psi * psi;
        }
        let d_f = d_count as f64;
        ll.add(-w_bar * (d_f * ln_s0 + ll_tie_corr));

        let c0 = a0_sum * inv_s0;
        let c1 = a1_sum * inv_s0;
        for j in 0..p {
            let xs_j = s1_t[j] * inv_s0;
            let del_j = d1[j] * inv_s0 - rho * xs_j;
            xbar[j] = xs_j;
            delta_x[j] = del_j;
            score_acc[j].add(-w_bar * (d_f * xs_j - a1_sum * del_j));
        }
        let mut t_idx = 0usize;
        for j in 0..p {
            let xs_j = xbar[j];
            let del_j = delta_x[j];
            for k in j..p {
                let xs_k = xbar[k];
                let del_k = delta_x[k];
                let first = c0 * s2_t[t_idx] - c1 * d2[t_idx];
                let second = d_f * xs_j * xs_k - a1_sum * (xs_j * del_k + del_j * xs_k)
                    + a2_sum * del_j * del_k;
                omega_acc[t_idx].add(w_bar * (first - second));
                t_idx += 1;
            }
        }
    } else {
        for l in 0..d_count {
            let phi = (l as f64) * inv_d;
            let a0 = s0_tilde - phi * d0;
            if !a0.is_finite() || a0 <= 0.0 {
                return false;
            }
            ll.add(-w_bar * a0.ln());
            let inv_a0 = 1.0 / a0;
            for j in 0..p {
                let xbj = (s1_t[j] - phi * d1[j]) * inv_a0;
                xbar[j] = xbj;
                score_acc[j].add(-w_bar * xbj);
            }
            let mut t_idx = 0usize;
            for j in 0..p {
                let xbj = xbar[j];
                for &xbk in &xbar[j..p] {
                    let a2_jk = s2_t[t_idx] - phi * d2[t_idx];
                    omega_acc[t_idx].add(w_bar * (a2_jk * inv_a0 - xbj * xbk));
                    t_idx += 1;
                }
            }
        }
    }
    true
}

#[inline]
fn eval_fg_abel_scalars(
    ties: TieHandling,
    d_count: usize,
    w_ev: f64,
    sum_w_eta_shifted: f64,
    s0_tilde: f64,
    d0: f64,
    ll: &mut NeumaierSum,
) -> Option<(f64, f64, f64, f64, f64)> {
    if !s0_tilde.is_finite() || s0_tilde <= 0.0 {
        return None;
    }
    if ties == TieHandling::Breslow || d_count == 1 {
        ll.add(sum_w_eta_shifted - w_ev * s0_tilde.ln());
        let inv_s0 = 1.0 / s0_tilde;
        let c0 = w_ev * inv_s0;
        let a0 = c0 * inv_s0;
        return Some((c0, 0.0, a0, 0.0, 0.0));
    }
    let inv_d = 1.0 / (d_count as f64);
    let w_bar = w_ev * inv_d;
    ll.add(sum_w_eta_shifted);
    let rho = d0 / s0_tilde;
    if d_count >= 3 && rho <= 0.5 {
        let inv_s0 = 1.0 / s0_tilde;
        let inv_s0_2 = inv_s0 * inv_s0;
        let mut c0_sum = 0.0;
        let mut c1_sum = 0.0;
        let mut a0_sum = 0.0;
        let mut a1_sum = 0.0;
        let mut a2_sum = 0.0;
        let mut ll_tie_corr = 0.0;
        for l in 0..d_count {
            let phi = (l as f64) * inv_d;
            let prod = phi * rho;
            let denom_rel = 1.0 - prod;
            if !denom_rel.is_finite() || denom_rel <= 0.0 {
                return None;
            }
            let inv_rel = 1.0 / denom_rel;
            let inv_rel_2 = inv_rel * inv_rel;
            ll_tie_corr += (-prod).ln_1p();
            c0_sum += inv_rel;
            c1_sum += phi * inv_rel;
            a0_sum += inv_rel_2;
            a1_sum += phi * inv_rel_2;
            a2_sum += phi * phi * inv_rel_2;
        }
        ll.add(-w_bar * ((d_count as f64) * s0_tilde.ln() + ll_tie_corr));
        Some((
            w_bar * inv_s0 * c0_sum,
            w_bar * inv_s0 * c1_sum,
            w_bar * inv_s0_2 * a0_sum,
            w_bar * inv_s0_2 * a1_sum,
            w_bar * inv_s0_2 * a2_sum,
        ))
    } else {
        let mut c0_sum = 0.0;
        let mut c1_sum = 0.0;
        let mut a0_sum = 0.0;
        let mut a1_sum = 0.0;
        let mut a2_sum = 0.0;
        for l in 0..d_count {
            let phi = (l as f64) * inv_d;
            let a0_l = s0_tilde - phi * d0;
            if !a0_l.is_finite() || a0_l <= 0.0 {
                return None;
            }
            ll.add(-w_bar * a0_l.ln());
            let inv_a0 = 1.0 / a0_l;
            let inv_a0_2 = inv_a0 * inv_a0;
            c0_sum += inv_a0;
            c1_sum += phi * inv_a0;
            a0_sum += inv_a0_2;
            a1_sum += phi * inv_a0_2;
            a2_sum += phi * phi * inv_a0_2;
        }
        Some((
            w_bar * c0_sum,
            w_bar * c1_sum,
            w_bar * a0_sum,
            w_bar * a1_sum,
            w_bar * a2_sum,
        ))
    }
}

#[inline]
fn fg_has_cancellation(pos_upper: &[f64], neg_upper: &[f64], p: usize) -> bool {
    let mut diag_idx = 0usize;
    for j in 0..p {
        let pos_d = pos_upper[diag_idx];
        let neg_d = neg_upper[diag_idx];
        if pos_d > 0.0 && neg_d > 0.9999 * pos_d {
            return true;
        }
        diag_idx += p - j;
    }
    false
}

#[inline]
fn fg_push_neg_vec(
    vec_src: &[f64],
    weight: f64,
    p: usize,
    neg_vecs: &mut [f64],
    neg_ws: &mut [f64],
    count: &mut usize,
    neg_s2: &mut [f64],
) {
    if weight <= 0.0 {
        return;
    }
    let off = *count * p;
    neg_vecs[off..off + p].copy_from_slice(vec_src);
    neg_ws[*count] = weight;
    *count += 1;
    if *count == 64 {
        accum_batch_s2_upper(&neg_vecs[..64 * p], &neg_ws[..64], p, neg_s2);
        *count = 0;
    }
}

/// Phase 2 (1-pass `O(N p)`): reads `x_sorted` once, computes `r_vals`, and populates compact
/// `act_b0/act_b1` and `comp_b0/comp_b1` buckets with zero `s2`/`b2`/`comp_x_buf` traffic.
#[allow(clippy::too_many_arguments)]
fn fg_phase2_buckets(
    blocks: &[TimeBlock],
    chunk: FgChunk,
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    max_eta: f64,
    p: usize,
    target_cause: u8,
    ties: TieHandling,
    cs: &mut FgChunkState,
) {
    let obs_base = chunk.obs_start;
    let pm_base = chunk.pm_start;
    let x_chunk = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
    let st_chunk = &status_sorted[chunk.obs_start..chunk.obs_end];
    let w_chunk = weights_sorted.map(|w| &w[chunk.obs_start..chunk.obs_end]);

    match w_chunk {
        Some(ws) => {
            for ((r_slot, &eta), &w) in cs.r_vals.iter_mut().zip(cs.etas.iter()).zip(ws.iter()) {
                *r_slot = w * (eta - max_eta).exp();
            }
        }
        None => {
            for (r_slot, &eta) in cs.r_vals.iter_mut().zip(cs.etas.iter()) {
                *r_slot = (eta - max_eta).exp();
            }
        }
    }

    let Some(ref mut bcache) = cs.buckets else {
        let tri_len = p * (p + 1) / 2;
        let mut comp_s0 = NeumaierSum::new();
        cs.comp_s1.fill(NeumaierSum::new());
        cs.comp_s2.fill(NeumaierSum::new());
        let mut act_s0 = NeumaierSum::new();
        cs.act_s1.fill(NeumaierSum::new());
        cs.act_s2.fill(NeumaierSum::new());
        let mut comp_r = Vec::with_capacity(64);
        let mut comp_x = Vec::with_capacity(64 * p);

        for blk in &blocks[chunk.b_start..chunk.b_end] {
            let b_start = blk.start - obs_base;
            let b_end = blk.end - obs_base;
            let inv_g = blk.inv_g_left;
            let mut cur = b_start;
            while cur < b_end {
                let batch_end = (cur + 64).min(b_end);
                let mut a0 = 0.0;
                cs.a1.fill(0.0);
                cs.a2.fill(0.0);
                accum_batch_s0_s1_s2_upper(
                    &x_chunk[cur * p..batch_end * p],
                    &cs.r_vals[cur..batch_end],
                    p,
                    &mut a0,
                    &mut cs.a1,
                    &mut cs.a2,
                );
                act_s0.add(a0);
                for j in 0..p {
                    cs.act_s1[j].add(cs.a1[j]);
                }
                for k in 0..tri_len {
                    cs.act_s2[k].add(cs.a2[k]);
                }

                if inv_g > 0.0 {
                    comp_r.clear();
                    comp_x.clear();
                    for pos in cur..batch_end {
                        let st = st_chunk[pos];
                        if st != 0 && st != target_cause {
                            comp_r.push(cs.r_vals[pos] * inv_g);
                            comp_x.extend_from_slice(&x_chunk[pos * p..(pos + 1) * p]);
                        }
                    }
                    if !comp_r.is_empty() {
                        let mut c0 = 0.0;
                        cs.c1.fill(0.0);
                        cs.c2.fill(0.0);
                        accum_batch_s0_s1_s2_upper(
                            &comp_x, &comp_r, p, &mut c0, &mut cs.c1, &mut cs.c2,
                        );
                        comp_s0.add(c0);
                        for j in 0..p {
                            cs.comp_s1[j].add(cs.c1[j]);
                        }
                        for k in 0..tri_len {
                            cs.comp_s2[k].add(cs.c2[k]);
                        }
                    }
                }
                cur = batch_end;
            }
        }
        cs.chunk_comp_s0 = comp_s0.total();
        cs.chunk_act_s0 = act_s0.total();
        for j in 0..p {
            cs.chunk_comp_s1[j] = cs.comp_s1[j].total();
            cs.chunk_act_s1[j] = cs.act_s1[j].total();
        }
        for k in 0..tri_len {
            cs.chunk_comp_s2[k] = cs.comp_s2[k].total();
            cs.chunk_act_s2[k] = cs.act_s2[k].total();
        }
        cs.spill_comp0 = 0.0;
        cs.spill_comp1.fill(0.0);
        cs.spill_comp2.fill(0.0);
        return;
    };

    let pm_count = bcache.pm_count;
    bcache.act_b0.fill(0.0);
    bcache.act_b1.fill(0.0);
    bcache.comp_b0.fill(0.0);
    bcache.comp_b1.fill(0.0);
    bcache.spill_comp0 = 0.0;
    bcache.spill_comp1.fill(0.0);
    bcache.spill_act0 = 0.0;
    bcache.spill_act1.fill(0.0);

    let mut tie_cursor = 0usize;

    for blk in &blocks[chunk.b_start..chunk.b_end] {
        let b_start = blk.start - obs_base;
        let b_end = blk.end - obs_base;

        if blk.act_bucket != usize::MAX {
            if blk.act_bucket < pm_base {
                // Leading non-primary block before this chunk's first primary event:
                // exclude from this chunk's buckets, contribute to earlier chunks via chunk_act_s*.
                accum_batch_s0_s1(
                    &x_chunk[b_start * p..b_end * p],
                    &cs.r_vals[b_start..b_end],
                    p,
                    &mut bcache.spill_act0,
                    bcache.spill_act1.as_mut_slice(),
                );
            } else {
                let local_pm = blk.act_bucket - pm_base;
                let b1_slice = &mut bcache.act_b1[local_pm * p..(local_pm + 1) * p];
                accum_batch_s0_s1(
                    &x_chunk[b_start * p..b_end * p],
                    &cs.r_vals[b_start..b_end],
                    p,
                    &mut bcache.act_b0[local_pm],
                    b1_slice,
                );
            }
        }

        if blk.inv_g_left > 0.0 && blk.comp_bucket != usize::MAX && blk.comp_bucket >= pm_base {
            let inv_g = blk.inv_g_left;
            let local_c = blk.comp_bucket - pm_base;
            let is_spill = local_c >= pm_count;
            let (cb0, cb1) = if is_spill {
                (&mut bcache.spill_comp0, bcache.spill_comp1.as_mut_slice())
            } else {
                (
                    &mut bcache.comp_b0[local_c],
                    &mut bcache.comp_b1[local_c * p..(local_c + 1) * p],
                )
            };
            for pos in b_start..b_end {
                let st = st_chunk[pos];
                if st != 0 && st != target_cause {
                    let rt = cs.r_vals[pos] * inv_g;
                    *cb0 += rt;
                    axpy_unrolled4(cb1, rt, &x_chunk[pos * p..(pos + 1) * p]);
                }
            }
        }

        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            bcache.g_pm[pm] = blk.g_left;
            let mut d_count = 0usize;
            let mut w_ev = 0.0;
            let mut sum_w_eta = 0.0;

            for pos in b_start..b_end {
                if st_chunk[pos] == target_cause {
                    let w = w_chunk.map_or(1.0, |ws| ws[pos]);
                    d_count += 1;
                    w_ev += w;
                    sum_w_eta += w * (cs.etas[pos] - max_eta);
                }
            }
            bcache.ev_w[pm] = w_ev;
            bcache.ev_eta[pm] = sum_w_eta;
            bcache.ev_d_count[pm] = d_count;

            if ties == TieHandling::Efron && d_count > 1 {
                let mut d0 = 0.0;
                let d1_dst = &mut bcache.ev_d1[tie_cursor * p..(tie_cursor + 1) * p];
                d1_dst.fill(0.0);
                for pos in b_start..b_end {
                    if st_chunk[pos] == target_cause {
                        let r = cs.r_vals[pos];
                        d0 += r;
                        axpy_unrolled4(d1_dst, r, &x_chunk[pos * p..(pos + 1) * p]);
                    }
                }
                bcache.ev_d0[tie_cursor] = d0;
                bcache.ev_tie_idx[pm] = tie_cursor;
                tie_cursor += 1;
            } else if ties == TieHandling::Efron {
                bcache.ev_tie_idx[pm] = usize::MAX;
            }
        }
    }

    let mut comp_s0 = NeumaierSum::new();
    let mut act_s0 = NeumaierSum::new();
    act_s0.add(bcache.spill_act0);
    cs.comp_s1.fill(NeumaierSum::new());
    cs.act_s1.fill(NeumaierSum::new());
    for j in 0..p {
        cs.act_s1[j].add(bcache.spill_act1[j]);
    }
    for pm in 0..pm_count {
        comp_s0.add(bcache.comp_b0[pm]);
        act_s0.add(bcache.act_b0[pm]);
        let off1 = pm * p;
        for j in 0..p {
            cs.comp_s1[j].add(bcache.comp_b1[off1 + j]);
            cs.act_s1[j].add(bcache.act_b1[off1 + j]);
        }
    }

    cs.chunk_comp_s0 = comp_s0.total();
    cs.chunk_act_s0 = act_s0.total();
    for j in 0..p {
        cs.chunk_comp_s1[j] = cs.comp_s1[j].total();
        cs.chunk_act_s1[j] = cs.act_s1[j].total();
    }
    cs.spill_comp0 = bcache.spill_comp0;
    cs.spill_comp1.copy_from_slice(&bcache.spill_comp1);
}

/// Phase 2.5 (L2-resident, zero `x_sorted` reads): converts `comp_b0/1` and `act_b0/1` buckets
/// into prefix/suffix sums, computes exact `ll`, Abel scalars `(c0, c1)`, chunk hazard totals
/// `(h_act_tot, h_comp_tot)`, and the negative PSD matrix `neg_omega_out`.
fn fg_phase2b_abel_scalars(
    p: usize,
    ties: TieHandling,
    cs: &mut FgChunkState,
) -> Option<(f64, f64)> {
    let tri_len = p * (p + 1) / 2;
    let bcache = cs.buckets.as_mut()?;
    let pm_count = bcache.pm_count;

    let mut comp_s0 = NeumaierSum::new();
    comp_s0.add(cs.init_comp_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_comp_s1[j]);
        cs.comp_s1[j] = acc;
    }
    for pm in 0..pm_count {
        comp_s0.add(bcache.comp_b0[pm]);
        bcache.comp_b0[pm] = comp_s0.total();
        let off1 = pm * p;
        for j in 0..p {
            cs.comp_s1[j].add(bcache.comp_b1[off1 + j]);
            bcache.comp_b1[off1 + j] = cs.comp_s1[j].total();
        }
    }

    let mut act_s0 = NeumaierSum::new();
    act_s0.add(cs.init_act_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_act_s1[j]);
        cs.act_s1[j] = acc;
    }

    let mut ll = NeumaierSum::new();
    let mut h_act_tot = NeumaierSum::new();
    let mut h_comp_tot = NeumaierSum::new();
    let mut neg_cnt = 0usize;
    cs.neg_s2.fill(0.0);

    for pm in (0..pm_count).rev() {
        act_s0.add(bcache.act_b0[pm]);
        let off1 = pm * p;
        for j in 0..p {
            cs.act_s1[j].add(bcache.act_b1[off1 + j]);
        }

        let g_m = bcache.g_pm[pm];
        let s0_tilde = act_s0.total() + g_m * bcache.comp_b0[pm];
        for j in 0..p {
            cs.s1_t[j] = cs.act_s1[j].total() + g_m * bcache.comp_b1[off1 + j];
        }

        let d_count = bcache.ev_d_count[pm];
        let is_efron_tie = ties == TieHandling::Efron && d_count > 1;
        let (d0, d1_opt) = if is_efron_tie {
            let tidx = bcache.ev_tie_idx[pm];
            if tidx != usize::MAX {
                (
                    bcache.ev_d0[tidx],
                    Some(&bcache.ev_d1[tidx * p..(tidx + 1) * p]),
                )
            } else {
                (0.0, None)
            }
        } else {
            (0.0, None)
        };

        let (c0, c1, a0, a1, a2) = eval_fg_abel_scalars(
            ties,
            d_count,
            bcache.ev_w[pm],
            bcache.ev_eta[pm],
            s0_tilde,
            d0,
            &mut ll,
        )?;
        bcache.ev_w[pm] = c0;
        bcache.ev_eta[pm] = c1;
        h_act_tot.add(c0);
        h_comp_tot.add(g_m * c0);

        if let Some(d1_slice) = d1_opt {
            let alpha = a1 / a0;
            for j in 0..p {
                cs.delta_x[j] = cs.s1_t[j] - alpha * d1_slice[j];
            }
            fg_push_neg_vec(
                &cs.delta_x,
                a0,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
            let w2 = (a2 - a1 * alpha).max(0.0);
            fg_push_neg_vec(
                d1_slice,
                w2,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
        } else {
            fg_push_neg_vec(
                &cs.s1_t,
                a0,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
        }
    }
    if neg_cnt > 0 {
        accum_batch_s2_upper(
            &cs.neg_vecs[..neg_cnt * p],
            &cs.neg_ws[..neg_cnt],
            p,
            &mut cs.neg_s2,
        );
    }

    let ll_val = ll.total();
    if !ll_val.is_finite() {
        return None;
    }
    cs.ll_out = ll_val;
    for k in 0..tri_len {
        if !cs.neg_s2[k].is_finite() {
            return None;
        }
        cs.neg_omega_out[k] = cs.neg_s2[k];
    }
    Some((h_act_tot.total(), h_comp_tot.total()))
}

/// Phase 3 (contiguous 4-row-tiled Gram pass): builds exact scalar effective weights `w_tilde`
/// and computes `pos_s1`, `pos_omega_out` with zero block breaks and zero memcpys.
#[allow(clippy::too_many_arguments)]
fn fg_phase3_abel_pos(
    blocks: &[TimeBlock],
    chunk: FgChunk,
    status_sorted: &[u8],
    x_sorted: &[f64],
    p: usize,
    target_cause: u8,
    init_h_act: f64,
    init_h_comp: f64,
    cs: &mut FgChunkState,
) -> bool {
    let tri_len = p * (p + 1) / 2;
    let obs_base = chunk.obs_start;
    let pm_base = chunk.pm_start;
    let x_chunk = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
    let st_chunk = &status_sorted[chunk.obs_start..chunk.obs_end];
    let Some(ref mut bcache) = cs.buckets else {
        return false;
    };
    let pm_count = bcache.pm_count;

    let mut pref_acc = NeumaierSum::new();
    pref_acc.add(init_h_act);
    bcache.pref_h_act[0] = pref_acc.total();
    for pm in 0..pm_count {
        pref_acc.add(bcache.ev_w[pm]);
        bcache.pref_h_act[pm + 1] = pref_acc.total();
    }

    let mut suff_acc = NeumaierSum::new();
    suff_acc.add(init_h_comp);
    bcache.suff_h_comp[pm_count] = suff_acc.total();
    for pm in (0..pm_count).rev() {
        suff_acc.add(bcache.g_pm[pm] * bcache.ev_w[pm]);
        bcache.suff_h_comp[pm] = suff_acc.total();
    }

    let mut cur_local_pm = 0usize;
    for blk in &blocks[chunk.b_start..chunk.b_end] {
        let b_start = blk.start - obs_base;
        let b_end = blk.end - obs_base;
        let inv_g = blk.inv_g_left;

        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            let h_act_le = bcache.pref_h_act[pm + 1];
            let h_prim = bcache.pref_h_act[pm] + (bcache.ev_w[pm] - bcache.ev_eta[pm]);
            let h_comp = h_act_le + inv_g * bcache.suff_h_comp[pm + 1];
            for pos in b_start..b_end {
                let st = st_chunk[pos];
                let h = if st == target_cause {
                    h_prim
                } else if st == 0 {
                    h_act_le
                } else {
                    h_comp
                };
                cs.w_tilde[pos] = cs.r_vals[pos] * h;
            }
            cur_local_pm = pm + 1;
        } else {
            let h_act_le = bcache.pref_h_act[cur_local_pm];
            let h_comp = h_act_le + inv_g * bcache.suff_h_comp[cur_local_pm];
            for pos in b_start..b_end {
                let st = st_chunk[pos];
                let h = if st == 0 { h_act_le } else { h_comp };
                cs.w_tilde[pos] = cs.r_vals[pos] * h;
            }
        }
    }

    let count = chunk.obs_end - chunk.obs_start;
    cs.score_acc.fill(NeumaierSum::new());
    cs.omega_acc.fill(NeumaierSum::new());
    let mut cur = 0usize;
    while cur < count {
        let end = (cur + 256).min(count);
        cs.pos_s1.fill(0.0);
        cs.pos_s2.fill(0.0);
        accum_batch_s1_s2_upper_tiled(
            &x_chunk[cur * p..end * p],
            &cs.w_tilde[cur..end],
            p,
            &mut cs.pos_s1,
            &mut cs.pos_s2,
        );
        for j in 0..p {
            cs.score_acc[j].add(cs.pos_s1[j]);
        }
        for k in 0..tri_len {
            cs.omega_acc[k].add(cs.pos_s2[k]);
        }
        cur = end;
    }

    for j in 0..p {
        let v = cs.score_acc[j].total();
        if !v.is_finite() {
            return false;
        }
        cs.score_out[j] = v;
    }
    for k in 0..tri_len {
        let v = cs.omega_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        cs.pos_omega_out[k] = v;
        cs.omega_out[k] = v - cs.neg_omega_out[k];
    }
    true
}

/// Memory-bounded fallback evaluation when `m_primary * (1 + p + tri_len) * 16 > MAX_FG_BUCKET_BYTES`.
#[allow(clippy::too_many_arguments)]
fn eval_fg_chunk_fallback(
    blocks: &[TimeBlock],
    chunk: FgChunk,
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    max_eta: f64,
    p: usize,
    target_cause: u8,
    ties: TieHandling,
    cs: &mut FgChunkState,
) -> bool {
    let tri_len = p * (p + 1) / 2;
    let obs_base = chunk.obs_start;
    let pm_base = chunk.pm_start;
    let x_chunk = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
    let st_chunk = &status_sorted[chunk.obs_start..chunk.obs_end];
    let w_chunk = weights_sorted.map(|w| &w[chunk.obs_start..chunk.obs_end]);
    let mut comp_r = Vec::with_capacity(64);
    let mut comp_x = Vec::with_capacity(64 * p);

    let mut comp_s0 = NeumaierSum::new();
    comp_s0.add(cs.init_comp_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_comp_s1[j]);
        cs.comp_s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_comp_s2[k]);
        cs.comp_s2[k] = acc;
    }

    for blk in &blocks[chunk.b_start..chunk.b_end] {
        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            cs.comp_s0_fb[pm] = comp_s0.total();
            let s1_off = pm * p;
            for j in 0..p {
                cs.comp_s1_fb[s1_off + j] = cs.comp_s1[j].total();
            }
            let s2_off = pm * tri_len;
            for k in 0..tri_len {
                cs.comp_s2_fb[s2_off + k] = cs.comp_s2[k].total();
            }
        }
        if blk.inv_g_left > 0.0 {
            let inv_g = blk.inv_g_left;
            let b_start = blk.start - obs_base;
            let b_end = blk.end - obs_base;
            comp_r.clear();
            comp_x.clear();
            for pos in b_start..b_end {
                let st = st_chunk[pos];
                if st != 0 && st != target_cause {
                    comp_r.push(cs.r_vals[pos] * inv_g);
                    comp_x.extend_from_slice(&x_chunk[pos * p..(pos + 1) * p]);
                    if comp_r.len() == 64 {
                        let mut c0 = 0.0;
                        cs.c1.fill(0.0);
                        cs.c2.fill(0.0);
                        accum_batch_s0_s1_s2_upper(
                            &comp_x, &comp_r, p, &mut c0, &mut cs.c1, &mut cs.c2,
                        );
                        comp_s0.add(c0);
                        for j in 0..p {
                            cs.comp_s1[j].add(cs.c1[j]);
                        }
                        for k in 0..tri_len {
                            cs.comp_s2[k].add(cs.c2[k]);
                        }
                        comp_r.clear();
                        comp_x.clear();
                    }
                }
            }
            if !comp_r.is_empty() {
                let mut c0 = 0.0;
                cs.c1.fill(0.0);
                cs.c2.fill(0.0);
                accum_batch_s0_s1_s2_upper(&comp_x, &comp_r, p, &mut c0, &mut cs.c1, &mut cs.c2);
                comp_s0.add(c0);
                for j in 0..p {
                    cs.comp_s1[j].add(cs.c1[j]);
                }
                for k in 0..tri_len {
                    cs.comp_s2[k].add(cs.c2[k]);
                }
            }
        }
    }

    let mut act_s0 = NeumaierSum::new();
    act_s0.add(cs.init_act_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_act_s1[j]);
        cs.act_s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_act_s2[k]);
        cs.act_s2[k] = acc;
    }

    let mut ll = NeumaierSum::new();
    cs.score_acc.fill(NeumaierSum::new());
    cs.omega_acc.fill(NeumaierSum::new());

    for blk in blocks[chunk.b_start..chunk.b_end].iter().rev() {
        let b_start = blk.start - obs_base;
        let b_end = blk.end - obs_base;
        let mut cur = b_start;
        while cur < b_end {
            let batch_end = (cur + 64).min(b_end);
            let mut a0 = 0.0;
            cs.a1.fill(0.0);
            cs.a2.fill(0.0);
            accum_batch_s0_s1_s2_upper(
                &x_chunk[cur * p..batch_end * p],
                &cs.r_vals[cur..batch_end],
                p,
                &mut a0,
                &mut cs.a1,
                &mut cs.a2,
            );
            act_s0.add(a0);
            for j in 0..p {
                cs.act_s1[j].add(cs.a1[j]);
            }
            for k in 0..tri_len {
                cs.act_s2[k].add(cs.a2[k]);
            }
            cur = batch_end;
        }

        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            let mut d_count = 0usize;
            let mut w_ev = 0.0;
            let mut sum_w_eta = 0.0;
            let mut d0 = 0.0;
            cs.sum_w_x.fill(0.0);
            cs.d1.fill(0.0);
            cs.d2.fill(0.0);
            comp_r.clear();
            comp_x.clear();
            for pos in b_start..b_end {
                if st_chunk[pos] == target_cause {
                    let w = w_chunk.map_or(1.0, |ws| ws[pos]);
                    d_count += 1;
                    w_ev += w;
                    sum_w_eta += w * (cs.etas[pos] - max_eta);
                    axpy_unrolled4(&mut cs.sum_w_x, w, &x_chunk[pos * p..(pos + 1) * p]);
                    if ties == TieHandling::Efron {
                        comp_r.push(cs.r_vals[pos]);
                        comp_x.extend_from_slice(&x_chunk[pos * p..(pos + 1) * p]);
                        if comp_r.len() == 64 {
                            accum_batch_s0_s1_s2_upper(
                                &comp_x, &comp_r, p, &mut d0, &mut cs.d1, &mut cs.d2,
                            );
                            comp_r.clear();
                            comp_x.clear();
                        }
                    }
                }
            }
            if ties == TieHandling::Efron && !comp_r.is_empty() {
                accum_batch_s0_s1_s2_upper(&comp_x, &comp_r, p, &mut d0, &mut cs.d1, &mut cs.d2);
            }
            let g_m = blk.g_left;
            let s0_tilde = act_s0.total() + g_m * cs.comp_s0_fb[pm];
            let s1_off = pm * p;
            let s2_off = pm * tri_len;
            for j in 0..p {
                cs.s1_t[j] = cs.act_s1[j].total() + g_m * cs.comp_s1_fb[s1_off + j];
            }
            for k in 0..tri_len {
                cs.s2_t[k] = cs.act_s2[k].total() + g_m * cs.comp_s2_fb[s2_off + k];
            }

            if !add_fg_primary_contribution(
                ties,
                d_count,
                w_ev,
                sum_w_eta,
                &cs.sum_w_x,
                s0_tilde,
                &cs.s1_t,
                &cs.s2_t,
                d0,
                &cs.d1,
                &cs.d2,
                p,
                &mut cs.xbar,
                &mut cs.delta_x,
                &mut ll,
                &mut cs.score_acc,
                &mut cs.omega_acc,
            ) {
                return false;
            }
        }
    }

    let ll_val = ll.total();
    if !ll_val.is_finite() {
        return false;
    }
    cs.ll_out = ll_val;
    for j in 0..p {
        let v = cs.score_acc[j].total();
        if !v.is_finite() {
            return false;
        }
        cs.score_out[j] = v;
    }
    for k in 0..tri_len {
        let v = cs.omega_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        cs.omega_out[k] = v;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_fg_ll_only(
    blocks: &[TimeBlock],
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    p: usize,
    beta: &[f64],
    target_cause: u8,
    ties: TieHandling,
    m_primary: usize,
    etas_all: &mut [f64],
    r_all: &mut [f64],
) -> Option<f64> {
    let n = status_sorted.len();
    let mut max_eta = f64::NEG_INFINITY;
    for (i, eta_slot) in etas_all.iter_mut().enumerate().take(n) {
        let row = &x_sorted[i * p..(i + 1) * p];
        let eta = dot_unrolled4(row, beta);
        if !eta.is_finite() {
            return None;
        }
        if eta > max_eta {
            max_eta = eta;
        }
        *eta_slot = eta;
    }

    let mut comp_s0_arr = vec![0.0; m_primary];
    let mut comp_s0 = NeumaierSum::new();
    for blk in blocks {
        if let Some(pm) = blk.primary_idx {
            comp_s0_arr[pm] = comp_s0.total();
        }
        let inv_g = blk.inv_g_left;
        for pos in blk.start..blk.end {
            let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
            let r = w * (etas_all[pos] - max_eta).exp();
            r_all[pos] = r;
            if inv_g > 0.0 {
                let st = status_sorted[pos];
                if st != 0 && st != target_cause {
                    comp_s0.add(r * inv_g);
                }
            }
        }
    }

    let mut act_s0 = NeumaierSum::new();
    let mut ll = NeumaierSum::new();
    for blk in blocks.iter().rev() {
        let mut d_count = 0usize;
        let mut w_ev = 0.0;
        let mut sum_w_eta = 0.0;
        let mut d0 = 0.0;
        for pos in blk.start..blk.end {
            let r = r_all[pos];
            act_s0.add(r);
            if status_sorted[pos] == target_cause {
                let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
                d_count += 1;
                w_ev += w;
                sum_w_eta += w * (etas_all[pos] - max_eta);
                d0 += r;
            }
        }
        if let Some(pm) = blk.primary_idx {
            let s0_tilde = act_s0.total() + blk.g_left * comp_s0_arr[pm];
            if !s0_tilde.is_finite() || s0_tilde <= 0.0 {
                return None;
            }
            if ties == TieHandling::Breslow || d_count == 1 {
                ll.add(sum_w_eta - w_ev * s0_tilde.ln());
            } else {
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                ll.add(sum_w_eta);
                for l in 0..d_count {
                    let phi = (l as f64) * inv_d;
                    let a0 = s0_tilde - phi * d0;
                    if !a0.is_finite() || a0 <= 0.0 {
                        return None;
                    }
                    ll.add(-w_bar * a0.ln());
                }
            }
        }
    }

    let ll_val = ll.total();
    ll_val.is_finite().then_some(ll_val)
}

#[derive(Clone, Copy)]
enum FgCmd {
    Phase1,
    Phase2,
    Phase2b,
    Phase3,
    ExactPhase2,
    ExactPhase3,
    Stop,
}

struct FgShared {
    cmd: FgCmd,
    beta: Vec<f64>,
    max_eta: f64,
    chunk_max_eta: Vec<f64>,
    chunk_ok: Vec<bool>,
    chunk_comp_s0: Vec<f64>,
    chunk_comp_s1: Vec<f64>,
    chunk_comp_s2: Vec<f64>,
    spill_comp0: Vec<f64>,
    spill_comp1: Vec<f64>,
    spill_comp2: Vec<f64>,
    chunk_act_s0: Vec<f64>,
    chunk_act_s1: Vec<f64>,
    chunk_act_s2: Vec<f64>,
    init_comp_s0: Vec<f64>,
    init_comp_s1: Vec<f64>,
    init_comp_s2: Vec<f64>,
    init_act_s0: Vec<f64>,
    init_act_s1: Vec<f64>,
    init_act_s2: Vec<f64>,
    chunk_h_act: Vec<f64>,
    chunk_h_comp: Vec<f64>,
    init_h_act: Vec<f64>,
    init_h_comp: Vec<f64>,
    chunk_ll: Vec<f64>,
    chunk_score: Vec<f64>,
    chunk_omega: Vec<f64>,
    chunk_pos_omega: Vec<f64>,
    chunk_neg_omega: Vec<f64>,
}

impl FgShared {
    fn new(n_chunks: usize, p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            cmd: FgCmd::Stop,
            beta: vec![0.0; p],
            max_eta: f64::NEG_INFINITY,
            chunk_max_eta: vec![f64::NEG_INFINITY; n_chunks],
            chunk_ok: vec![true; n_chunks],
            chunk_comp_s0: vec![0.0; n_chunks],
            chunk_comp_s1: vec![0.0; n_chunks * p],
            chunk_comp_s2: vec![0.0; n_chunks * tri_len],
            spill_comp0: vec![0.0; n_chunks],
            spill_comp1: vec![0.0; n_chunks * p],
            spill_comp2: vec![0.0; n_chunks * tri_len],
            chunk_act_s0: vec![0.0; n_chunks],
            chunk_act_s1: vec![0.0; n_chunks * p],
            chunk_act_s2: vec![0.0; n_chunks * tri_len],
            init_comp_s0: vec![0.0; n_chunks],
            init_comp_s1: vec![0.0; n_chunks * p],
            init_comp_s2: vec![0.0; n_chunks * tri_len],
            init_act_s0: vec![0.0; n_chunks],
            init_act_s1: vec![0.0; n_chunks * p],
            init_act_s2: vec![0.0; n_chunks * tri_len],
            chunk_h_act: vec![0.0; n_chunks],
            chunk_h_comp: vec![0.0; n_chunks],
            init_h_act: vec![0.0; n_chunks],
            init_h_comp: vec![0.0; n_chunks],
            chunk_ll: vec![0.0; n_chunks],
            chunk_score: vec![0.0; n_chunks * p],
            chunk_omega: vec![0.0; n_chunks * tri_len],
            chunk_pos_omega: vec![0.0; n_chunks * tri_len],
            chunk_neg_omega: vec![0.0; n_chunks * tri_len],
        }
    }
}

/// Exact fallback `Phase 2` computing full chunk totals `(comp_s0..2, act_s0..2)` on demand.
#[allow(clippy::too_many_arguments)]
fn fg_exact_phase2_totals(
    blocks: &[TimeBlock],
    chunk: FgChunk,
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    max_eta: f64,
    p: usize,
    target_cause: u8,
    cs: &mut FgChunkState,
) {
    let tri_len = p * (p + 1) / 2;
    let obs_base = chunk.obs_start;
    let x_chunk = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
    let st_chunk = &status_sorted[chunk.obs_start..chunk.obs_end];
    let w_chunk = weights_sorted.map(|w| &w[chunk.obs_start..chunk.obs_end]);
    match w_chunk {
        Some(ws) => {
            for ((r_slot, &eta), &w) in cs.r_vals.iter_mut().zip(cs.etas.iter()).zip(ws.iter()) {
                *r_slot = w * (eta - max_eta).exp();
            }
        }
        None => {
            for (r_slot, &eta) in cs.r_vals.iter_mut().zip(cs.etas.iter()) {
                *r_slot = (eta - max_eta).exp();
            }
        }
    }

    let mut comp_s0 = NeumaierSum::new();
    cs.comp_s1.fill(NeumaierSum::new());
    cs.comp_s2.fill(NeumaierSum::new());
    let mut act_s0 = NeumaierSum::new();
    cs.act_s1.fill(NeumaierSum::new());
    cs.act_s2.fill(NeumaierSum::new());
    let mut comp_r = Vec::with_capacity(64);
    let mut comp_x = Vec::with_capacity(64 * p);

    for blk in &blocks[chunk.b_start..chunk.b_end] {
        let b_start = blk.start - obs_base;
        let b_end = blk.end - obs_base;
        let inv_g = blk.inv_g_left;
        let mut cur = b_start;
        while cur < b_end {
            let batch_end = (cur + 64).min(b_end);
            let mut a0 = 0.0;
            cs.a1.fill(0.0);
            cs.a2.fill(0.0);
            accum_batch_s0_s1_s2_upper(
                &x_chunk[cur * p..batch_end * p],
                &cs.r_vals[cur..batch_end],
                p,
                &mut a0,
                &mut cs.a1,
                &mut cs.a2,
            );
            act_s0.add(a0);
            for j in 0..p {
                cs.act_s1[j].add(cs.a1[j]);
            }
            for k in 0..tri_len {
                cs.act_s2[k].add(cs.a2[k]);
            }
            if inv_g > 0.0 {
                comp_r.clear();
                comp_x.clear();
                for pos in cur..batch_end {
                    let st = st_chunk[pos];
                    if st != 0 && st != target_cause {
                        comp_r.push(cs.r_vals[pos] * inv_g);
                        comp_x.extend_from_slice(&x_chunk[pos * p..(pos + 1) * p]);
                    }
                }
                if !comp_r.is_empty() {
                    let mut c0 = 0.0;
                    cs.c1.fill(0.0);
                    cs.c2.fill(0.0);
                    accum_batch_s0_s1_s2_upper(
                        &comp_x, &comp_r, p, &mut c0, &mut cs.c1, &mut cs.c2,
                    );
                    comp_s0.add(c0);
                    for j in 0..p {
                        cs.comp_s1[j].add(cs.c1[j]);
                    }
                    for k in 0..tri_len {
                        cs.comp_s2[k].add(cs.c2[k]);
                    }
                }
            }
            cur = batch_end;
        }
    }
    cs.chunk_comp_s0 = comp_s0.total();
    cs.chunk_act_s0 = act_s0.total();
    for j in 0..p {
        cs.chunk_comp_s1[j] = cs.comp_s1[j].total();
        cs.chunk_act_s1[j] = cs.act_s1[j].total();
    }
    for k in 0..tri_len {
        cs.chunk_comp_s2[k] = cs.comp_s2[k].total();
        cs.chunk_act_s2[k] = cs.act_s2[k].total();
    }
    cs.spill_comp0 = 0.0;
    cs.spill_comp1.fill(0.0);
    cs.spill_comp2.fill(0.0);
}

#[allow(clippy::too_many_arguments)]
fn run_fg_worker_cmd(
    cid: usize,
    cmd: FgCmd,
    blocks: &[TimeBlock],
    chunk: FgChunk,
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    p: usize,
    target_cause: u8,
    ties: TieHandling,
    shared: &Mutex<FgShared>,
    cs: &mut FgChunkState,
) {
    let tri_len = p * (p + 1) / 2;
    match cmd {
        FgCmd::Phase1 => {
            let beta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.beta.clone()
            };
            let x_slice = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
            let mut m_eta = f64::NEG_INFINITY;
            let mut ok = true;
            for (i, slot) in cs.etas.iter_mut().enumerate() {
                let eta = dot_unrolled4(&x_slice[i * p..(i + 1) * p], &beta);
                if !eta.is_finite() {
                    ok = false;
                    break;
                }
                if eta > m_eta {
                    m_eta = eta;
                }
                *slot = eta;
            }
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_max_eta[cid] = m_eta;
            g.chunk_ok[cid] = ok;
        }
        FgCmd::Phase2 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.max_eta
            };
            cs.max_eta = max_eta;
            fg_phase2_buckets(
                blocks,
                chunk,
                status_sorted,
                weights_sorted,
                x_sorted,
                max_eta,
                p,
                target_cause,
                ties,
                cs,
            );
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_comp_s0[cid] = cs.chunk_comp_s0;
            g.chunk_comp_s1[cid * p..(cid + 1) * p].copy_from_slice(&cs.chunk_comp_s1);
            g.spill_comp0[cid] = cs.spill_comp0;
            g.spill_comp1[cid * p..(cid + 1) * p].copy_from_slice(&cs.spill_comp1);
            g.chunk_act_s0[cid] = cs.chunk_act_s0;
            g.chunk_act_s1[cid * p..(cid + 1) * p].copy_from_slice(&cs.chunk_act_s1);
            if cs.buckets.is_none() {
                g.chunk_comp_s2[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.chunk_comp_s2);
                g.spill_comp2[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.spill_comp2);
                g.chunk_act_s2[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.chunk_act_s2);
            }
        }
        FgCmd::Phase2b => {
            {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                cs.init_comp_s0 = g.init_comp_s0[cid];
                cs.init_comp_s1
                    .copy_from_slice(&g.init_comp_s1[cid * p..(cid + 1) * p]);
                cs.init_act_s0 = g.init_act_s0[cid];
                cs.init_act_s1
                    .copy_from_slice(&g.init_act_s1[cid * p..(cid + 1) * p]);
            }
            let h_opt = fg_phase2b_abel_scalars(p, ties, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((h_act, h_comp)) = h_opt {
                g.chunk_ok[cid] = true;
                g.chunk_h_act[cid] = h_act;
                g.chunk_h_comp[cid] = h_comp;
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_neg_omega[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.neg_omega_out);
            } else {
                g.chunk_ok[cid] = false;
            }
        }
        FgCmd::Phase3 => {
            let (init_h_act, init_h_comp) = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                (g.init_h_act[cid], g.init_h_comp[cid])
            };
            let ok = fg_phase3_abel_pos(
                blocks,
                chunk,
                status_sorted,
                x_sorted,
                p,
                target_cause,
                init_h_act,
                init_h_comp,
                cs,
            );
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            if ok {
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_pos_omega[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.pos_omega_out);
            }
        }
        FgCmd::ExactPhase2 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.max_eta
            };
            cs.max_eta = max_eta;
            fg_exact_phase2_totals(
                blocks,
                chunk,
                status_sorted,
                weights_sorted,
                x_sorted,
                max_eta,
                p,
                target_cause,
                cs,
            );
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_comp_s0[cid] = cs.chunk_comp_s0;
            g.chunk_comp_s1[cid * p..(cid + 1) * p].copy_from_slice(&cs.chunk_comp_s1);
            g.chunk_comp_s2[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.chunk_comp_s2);
            g.spill_comp0[cid] = cs.spill_comp0;
            g.spill_comp1[cid * p..(cid + 1) * p].copy_from_slice(&cs.spill_comp1);
            g.spill_comp2[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.spill_comp2);
            g.chunk_act_s0[cid] = cs.chunk_act_s0;
            g.chunk_act_s1[cid * p..(cid + 1) * p].copy_from_slice(&cs.chunk_act_s1);
            g.chunk_act_s2[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.chunk_act_s2);
        }
        FgCmd::ExactPhase3 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                cs.init_comp_s0 = g.init_comp_s0[cid];
                cs.init_comp_s1
                    .copy_from_slice(&g.init_comp_s1[cid * p..(cid + 1) * p]);
                cs.init_comp_s2
                    .copy_from_slice(&g.init_comp_s2[cid * tri_len..(cid + 1) * tri_len]);
                cs.init_act_s0 = g.init_act_s0[cid];
                cs.init_act_s1
                    .copy_from_slice(&g.init_act_s1[cid * p..(cid + 1) * p]);
                cs.init_act_s2
                    .copy_from_slice(&g.init_act_s2[cid * tri_len..(cid + 1) * tri_len]);
                g.max_eta
            };
            let pm_cnt = chunk.pm_end - chunk.pm_start;
            if cs.comp_s0_fb.len() < pm_cnt {
                cs.comp_s0_fb.resize(pm_cnt, 0.0);
                cs.comp_s1_fb.resize(pm_cnt * p, 0.0);
                cs.comp_s2_fb.resize(pm_cnt * tri_len, 0.0);
            }
            let ok = eval_fg_chunk_fallback(
                blocks,
                chunk,
                status_sorted,
                weights_sorted,
                x_sorted,
                max_eta,
                p,
                target_cause,
                ties,
                cs,
            );
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            if ok {
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_omega[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.omega_out);
            }
        }
        FgCmd::Stop => {}
    }
}

/// Computes Fine & Gray (1999) asymptotic variance $\Omega^{-1} \Sigma \Omega^{-1}$ and
/// baseline cumulative subdistribution hazard in $O(N p)$ total time.
#[allow(clippy::too_many_arguments)]
fn compute_variance_and_baseline(
    blocks: &[TimeBlock],
    chunks: &[FgChunk],
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_orig_sorted: &[f64],
    p: usize,
    m_primary: usize,
    max_eta_orig: f64,
    r_weighted_sorted: &[f64],
    omega_inv: &Matrix,
    g_censor_times: &[f64],
    g_censor_pi: &[f64],
    g_censor_dc: &[f64],
    target_cause: u8,
    ties: TieHandling,
) -> Result<(Matrix, Vec<f64>, Vec<f64>)> {
    let tri_len = p * (p + 1) / 2;
    let inv_shift = (-max_eta_orig).exp();

    let r_unit_owned: Option<Vec<f64>> = weights_sorted.map(|ws| {
        r_weighted_sorted
            .iter()
            .zip(ws.iter())
            .map(|(&rw, &w)| rw / w)
            .collect()
    });
    let r_unit_vec: &[f64] = r_unit_owned.as_deref().unwrap_or(r_weighted_sorted);

    // Forward pass: snapshot prior competing-event S^(0) and S^(1).
    let mut comp_s0_snap = vec![0.0; m_primary];
    let mut comp_s1_snap = vec![0.0; m_primary * p];
    let mut comp_s0 = NeumaierSum::new();
    let mut comp_s1 = vec![NeumaierSum::new(); p];
    let mut c1 = vec![0.0; p];
    let mut comp_r_buf = Vec::with_capacity(64);
    let mut comp_x_buf = Vec::with_capacity(64 * p);

    for blk in blocks {
        if let Some(pm) = blk.primary_idx {
            comp_s0_snap[pm] = comp_s0.total();
            for j in 0..p {
                comp_s1_snap[pm * p + j] = comp_s1[j].total();
            }
        }
        if blk.inv_g_left > 0.0 {
            let inv_g = blk.inv_g_left;
            comp_r_buf.clear();
            comp_x_buf.clear();
            for pos in blk.start..blk.end {
                let st = status_sorted[pos];
                if st != 0 && st != target_cause {
                    comp_r_buf.push(r_weighted_sorted[pos] * inv_g);
                    comp_x_buf.extend_from_slice(&x_orig_sorted[pos * p..(pos + 1) * p]);
                    if comp_r_buf.len() == 64 {
                        let mut c0 = 0.0;
                        c1.fill(0.0);
                        accum_batch_s0_s1(&comp_x_buf, &comp_r_buf, p, &mut c0, &mut c1);
                        comp_s0.add(c0);
                        for j in 0..p {
                            comp_s1[j].add(c1[j]);
                        }
                        comp_r_buf.clear();
                        comp_x_buf.clear();
                    }
                }
            }
            if !comp_r_buf.is_empty() {
                let mut c0 = 0.0;
                c1.fill(0.0);
                accum_batch_s0_s1(&comp_x_buf, &comp_r_buf, p, &mut c0, &mut c1);
                comp_s0.add(c0);
                for j in 0..p {
                    comp_s1[j].add(c1[j]);
                }
            }
        }
    }

    // Backward pass: compute primary-block hazard increments and risk-set means.
    let mut primary_times = vec![0.0; m_primary];
    let mut a_full = vec![0.0; m_primary];
    let mut b_full = vec![0.0; m_primary * p];
    let mut a_ev = vec![0.0; m_primary];
    let mut b_ev = vec![0.0; m_primary * p];
    let mut xbar_ev = vec![0.0; m_primary * p];
    let mut a_g = vec![0.0; m_primary];
    let mut b_g = vec![0.0; m_primary * p];

    let mut act_s0 = NeumaierSum::new();
    let mut act_s1 = vec![NeumaierSum::new(); p];
    let mut s1_t_buf = vec![0.0; p];
    let mut a1 = vec![0.0; p];
    let mut d1 = vec![0.0; p];

    for blk in blocks.iter().rev() {
        let mut cur = blk.start;
        while cur < blk.end {
            let batch_end = (cur + 64).min(blk.end);
            let mut a0 = 0.0;
            a1.fill(0.0);
            accum_batch_s0_s1(
                &x_orig_sorted[cur * p..batch_end * p],
                &r_weighted_sorted[cur..batch_end],
                p,
                &mut a0,
                &mut a1,
            );
            act_s0.add(a0);
            for j in 0..p {
                act_s1[j].add(a1[j]);
            }
            cur = batch_end;
        }

        if let Some(pm) = blk.primary_idx {
            let mut d_count = 0usize;
            let mut w_ev = 0.0;
            let mut d0 = 0.0;
            if ties == TieHandling::Efron {
                d1.fill(0.0);
            }
            for pos in blk.start..blk.end {
                if status_sorted[pos] == target_cause {
                    let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
                    d_count += 1;
                    w_ev += w;
                    if ties == TieHandling::Efron {
                        let r = r_weighted_sorted[pos];
                        d0 += r;
                        axpy_unrolled4(&mut d1, r, &x_orig_sorted[pos * p..(pos + 1) * p]);
                    }
                }
            }

            let g_m = blk.g_left;
            let s0_t = act_s0.total() + g_m * comp_s0_snap[pm];
            if !s0_t.is_finite() || s0_t <= 0.0 {
                return Err(CoxphError::SingularMatrix {
                    context: "fit_fine_gray (variance risk set underflow)".to_string(),
                    min_pivot: s0_t,
                });
            }
            primary_times[pm] = blk.time;
            let off = pm * p;

            if ties == TieHandling::Breslow || d_count == 1 {
                let inv_s0 = 1.0 / s0_t;
                let am = w_ev * inv_s0;
                a_full[pm] = am;
                a_ev[pm] = am;
                a_g[pm] = am * g_m;
                for j in 0..p {
                    let xb = (act_s1[j].total() + g_m * comp_s1_snap[off + j]) * inv_s0;
                    xbar_ev[off + j] = xb;
                    let bm = am * xb;
                    b_full[off + j] = bm;
                    b_ev[off + j] = bm;
                    b_g[off + j] = bm * g_m;
                }
            } else {
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                for j in 0..p {
                    s1_t_buf[j] = act_s1[j].total() + g_m * comp_s1_snap[off + j];
                }
                let mut af = 0.0;
                let mut ae = 0.0;
                for l in 0..d_count {
                    let phi = (l as f64) * inv_d;
                    let a0 = s0_t - phi * d0;
                    if !a0.is_finite() || a0 <= 0.0 {
                        return Err(CoxphError::SingularMatrix {
                            context: "fit_fine_gray (Efron variance risk set underflow)"
                                .to_string(),
                            min_pivot: a0,
                        });
                    }
                    let inv_a0 = 1.0 / a0;
                    let h_l = w_bar * inv_a0;
                    let ev_wt = 1.0 - phi;
                    af += h_l;
                    ae += ev_wt * h_l;
                    for j in 0..p {
                        let xb_l = (s1_t_buf[j] - phi * d1[j]) * inv_a0;
                        xbar_ev[off + j] += xb_l * inv_d;
                        b_full[off + j] += h_l * xb_l;
                        b_ev[off + j] += ev_wt * h_l * xb_l;
                    }
                }
                a_full[pm] = af;
                a_ev[pm] = ae;
                a_g[pm] = af * g_m;
                for j in 0..p {
                    b_g[off + j] = b_full[off + j] * g_m;
                }
            }
        }
    }

    // Baseline cumulative subdistribution hazard at x = 0.
    let use_mul = inv_shift.is_finite() && inv_shift > 0.0;
    let mut baseline_cum_subhazard = Vec::with_capacity(m_primary);
    let mut h0_acc = NeumaierSum::new();
    for &am in &a_full {
        let jump = if use_mul {
            am * inv_shift
        } else if am > 0.0 {
            (am.ln() - max_eta_orig).exp()
        } else {
            0.0
        };
        h0_acc.add(jump);
        baseline_cum_subhazard.push(h0_acc.total());
    }

    // Prefix sums over primary event times.
    let mut pref_a = vec![0.0; m_primary + 1];
    let mut pref_b = vec![0.0; (m_primary + 1) * p];
    let mut acc_a = NeumaierSum::new();
    let mut acc_b = vec![NeumaierSum::new(); p];
    for m in 0..m_primary {
        acc_a.add(a_full[m]);
        pref_a[m + 1] = acc_a.total();
        for j in 0..p {
            acc_b[j].add(b_full[m * p + j]);
            pref_b[(m + 1) * p + j] = acc_b[j].total();
        }
    }

    // Suffix sums over primary event times.
    let mut suff_ag = vec![0.0; m_primary + 1];
    let mut suff_bg = vec![0.0; (m_primary + 1) * p];
    let mut sacc_a = NeumaierSum::new();
    let mut sacc_b = vec![NeumaierSum::new(); p];
    for m in (0..m_primary).rev() {
        sacc_a.add(a_g[m]);
        suff_ag[m] = sacc_a.total();
        for j in 0..p {
            sacc_b[j].add(b_g[m * p + j]);
            suff_bg[m * p + j] = sacc_b[j].total();
        }
    }

    // Evaluate q(c_r) / pi(c_r) at every distinct censoring time c_r in O((N + R_C) p).
    let r_c = g_censor_times.len();
    let mut q_over_pi = vec![0.0; r_c * p];
    let mut q_cum = vec![0.0; (r_c + 1) * p];

    if r_c > 0 {
        let mut c0_acc = NeumaierSum::new();
        let mut c1_acc = vec![NeumaierSum::new(); p];
        let mut blk_cursor = 0usize;
        let mut q_cum_acc = vec![NeumaierSum::new(); p];

        for r in 0..r_c {
            let c_time = g_censor_times[r];
            while blk_cursor < blocks.len() && blocks[blk_cursor].time <= c_time {
                let blk = &blocks[blk_cursor];
                if blk.inv_g_left > 0.0 {
                    let inv_g = blk.inv_g_left;
                    for pos in blk.start..blk.end {
                        let st = status_sorted[pos];
                        if st != 0 && st != target_cause {
                            let r_tilde = r_weighted_sorted[pos] * inv_g;
                            let row = &x_orig_sorted[pos * p..(pos + 1) * p];
                            c0_acc.add(r_tilde);
                            for j in 0..p {
                                c1_acc[j].add(r_tilde * row[j]);
                            }
                        }
                    }
                }
                blk_cursor += 1;
            }

            let gt_idx = primary_times.partition_point(|&tm| tm <= c_time);
            let ag = suff_ag[gt_idx];
            let bg = &suff_bg[gt_idx * p..(gt_idx + 1) * p];
            let c0 = c0_acc.total();
            let pi_r = g_censor_pi[r];
            let dc_r = g_censor_dc[r];

            if pi_r > 0.0 {
                let inv_pi = 1.0 / pi_r;
                let hazard_c = dc_r * inv_pi;
                for j in 0..p {
                    let q_j = c1_acc[j].total() * ag - c0 * bg[j];
                    let qp = q_j * inv_pi;
                    q_over_pi[r * p + j] = qp;
                    q_cum_acc[j].add(qp * hazard_c);
                    q_cum[(r + 1) * p + j] = q_cum_acc[j].total();
                }
            } else {
                for j in 0..p {
                    q_cum[(r + 1) * p + j] = q_cum_acc[j].total();
                }
            }
        }
    }

    // Parallel Sigma = sum (w_i * (eta_i + psi_i))(w_i * (eta_i + psi_i))^T using 4-row tiled batching.
    let accumulate_sigma_chunk = |blk_slice: &[TimeBlock], out: &mut [f64]| {
        let mut sigma_local = vec![NeumaierSum::new(); tri_len];
        let mut batch_sigma = vec![0.0; tri_len];
        let mut infl_buf = vec![0.0; 64 * p];
        let mut ones_buf = [1.0_f64; 64];
        let mut batch_cnt = 0usize;
        let mut dummy_s0 = 0.0;
        let mut dummy_s1 = vec![0.0; p];

        let mut le_cnt = blk_slice
            .first()
            .map_or(0, |b| primary_times.partition_point(|&tm| tm <= b.time));
        let mut c_le = blk_slice
            .first()
            .map_or(0, |b| g_censor_times.partition_point(|&cr| cr <= b.time));

        for blk in blk_slice {
            let t_i = blk.time;
            let inv_g_i = blk.inv_g_left;
            while le_cnt < primary_times.len() && primary_times[le_cnt] <= t_i {
                le_cnt += 1;
            }
            while c_le < g_censor_times.len() && g_censor_times[c_le] <= t_i {
                c_le += 1;
            }
            let c_idx = c_le.saturating_sub(1);
            let has_c_jump = c_le > 0 && g_censor_times[c_idx] == t_i;

            for pos in blk.start..blk.end {
                let w_i = weights_sorted.map_or(1.0, |ws| ws[pos]);
                let r_unit = r_unit_vec[pos];
                let row = &x_orig_sorted[pos * p..(pos + 1) * p];
                let st_i = status_sorted[pos];
                let infl = &mut infl_buf[batch_cnt * p..(batch_cnt + 1) * p];

                if st_i == target_cause {
                    if let Some(pm) = blk.primary_idx {
                        let a_tot = pref_a[pm] + a_ev[pm];
                        for j in 0..p {
                            let b_tot = pref_b[pm * p + j] + b_ev[pm * p + j];
                            let eta_j =
                                (row[j] - xbar_ev[pm * p + j]) - r_unit * (row[j] * a_tot - b_tot);
                            let psi_j = -q_cum[c_le * p + j];
                            infl[j] = w_i * (eta_j + psi_j);
                        }
                    } else {
                        infl.fill(0.0);
                    }
                } else if st_i == 0 {
                    let a_tot = pref_a[le_cnt];
                    for j in 0..p {
                        let b_tot = pref_b[le_cnt * p + j];
                        let eta_j = -r_unit * (row[j] * a_tot - b_tot);
                        let jump = if has_c_jump {
                            q_over_pi[c_idx * p + j]
                        } else {
                            0.0
                        };
                        let psi_j = jump - q_cum[c_le * p + j];
                        infl[j] = w_i * (eta_j + psi_j);
                    }
                } else {
                    let a_tot = pref_a[le_cnt];
                    let ag_after = suff_ag[le_cnt];
                    let r_over_g = r_unit * inv_g_i;
                    for j in 0..p {
                        let b_tot = pref_b[le_cnt * p + j];
                        let bg_after = suff_bg[le_cnt * p + j];
                        let eta_j = -r_unit * (row[j] * a_tot - b_tot)
                            - r_over_g * (row[j] * ag_after - bg_after);
                        let psi_j = -q_cum[c_le * p + j];
                        infl[j] = w_i * (eta_j + psi_j);
                    }
                }

                batch_cnt += 1;
                if batch_cnt == 64 {
                    batch_sigma.fill(0.0);
                    accum_batch_s0_s1_s2_upper(
                        &infl_buf[..64 * p],
                        &ones_buf,
                        p,
                        &mut dummy_s0,
                        &mut dummy_s1,
                        &mut batch_sigma,
                    );
                    for k in 0..tri_len {
                        sigma_local[k].add(batch_sigma[k]);
                    }
                    batch_cnt = 0;
                }
            }
        }
        if batch_cnt > 0 {
            batch_sigma.fill(0.0);
            accum_batch_s0_s1_s2_upper(
                &infl_buf[..batch_cnt * p],
                &ones_buf[..batch_cnt],
                p,
                &mut dummy_s0,
                &mut dummy_s1,
                &mut batch_sigma,
            );
            for k in 0..tri_len {
                sigma_local[k].add(batch_sigma[k]);
            }
        }
        let _ = &mut ones_buf;
        for (slot, acc) in out.iter_mut().zip(sigma_local) {
            *slot = acc.total();
        }
    };

    let sigma_vals: Vec<f64> = if chunks.len() > 1 {
        let mut flat_parts = vec![0.0; chunks.len() * tri_len];
        std::thread::scope(|scope| {
            for (chunk, out_slice) in chunks.iter().zip(flat_parts.chunks_mut(tri_len)) {
                let blk_slice = &blocks[chunk.b_start..chunk.b_end];
                let f = &accumulate_sigma_chunk;
                scope.spawn(move || f(blk_slice, out_slice));
            }
        });
        let mut merged = vec![NeumaierSum::new(); tri_len];
        for part in flat_parts.chunks_exact(tri_len) {
            for k in 0..tri_len {
                merged[k].add(part[k]);
            }
        }
        merged.into_iter().map(NeumaierSum::total).collect()
    } else {
        let mut out = vec![0.0; tri_len];
        accumulate_sigma_chunk(blocks, &mut out);
        out
    };

    let sigma = Matrix::from_symmetric_upper(p, &sigma_vals)?;
    let mut fg_cov = omega_inv.matmul(&sigma)?.matmul(omega_inv)?;
    fg_cov.symmetrize()?;

    Ok((fg_cov, primary_times, baseline_cum_subhazard))
}

/// Fits a Fine & Gray (1999) subdistribution hazards model via IPCW weighted Newton-Raphson.
pub fn fit_fine_gray(data: &CompetingRisksData, config: &FineGrayConfig) -> Result<FineGrayFit> {
    data.validate()?;
    if config.target_cause == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "target_cause".to_string(),
            reason: "cause 0 is censoring; target_cause must be >= 1".to_string(),
        });
    }
    let x = data
        .covariates
        .as_ref()
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "Fine-Gray regression requires a covariate design matrix".to_string(),
        })?;
    let p = x.ncols();
    if p == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "covariate matrix must have at least 1 column".to_string(),
        });
    }
    let n_events_primary = data.count_cause(config.target_cause);
    if n_events_primary == 0 {
        return Err(CoxphError::NoEvents {
            context: format!("fit_fine_gray (cause={})", config.target_cause),
        });
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }
    if config.max_iter == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "max_iter".to_string(),
            reason: "max_iter must be >= 1".to_string(),
        });
    }
    for (name, val) in [
        ("rel_tol", config.rel_tol),
        ("beta_tol", config.beta_tol),
        ("grad_tol", config.grad_tol),
        ("singular_tol", config.singular_tol),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(CoxphError::InvalidParameter {
                name: name.to_string(),
                reason: "tolerance must be finite and >= 0".to_string(),
            });
        }
    }
    if let Some(ref init) = config.init_beta {
        if init.len() != p {
            return Err(CoxphError::DimensionMismatch {
                context: "init_beta".to_string(),
                expected: p,
                actual: init.len(),
            });
        }
        for (idx, &v) in init.iter().enumerate() {
            if !v.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "init_beta".to_string(),
                    index: idx,
                });
            }
        }
    }

    let n = data.n_obs();
    let workers = resolve_threads(config.n_threads);
    let n_censored = data.count_cause(0);
    let n_events_competing = n - n_events_primary - n_censored;

    // 1. Estimate censoring survival distribution G(t) via KM on (T_i, status_i == 0).
    let censor_events: Vec<bool> = data.status.iter().map(|&s| s == 0).collect();
    let mut censor_surv = SurvivalData::new(data.times.clone(), censor_events)?;
    if let Some(ref ws) = data.weights {
        censor_surv = censor_surv.with_weights(ws.clone())?;
    }
    let g_km = kaplan_meier(&censor_surv, &NonparametricConfig::default())?;

    // 2. Compute column means/scales without allocating an intermediate N x p standardized matrix.
    let (means, scales) = column_stats_strict_parallel(x, &data.covariate_names, workers)?;
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    let x_orig_slice = x.as_slice();

    // 3. Contiguous ascending sort + fused standardize-and-pack into `x_std_sorted`.
    let mut sort_items: Vec<FgSortItem> = Vec::with_capacity(n);
    for (idx, (&time, &status)) in data.times.iter().zip(data.status.iter()).enumerate() {
        sort_items.push(FgSortItem { time, status, idx });
    }
    sort_items.sort_unstable_by(|a, b| a.time.total_cmp(&b.time).then_with(|| a.idx.cmp(&b.idx)));

    let mut x_std_sorted = vec![0.0; n * p];
    let mut status_sorted = vec![0u8; n];
    if workers > 1 && n >= 16_384 {
        let chunk_rows = n.div_ceil(workers);
        let means_ref = &means;
        let inv_ref = &inv_scales;
        std::thread::scope(|scope| {
            let mut item_rest = sort_items.as_slice();
            let mut x_rest = x_std_sorted.as_mut_slice();
            let mut st_rest = status_sorted.as_mut_slice();
            while !item_rest.is_empty() {
                let take = chunk_rows.min(item_rest.len());
                let (it_c, it_n) = item_rest.split_at(take);
                let (x_c, x_n) = x_rest.split_at_mut(take * p);
                let (st_c, st_n) = st_rest.split_at_mut(take);
                item_rest = it_n;
                x_rest = x_n;
                st_rest = st_n;
                scope.spawn(move || {
                    for (pos, it) in it_c.iter().enumerate() {
                        st_c[pos] = it.status;
                        let src = &x_orig_slice[it.idx * p..(it.idx + 1) * p];
                        let dst = &mut x_c[pos * p..(pos + 1) * p];
                        let (sc, srem) = src.as_chunks::<4>();
                        let (mc, mrem) = means_ref.as_chunks::<4>();
                        let (ic, irem) = inv_ref.as_chunks::<4>();
                        let (dc, drem) = dst.as_chunks_mut::<4>();
                        for (((s4, m4), i4), d4) in
                            sc.iter().zip(mc.iter()).zip(ic.iter()).zip(dc.iter_mut())
                        {
                            d4[0] = (s4[0] - m4[0]) * i4[0];
                            d4[1] = (s4[1] - m4[1]) * i4[1];
                            d4[2] = (s4[2] - m4[2]) * i4[2];
                            d4[3] = (s4[3] - m4[3]) * i4[3];
                        }
                        for (((&sv, &mv), &iv), dv) in srem
                            .iter()
                            .zip(mrem.iter())
                            .zip(irem.iter())
                            .zip(drem.iter_mut())
                        {
                            *dv = (sv - mv) * iv;
                        }
                    }
                });
            }
        });
    } else {
        for (pos, it) in sort_items.iter().enumerate() {
            status_sorted[pos] = it.status;
            let src = &x_orig_slice[it.idx * p..(it.idx + 1) * p];
            let dst = &mut x_std_sorted[pos * p..(pos + 1) * p];
            for j in 0..p {
                dst[j] = (src[j] - means[j]) * inv_scales[j];
            }
        }
    }
    let weights_sorted = data
        .weights
        .as_deref()
        .map(|ws| sort_items.iter().map(|it| ws[it.idx]).collect::<Vec<f64>>());

    // Precompute constant sum of weighted primary-event covariates once before Newton loop.
    let mut prim_wx_accs = vec![NeumaierSum::new(); p];
    for pos in 0..n {
        if status_sorted[pos] == config.target_cause {
            let w = weights_sorted.as_deref().map_or(1.0, |ws| ws[pos]);
            let row = &x_std_sorted[pos * p..(pos + 1) * p];
            for (acc, &xv) in prim_wx_accs.iter_mut().zip(row.iter()) {
                acc.add(w * xv);
            }
        }
    }
    let total_prim_wx: Vec<f64> = prim_wx_accs.into_iter().map(NeumaierSum::total).collect();

    // Build ascending time blocks and count primary event blocks.
    let mut blocks: Vec<TimeBlock> = Vec::new();
    let mut m_primary = 0usize;
    let mut pos = 0;
    while pos < n {
        let t = sort_items[pos].time;
        let start = pos;
        let mut has_primary = false;
        while pos < n && sort_items[pos].time == t {
            if status_sorted[pos] == config.target_cause {
                has_primary = true;
            }
            pos += 1;
        }
        let primary_idx = if has_primary {
            let idx = m_primary;
            m_primary += 1;
            Some(idx)
        } else {
            None
        };
        let g_left = g_km.survival_left(t);
        blocks.push(TimeBlock {
            time: t,
            g_left,
            inv_g_left: if g_left > 0.0 { 1.0 / g_left } else { 0.0 },
            start,
            end: pos,
            primary_idx,
            act_bucket: usize::MAX,
            comp_bucket: usize::MAX,
        });
    }

    // Assign exact primary-interval bucket indices for single-pass aggregation.
    let mut cur_pm = 0usize;
    for blk in &mut blocks {
        if let Some(k) = blk.primary_idx {
            blk.act_bucket = k;
            blk.comp_bucket = if k + 1 < m_primary { k + 1 } else { usize::MAX };
            cur_pm += 1;
        } else if cur_pm == 0 {
            blk.act_bucket = usize::MAX;
            blk.comp_bucket = 0;
        } else if cur_pm == m_primary {
            blk.act_bucket = m_primary - 1;
            blk.comp_bucket = usize::MAX;
        } else {
            blk.act_bucket = cur_pm - 1;
            blk.comp_bucket = cur_pm;
        }
    }

    let tri_len = p * (p + 1) / 2;
    let use_buckets = m_primary >= 1 && {
        // Compact O(p) Abel Fine-Gray bucket cache: zero b2/d2/sum_wx arrays!
        let bytes_per_pm = (7 + 2 * p) * 8;
        m_primary.saturating_mul(bytes_per_pm) <= MAX_FG_BUCKET_BYTES
    };

    // Partition blocks aligned on primary-event boundaries so every chunk owns disjoint buckets.
    let n_chunks = if workers > 1 && n >= 8_192 && m_primary >= 2 {
        workers.min(m_primary)
    } else {
        1
    };
    let mut chunks = Vec::with_capacity(n_chunks);
    if n_chunks == 1 {
        let mut n_tie_pm = 0usize;
        for blk in &blocks {
            if blk.primary_idx.is_some() {
                let d_cnt = status_sorted[blk.start..blk.end]
                    .iter()
                    .filter(|&&st| st == config.target_cause)
                    .count();
                if d_cnt > 1 {
                    n_tie_pm += 1;
                }
            }
        }
        chunks.push(FgChunk {
            b_start: 0,
            b_end: blocks.len(),
            obs_start: 0,
            obs_end: n,
            pm_start: 0,
            pm_end: m_primary,
            n_tie_pm,
        });
    } else {
        let mut b_cur = 0usize;
        let mut pm_cur = 0usize;
        for c in 0..n_chunks {
            if b_cur >= blocks.len() || pm_cur >= m_primary {
                break;
            }
            let b_start = b_cur;
            let obs_start = blocks[b_start].start;
            let pm_start = pm_cur;
            let mut n_tie_pm = 0usize;
            if c + 1 == n_chunks {
                while b_cur < blocks.len() {
                    if blocks[b_cur].primary_idx.is_some() {
                        let d_cnt = status_sorted[blocks[b_cur].start..blocks[b_cur].end]
                            .iter()
                            .filter(|&&st| st == config.target_cause)
                            .count();
                        if d_cnt > 1 {
                            n_tie_pm += 1;
                        }
                        pm_cur += 1;
                    }
                    b_cur += 1;
                }
            } else {
                let target_obs = ((c + 1) * n) / n_chunks;
                let mut found_primary = false;
                while b_cur < blocks.len() {
                    let is_pm = blocks[b_cur].primary_idx.is_some();
                    let blk_end = blocks[b_cur].end;
                    if is_pm {
                        let d_cnt = status_sorted[blocks[b_cur].start..blk_end]
                            .iter()
                            .filter(|&&st| st == config.target_cause)
                            .count();
                        if d_cnt > 1 {
                            n_tie_pm += 1;
                        }
                        pm_cur += 1;
                        found_primary = true;
                    }
                    b_cur += 1;
                    // End strictly on a primary event block so bucket ranges are disjoint.
                    if found_primary && blk_end >= target_obs {
                        break;
                    }
                    // Reserve at least 1 primary event for each remaining chunk.
                    if found_primary && (m_primary - pm_cur) <= (n_chunks - c - 1) {
                        break;
                    }
                }
            }
            let obs_end = blocks[b_cur - 1].end;
            chunks.push(FgChunk {
                b_start,
                b_end: b_cur,
                obs_start,
                obs_end,
                pm_start,
                pm_end: pm_cur,
                n_tie_pm,
            });
        }
    }

    let weights_ref = weights_sorted.as_deref();
    let total_chunks = chunks.len();
    let use_parallel = workers > 1 && total_chunks >= 2;

    let mut chunk_states: Vec<FgChunkState> = chunks
        .iter()
        .map(|&ch| {
            let obs_cnt = ch.obs_end - ch.obs_start;
            let pm_cnt = ch.pm_end - ch.pm_start;
            let bcache = if use_buckets {
                Some(FgBucketCache::new(pm_cnt, ch.n_tie_pm, p, config.ties))
            } else {
                None
            };
            FgChunkState::new(obs_cnt, pm_cnt, p, bcache)
        })
        .collect();

    let zero_beta = vec![0.0; p];
    let mut beta_std = match &config.init_beta {
        Some(init) => init
            .iter()
            .zip(scales.iter())
            .map(|(&b, &s)| b * s)
            .collect::<Vec<f64>>(),
        None => vec![0.0; p],
    };

    let mut ll_null = 0.0;
    let mut ll = 0.0;
    let mut score = vec![0.0; p];
    let mut omega = Matrix::zeros(p, p);
    let mut iterations = 0usize;
    let mut converged = false;
    let mut ws_matches_beta = true;
    let mut last_delta = f64::INFINITY;
    let mut max_eta_std_final = f64::NEG_INFINITY;

    let mut ll_etas_scratch: Vec<f64> = Vec::new();
    let mut ll_r_scratch: Vec<f64> = Vec::new();

    let reduce_fg_abel = |shared_ref: &FgShared| -> Result<Option<(f64, Vec<f64>, Matrix)>> {
        let mut ll_sum = NeumaierSum::new();
        let mut pos_s1_acc = vec![NeumaierSum::new(); p];
        let mut pos_acc = vec![NeumaierSum::new(); tri_len];
        let mut neg_acc = vec![NeumaierSum::new(); tri_len];
        for cid in 0..total_chunks {
            if !shared_ref.chunk_ok[cid] {
                return Ok(None);
            }
            ll_sum.add(shared_ref.chunk_ll[cid]);
            let s_off = cid * p;
            for j in 0..p {
                pos_s1_acc[j].add(shared_ref.chunk_score[s_off + j]);
            }
            let o_off = cid * tri_len;
            for k in 0..tri_len {
                pos_acc[k].add(shared_ref.chunk_pos_omega[o_off + k]);
                neg_acc[k].add(shared_ref.chunk_neg_omega[o_off + k]);
            }
        }
        let ll_val = ll_sum.total();
        if !ll_val.is_finite() {
            return Ok(None);
        }
        let pos_vec: Vec<f64> = pos_acc.into_iter().map(NeumaierSum::total).collect();
        let neg_vec: Vec<f64> = neg_acc.into_iter().map(NeumaierSum::total).collect();
        if fg_has_cancellation(&pos_vec, &neg_vec, p) {
            return Err(CoxphError::SingularMatrix {
                context: "fg_abel_cancel".to_string(),
                min_pivot: 0.0,
            });
        }
        let sc_vec: Vec<f64> = total_prim_wx
            .iter()
            .zip(pos_s1_acc)
            .map(|(&ev, ps)| ev - ps.total())
            .collect();
        let om_vec: Vec<f64> = pos_vec
            .iter()
            .zip(neg_vec.iter())
            .map(|(&pv, &nv)| pv - nv)
            .collect();
        let mat = match Matrix::from_symmetric_upper(p, &om_vec) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        Ok(Some((ll_val, sc_vec, mat)))
    };

    let reduce_fg_exact = |shared_ref: &FgShared| -> Option<(f64, Vec<f64>, Matrix)> {
        let mut ll_sum = NeumaierSum::new();
        let mut sc_acc = vec![NeumaierSum::new(); p];
        let mut om_acc = vec![NeumaierSum::new(); tri_len];
        for cid in 0..total_chunks {
            if !shared_ref.chunk_ok[cid] {
                return None;
            }
            ll_sum.add(shared_ref.chunk_ll[cid]);
            let s_off = cid * p;
            for j in 0..p {
                sc_acc[j].add(shared_ref.chunk_score[s_off + j]);
            }
            let o_off = cid * tri_len;
            for k in 0..tri_len {
                om_acc[k].add(shared_ref.chunk_omega[o_off + k]);
            }
        }
        let ll_val = ll_sum.total();
        if !ll_val.is_finite() {
            return None;
        }
        let sc_vec: Vec<f64> = sc_acc.into_iter().map(NeumaierSum::total).collect();
        let om_vec: Vec<f64> = om_acc.into_iter().map(NeumaierSum::total).collect();
        let mat = Matrix::from_symmetric_upper(p, &om_vec).ok()?;
        Some((ll_val, sc_vec, mat))
    };

    let newton_result: Result<()> = if use_parallel {
        let b_start = Barrier::new(total_chunks);
        let b_end = Barrier::new(total_chunks);
        let shared = Mutex::new(FgShared::new(total_chunks, p));

        std::thread::scope(|scope| {
            let mut cs_iter = chunk_states.iter_mut();
            let cs0 = match cs_iter.next() {
                Some(c) => c,
                None => return Err(CoxphError::EmptyData),
            };
            let rest_cs: Vec<&mut FgChunkState> = cs_iter.collect();

            for (offset, cs_w) in rest_cs.into_iter().enumerate() {
                let cid = offset + 1;
                let chunk = chunks[cid];
                let blocks_ref = &blocks;
                let st_ref = &status_sorted;
                let x_ref = &x_std_sorted;
                let b_start_ref = &b_start;
                let b_end_ref = &b_end;
                let shared_ref = &shared;
                let target_cause = config.target_cause;
                let ties = config.ties;
                scope.spawn(move || loop {
                    b_start_ref.wait();
                    let cmd = {
                        let g = shared_ref.lock().unwrap_or_else(|e| e.into_inner());
                        g.cmd
                    };
                    if matches!(cmd, FgCmd::Stop) {
                        break;
                    }
                    run_fg_worker_cmd(
                        cid,
                        cmd,
                        blocks_ref,
                        chunk,
                        st_ref,
                        weights_ref,
                        x_ref,
                        p,
                        target_cause,
                        ties,
                        shared_ref,
                        cs_w,
                    );
                    b_end_ref.wait();
                });
            }

            let chunk0 = chunks[0];
            let dispatch = |cmd: FgCmd, cs0_ref: &mut FgChunkState| {
                {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.cmd = cmd;
                }
                b_start.wait();
                run_fg_worker_cmd(
                    0,
                    cmd,
                    &blocks,
                    chunk0,
                    &status_sorted,
                    weights_ref,
                    &x_std_sorted,
                    p,
                    config.target_cause,
                    config.ties,
                    &shared,
                    cs0_ref,
                );
                b_end.wait();
            };

            let eval_full_pool = |beta_cand: &[f64],
                                  cs0_ref: &mut FgChunkState|
             -> Option<(f64, Vec<f64>, Matrix)> {
                {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.beta.copy_from_slice(beta_cand);
                }
                dispatch(FgCmd::Phase1, cs0_ref);
                let p1_ok = {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    let mut m_eta = f64::NEG_INFINITY;
                    let mut ok = true;
                    for cid in 0..total_chunks {
                        if !g.chunk_ok[cid] {
                            ok = false;
                            break;
                        }
                        if g.chunk_max_eta[cid] > m_eta {
                            m_eta = g.chunk_max_eta[cid];
                        }
                    }
                    g.max_eta = m_eta;
                    ok
                };
                if !p1_ok {
                    return None;
                }

                if use_buckets {
                    dispatch(FgCmd::Phase2, cs0_ref);
                    {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        let mut pref_c0 = NeumaierSum::new();
                        let mut pref_c1 = vec![NeumaierSum::new(); p];
                        for cid in 0..total_chunks {
                            g.init_comp_s0[cid] = pref_c0.total();
                            let off1 = cid * p;
                            for j in 0..p {
                                g.init_comp_s1[off1 + j] = pref_c1[j].total();
                                pref_c1[j].add(g.chunk_comp_s1[off1 + j]);
                                pref_c1[j].add(g.spill_comp1[off1 + j]);
                            }
                            pref_c0.add(g.chunk_comp_s0[cid]);
                            pref_c0.add(g.spill_comp0[cid]);
                        }

                        let mut suff_a0 = NeumaierSum::new();
                        let mut suff_a1 = vec![NeumaierSum::new(); p];
                        for cid in (0..total_chunks).rev() {
                            g.init_act_s0[cid] = suff_a0.total();
                            let off1 = cid * p;
                            for j in 0..p {
                                g.init_act_s1[off1 + j] = suff_a1[j].total();
                                suff_a1[j].add(g.chunk_act_s1[off1 + j]);
                            }
                            suff_a0.add(g.chunk_act_s0[cid]);
                        }
                    }

                    dispatch(FgCmd::Phase2b, cs0_ref);
                    let p2b_ok = {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        let mut ok = true;
                        let mut pref_h_act = NeumaierSum::new();
                        for cid in 0..total_chunks {
                            if !g.chunk_ok[cid] {
                                ok = false;
                                break;
                            }
                            g.init_h_act[cid] = pref_h_act.total();
                            pref_h_act.add(g.chunk_h_act[cid]);
                        }
                        if ok {
                            let mut suff_h_comp = NeumaierSum::new();
                            for cid in (0..total_chunks).rev() {
                                g.init_h_comp[cid] = suff_h_comp.total();
                                suff_h_comp.add(g.chunk_h_comp[cid]);
                            }
                        }
                        ok
                    };
                    if !p2b_ok {
                        return None;
                    }

                    dispatch(FgCmd::Phase3, cs0_ref);
                    let res = {
                        let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        reduce_fg_abel(&g)
                    };
                    match res {
                        Ok(opt) => opt,
                        Err(_) => {
                            dispatch(FgCmd::ExactPhase2, cs0_ref);
                            {
                                let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                                let mut pref_c0 = NeumaierSum::new();
                                let mut pref_c1 = vec![NeumaierSum::new(); p];
                                let mut pref_c2 = vec![NeumaierSum::new(); tri_len];
                                for cid in 0..total_chunks {
                                    g.init_comp_s0[cid] = pref_c0.total();
                                    let off1 = cid * p;
                                    for j in 0..p {
                                        g.init_comp_s1[off1 + j] = pref_c1[j].total();
                                        pref_c1[j].add(g.chunk_comp_s1[off1 + j]);
                                        pref_c1[j].add(g.spill_comp1[off1 + j]);
                                    }
                                    let off2 = cid * tri_len;
                                    for k in 0..tri_len {
                                        g.init_comp_s2[off2 + k] = pref_c2[k].total();
                                        pref_c2[k].add(g.chunk_comp_s2[off2 + k]);
                                        pref_c2[k].add(g.spill_comp2[off2 + k]);
                                    }
                                    pref_c0.add(g.chunk_comp_s0[cid]);
                                    pref_c0.add(g.spill_comp0[cid]);
                                }
                                let mut suff_a0 = NeumaierSum::new();
                                let mut suff_a1 = vec![NeumaierSum::new(); p];
                                let mut suff_a2 = vec![NeumaierSum::new(); tri_len];
                                for cid in (0..total_chunks).rev() {
                                    g.init_act_s0[cid] = suff_a0.total();
                                    let off1 = cid * p;
                                    for j in 0..p {
                                        g.init_act_s1[off1 + j] = suff_a1[j].total();
                                        suff_a1[j].add(g.chunk_act_s1[off1 + j]);
                                    }
                                    let off2 = cid * tri_len;
                                    for k in 0..tri_len {
                                        g.init_act_s2[off2 + k] = suff_a2[k].total();
                                        suff_a2[k].add(g.chunk_act_s2[off2 + k]);
                                    }
                                    suff_a0.add(g.chunk_act_s0[cid]);
                                }
                            }
                            dispatch(FgCmd::ExactPhase3, cs0_ref);
                            let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            reduce_fg_exact(&g)
                        }
                    }
                } else {
                    dispatch(FgCmd::ExactPhase2, cs0_ref);
                    {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        let mut pref_c0 = NeumaierSum::new();
                        let mut pref_c1 = vec![NeumaierSum::new(); p];
                        let mut pref_c2 = vec![NeumaierSum::new(); tri_len];
                        for cid in 0..total_chunks {
                            g.init_comp_s0[cid] = pref_c0.total();
                            let off1 = cid * p;
                            for j in 0..p {
                                g.init_comp_s1[off1 + j] = pref_c1[j].total();
                                pref_c1[j].add(g.chunk_comp_s1[off1 + j]);
                                pref_c1[j].add(g.spill_comp1[off1 + j]);
                            }
                            let off2 = cid * tri_len;
                            for k in 0..tri_len {
                                g.init_comp_s2[off2 + k] = pref_c2[k].total();
                                pref_c2[k].add(g.chunk_comp_s2[off2 + k]);
                                pref_c2[k].add(g.spill_comp2[off2 + k]);
                            }
                            pref_c0.add(g.chunk_comp_s0[cid]);
                            pref_c0.add(g.spill_comp0[cid]);
                        }
                        let mut suff_a0 = NeumaierSum::new();
                        let mut suff_a1 = vec![NeumaierSum::new(); p];
                        let mut suff_a2 = vec![NeumaierSum::new(); tri_len];
                        for cid in (0..total_chunks).rev() {
                            g.init_act_s0[cid] = suff_a0.total();
                            let off1 = cid * p;
                            for j in 0..p {
                                g.init_act_s1[off1 + j] = suff_a1[j].total();
                                suff_a1[j].add(g.chunk_act_s1[off1 + j]);
                            }
                            let off2 = cid * tri_len;
                            for k in 0..tri_len {
                                g.init_act_s2[off2 + k] = suff_a2[k].total();
                                suff_a2[k].add(g.chunk_act_s2[off2 + k]);
                            }
                            suff_a0.add(g.chunk_act_s0[cid]);
                        }
                    }
                    dispatch(FgCmd::ExactPhase3, cs0_ref);
                    let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    reduce_fg_exact(&g)
                }
            };

            let run_res: Result<()> = (|| {
                let (ln0, sc0, om0) =
                    eval_full_pool(&zero_beta, cs0).ok_or_else(|| CoxphError::SingularMatrix {
                        context: "fit_fine_gray (null evaluation)".to_string(),
                        min_pivot: 0.0,
                    })?;
                let _ = solve_spd_or_pivoted(&om0, &sc0, config.singular_tol)?;
                ll_null = ln0;

                if config.init_beta.is_none() {
                    ll = ln0;
                    score = sc0;
                    omega = om0;
                } else {
                    let (li, si, oi) = eval_full_pool(&beta_std, cs0).ok_or_else(|| {
                        CoxphError::InvalidParameter {
                            name: "init_beta".to_string(),
                            reason:
                                "initial parameter vector produced non-finite pseudo-likelihood"
                                    .to_string(),
                        }
                    })?;
                    ll = li;
                    score = si;
                    omega = oi;
                }

                let mut candidate = vec![0.0; p];
                for iter in 1..=config.max_iter {
                    iterations = iter;
                    let (delta, damping) = solve_spd_damped(&omega, &score, config.singular_tol)?;

                    let mut alpha_step = 1.0;
                    for j in 0..p {
                        candidate[j] = beta_std[j] + delta[j];
                    }
                    let mut next_full = eval_full_pool(&candidate, cs0);
                    let mut accepted = match &next_full {
                        Some((next_ll, _, _)) => *next_ll >= ll - 1e-13 * (1.0 + ll.abs()),
                        None => false,
                    };

                    if !accepted {
                        if ll_etas_scratch.is_empty() {
                            ll_etas_scratch.resize(n, 0.0);
                            ll_r_scratch.resize(n, 0.0);
                        }
                        alpha_step = 0.5;
                        for _ in 1..=config.max_step_halvings {
                            for j in 0..p {
                                candidate[j] = beta_std[j] + alpha_step * delta[j];
                            }
                            if let Some(next_ll) = eval_fg_ll_only(
                                &blocks,
                                &status_sorted,
                                weights_ref,
                                &x_std_sorted,
                                p,
                                &candidate,
                                config.target_cause,
                                config.ties,
                                m_primary,
                                &mut ll_etas_scratch,
                                &mut ll_r_scratch,
                            ) {
                                if next_ll >= ll - 1e-13 * (1.0 + ll.abs()) {
                                    next_full = eval_full_pool(&candidate, cs0);
                                    accepted = next_full.is_some();
                                    break;
                                }
                            }
                            alpha_step *= 0.5;
                        }
                    }

                    if !accepted {
                        let max_grad_std = score.iter().map(|&g| g.abs()).fold(0.0_f64, f64::max);
                        if max_grad_std <= config.grad_tol {
                            converged = true;
                            ws_matches_beta = false;
                            break;
                        }
                        return Err(CoxphError::ConvergenceFailed {
                            method: "fit_fine_gray".to_string(),
                            iterations,
                            last_delta,
                        });
                    }

                    let Some((new_ll, new_score, new_omega)) = next_full else {
                        return Err(CoxphError::ConvergenceFailed {
                            method: "fit_fine_gray".to_string(),
                            iterations,
                            last_delta,
                        });
                    };

                    let rel_ll = (new_ll - ll).abs() / (1.0 + new_ll.abs().max(ll.abs()));
                    let max_step_rel_orig = delta
                        .iter()
                        .enumerate()
                        .map(|(j, &d)| {
                            let step_o = (alpha_step * d / scales[j]).abs();
                            let beta_o = (candidate[j] / scales[j]).abs();
                            step_o / (1.0 + beta_o)
                        })
                        .fold(0.0_f64, f64::max);
                    let max_step_std = delta
                        .iter()
                        .map(|&d| (alpha_step * d).abs())
                        .fold(0.0_f64, f64::max);
                    let max_grad_std = new_score.iter().map(|&g| g.abs()).fold(0.0_f64, f64::max);

                    beta_std.copy_from_slice(&candidate);
                    ll = new_ll;
                    score = new_score;
                    omega = new_omega;
                    last_delta = rel_ll.max(max_step_rel_orig).max(max_step_std);

                    if (rel_ll <= config.rel_tol
                        && max_step_rel_orig <= config.beta_tol
                        && max_step_std <= config.beta_tol
                        && max_grad_std <= config.grad_tol)
                        || (alpha_step == 1.0
                            && damping == 0.0
                            && rel_ll <= 1e-14
                            && max_step_rel_orig <= 1e-13
                            && max_step_std <= 1e-13)
                    {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    return Err(CoxphError::ConvergenceFailed {
                        method: "fit_fine_gray".to_string(),
                        iterations,
                        last_delta,
                    });
                }
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                max_eta_std_final = g.max_eta;
                Ok(())
            })();

            {
                let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.cmd = FgCmd::Stop;
            }
            b_start.wait();
            run_res
        })
    } else {
        // Single-chunk serial path using the same 1-pass bucket cache (reads x_std_sorted once per iter).
        let chunk0 = chunks[0];
        let cs0 = &mut chunk_states[0];
        cs0.init_comp_s0 = 0.0;
        cs0.init_comp_s1.fill(0.0);
        cs0.init_comp_s2.fill(0.0);
        cs0.init_act_s0 = 0.0;
        cs0.init_act_s1.fill(0.0);
        cs0.init_act_s2.fill(0.0);

        let mut eval_full_serial = |beta_cand: &[f64]| -> Option<(f64, Vec<f64>, Matrix)> {
            let mut m_eta = f64::NEG_INFINITY;
            for (i, slot) in cs0.etas.iter_mut().enumerate() {
                let eta = dot_unrolled4(&x_std_sorted[i * p..(i + 1) * p], beta_cand);
                if !eta.is_finite() {
                    return None;
                }
                if eta > m_eta {
                    m_eta = eta;
                }
                *slot = eta;
            }
            cs0.max_eta = m_eta;
            max_eta_std_final = m_eta;
            fg_phase2_buckets(
                &blocks,
                chunk0,
                &status_sorted,
                weights_ref,
                &x_std_sorted,
                m_eta,
                p,
                config.target_cause,
                config.ties,
                cs0,
            );
            if cs0.buckets.is_some() {
                let _ = fg_phase2b_abel_scalars(p, config.ties, cs0)?;
                if !fg_phase3_abel_pos(
                    &blocks,
                    chunk0,
                    &status_sorted,
                    &x_std_sorted,
                    p,
                    config.target_cause,
                    0.0,
                    0.0,
                    cs0,
                ) {
                    return None;
                }
                if fg_has_cancellation(&cs0.pos_omega_out, &cs0.neg_omega_out, p) {
                    let pm_cnt = chunk0.pm_end - chunk0.pm_start;
                    if cs0.comp_s0_fb.len() < pm_cnt {
                        cs0.comp_s0_fb.resize(pm_cnt, 0.0);
                        cs0.comp_s1_fb.resize(pm_cnt * p, 0.0);
                        cs0.comp_s2_fb.resize(pm_cnt * tri_len, 0.0);
                    }
                    if !eval_fg_chunk_fallback(
                        &blocks,
                        chunk0,
                        &status_sorted,
                        weights_ref,
                        &x_std_sorted,
                        m_eta,
                        p,
                        config.target_cause,
                        config.ties,
                        cs0,
                    ) {
                        return None;
                    }
                    let mat = Matrix::from_symmetric_upper(p, &cs0.omega_out).ok()?;
                    return Some((cs0.ll_out, cs0.score_out.clone(), mat));
                }
                let sc_vec: Vec<f64> = total_prim_wx
                    .iter()
                    .zip(cs0.score_out.iter())
                    .map(|(&ev, &ps)| ev - ps)
                    .collect();
                let mat = Matrix::from_symmetric_upper(p, &cs0.omega_out).ok()?;
                Some((cs0.ll_out, sc_vec, mat))
            } else {
                if !eval_fg_chunk_fallback(
                    &blocks,
                    chunk0,
                    &status_sorted,
                    weights_ref,
                    &x_std_sorted,
                    m_eta,
                    p,
                    config.target_cause,
                    config.ties,
                    cs0,
                ) {
                    return None;
                }
                let mat = Matrix::from_symmetric_upper(p, &cs0.omega_out).ok()?;
                Some((cs0.ll_out, cs0.score_out.clone(), mat))
            }
        };

        let (ln0, sc0, om0) =
            eval_full_serial(&zero_beta).ok_or_else(|| CoxphError::SingularMatrix {
                context: "fit_fine_gray (null evaluation)".to_string(),
                min_pivot: 0.0,
            })?;
        let _ = solve_spd_or_pivoted(&om0, &sc0, config.singular_tol)?;
        ll_null = ln0;

        if config.init_beta.is_none() {
            ll = ln0;
            score = sc0;
            omega = om0;
        } else {
            let (li, si, oi) =
                eval_full_serial(&beta_std).ok_or_else(|| CoxphError::InvalidParameter {
                    name: "init_beta".to_string(),
                    reason: "initial parameter vector produced non-finite pseudo-likelihood"
                        .to_string(),
                })?;
            ll = li;
            score = si;
            omega = oi;
        }

        let mut candidate = vec![0.0; p];
        for iter in 1..=config.max_iter {
            iterations = iter;
            let (delta, damping) = solve_spd_damped(&omega, &score, config.singular_tol)?;

            let mut alpha_step = 1.0;
            for j in 0..p {
                candidate[j] = beta_std[j] + delta[j];
            }
            let mut next_full = eval_full_serial(&candidate);
            let mut accepted = match &next_full {
                Some((next_ll, _, _)) => *next_ll >= ll - 1e-13 * (1.0 + ll.abs()),
                None => false,
            };

            if !accepted {
                if ll_etas_scratch.is_empty() {
                    ll_etas_scratch.resize(n, 0.0);
                    ll_r_scratch.resize(n, 0.0);
                }
                alpha_step = 0.5;
                for _ in 1..=config.max_step_halvings {
                    for j in 0..p {
                        candidate[j] = beta_std[j] + alpha_step * delta[j];
                    }
                    if let Some(next_ll) = eval_fg_ll_only(
                        &blocks,
                        &status_sorted,
                        weights_ref,
                        &x_std_sorted,
                        p,
                        &candidate,
                        config.target_cause,
                        config.ties,
                        m_primary,
                        &mut ll_etas_scratch,
                        &mut ll_r_scratch,
                    ) {
                        if next_ll >= ll - 1e-13 * (1.0 + ll.abs()) {
                            next_full = eval_full_serial(&candidate);
                            accepted = next_full.is_some();
                            break;
                        }
                    }
                    alpha_step *= 0.5;
                }
            }

            if !accepted {
                let max_grad_std = score.iter().map(|&g| g.abs()).fold(0.0_f64, f64::max);
                if max_grad_std <= config.grad_tol {
                    converged = true;
                    ws_matches_beta = false;
                    break;
                }
                return Err(CoxphError::ConvergenceFailed {
                    method: "fit_fine_gray".to_string(),
                    iterations,
                    last_delta,
                });
            }

            let Some((new_ll, new_score, new_omega)) = next_full else {
                return Err(CoxphError::ConvergenceFailed {
                    method: "fit_fine_gray".to_string(),
                    iterations,
                    last_delta,
                });
            };

            let rel_ll = (new_ll - ll).abs() / (1.0 + new_ll.abs().max(ll.abs()));
            let max_step_rel_orig = delta
                .iter()
                .enumerate()
                .map(|(j, &d)| {
                    let step_o = (alpha_step * d / scales[j]).abs();
                    let beta_o = (candidate[j] / scales[j]).abs();
                    step_o / (1.0 + beta_o)
                })
                .fold(0.0_f64, f64::max);
            let max_step_std = delta
                .iter()
                .map(|&d| (alpha_step * d).abs())
                .fold(0.0_f64, f64::max);
            let max_grad_std = new_score.iter().map(|&g| g.abs()).fold(0.0_f64, f64::max);

            beta_std.copy_from_slice(&candidate);
            ll = new_ll;
            score = new_score;
            omega = new_omega;
            last_delta = rel_ll.max(max_step_rel_orig).max(max_step_std);

            if (rel_ll <= config.rel_tol
                && max_step_rel_orig <= config.beta_tol
                && max_step_std <= config.beta_tol
                && max_grad_std <= config.grad_tol)
                || (alpha_step == 1.0
                    && damping == 0.0
                    && rel_ll <= 1e-14
                    && max_step_rel_orig <= 1e-13
                    && max_step_std <= 1e-13)
            {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(CoxphError::ConvergenceFailed {
                method: "fit_fine_gray".to_string(),
                iterations,
                last_delta,
            });
        }
        Ok(())
    };
    newton_result?;

    // 6. Map coefficients and naive inverse information back to original covariate scale.
    let naive_cov_std = invert_symmetric(&omega, config.singular_tol)?;
    let mut coefficients = vec![0.0; p];
    let mut naive_covariance = Matrix::zeros(p, p);
    for j in 0..p {
        coefficients[j] = beta_std[j] / scales[j];
        for k in 0..p {
            let v = naive_cov_std.get(j, k).unwrap_or(0.0) / (scales[j] * scales[k]);
            naive_covariance.set(j, k, v)?;
        }
    }
    naive_covariance.symmetrize()?;

    let naive_std_errors: Vec<f64> = (0..p)
        .map(|j| naive_covariance.get(j, j).unwrap_or(0.0).max(0.0).sqrt())
        .collect();

    // 7. Reassemble converged r_weighted vector from chunks without recomputing exp().
    let mut r_weighted_all = Vec::with_capacity(n);
    let max_eta_orig = if ws_matches_beta {
        for cs in &chunk_states {
            r_weighted_all.extend_from_slice(&cs.r_vals);
        }
        max_eta_std_final + dot_unrolled4(&means, &coefficients)
    } else {
        let mut etas_tmp = vec![0.0; n];
        let mut max_eta_std = f64::NEG_INFINITY;
        for (i, slot) in etas_tmp.iter_mut().enumerate() {
            let eta = dot_unrolled4(&x_std_sorted[i * p..(i + 1) * p], &beta_std);
            if eta > max_eta_std {
                max_eta_std = eta;
            }
            *slot = eta;
        }
        match weights_ref {
            Some(ws) => {
                for (&eta, &w) in etas_tmp.iter().zip(ws.iter()) {
                    r_weighted_all.push(w * (eta - max_eta_std).exp());
                }
            }
            None => {
                for &eta in &etas_tmp {
                    r_weighted_all.push((eta - max_eta_std).exp());
                }
            }
        }
        max_eta_std + dot_unrolled4(&means, &coefficients)
    };

    let (covariance_std, baseline_times, baseline_cum_subhazard) = compute_variance_and_baseline(
        &blocks,
        &chunks,
        &status_sorted,
        weights_ref,
        &x_std_sorted,
        p,
        m_primary,
        max_eta_orig,
        &r_weighted_all,
        &naive_cov_std,
        &g_km.times,
        &g_km.n_risk,
        &g_km.n_event,
        config.target_cause,
        config.ties,
    )?;

    let mut covariance = Matrix::zeros(p, p);
    for j in 0..p {
        for k in 0..p {
            let v = covariance_std.get(j, k).unwrap_or(0.0) / (scales[j] * scales[k]);
            covariance.set(j, k, v)?;
        }
    }
    covariance.symmetrize()?;

    let std_errors: Vec<f64> = (0..p)
        .map(|j| covariance.get(j, j).unwrap_or(0.0).max(0.0).sqrt())
        .collect();

    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;
    let mut sub_hazard_ratios = Vec::with_capacity(p);
    let mut shr_lower_ci = Vec::with_capacity(p);
    let mut shr_upper_ci = Vec::with_capacity(p);
    let mut z_scores = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);

    for j in 0..p {
        let b = coefficients[j];
        let se = std_errors[j];
        sub_hazard_ratios.push(b.exp());
        shr_lower_ci.push((b - z_crit * se).exp());
        shr_upper_ci.push((b + z_crit * se).exp());
        let z = if se > 0.0 { b / se } else { 0.0 };
        z_scores.push(z);
        p_values.push(normal_two_sided_p(z));
    }

    let v_inv_b = solve_spd_or_pivoted(&covariance_std, &beta_std, config.singular_tol)?;
    let wald_stat = dot_unrolled4(&beta_std, &v_inv_b).max(0.0);
    let wald_test = ChiSquareTest {
        statistic: wald_stat,
        df: p,
        p_value: chi2_sf(wald_stat, p)?,
    };

    let covariate_names = if data.covariate_names.len() == p {
        data.covariate_names.clone()
    } else {
        (0..p).map(|j| format!("x{j}")).collect()
    };

    Ok(FineGrayFit {
        target_cause: config.target_cause,
        covariate_names,
        coefficients,
        std_errors,
        naive_std_errors,
        sub_hazard_ratios,
        shr_lower_ci,
        shr_upper_ci,
        z_scores,
        p_values,
        covariance,
        naive_covariance,
        log_likelihood_null: ll_null,
        log_likelihood: ll,
        wald_test,
        baseline_times,
        baseline_cum_subhazard,
        n_obs: n,
        n_events_primary,
        n_events_competing,
        n_censored,
        iterations,
        converged,
    })
}
