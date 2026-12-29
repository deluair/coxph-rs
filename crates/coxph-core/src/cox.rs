//! Cox (1972) Proportional Hazards partial likelihood MLE via Newton-Raphson.
//!
//! Supports exact Breslow (1974) and Efron (1977) tie handling, stratified baselines,
//! $O(N \log N)$ risk-set prefix sums, contiguous cache-friendly stratum layouts,
//! zero-allocation Newton workspaces, 4x-unrolled SIMD reductions, multi-core
//! `std::thread::scope` parallelism (both across strata and via parallel block-prefix
//! scans within large strata), Lin-Wei (1989) robust sandwich covariance, global
//! LRT/Wald/Score tests, and $O(N \log N)$ Harrell concordance index.

use std::collections::BTreeMap;

use crate::data::SurvivalData;
use crate::error::{CoxphError, Result};
use crate::linalg::{
    add_outer_upper_unrolled4, axpy_unrolled4, dot_unrolled4, invert_symmetric, quadratic_form,
    resolve_thread_count, solve_spd_damped, solve_spd_or_pivoted,
    standardize_columns_strict_parallel, Matrix,
};
use crate::stats::{chi2_sf, normal_quantile, normal_two_sided_p, NeumaierSum};

/// Tie-handling approximation for partial likelihood with tied failure times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TieHandling {
    /// Efron (1977) approximation (default; matches `survival::coxph` default).
    Efron,
    /// Breslow (1974) approximation.
    Breslow,
}

/// Configuration parameters for Cox PH Newton-Raphson estimation.
#[derive(Debug, Clone)]
pub struct CoxConfig {
    /// Tie-handling method (`Efron` or `Breslow`).
    pub ties: TieHandling,
    /// Maximum Newton-Raphson iterations (default `50`).
    pub max_iter: usize,
    /// Relative log-likelihood convergence tolerance $\epsilon_{\text{rel}}$ (default `1e-11`).
    pub rel_tol: f64,
    /// Infinity-norm parameter step tolerance $\epsilon_\beta$ (default `1e-10`).
    pub beta_tol: f64,
    /// Infinity-norm score gradient tolerance $\epsilon_{\text{grad}}$ (default `1e-9`).
    pub grad_tol: f64,
    /// Maximum step-halving backtracking attempts per iteration (default `20`).
    pub max_step_halvings: usize,
    /// Minimum pivot threshold for singularity detection (default `1e-12`).
    pub singular_tol: f64,
    /// Two-sided significance level $\alpha$ for hazard-ratio confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Whether to compute the Lin-Wei (1989) robust sandwich variance matrix.
    pub compute_robust_se: bool,
    /// Whether to compute Harrell's $O(N \log N)$ concordance index.
    pub compute_concordance: bool,
    /// Whether to estimate per-stratum baseline cumulative hazard curves.
    pub compute_baseline_hazard: bool,
    /// Optional starting parameter vector $\beta^{(0)} \in \mathbb{R}^p$ (zeros if `None`).
    pub init_beta: Option<Vec<f64>>,
    /// Number of worker threads (`0` = `std::thread::available_parallelism`).
    pub n_threads: usize,
}

impl Default for CoxConfig {
    fn default() -> Self {
        Self {
            ties: TieHandling::Efron,
            max_iter: 50,
            rel_tol: 1e-11,
            beta_tol: 1e-10,
            grad_tol: 1e-9,
            max_step_halvings: 20,
            singular_tol: 1e-12,
            alpha: 0.05,
            compute_robust_se: false,
            compute_concordance: true,
            compute_baseline_hazard: true,
            init_beta: None,
            n_threads: 0,
        }
    }
}

/// Global chi-square hypothesis test summary (LRT, Wald, or Score).
#[derive(Debug, Clone, Copy)]
pub struct ChiSquareTest {
    /// Chi-square test statistic.
    pub statistic: f64,
    /// Degrees of freedom ($\text{df} = p$).
    pub df: usize,
    /// Upper-tail $p$-value $P(\chi^2_{\text{df}} \ge \text{statistic})$.
    pub p_value: f64,
}

/// Estimated baseline cumulative hazard curve $\hat{H}_{0s}(t)$ for a single stratum $s$.
#[derive(Debug, Clone)]
pub struct BaselineHazardStratum {
    /// Stratum identifier $s$.
    pub stratum: usize,
    /// Distinct ordered failure times in stratum $s$.
    pub times: Vec<f64>,
    /// Cumulative baseline hazard $\hat{H}_{0s}(t_m)$ evaluated at covariates $x = 0$.
    pub cum_hazard: Vec<f64>,
    /// Baseline survival probability $\hat{S}_{0s}(t_m) = \exp(-\hat{H}_{0s}(t_m))$.
    pub survival: Vec<f64>,
}

/// Fitted Cox Proportional Hazards regression model.
#[derive(Debug, Clone)]
pub struct CoxFit {
    /// Covariate names (length $p$).
    pub covariate_names: Vec<String>,
    /// Estimated log-hazard coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Model-based standard errors $\widehat{\operatorname{SE}}(\hat{\beta}_j)$ (length $p$).
    pub std_errors: Vec<f64>,
    /// Optional Lin-Wei robust sandwich standard errors (length $p$).
    pub robust_std_errors: Option<Vec<f64>>,
    /// Hazard ratios $\exp(\hat{\beta}_j)$ (length $p$).
    pub hazard_ratios: Vec<f64>,
    /// Lower $1-\alpha$ confidence bounds for hazard ratios (length $p$).
    pub hr_lower_ci: Vec<f64>,
    /// Upper $1-\alpha$ confidence bounds for hazard ratios (length $p$).
    pub hr_upper_ci: Vec<f64>,
    /// Per-covariate Wald $z$-statistics $\hat{\beta}_j / \widehat{\operatorname{SE}}_j$ (length $p$).
    pub z_scores: Vec<f64>,
    /// Per-covariate two-sided Wald $p$-values (length $p$).
    pub p_values: Vec<f64>,
    /// Model-based covariance matrix $\mathcal{I}(\hat{\beta})^{-1} \in \mathbb{R}^{p \times p}$.
    pub covariance: Matrix,
    /// Optional Lin-Wei robust sandwich covariance matrix $\in \mathbb{R}^{p \times p}$.
    pub robust_covariance: Option<Matrix>,
    /// Observed Fisher information matrix $\mathcal{I}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    pub information: Matrix,
    /// Partial log-likelihood at $\beta = 0$: $\ell(0)$.
    pub log_likelihood_null: f64,
    /// Partial log-likelihood at MLE $\hat{\beta}$: $\ell(\hat{\beta})$.
    pub log_likelihood: f64,
    /// Likelihood ratio test $2(\ell(\hat{\beta}) - \ell(0))$.
    pub lrt_test: ChiSquareTest,
    /// Global Wald test $\hat{\beta}^\top \widehat{V}^{-1} \hat{\beta}$.
    pub wald_test: ChiSquareTest,
    /// Global score test $U(0)^\top \mathcal{I}(0)^{-1} U(0)$.
    pub score_test: ChiSquareTest,
    /// Harrell's concordance index ($C$-index), if computed.
    pub concordance: Option<f64>,
    /// Estimated baseline cumulative hazards per stratum, if computed.
    pub baseline_hazards: Vec<BaselineHazardStratum>,
    /// Linear predictors $\hat{\eta}_i = x_i^\top \hat{\beta} + o_i$ (length $N$).
    pub linear_predictors: Vec<f64>,
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of observed events $D = \sum_i \delta_i$.
    pub n_events: usize,
    /// Number of strata $S$.
    pub n_strata: usize,
    /// Tie-handling method used.
    pub ties: TieHandling,
    /// Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Whether the optimizer satisfied all convergence tolerances.
    pub converged: bool,
}

/// Resolves worker thread count (`0` -> `available_parallelism`).
#[inline]
pub(crate) fn resolve_threads(n_threads: usize) -> usize {
    resolve_thread_count(n_threads)
}

/// Groups observation indices by stratum and sorts each stratum descending by time,
/// placing censored observations before events at identical times.
pub(crate) fn partition_and_sort_strata(data: &SurvivalData) -> Vec<(usize, Vec<usize>)> {
    let n = data.n_obs();
    let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    match &data.strata {
        Some(strata) => {
            for (idx, &s) in strata.iter().enumerate() {
                map.entry(s).or_default().push(idx);
            }
        }
        None => {
            map.insert(0, (0..n).collect());
        }
    }
    let mut out = Vec::with_capacity(map.len());
    for (s, mut indices) in map {
        indices.sort_unstable_by(|&a, &b| {
            data.times[b]
                .total_cmp(&data.times[a])
                .then_with(|| data.events[a].cmp(&data.events[b]))
                .then_with(|| a.cmp(&b))
        });
        out.push((s, indices));
    }
    out
}

#[derive(Clone, Copy)]
struct CoxTimeBlock {
    cens_start: usize,
    cens_end: usize,
    ev_start: usize,
    ev_end: usize,
}

#[derive(Clone, Copy)]
struct ChunkBound {
    b_start: usize,
    b_end: usize,
    obs_start: usize,
    obs_end: usize,
}

/// Cache-contiguous sorted stratum storage eliminating indirect gathers in Newton loops.
struct PreparedStratum {
    m: usize,
    p: usize,
    x_flat: Vec<f64>,
    weights: Option<Vec<f64>>,
    offsets: Option<Vec<f64>>,
    blocks: Vec<CoxTimeBlock>,
    chunks: Vec<ChunkBound>,
}

struct StratumBuildInput<'a> {
    indices: &'a [usize],
    times: &'a [f64],
    events: &'a [bool],
    x_std: &'a [f64],
    p: usize,
    weights: Option<&'a [f64]>,
    offsets: Option<&'a [f64]>,
    max_chunks: usize,
}

struct ChunkEvalInput<'a> {
    blocks: &'a [CoxTimeBlock],
    obs_base: usize,
    x_chunk: &'a [f64],
    weights_chunk: Option<&'a [f64]>,
    etas_chunk: &'a [f64],
    r_chunk: &'a [f64],
    max_eta: f64,
    p: usize,
    ties: TieHandling,
}

struct ChunkLlInput<'a> {
    blocks: &'a [CoxTimeBlock],
    obs_base: usize,
    weights_chunk: Option<&'a [f64]>,
    etas_chunk: &'a [f64],
    r_chunk: &'a [f64],
    max_eta: f64,
    init_s0: f64,
    ties: TieHandling,
}

impl PreparedStratum {
    fn build(inp: StratumBuildInput<'_>) -> Self {
        let StratumBuildInput {
            indices,
            times,
            events,
            x_std,
            p,
            weights,
            offsets,
            max_chunks,
        } = inp;
        let m = indices.len();
        let mut x_flat = vec![0.0; m * p];
        for (pos, &idx) in indices.iter().enumerate() {
            x_flat[pos * p..(pos + 1) * p].copy_from_slice(&x_std[idx * p..(idx + 1) * p]);
        }
        let w_sorted = weights.map(|ws| indices.iter().map(|&idx| ws[idx]).collect::<Vec<f64>>());
        let o_sorted = offsets.map(|os| indices.iter().map(|&idx| os[idx]).collect::<Vec<f64>>());

        let mut blocks = Vec::new();
        let mut pos = 0;
        while pos < m {
            let t = times[indices[pos]];
            let cens_start = pos;
            while pos < m && times[indices[pos]] == t && !events[indices[pos]] {
                pos += 1;
            }
            let cens_end = pos;
            let ev_start = pos;
            while pos < m && times[indices[pos]] == t && events[indices[pos]] {
                pos += 1;
            }
            let ev_end = pos;
            blocks.push(CoxTimeBlock {
                cens_start,
                cens_end,
                ev_start,
                ev_end,
            });
        }

        // Partition blocks into contiguous balanced chunks for within-stratum parallelism.
        let n_chunks = if max_chunks > 1 && m >= 8_192 && blocks.len() >= 2 {
            max_chunks.min(blocks.len())
        } else {
            1
        };
        let mut chunks = Vec::with_capacity(n_chunks);
        if n_chunks == 1 {
            chunks.push(ChunkBound {
                b_start: 0,
                b_end: blocks.len(),
                obs_start: 0,
                obs_end: m,
            });
        } else {
            let mut b_cur = 0usize;
            for c in 0..n_chunks {
                if b_cur >= blocks.len() {
                    break;
                }
                let target_obs = ((c + 1) * m) / n_chunks;
                let b_start = b_cur;
                let obs_start = blocks[b_start].cens_start;
                if c + 1 == n_chunks {
                    b_cur = blocks.len();
                } else {
                    while b_cur < blocks.len() && blocks[b_cur].ev_end < target_obs {
                        b_cur += 1;
                    }
                    if b_cur == b_start {
                        b_cur += 1;
                    }
                }
                let obs_end = blocks[b_cur - 1].ev_end;
                chunks.push(ChunkBound {
                    b_start,
                    b_end: b_cur,
                    obs_start,
                    obs_end,
                });
            }
        }

        Self {
            m,
            p,
            x_flat,
            weights: w_sorted,
            offsets: o_sorted,
            blocks,
            chunks,
        }
    }
}

/// Reusable per-worker scratch buffers (zero heap allocations inside Newton iterations).
struct WorkerScratch {
    max_eta: f64,
    ok: bool,
    chunk_s0: f64,
    chunk_s1: Vec<f64>,
    chunk_s2: Vec<f64>,
    init_s0: f64,
    init_s1: Vec<f64>,
    init_s2: Vec<f64>,
    s1: Vec<NeumaierSum>,
    s2: Vec<NeumaierSum>,
    s1_vals: Vec<f64>,
    s2_vals: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    sum_w_x: Vec<f64>,
    xbar: Vec<f64>,
    delta_x: Vec<f64>,
    score_acc: Vec<NeumaierSum>,
    info_acc: Vec<NeumaierSum>,
    ll_out: f64,
    score_out: Vec<f64>,
    info_out: Vec<f64>,
}

impl WorkerScratch {
    fn new(p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            max_eta: f64::NEG_INFINITY,
            ok: true,
            chunk_s0: 0.0,
            chunk_s1: vec![0.0; p],
            chunk_s2: vec![0.0; tri_len],
            init_s0: 0.0,
            init_s1: vec![0.0; p],
            init_s2: vec![0.0; tri_len],
            s1: vec![NeumaierSum::new(); p],
            s2: vec![NeumaierSum::new(); tri_len],
            s1_vals: vec![0.0; p],
            s2_vals: vec![0.0; tri_len],
            c1: vec![0.0; p],
            c2: vec![0.0; tri_len],
            d1: vec![0.0; p],
            d2: vec![0.0; tri_len],
            sum_w_x: vec![0.0; p],
            xbar: vec![0.0; p],
            delta_x: vec![0.0; p],
            score_acc: vec![NeumaierSum::new(); p],
            info_acc: vec![NeumaierSum::new(); tri_len],
            ll_out: 0.0,
            score_out: vec![0.0; p],
            info_out: vec![0.0; tri_len],
        }
    }
}

/// Reusable per-stratum evaluation workspace across all Newton-Raphson iterations.
struct StratumWorkspace {
    etas: Vec<f64>,
    r_vals: Vec<f64>,
    max_eta: f64,
    workers: Vec<WorkerScratch>,
    pref_s1: Vec<NeumaierSum>,
    pref_s2: Vec<NeumaierSum>,
    red_score: Vec<NeumaierSum>,
    red_info: Vec<NeumaierSum>,
    ll: f64,
    score: Vec<f64>,
    info_upper: Vec<f64>,
}

impl StratumWorkspace {
    fn new(m: usize, p: usize, n_chunks: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        let workers = (0..n_chunks.max(1))
            .map(|_| WorkerScratch::new(p))
            .collect();
        Self {
            etas: vec![0.0; m],
            r_vals: vec![0.0; m],
            max_eta: f64::NEG_INFINITY,
            workers,
            pref_s1: vec![NeumaierSum::new(); p],
            pref_s2: vec![NeumaierSum::new(); tri_len],
            red_score: vec![NeumaierSum::new(); p],
            red_info: vec![NeumaierSum::new(); tri_len],
            ll: 0.0,
            score: vec![0.0; p],
            info_upper: vec![0.0; tri_len],
        }
    }
}

#[inline]
fn compute_etas_slice(
    x_chunk: &[f64],
    offsets_chunk: Option<&[f64]>,
    beta: &[f64],
    p: usize,
    etas_out: &mut [f64],
) -> Option<f64> {
    let mut max_eta = f64::NEG_INFINITY;
    match offsets_chunk {
        Some(offs) => {
            for (i, (eta_slot, &off)) in etas_out.iter_mut().zip(offs.iter()).enumerate() {
                let row = &x_chunk[i * p..(i + 1) * p];
                let eta = off + dot_unrolled4(row, beta);
                if !eta.is_finite() {
                    return None;
                }
                if eta > max_eta {
                    max_eta = eta;
                }
                *eta_slot = eta;
            }
        }
        None => {
            for (i, eta_slot) in etas_out.iter_mut().enumerate() {
                let row = &x_chunk[i * p..(i + 1) * p];
                let eta = dot_unrolled4(row, beta);
                if !eta.is_finite() {
                    return None;
                }
                if eta > max_eta {
                    max_eta = eta;
                }
                *eta_slot = eta;
            }
        }
    }
    Some(max_eta)
}

fn eval_chunk_blocks_full(inp: &ChunkEvalInput<'_>, wb: &mut WorkerScratch) -> bool {
    let ChunkEvalInput {
        blocks,
        obs_base,
        x_chunk,
        weights_chunk,
        etas_chunk,
        r_chunk,
        max_eta,
        p,
        ties,
    } = *inp;
    let tri_len = p * (p + 1) / 2;

    let mut s0 = NeumaierSum::new();
    s0.add(wb.init_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_s1[j]);
        wb.s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_s2[k]);
        wb.s2[k] = acc;
    }

    let mut ll = NeumaierSum::new();
    wb.score_acc.fill(NeumaierSum::new());
    wb.info_acc.fill(NeumaierSum::new());

    for blk in blocks {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;

        // 1. Censored observations at time t enter risk set first (batched 64 rows for SIMD).
        let mut cur = c_start;
        while cur < c_end {
            let batch_end = (cur + 64).min(c_end);
            let mut c0 = 0.0;
            wb.c1.fill(0.0);
            wb.c2.fill(0.0);
            for pos in cur..batch_end {
                let r = r_chunk[pos];
                let row = &x_chunk[pos * p..(pos + 1) * p];
                c0 += r;
                axpy_unrolled4(&mut wb.c1, r, row);
                add_outer_upper_unrolled4(&mut wb.c2, r, row);
            }
            s0.add(c0);
            for j in 0..p {
                wb.s1[j].add(wb.c1[j]);
            }
            for k in 0..tri_len {
                wb.s2[k].add(wb.c2[k]);
            }
            cur = batch_end;
        }

        // 2. Event observations at time t.
        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        if e_start < e_end {
            let d_count = e_end - e_start;
            let mut w_ev = 0.0;
            let mut sum_w_eta_shifted = 0.0;
            let mut d0 = 0.0;
            wb.d1.fill(0.0);
            wb.d2.fill(0.0);
            wb.sum_w_x.fill(0.0);

            for pos in e_start..e_end {
                let w = weights_chunk.map_or(1.0, |ws| ws[pos]);
                let eta_shifted = etas_chunk[pos] - max_eta;
                let r = r_chunk[pos];
                let row = &x_chunk[pos * p..(pos + 1) * p];

                w_ev += w;
                sum_w_eta_shifted += w * eta_shifted;
                d0 += r;
                axpy_unrolled4(&mut wb.sum_w_x, w, row);
                axpy_unrolled4(&mut wb.d1, r, row);
                add_outer_upper_unrolled4(&mut wb.d2, r, row);
            }

            s0.add(d0);
            for j in 0..p {
                wb.s1[j].add(wb.d1[j]);
            }
            for k in 0..tri_len {
                wb.s2[k].add(wb.d2[k]);
            }

            let s0_val = s0.total();
            if !s0_val.is_finite() || s0_val <= 0.0 {
                return false;
            }

            if ties == TieHandling::Breslow || d_count == 1 {
                ll.add(sum_w_eta_shifted - w_ev * s0_val.ln());
                let inv_s0 = 1.0 / s0_val;
                for j in 0..p {
                    wb.xbar[j] = wb.s1[j].total() * inv_s0;
                    wb.score_acc[j].add(wb.sum_w_x[j] - w_ev * wb.xbar[j]);
                }
                let mut t_idx = 0usize;
                for j in 0..p {
                    let xbj = wb.xbar[j];
                    for k in j..p {
                        let cov_jk = wb.s2[t_idx].total() * inv_s0 - xbj * wb.xbar[k];
                        wb.info_acc[t_idx].add(w_ev * cov_jk);
                        t_idx += 1;
                    }
                }
            } else {
                // Exact Efron (1977) partial likelihood, score, and observed information.
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                ll.add(sum_w_eta_shifted);
                for j in 0..p {
                    wb.score_acc[j].add(wb.sum_w_x[j]);
                    wb.s1_vals[j] = wb.s1[j].total();
                }
                for k in 0..tri_len {
                    wb.s2_vals[k] = wb.s2[k].total();
                }

                let rho = d0 / s0_val;
                if d_count >= 3 && rho <= 0.5 {
                    // Exact centered algebraic reduction: O(d + p^2) instead of O(d * p^2).
                    // With psi_l = phi_l / (1 - phi_l * rho) >= 0 and delta = d1/s0 - rho * x_s,
                    // (s1 - phi_l * d1) / (s0 - phi_l * d0) = x_s - psi_l * delta.
                    let inv_s0 = 1.0 / s0_val;
                    let mut a0_sum = 0.0;
                    let mut a1_sum = 0.0;
                    let mut a2_sum = 0.0;
                    let mut ll_tie_corr = 0.0;
                    let ln_s0 = s0_val.ln();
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
                        let xs_j = wb.s1_vals[j] * inv_s0;
                        let del_j = wb.d1[j] * inv_s0 - rho * xs_j;
                        wb.xbar[j] = xs_j;
                        wb.delta_x[j] = del_j;
                        wb.score_acc[j].add(-w_bar * (d_f * xs_j - a1_sum * del_j));
                    }
                    let mut t_idx = 0usize;
                    for j in 0..p {
                        let xs_j = wb.xbar[j];
                        let del_j = wb.delta_x[j];
                        for k in j..p {
                            let xs_k = wb.xbar[k];
                            let del_k = wb.delta_x[k];
                            let first = c0 * wb.s2_vals[t_idx] - c1 * wb.d2[t_idx];
                            let second = d_f * xs_j * xs_k - a1_sum * (xs_j * del_k + del_j * xs_k)
                                + a2_sum * del_j * del_k;
                            wb.info_acc[t_idx].add(w_bar * (first - second));
                            t_idx += 1;
                        }
                    }
                } else {
                    for l in 0..d_count {
                        let phi = (l as f64) * inv_d;
                        let a0 = s0_val - phi * d0;
                        if !a0.is_finite() || a0 <= 0.0 {
                            return false;
                        }
                        ll.add(-w_bar * a0.ln());
                        let inv_a0 = 1.0 / a0;
                        for j in 0..p {
                            wb.xbar[j] = (wb.s1_vals[j] - phi * wb.d1[j]) * inv_a0;
                            wb.score_acc[j].add(-w_bar * wb.xbar[j]);
                        }
                        let mut t_idx = 0usize;
                        for j in 0..p {
                            let xbj = wb.xbar[j];
                            for k in j..p {
                                let a2_jk = wb.s2_vals[t_idx] - phi * wb.d2[t_idx];
                                wb.info_acc[t_idx].add(w_bar * (a2_jk * inv_a0 - xbj * wb.xbar[k]));
                                t_idx += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let ll_val = ll.total();
    if !ll_val.is_finite() {
        return false;
    }
    wb.ll_out = ll_val;
    for j in 0..p {
        let v = wb.score_acc[j].total();
        if !v.is_finite() {
            return false;
        }
        wb.score_out[j] = v;
    }
    for k in 0..tri_len {
        let v = wb.info_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        wb.info_out[k] = v;
    }
    true
}

fn eval_stratum_full_ws(
    stratum: &PreparedStratum,
    beta: &[f64],
    ties: TieHandling,
    ws: &mut StratumWorkspace,
) -> bool {
    let p = stratum.p;
    let tri_len = p * (p + 1) / 2;
    let n_chunks = stratum.chunks.len();

    if n_chunks == 1 {
        let Some(max_eta) = compute_etas_slice(
            &stratum.x_flat,
            stratum.offsets.as_deref(),
            beta,
            p,
            &mut ws.etas,
        ) else {
            return false;
        };
        ws.max_eta = max_eta;

        // Precompute shifted relative risks once per observation.
        match stratum.weights.as_deref() {
            Some(weights) => {
                for ((r_slot, &eta), &w) in
                    ws.r_vals.iter_mut().zip(ws.etas.iter()).zip(weights.iter())
                {
                    *r_slot = w * (eta - max_eta).exp();
                }
            }
            None => {
                for (r_slot, &eta) in ws.r_vals.iter_mut().zip(ws.etas.iter()) {
                    *r_slot = (eta - max_eta).exp();
                }
            }
        }

        let wb = &mut ws.workers[0];
        wb.init_s0 = 0.0;
        wb.init_s1.fill(0.0);
        wb.init_s2.fill(0.0);

        if !eval_chunk_blocks_full(
            &ChunkEvalInput {
                blocks: &stratum.blocks,
                obs_base: 0,
                x_chunk: &stratum.x_flat,
                weights_chunk: stratum.weights.as_deref(),
                etas_chunk: &ws.etas,
                r_chunk: &ws.r_vals,
                max_eta,
                p,
                ties,
            },
            wb,
        ) {
            return false;
        }
        ws.ll = wb.ll_out;
        ws.score.copy_from_slice(&wb.score_out);
        ws.info_upper.copy_from_slice(&wb.info_out);
        return true;
    }

    // Multi-core 2-phase block-prefix scan across contiguous chunks via std::thread::scope.
    // Phase 1: Parallel linear predictors + chunk max_eta.
    std::thread::scope(|scope| {
        let mut eta_rest = ws.etas.as_mut_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (eta_slice, next_eta) = eta_rest.split_at_mut(count);
            eta_rest = next_eta;
            let x_slice = &stratum.x_flat[chunk.obs_start * p..chunk.obs_end * p];
            let off_slice = stratum
                .offsets
                .as_deref()
                .map(|o| &o[chunk.obs_start..chunk.obs_end]);
            scope.spawn(move || {
                if let Some(m_eta) = compute_etas_slice(x_slice, off_slice, beta, p, eta_slice) {
                    wb.max_eta = m_eta;
                    wb.ok = true;
                } else {
                    wb.ok = false;
                }
            });
        }
    });

    let mut max_eta = f64::NEG_INFINITY;
    for wb in &ws.workers[..n_chunks] {
        if !wb.ok {
            return false;
        }
        if wb.max_eta > max_eta {
            max_eta = wb.max_eta;
        }
    }
    ws.max_eta = max_eta;

    // Phase 2: Parallel exp() + chunk risk-set totals (s0, s1, s2).
    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_mut_slice();
        let mut eta_rest = ws.etas.as_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (r_slice, next_r) = r_rest.split_at_mut(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            r_rest = next_r;
            eta_rest = next_eta;
            let x_slice = &stratum.x_flat[chunk.obs_start * p..chunk.obs_end * p];
            let w_slice = stratum
                .weights
                .as_deref()
                .map(|w| &w[chunk.obs_start..chunk.obs_end]);

            scope.spawn(move || {
                let mut s0 = NeumaierSum::new();
                wb.s1.fill(NeumaierSum::new());
                wb.s2.fill(NeumaierSum::new());

                let mut cur = 0usize;
                while cur < count {
                    let batch_end = (cur + 64).min(count);
                    let mut c0 = 0.0;
                    wb.c1.fill(0.0);
                    wb.c2.fill(0.0);
                    for pos in cur..batch_end {
                        let w = w_slice.map_or(1.0, |ws| ws[pos]);
                        let r = w * (eta_slice[pos] - max_eta).exp();
                        r_slice[pos] = r;
                        let row = &x_slice[pos * p..(pos + 1) * p];
                        c0 += r;
                        axpy_unrolled4(&mut wb.c1, r, row);
                        add_outer_upper_unrolled4(&mut wb.c2, r, row);
                    }
                    s0.add(c0);
                    for j in 0..p {
                        wb.s1[j].add(wb.c1[j]);
                    }
                    for k in 0..tri_len {
                        wb.s2[k].add(wb.c2[k]);
                    }
                    cur = batch_end;
                }
                wb.chunk_s0 = s0.total();
                for j in 0..p {
                    wb.chunk_s1[j] = wb.s1[j].total();
                }
                for k in 0..tri_len {
                    wb.chunk_s2[k] = wb.s2[k].total();
                }
            });
        }
    });

    // Deterministic serial prefix scan over the W chunks (< 1 microsecond, zero allocs).
    let mut pref_s0 = NeumaierSum::new();
    ws.pref_s1.fill(NeumaierSum::new());
    ws.pref_s2.fill(NeumaierSum::new());
    for wb in &mut ws.workers[..n_chunks] {
        wb.init_s0 = pref_s0.total();
        for j in 0..p {
            wb.init_s1[j] = ws.pref_s1[j].total();
            ws.pref_s1[j].add(wb.chunk_s1[j]);
        }
        for k in 0..tri_len {
            wb.init_s2[k] = ws.pref_s2[k].total();
            ws.pref_s2[k].add(wb.chunk_s2[k]);
        }
        pref_s0.add(wb.chunk_s0);
    }

    // Phase 3: Parallel chunk evaluation of partial log-likelihood, score, and information.
    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_slice();
        let mut eta_rest = ws.etas.as_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (r_slice, next_r) = r_rest.split_at(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            r_rest = next_r;
            eta_rest = next_eta;
            let blocks_slice = &stratum.blocks[chunk.b_start..chunk.b_end];
            let obs_base = chunk.obs_start;
            let x_slice = &stratum.x_flat[chunk.obs_start * p..chunk.obs_end * p];
            let w_slice = stratum
                .weights
                .as_deref()
                .map(|w| &w[chunk.obs_start..chunk.obs_end]);

            scope.spawn(move || {
                wb.ok = eval_chunk_blocks_full(
                    &ChunkEvalInput {
                        blocks: blocks_slice,
                        obs_base,
                        x_chunk: x_slice,
                        weights_chunk: w_slice,
                        etas_chunk: eta_slice,
                        r_chunk: r_slice,
                        max_eta,
                        p,
                        ties,
                    },
                    wb,
                );
            });
        }
    });

    // Deterministic chunk-order reduction (zero allocs).
    let mut ll_sum = NeumaierSum::new();
    ws.red_score.fill(NeumaierSum::new());
    ws.red_info.fill(NeumaierSum::new());
    for wb in &ws.workers[..n_chunks] {
        if !wb.ok {
            return false;
        }
        ll_sum.add(wb.ll_out);
        for j in 0..p {
            ws.red_score[j].add(wb.score_out[j]);
        }
        for k in 0..tri_len {
            ws.red_info[k].add(wb.info_out[k]);
        }
    }
    ws.ll = ll_sum.total();
    for j in 0..p {
        ws.score[j] = ws.red_score[j].total();
    }
    for k in 0..tri_len {
        ws.info_upper[k] = ws.red_info[k].total();
    }
    true
}

fn eval_chunk_blocks_ll(inp: &ChunkLlInput<'_>) -> Option<f64> {
    let ChunkLlInput {
        blocks,
        obs_base,
        weights_chunk,
        etas_chunk,
        r_chunk,
        max_eta,
        init_s0,
        ties,
    } = *inp;
    let mut s0 = NeumaierSum::new();
    s0.add(init_s0);
    let mut ll = NeumaierSum::new();

    for blk in blocks {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;
        let mut c0 = 0.0;
        for &r in &r_chunk[c_start..c_end] {
            c0 += r;
        }
        if c0 != 0.0 {
            s0.add(c0);
        }

        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        if e_start < e_end {
            let d_count = e_end - e_start;
            let mut w_ev = 0.0;
            let mut sum_w_eta_shifted = 0.0;
            let mut d0 = 0.0;
            for pos in e_start..e_end {
                let w = weights_chunk.map_or(1.0, |ws| ws[pos]);
                w_ev += w;
                sum_w_eta_shifted += w * (etas_chunk[pos] - max_eta);
                d0 += r_chunk[pos];
            }
            s0.add(d0);
            let s0_val = s0.total();
            if !s0_val.is_finite() || s0_val <= 0.0 {
                return None;
            }
            if ties == TieHandling::Breslow || d_count == 1 {
                ll.add(sum_w_eta_shifted - w_ev * s0_val.ln());
            } else {
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                ll.add(sum_w_eta_shifted);
                for l in 0..d_count {
                    let phi = (l as f64) * inv_d;
                    let a0 = s0_val - phi * d0;
                    if !a0.is_finite() || a0 <= 0.0 {
                        return None;
                    }
                    ll.add(-w_bar * a0.ln());
                }
            }
        }
    }

    let ll_val = ll.total();
    if ll_val.is_finite() {
        Some(ll_val)
    } else {
        None
    }
}

fn eval_stratum_ll_ws(
    stratum: &PreparedStratum,
    beta: &[f64],
    ties: TieHandling,
    ws: &mut StratumWorkspace,
) -> Option<f64> {
    let p = stratum.p;
    let n_chunks = stratum.chunks.len();

    if n_chunks == 1 {
        let max_eta = compute_etas_slice(
            &stratum.x_flat,
            stratum.offsets.as_deref(),
            beta,
            p,
            &mut ws.etas,
        )?;
        match stratum.weights.as_deref() {
            Some(weights) => {
                for ((r_slot, &eta), &w) in
                    ws.r_vals.iter_mut().zip(ws.etas.iter()).zip(weights.iter())
                {
                    *r_slot = w * (eta - max_eta).exp();
                }
            }
            None => {
                for (r_slot, &eta) in ws.r_vals.iter_mut().zip(ws.etas.iter()) {
                    *r_slot = (eta - max_eta).exp();
                }
            }
        }
        return eval_chunk_blocks_ll(&ChunkLlInput {
            blocks: &stratum.blocks,
            obs_base: 0,
            weights_chunk: stratum.weights.as_deref(),
            etas_chunk: &ws.etas,
            r_chunk: &ws.r_vals,
            max_eta,
            init_s0: 0.0,
            ties,
        });
    }

    // Parallel ll_only evaluation for large strata.
    std::thread::scope(|scope| {
        let mut eta_rest = ws.etas.as_mut_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (eta_slice, next_eta) = eta_rest.split_at_mut(count);
            eta_rest = next_eta;
            let x_slice = &stratum.x_flat[chunk.obs_start * p..chunk.obs_end * p];
            let off_slice = stratum
                .offsets
                .as_deref()
                .map(|o| &o[chunk.obs_start..chunk.obs_end]);
            scope.spawn(move || {
                if let Some(m_eta) = compute_etas_slice(x_slice, off_slice, beta, p, eta_slice) {
                    wb.max_eta = m_eta;
                    wb.ok = true;
                } else {
                    wb.ok = false;
                }
            });
        }
    });

    let mut max_eta = f64::NEG_INFINITY;
    for wb in &ws.workers[..n_chunks] {
        if !wb.ok {
            return None;
        }
        if wb.max_eta > max_eta {
            max_eta = wb.max_eta;
        }
    }

    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_mut_slice();
        let mut eta_rest = ws.etas.as_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (r_slice, next_r) = r_rest.split_at_mut(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            r_rest = next_r;
            eta_rest = next_eta;
            let w_slice = stratum
                .weights
                .as_deref()
                .map(|w| &w[chunk.obs_start..chunk.obs_end]);
            scope.spawn(move || {
                let mut s0 = NeumaierSum::new();
                for pos in 0..count {
                    let w = w_slice.map_or(1.0, |ws| ws[pos]);
                    let r = w * (eta_slice[pos] - max_eta).exp();
                    r_slice[pos] = r;
                    s0.add(r);
                }
                wb.chunk_s0 = s0.total();
            });
        }
    });

    let mut pref_s0 = NeumaierSum::new();
    for wb in &mut ws.workers[..n_chunks] {
        wb.init_s0 = pref_s0.total();
        pref_s0.add(wb.chunk_s0);
    }

    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_slice();
        let mut eta_rest = ws.etas.as_slice();
        for (chunk, wb) in stratum.chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (r_slice, next_r) = r_rest.split_at(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            r_rest = next_r;
            eta_rest = next_eta;
            let blocks_slice = &stratum.blocks[chunk.b_start..chunk.b_end];
            let obs_base = chunk.obs_start;
            let w_slice = stratum
                .weights
                .as_deref()
                .map(|w| &w[chunk.obs_start..chunk.obs_end]);
            scope.spawn(move || {
                if let Some(ll_c) = eval_chunk_blocks_ll(&ChunkLlInput {
                    blocks: blocks_slice,
                    obs_base,
                    weights_chunk: w_slice,
                    etas_chunk: eta_slice,
                    r_chunk: r_slice,
                    max_eta,
                    init_s0: wb.init_s0,
                    ties,
                }) {
                    wb.ll_out = ll_c;
                    wb.ok = true;
                } else {
                    wb.ok = false;
                }
            });
        }
    });

    let mut total_ll = NeumaierSum::new();
    for wb in &ws.workers[..n_chunks] {
        if !wb.ok {
            return None;
        }
        total_ll.add(wb.ll_out);
    }
    let val = total_ll.total();
    if val.is_finite() {
        Some(val)
    } else {
        None
    }
}

fn eval_all_strata_full_ws(
    prepared: &[PreparedStratum],
    workspaces: &mut [StratumWorkspace],
    p: usize,
    beta: &[f64],
    ties: TieHandling,
    n_obs: usize,
    workers: usize,
) -> Option<(f64, Vec<f64>, Matrix)> {
    let tri_len = p * (p + 1) / 2;
    let use_stratum_parallel = prepared.len() >= 2 && n_obs >= 2048 && workers > 1;

    let all_ok = if use_stratum_parallel {
        let active_workers = workers.min(prepared.len()).max(1);
        let chunk_size = prepared.len().div_ceil(active_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active_workers);
            for (p_chunk, ws_chunk) in prepared
                .chunks(chunk_size)
                .zip(workspaces.chunks_mut(chunk_size))
            {
                handles.push(scope.spawn(move || {
                    let mut ok = true;
                    for (st, ws) in p_chunk.iter().zip(ws_chunk.iter_mut()) {
                        if !eval_stratum_full_ws(st, beta, ties, ws) {
                            ok = false;
                            break;
                        }
                    }
                    ok
                }));
            }
            handles.into_iter().all(|h| h.join().unwrap_or(false))
        })
    } else {
        let mut ok = true;
        for (st, ws) in prepared.iter().zip(workspaces.iter_mut()) {
            if !eval_stratum_full_ws(st, beta, ties, ws) {
                ok = false;
                break;
            }
        }
        ok
    };

    if !all_ok {
        return None;
    }

    let mut total_ll = NeumaierSum::new();
    let mut total_score = vec![NeumaierSum::new(); p];
    let mut total_info = vec![NeumaierSum::new(); tri_len];

    for ws in workspaces.iter() {
        total_ll.add(ws.ll);
        for j in 0..p {
            total_score[j].add(ws.score[j]);
        }
        for k in 0..tri_len {
            total_info[k].add(ws.info_upper[k]);
        }
    }

    let score: Vec<f64> = total_score.into_iter().map(NeumaierSum::total).collect();
    let upper: Vec<f64> = total_info.into_iter().map(NeumaierSum::total).collect();
    let info = Matrix::from_symmetric_upper(p, &upper).ok()?;
    Some((total_ll.total(), score, info))
}

fn eval_all_strata_ll_ws(
    prepared: &[PreparedStratum],
    workspaces: &mut [StratumWorkspace],
    beta: &[f64],
    ties: TieHandling,
) -> Option<f64> {
    let mut total = NeumaierSum::new();
    for (st, ws) in prepared.iter().zip(workspaces.iter_mut()) {
        let ll = eval_stratum_ll_ws(st, beta, ties, ws)?;
        total.add(ll);
    }
    Some(total.total())
}

fn compute_baseline_hazards_prepared(
    strata: &[(usize, Vec<usize>)],
    prepared: &[PreparedStratum],
    workspaces: &[StratumWorkspace],
    data: &SurvivalData,
    mean_shift: f64,
    ties: TieHandling,
) -> Vec<BaselineHazardStratum> {
    let mut out = Vec::with_capacity(strata.len());

    for ((stratum_id, indices), (prep, ws)) in
        strata.iter().zip(prepared.iter().zip(workspaces.iter()))
    {
        // eta_orig = eta_std + dot(means, coefficients), so exp(eta_orig - max_orig) == exp(eta_std - max_std)
        // and ws.r_vals already holds exact w_i * exp(eta_orig - max_orig) in contiguous sorted order.
        let max_eta_orig = ws.max_eta + mean_shift;
        let inv_shift = (-max_eta_orig).exp();
        let use_mul = inv_shift.is_finite() && inv_shift > 0.0;
        let weights = prep.weights.as_deref();
        let r_vals = &ws.r_vals;

        let mut s0 = NeumaierSum::new();
        let mut rev_times = Vec::with_capacity(prep.blocks.len());
        let mut rev_jumps = Vec::with_capacity(prep.blocks.len());

        for blk in &prep.blocks {
            let mut c0 = 0.0;
            for &r in &r_vals[blk.cens_start..blk.cens_end] {
                c0 += r;
            }
            if c0 != 0.0 {
                s0.add(c0);
            }
            if blk.ev_start < blk.ev_end {
                let d_count = blk.ev_end - blk.ev_start;
                let mut w_ev = 0.0;
                let mut d0 = 0.0;
                for pos in blk.ev_start..blk.ev_end {
                    let w = weights.map_or(1.0, |ws| ws[pos]);
                    w_ev += w;
                    d0 += r_vals[pos];
                }
                s0.add(d0);
                let s0_val = s0.total();
                let jump = if ties == TieHandling::Breslow || d_count == 1 {
                    if s0_val <= 0.0 {
                        0.0
                    } else if use_mul {
                        (w_ev / s0_val) * inv_shift
                    } else if w_ev > 0.0 {
                        (w_ev.ln() - s0_val.ln() - max_eta_orig).exp()
                    } else {
                        0.0
                    }
                } else {
                    let inv_d = 1.0 / (d_count as f64);
                    let w_bar = w_ev * inv_d;
                    let mut sum = 0.0;
                    for l in 0..d_count {
                        let phi = (l as f64) * inv_d;
                        let a0 = s0_val - phi * d0;
                        if a0 > 0.0 {
                            if use_mul {
                                sum += (w_bar / a0) * inv_shift;
                            } else if w_bar > 0.0 {
                                sum += (w_bar.ln() - a0.ln() - max_eta_orig).exp();
                            }
                        }
                    }
                    sum
                };
                rev_times.push(data.times[indices[blk.ev_start]]);
                rev_jumps.push(jump);
            }
        }

        rev_times.reverse();
        rev_jumps.reverse();

        let mut cum_acc = NeumaierSum::new();
        let mut cum_hazard = Vec::with_capacity(rev_times.len());
        let mut survival = Vec::with_capacity(rev_times.len());
        for &jump in &rev_jumps {
            cum_acc.add(jump);
            let h = cum_acc.total();
            cum_hazard.push(h);
            survival.push((-h).exp());
        }

        out.push(BaselineHazardStratum {
            stratum: *stratum_id,
            times: rev_times,
            cum_hazard,
            survival,
        });
    }
    out
}

fn compute_baseline_hazards(
    strata: &[(usize, Vec<usize>)],
    data: &SurvivalData,
    linear_predictors: &[f64],
    ties: TieHandling,
) -> Vec<BaselineHazardStratum> {
    let weights = data.weights.as_deref();
    let mut out = Vec::with_capacity(strata.len());

    for (stratum_id, indices) in strata {
        let m = indices.len();
        let mut max_eta = f64::NEG_INFINITY;
        for &idx in indices {
            if linear_predictors[idx] > max_eta {
                max_eta = linear_predictors[idx];
            }
        }
        let inv_shift = (-max_eta).exp();
        let use_mul = inv_shift.is_finite() && inv_shift > 0.0;

        let mut s0 = NeumaierSum::new();
        let mut rev_times = Vec::new();
        let mut rev_jumps = Vec::new();

        let mut pos = 0;
        while pos < m {
            let t = data.times[indices[pos]];
            while pos < m && data.times[indices[pos]] == t && !data.events[indices[pos]] {
                let idx = indices[pos];
                let w = weights.map_or(1.0, |ws| ws[idx]);
                s0.add(w * (linear_predictors[idx] - max_eta).exp());
                pos += 1;
            }
            let mut d_count = 0usize;
            let mut w_ev = 0.0;
            let mut d0 = 0.0;
            while pos < m && data.times[indices[pos]] == t && data.events[indices[pos]] {
                let idx = indices[pos];
                let w = weights.map_or(1.0, |ws| ws[idx]);
                d_count += 1;
                w_ev += w;
                d0 += w * (linear_predictors[idx] - max_eta).exp();
                pos += 1;
            }
            if d_count > 0 {
                s0.add(d0);
                let s0_val = s0.total();
                let jump = if ties == TieHandling::Breslow || d_count == 1 {
                    if s0_val <= 0.0 {
                        0.0
                    } else if use_mul {
                        (w_ev / s0_val) * inv_shift
                    } else if w_ev > 0.0 {
                        (w_ev.ln() - s0_val.ln() - max_eta).exp()
                    } else {
                        0.0
                    }
                } else {
                    let inv_d = 1.0 / (d_count as f64);
                    let w_bar = w_ev * inv_d;
                    let mut sum = 0.0;
                    for l in 0..d_count {
                        let phi = (l as f64) * inv_d;
                        let a0 = s0_val - phi * d0;
                        if a0 > 0.0 {
                            if use_mul {
                                sum += (w_bar / a0) * inv_shift;
                            } else if w_bar > 0.0 {
                                sum += (w_bar.ln() - a0.ln() - max_eta).exp();
                            }
                        }
                    }
                    sum
                };
                rev_times.push(t);
                rev_jumps.push(jump);
            }
        }

        rev_times.reverse();
        rev_jumps.reverse();

        let mut cum_acc = NeumaierSum::new();
        let mut cum_hazard = Vec::with_capacity(rev_times.len());
        let mut survival = Vec::with_capacity(rev_times.len());
        for &jump in &rev_jumps {
            cum_acc.add(jump);
            let h = cum_acc.total();
            cum_hazard.push(h);
            survival.push((-h).exp());
        }

        out.push(BaselineHazardStratum {
            stratum: *stratum_id,
            times: rev_times,
            cum_hazard,
            survival,
        });
    }
    out
}

/// Computes the Lin-Wei (1989) robust sandwich covariance $\mathcal{I}^{-1} B \mathcal{I}^{-1}$
/// in $O(N p^2)$ using standardized covariates (eliminating catastrophic cancellation on
/// large-mean predictors), flat contiguous buffers, and exact Breslow/Efron score residuals.
fn compute_robust_covariance(
    strata: &[(usize, Vec<usize>)],
    data: &SurvivalData,
    x_mat: &Matrix,
    linear_predictors: &[f64],
    cov_model: &Matrix,
    ties: TieHandling,
) -> Result<Matrix> {
    let p = x_mat.ncols();
    let tri_len = p * (p + 1) / 2;
    let x_data = x_mat.as_slice();
    let weights = data.weights.as_deref();
    let mut meat_upper = vec![NeumaierSum::new(); tri_len];

    // Flat reusable per-stratum buffers (zero per-event-block heap allocations).
    let mut s1 = vec![NeumaierSum::new(); p];
    let mut s1_vals = vec![0.0; p];
    let mut c1 = vec![0.0; p];
    let mut d1 = vec![0.0; p];
    let mut xbar_tmp = vec![0.0; p];
    let mut g_full_tmp = vec![0.0; p];
    let mut g_ev_tmp = vec![0.0; p];
    let mut u_i = vec![0.0; p];
    let mut g_prev = vec![0.0; p];
    let mut batch_meat = vec![0.0; tri_len];

    let mut blk_times: Vec<f64> = Vec::new();
    let mut blk_h_full: Vec<f64> = Vec::new();
    let mut blk_h_ev: Vec<f64> = Vec::new();
    let mut blk_xbar_flat: Vec<f64> = Vec::new();
    let mut blk_g_full_flat: Vec<f64> = Vec::new();
    let mut blk_g_ev_flat: Vec<f64> = Vec::new();

    for (_, indices_desc) in strata {
        let m = indices_desc.len();
        let mut max_eta = f64::NEG_INFINITY;
        for &idx in indices_desc {
            if linear_predictors[idx] > max_eta {
                max_eta = linear_predictors[idx];
            }
        }

        let mut s0 = NeumaierSum::new();
        s1.fill(NeumaierSum::new());
        blk_times.clear();
        blk_h_full.clear();
        blk_h_ev.clear();
        blk_xbar_flat.clear();
        blk_g_full_flat.clear();
        blk_g_ev_flat.clear();

        let mut pos = 0;
        while pos < m {
            let t = data.times[indices_desc[pos]];
            let cens_start = pos;
            while pos < m && data.times[indices_desc[pos]] == t && !data.events[indices_desc[pos]] {
                pos += 1;
            }
            if pos > cens_start {
                let mut cur = cens_start;
                while cur < pos {
                    let batch_end = (cur + 64).min(pos);
                    let mut c0 = 0.0;
                    c1.fill(0.0);
                    for &idx in &indices_desc[cur..batch_end] {
                        let w = weights.map_or(1.0, |ws| ws[idx]);
                        let r = w * (linear_predictors[idx] - max_eta).exp();
                        let row = &x_data[idx * p..(idx + 1) * p];
                        c0 += r;
                        axpy_unrolled4(&mut c1, r, row);
                    }
                    s0.add(c0);
                    for j in 0..p {
                        s1[j].add(c1[j]);
                    }
                    cur = batch_end;
                }
            }

            if pos < m && data.times[indices_desc[pos]] == t && data.events[indices_desc[pos]] {
                let mut d_count = 0usize;
                let mut w_ev = 0.0;
                let mut d0 = 0.0;
                d1.fill(0.0);
                while pos < m
                    && data.times[indices_desc[pos]] == t
                    && data.events[indices_desc[pos]]
                {
                    let idx = indices_desc[pos];
                    let w = weights.map_or(1.0, |ws| ws[idx]);
                    let r = w * (linear_predictors[idx] - max_eta).exp();
                    let row = &x_data[idx * p..(idx + 1) * p];
                    d_count += 1;
                    w_ev += w;
                    d0 += r;
                    axpy_unrolled4(&mut d1, r, row);
                    pos += 1;
                }
                s0.add(d0);
                for j in 0..p {
                    s1[j].add(d1[j]);
                    s1_vals[j] = s1[j].total();
                }
                let s0_val = s0.total();

                blk_times.push(t);
                if ties == TieHandling::Breslow || d_count == 1 {
                    if s0_val > 0.0 {
                        let h = w_ev / s0_val;
                        let inv_s0 = 1.0 / s0_val;
                        for j in 0..p {
                            let xb = s1_vals[j] * inv_s0;
                            xbar_tmp[j] = xb;
                            let gj = h * xb;
                            g_full_tmp[j] = gj;
                            g_ev_tmp[j] = gj;
                        }
                        blk_h_full.push(h);
                        blk_h_ev.push(h);
                    } else {
                        xbar_tmp.fill(0.0);
                        g_full_tmp.fill(0.0);
                        g_ev_tmp.fill(0.0);
                        blk_h_full.push(0.0);
                        blk_h_ev.push(0.0);
                    }
                } else {
                    let inv_d = 1.0 / (d_count as f64);
                    let w_bar = w_ev * inv_d;
                    let mut h_full = 0.0;
                    let mut h_ev = 0.0;
                    xbar_tmp.fill(0.0);
                    g_full_tmp.fill(0.0);
                    g_ev_tmp.fill(0.0);
                    for l in 0..d_count {
                        let phi = (l as f64) * inv_d;
                        let a0 = s0_val - phi * d0;
                        if a0 <= 0.0 {
                            continue;
                        }
                        let inv_a0 = 1.0 / a0;
                        let h_l = w_bar * inv_a0;
                        let ev_wt = 1.0 - phi;
                        h_full += h_l;
                        h_ev += ev_wt * h_l;
                        for j in 0..p {
                            let xb_l = (s1_vals[j] - phi * d1[j]) * inv_a0;
                            xbar_tmp[j] += xb_l * inv_d;
                            g_full_tmp[j] += h_l * xb_l;
                            g_ev_tmp[j] += ev_wt * h_l * xb_l;
                        }
                    }
                    blk_h_full.push(h_full);
                    blk_h_ev.push(h_ev);
                }
                blk_xbar_flat.extend_from_slice(&xbar_tmp);
                blk_g_full_flat.extend_from_slice(&g_full_tmp);
                blk_g_ev_flat.extend_from_slice(&g_ev_tmp);
            }
        }

        // Forward sweep (ascending time): blocks were recorded in descending time order,
        // so read them in reverse index order without reversing flat buffers.
        let n_blk = blk_times.len();
        let mut blk_rev = n_blk;
        let mut cum_h_strict = NeumaierSum::new();
        let mut cum_g_strict = vec![NeumaierSum::new(); p];
        let mut batch_count = 0usize;
        batch_meat.fill(0.0);

        let mut rev_pos = m;
        while rev_pos > 0 {
            let t = data.times[indices_desc[rev_pos - 1]];
            let mut block_start = rev_pos;
            while block_start > 0 && data.times[indices_desc[block_start - 1]] == t {
                block_start -= 1;
            }

            let matched = if blk_rev > 0 && blk_times[blk_rev - 1] == t {
                Some(blk_rev - 1)
            } else {
                None
            };

            let h_prev = cum_h_strict.total();
            for j in 0..p {
                g_prev[j] = cum_g_strict[j].total();
            }

            for &idx in &indices_desc[block_start..rev_pos] {
                let w = weights.map_or(1.0, |ws| ws[idx]);
                let r_unit = (linear_predictors[idx] - max_eta).exp();
                let row = &x_data[idx * p..(idx + 1) * p];

                if data.events[idx] {
                    if let Some(b) = matched {
                        let off = b * p;
                        let h_tot = h_prev + blk_h_ev[b];
                        for j in 0..p {
                            let g_tot = g_prev[j] + blk_g_ev_flat[off + j];
                            u_i[j] = (row[j] - blk_xbar_flat[off + j])
                                - r_unit * (row[j] * h_tot - g_tot);
                        }
                    } else {
                        u_i.fill(0.0);
                    }
                } else if let Some(b) = matched {
                    let off = b * p;
                    let h_tot = h_prev + blk_h_full[b];
                    for j in 0..p {
                        let g_tot = g_prev[j] + blk_g_full_flat[off + j];
                        u_i[j] = -r_unit * (row[j] * h_tot - g_tot);
                    }
                } else {
                    for j in 0..p {
                        u_i[j] = -r_unit * (row[j] * h_prev - g_prev[j]);
                    }
                }

                add_outer_upper_unrolled4(&mut batch_meat, w * w, &u_i);
                batch_count += 1;
                if batch_count == 64 {
                    for k in 0..tri_len {
                        meat_upper[k].add(batch_meat[k]);
                    }
                    batch_meat.fill(0.0);
                    batch_count = 0;
                }
            }

            if let Some(b) = matched {
                let off = b * p;
                cum_h_strict.add(blk_h_full[b]);
                for j in 0..p {
                    cum_g_strict[j].add(blk_g_full_flat[off + j]);
                }
                blk_rev -= 1;
            }
            rev_pos = block_start;
        }
        if batch_count > 0 {
            for k in 0..tri_len {
                meat_upper[k].add(batch_meat[k]);
            }
        }
    }

    let meat_vals: Vec<f64> = meat_upper.into_iter().map(NeumaierSum::total).collect();
    let meat = Matrix::from_symmetric_upper(p, &meat_vals)?;
    let mut robust = cov_model.matmul(&meat)?.matmul(cov_model)?;
    robust.symmetrize()?;
    Ok(robust)
}

/// Fenwick tree (Binary Indexed Tree) for $O(N \log N)$ Harrell concordance index.
struct FenwickTree {
    tree: Vec<f64>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0.0; size + 1],
        }
    }

    #[inline]
    fn add(&mut self, mut idx: usize, delta: f64) {
        let len = self.tree.len();
        while idx < len {
            self.tree[idx] += delta;
            idx += idx.isolate_lowest_one();
        }
    }

    #[inline]
    fn prefix_sum(&self, mut idx: usize) -> f64 {
        let mut acc = 0.0;
        while idx > 0 {
            acc += self.tree[idx];
            idx -= idx.isolate_lowest_one();
        }
        acc
    }
}

/// Computes Harrell's concordance index ($C$-index) within strata in $O(N \log N)$.
pub(crate) fn compute_concordance(
    strata: &[(usize, Vec<usize>)],
    data: &SurvivalData,
    linear_predictors: &[f64],
) -> Option<f64> {
    let weights = data.weights.as_deref();
    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();
    let mut ev_ranks: Vec<(usize, f64)> = Vec::new();
    let mut lp_pairs: Vec<(f64, usize)> = Vec::new();
    let mut ranks: Vec<usize> = Vec::new();

    for (_, indices_desc) in strata {
        let m = indices_desc.len();
        if m < 2 {
            continue;
        }

        // Contiguous (lp, pos) pack eliminates double-indirection cache misses during sort.
        lp_pairs.clear();
        lp_pairs.reserve(m.saturating_sub(lp_pairs.capacity()));
        for (local_pos, &orig_idx) in indices_desc.iter().enumerate() {
            lp_pairs.push((linear_predictors[orig_idx], local_pos));
        }
        lp_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        ranks.resize(m, 0);
        let mut cur_rank = 1usize;
        ranks[lp_pairs[0].1] = 1;
        let mut prev_lp = lp_pairs[0].0;
        for &(lp_val, local_pos) in &lp_pairs[1..] {
            if lp_val != prev_lp {
                cur_rank += 1;
                prev_lp = lp_val;
            }
            ranks[local_pos] = cur_rank;
        }

        let mut bit = FenwickTree::new(cur_rank);
        let mut total_in_tree = 0.0;

        let mut pos = 0;
        while pos < m {
            let t = data.times[indices_desc[pos]];

            // Censored observations at t are comparable with events at t.
            while pos < m && data.times[indices_desc[pos]] == t && !data.events[indices_desc[pos]] {
                let idx = indices_desc[pos];
                let w = weights.map_or(1.0, |ws| ws[idx]);
                bit.add(ranks[pos], w);
                total_in_tree += w;
                pos += 1;
            }

            // Score all events at t against observations already in tree (T_j > t or T_j == t censored).
            ev_ranks.clear();
            while pos < m && data.times[indices_desc[pos]] == t && data.events[indices_desc[pos]] {
                let idx = indices_desc[pos];
                let w = weights.map_or(1.0, |ws| ws[idx]);
                let rank = ranks[pos];
                let less_w = bit.prefix_sum(rank - 1);
                let leq_w = bit.prefix_sum(rank);
                let tie_w = (leq_w - less_w).max(0.0);

                num.add(w * (less_w + 0.5 * tie_w));
                den.add(w * total_in_tree);
                ev_ranks.push((rank, w));
                pos += 1;
            }

            // Insert events at t into tree only after scoring all events at t (reusing computed ranks).
            for &(rank, w) in &ev_ranks {
                bit.add(rank, w);
                total_in_tree += w;
            }
        }
    }

    let denom = den.total();
    if denom > 0.0 {
        Some((num.total() / denom).clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Fits a Cox Proportional Hazards model via Newton-Raphson partial likelihood MLE.
pub fn fit_coxph(data: &SurvivalData, config: &CoxConfig) -> Result<CoxFit> {
    data.validate()?;
    let x = data
        .covariates
        .as_ref()
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "Cox PH regression requires a covariate design matrix".to_string(),
        })?;
    let p = x.ncols();
    if p == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "covariate matrix must have at least 1 column".to_string(),
        });
    }
    let n_events = data.n_events();
    if n_events == 0 {
        return Err(CoxphError::NoEvents {
            context: "fit_coxph".to_string(),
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
    let std_x = standardize_columns_strict_parallel(x, &data.covariate_names, workers)?;
    let x_std_slice = std_x.matrix.as_slice();
    let scales = &std_x.scales;
    let strata = partition_and_sort_strata(data);

    // Within-stratum chunk parallelism is enabled when there are fewer strata than workers.
    let per_stratum_chunks = if strata.len() == 1 {
        workers
    } else if workers > strata.len() {
        (workers / strata.len()).max(1)
    } else {
        1
    };

    let prepared: Vec<PreparedStratum> = strata
        .iter()
        .map(|(_, idxs)| {
            PreparedStratum::build(StratumBuildInput {
                indices: idxs,
                times: &data.times,
                events: &data.events,
                x_std: x_std_slice,
                p,
                weights: data.weights.as_deref(),
                offsets: data.offsets.as_deref(),
                max_chunks: per_stratum_chunks,
            })
        })
        .collect();
    let mut workspaces: Vec<StratumWorkspace> = prepared
        .iter()
        .map(|st| StratumWorkspace::new(st.m, p, st.chunks.len()))
        .collect();

    // Evaluate null model (beta = 0) for log_likelihood_null and global score test.
    let zero_beta = vec![0.0; p];
    let (ll_null, score_null, info_null) = eval_all_strata_full_ws(
        &prepared,
        &mut workspaces,
        p,
        &zero_beta,
        config.ties,
        n,
        workers,
    )
    .ok_or_else(|| CoxphError::SingularMatrix {
        context: "fit_coxph (null evaluation)".to_string(),
        min_pivot: 0.0,
    })?;

    let score_stat = {
        let inv_u = solve_spd_or_pivoted(&info_null, &score_null, config.singular_tol)?;
        dot_unrolled4(&score_null, &inv_u).max(0.0)
    };
    let score_test = ChiSquareTest {
        statistic: score_stat,
        df: p,
        p_value: chi2_sf(score_stat, p)?,
    };

    // Initialize standardized parameter vector.
    let mut beta_std = match &config.init_beta {
        Some(init) => init
            .iter()
            .zip(scales.iter())
            .map(|(&b, &s)| b * s)
            .collect::<Vec<f64>>(),
        None => vec![0.0; p],
    };

    let (mut ll, mut score, mut info) = if config.init_beta.is_none() {
        (ll_null, score_null, info_null)
    } else {
        eval_all_strata_full_ws(
            &prepared,
            &mut workspaces,
            p,
            &beta_std,
            config.ties,
            n,
            workers,
        )
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "init_beta".to_string(),
            reason: "initial parameter vector produced non-finite likelihood".to_string(),
        })?
    };

    let mut iterations = 0usize;
    let mut converged = false;
    let mut ws_matches_beta = true;
    let mut last_delta = f64::INFINITY;
    let mut candidate = vec![0.0; p];

    for iter in 1..=config.max_iter {
        iterations = iter;
        let (delta, damping) = solve_spd_damped(&info, &score, config.singular_tol)?;

        // Optimistic full Newton step (alpha = 1.0): evaluates (ll, score, info) in a single pass.
        let mut alpha_step = 1.0;
        for j in 0..p {
            candidate[j] = beta_std[j] + delta[j];
        }

        let mut next_full = eval_all_strata_full_ws(
            &prepared,
            &mut workspaces,
            p,
            &candidate,
            config.ties,
            n,
            workers,
        );
        let mut accepted = match &next_full {
            Some((next_ll, _, _)) => *next_ll >= ll - 1e-13 * (1.0 + ll.abs()),
            None => false,
        };

        if !accepted {
            // Backtracking step-halving using lightweight ll-only evaluation.
            alpha_step = 0.5;
            for _ in 1..=config.max_step_halvings {
                for j in 0..p {
                    candidate[j] = beta_std[j] + alpha_step * delta[j];
                }
                if let Some(next_ll) =
                    eval_all_strata_ll_ws(&prepared, &mut workspaces, &candidate, config.ties)
                {
                    if next_ll >= ll - 1e-13 * (1.0 + ll.abs()) {
                        next_full = eval_all_strata_full_ws(
                            &prepared,
                            &mut workspaces,
                            p,
                            &candidate,
                            config.ties,
                            n,
                            workers,
                        );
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
                method: "fit_coxph".to_string(),
                iterations,
                last_delta,
            });
        }

        let Some((new_ll, new_score, new_info)) = next_full else {
            return Err(CoxphError::ConvergenceFailed {
                method: "fit_coxph".to_string(),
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
        info = new_info;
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
            method: "fit_coxph".to_string(),
            iterations,
            last_delta,
        });
    }

    // Invert standardized information matrix, then map back to original covariate scale.
    let cov_std = invert_symmetric(&info, config.singular_tol)?;
    let mut coefficients = vec![0.0; p];
    let mut information = Matrix::zeros(p, p);
    let mut covariance = Matrix::zeros(p, p);

    for j in 0..p {
        coefficients[j] = beta_std[j] / scales[j];
        for k in 0..p {
            let info_std_jk = info.get(j, k).unwrap_or(0.0);
            let cov_std_jk = cov_std.get(j, k).unwrap_or(0.0);
            information.set(j, k, info_std_jk * scales[j] * scales[k])?;
            covariance.set(j, k, cov_std_jk / (scales[j] * scales[k]))?;
        }
    }
    information.symmetrize()?;
    covariance.symmetrize()?;

    let mut std_errors = Vec::with_capacity(p);
    for j in 0..p {
        let v = covariance.get(j, j).unwrap_or(0.0);
        if !v.is_finite() || v < 0.0 {
            return Err(CoxphError::SingularMatrix {
                context: "fit_coxph (negative variance diagonal)".to_string(),
                min_pivot: v,
            });
        }
        std_errors.push(v.sqrt());
    }

    // Linear predictors on original scale: x_i^T beta_hat + offset_i (4x-unrolled).
    let x_orig_slice = x.as_slice();
    let offsets = data.offsets.as_deref();
    let mut linear_predictors = vec![0.0; n];
    if workers > 1 && n >= 16_384 {
        let chunk_rows = n.div_ceil(workers);
        let coef_ref = &coefficients;
        std::thread::scope(|scope| {
            let mut row_start = 0usize;
            for lp_chunk in linear_predictors.chunks_mut(chunk_rows) {
                let count = lp_chunk.len();
                let x_slice = &x_orig_slice[row_start * p..(row_start + count) * p];
                let off_slice = offsets.map(|o| &o[row_start..row_start + count]);
                scope.spawn(move || {
                    for (i, lp_slot) in lp_chunk.iter_mut().enumerate() {
                        let row = &x_slice[i * p..(i + 1) * p];
                        *lp_slot = off_slice.map_or(0.0, |o| o[i]) + dot_unrolled4(row, coef_ref);
                    }
                });
                row_start += count;
            }
        });
    } else {
        for (i, lp_slot) in linear_predictors.iter_mut().enumerate() {
            let row = &x_orig_slice[i * p..(i + 1) * p];
            *lp_slot = offsets.map_or(0.0, |o| o[i]) + dot_unrolled4(row, &coefficients);
        }
    }

    // Optional Lin-Wei robust sandwich covariance computed in standardized coordinates
    // to eliminate catastrophic cancellation and extreme-scale ill-conditioning.
    let (robust_covariance_std, robust_covariance, robust_std_errors) = if config.compute_robust_se
    {
        let mut eta_std = vec![0.0; n];
        for (i, slot) in eta_std.iter_mut().enumerate() {
            let row = &x_std_slice[i * p..(i + 1) * p];
            *slot = offsets.map_or(0.0, |o| o[i]) + dot_unrolled4(row, &beta_std);
        }
        let rcov_std = compute_robust_covariance(
            &strata,
            data,
            &std_x.matrix,
            &eta_std,
            &cov_std,
            config.ties,
        )?;
        let mut rcov = Matrix::zeros(p, p);
        for j in 0..p {
            for k in 0..p {
                let v = rcov_std.get(j, k).unwrap_or(0.0) / (scales[j] * scales[k]);
                rcov.set(j, k, v)?;
            }
        }
        rcov.symmetrize()?;
        let rse: Vec<f64> = (0..p)
            .map(|j| rcov.get(j, j).unwrap_or(0.0).max(0.0).sqrt())
            .collect();
        (Some(rcov_std), Some(rcov), Some(rse))
    } else {
        (None, None, None)
    };

    let active_se = robust_std_errors.as_deref().unwrap_or(&std_errors);
    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;

    let mut hazard_ratios = Vec::with_capacity(p);
    let mut hr_lower_ci = Vec::with_capacity(p);
    let mut hr_upper_ci = Vec::with_capacity(p);
    let mut z_scores = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);

    for j in 0..p {
        let b = coefficients[j];
        let se = active_se[j];
        hazard_ratios.push(b.exp());
        hr_lower_ci.push((b - z_crit * se).exp());
        hr_upper_ci.push((b + z_crit * se).exp());
        let z = if se > 0.0 { b / se } else { 0.0 };
        z_scores.push(z);
        p_values.push(normal_two_sided_p(z));
    }

    let lrt_stat = (2.0 * (ll - ll_null)).max(0.0);
    let lrt_test = ChiSquareTest {
        statistic: lrt_stat,
        df: p,
        p_value: chi2_sf(lrt_stat, p)?,
    };

    // Global Wald statistic is scale-invariant: beta^T V^{-1} beta == beta_std^T V_std^{-1} beta_std.
    let wald_stat = if let Some(ref rcov_s) = robust_covariance_std {
        let v_inv_b = solve_spd_or_pivoted(rcov_s, &beta_std, config.singular_tol)?;
        dot_unrolled4(&beta_std, &v_inv_b).max(0.0)
    } else {
        quadratic_form(&beta_std, &info)?.max(0.0)
    };
    let wald_test = ChiSquareTest {
        statistic: wald_stat,
        df: p,
        p_value: chi2_sf(wald_stat, p)?,
    };

    let concordance = if config.compute_concordance {
        compute_concordance(&strata, data, &linear_predictors)
    } else {
        None
    };

    let baseline_hazards = if config.compute_baseline_hazard {
        if ws_matches_beta {
            let mean_shift = dot_unrolled4(&std_x.means, &coefficients);
            compute_baseline_hazards_prepared(
                &strata,
                &prepared,
                &workspaces,
                data,
                mean_shift,
                config.ties,
            )
        } else {
            compute_baseline_hazards(&strata, data, &linear_predictors, config.ties)
        }
    } else {
        Vec::new()
    };

    let covariate_names = if data.covariate_names.len() == p {
        data.covariate_names.clone()
    } else {
        (0..p).map(|j| format!("x{j}")).collect()
    };

    Ok(CoxFit {
        covariate_names,
        coefficients,
        std_errors,
        robust_std_errors,
        hazard_ratios,
        hr_lower_ci,
        hr_upper_ci,
        z_scores,
        p_values,
        covariance,
        robust_covariance,
        information,
        log_likelihood_null: ll_null,
        log_likelihood: ll,
        lrt_test,
        wald_test,
        score_test,
        concordance,
        baseline_hazards,
        linear_predictors,
        n_obs: n,
        n_events,
        n_strata: strata.len(),
        ties: config.ties,
        iterations,
        converged,
    })
}
