//! Cox (1972) Proportional Hazards partial likelihood MLE via Newton-Raphson.
//!
//! Supports exact Breslow (1974) and Efron (1977) tie handling, stratified baselines,
//! $O(N \log N)$ risk-set prefix sums, fused standardize-and-pack contiguous stratum
//! layouts, 4-row register-tiled symmetric rank-k kernels, zero-allocation Newton
//! workspaces, single-pass multi-chunk event-block caching, persistent `std::sync::Barrier`
//! worker pools (`std::thread::scope`), Lin-Wei (1989) parallel robust sandwich covariance,
//! global LRT/Wald/Score tests, and parallel $O(N \log N)$ Harrell concordance index.

use std::collections::BTreeMap;
use std::sync::{Barrier, Mutex};

use crate::data::SurvivalData;
use crate::error::{CoxphError, Result};
use crate::linalg::{
    accum_batch_s0_s1, accum_batch_s0_s1_s2_upper, accum_batch_s1_s2_upper_tiled,
    accum_batch_s2_upper, add_outer_upper_unrolled4, axpy_unrolled4, column_stats_strict_parallel,
    dot_unrolled4, invert_symmetric, quadratic_form, resolve_thread_count, solve_spd_damped,
    solve_spd_or_pivoted, Matrix,
};
use crate::stats::{chi2_sf, normal_quantile, normal_two_sided_p, NeumaierSum};

/// Maximum memory budget (bytes) for per-event-block caches in multi-chunk parallel mode.
const MAX_EV_CACHE_BYTES: usize = 32 * 1024 * 1024;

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

/// Resolves worker thread count (`0` = `std::thread::available_parallelism`).
#[inline]
pub(crate) fn resolve_threads(n_threads: usize) -> usize {
    resolve_thread_count(n_threads)
}

/// Contiguous sort record eliminating random-access indirection during stratum sorting.
#[derive(Clone, Copy)]
struct CoxSortItem {
    time: f64,
    event: bool,
    idx: usize,
}

#[inline]
fn sort_cox_items_desc(items: &mut [CoxSortItem]) {
    items.sort_unstable_by(|a, b| {
        b.time
            .total_cmp(&a.time)
            .then_with(|| a.event.cmp(&b.event))
            .then_with(|| a.idx.cmp(&b.idx))
    });
}

/// Partitions observation indices by stratum using dense vector buckets for small stratum IDs.
fn partition_items_by_stratum(data: &SurvivalData) -> Vec<(usize, Vec<CoxSortItem>)> {
    let n = data.n_obs();
    match &data.strata {
        None => {
            let mut items = Vec::with_capacity(n);
            for (idx, (&time, &event)) in data.times.iter().zip(data.events.iter()).enumerate() {
                items.push(CoxSortItem { time, event, idx });
            }
            vec![(0, items)]
        }
        Some(strata) => {
            let max_s = strata.iter().copied().max().unwrap_or(0);
            if max_s < 4096 {
                let mut counts = vec![0usize; max_s + 1];
                for &s in strata {
                    counts[s] += 1;
                }
                let mut buckets: Vec<Vec<CoxSortItem>> =
                    counts.into_iter().map(Vec::with_capacity).collect();
                for (idx, ((&s, &time), &event)) in strata
                    .iter()
                    .zip(data.times.iter())
                    .zip(data.events.iter())
                    .enumerate()
                {
                    buckets[s].push(CoxSortItem { time, event, idx });
                }
                buckets
                    .into_iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_empty())
                    .collect()
            } else {
                let mut map: BTreeMap<usize, Vec<CoxSortItem>> = BTreeMap::new();
                for (idx, ((&s, &time), &event)) in strata
                    .iter()
                    .zip(data.times.iter())
                    .zip(data.events.iter())
                    .enumerate()
                {
                    map.entry(s)
                        .or_default()
                        .push(CoxSortItem { time, event, idx });
                }
                map.into_iter().collect()
            }
        }
    }
}

/// Groups observation indices by stratum and sorts each stratum descending by time,
/// placing censored observations before events at identical times.
pub(crate) fn partition_and_sort_strata(data: &SurvivalData) -> Vec<(usize, Vec<usize>)> {
    let mut parts = partition_items_by_stratum(data);
    for (_, items) in &mut parts {
        sort_cox_items_desc(items);
    }
    parts
        .into_iter()
        .map(|(s, items)| (s, items.into_iter().map(|it| it.idx).collect()))
        .collect()
}

#[derive(Clone, Copy)]
struct CoxTimeBlock {
    cens_start: usize,
    cens_end: usize,
    ev_start: usize,
    ev_end: usize,
    time: f64,
}

#[derive(Clone, Copy)]
struct ChunkBound {
    b_start: usize,
    b_end: usize,
    obs_start: usize,
    obs_end: usize,
    n_ev_blocks: usize,
    n_tie_blocks: usize,
}

/// Cache-contiguous sorted stratum storage with standardization and stratum-centering
/// fused directly into `x_flat` (zero cancellation in Abel summation across arbitrary strata).
struct PreparedStratum {
    stratum_id: usize,
    m: usize,
    p: usize,
    orig_indices: Vec<usize>,
    x_flat: Vec<f64>,
    stratum_mean_std: Vec<f64>,
    total_ev_wx: Vec<f64>,
    weights: Option<Vec<f64>>,
    offsets: Option<Vec<f64>>,
    blocks: Vec<CoxTimeBlock>,
    chunks: Vec<ChunkBound>,
}

impl PreparedStratum {
    #[allow(clippy::too_many_arguments)]
    fn build_fused(
        stratum_id: usize,
        mut items: Vec<CoxSortItem>,
        x_orig: &[f64],
        means: &[f64],
        inv_scales: &[f64],
        p: usize,
        weights: Option<&[f64]>,
        offsets: Option<&[f64]>,
        max_chunks: usize,
        ties: TieHandling,
    ) -> Self {
        sort_cox_items_desc(&mut items);
        let m = items.len();
        let mut x_flat = vec![0.0; m * p];
        let mut orig_indices = Vec::with_capacity(m);
        let mut mean_accs = vec![NeumaierSum::new(); p];

        for (pos, it) in items.iter().enumerate() {
            orig_indices.push(it.idx);
            let src = &x_orig[it.idx * p..(it.idx + 1) * p];
            let dst = &mut x_flat[pos * p..(pos + 1) * p];
            let (sc, srem) = src.as_chunks::<4>();
            let (mc, mrem) = means.as_chunks::<4>();
            let (ic, irem) = inv_scales.as_chunks::<4>();
            let (dc, drem) = dst.as_chunks_mut::<4>();
            for (((s4, m4), i4), d4) in sc.iter().zip(mc.iter()).zip(ic.iter()).zip(dc.iter_mut()) {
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
            for (acc, &val) in mean_accs.iter_mut().zip(dst.iter()) {
                acc.add(val);
            }
        }

        let inv_m = if m > 0 { 1.0 / (m as f64) } else { 0.0 };
        let stratum_mean_std: Vec<f64> = mean_accs.into_iter().map(|a| a.total() * inv_m).collect();
        let w_sorted: Option<Vec<f64>> =
            weights.map(|ws| orig_indices.iter().map(|&idx| ws[idx]).collect());
        let o_sorted = offsets.map(|os| orig_indices.iter().map(|&idx| os[idx]).collect());

        // Center each stratum's standardized covariates by `stratum_mean_std` (100% invariant
        // for Cox partial likelihood, score, Fisher information, and Lin-Wei covariance) and
        // precompute the constant total event covariate sum `total_ev_wx`.
        let mut ev_wx_accs = vec![NeumaierSum::new(); p];
        for (pos, it) in items.iter().enumerate() {
            let dst = &mut x_flat[pos * p..(pos + 1) * p];
            let (dc, drem) = dst.as_chunks_mut::<4>();
            let (mc, mrem) = stratum_mean_std.as_chunks::<4>();
            for (d4, m4) in dc.iter_mut().zip(mc.iter()) {
                d4[0] -= m4[0];
                d4[1] -= m4[1];
                d4[2] -= m4[2];
                d4[3] -= m4[3];
            }
            for (dv, &mv) in drem.iter_mut().zip(mrem.iter()) {
                *dv -= mv;
            }
            if it.event {
                let w = w_sorted.as_deref().map_or(1.0, |ws| ws[pos]);
                for (acc, &xv) in ev_wx_accs.iter_mut().zip(dst.iter()) {
                    acc.add(w * xv);
                }
            }
        }
        let total_ev_wx: Vec<f64> = ev_wx_accs.into_iter().map(NeumaierSum::total).collect();

        let mut blocks = Vec::new();
        let mut pos = 0;
        while pos < m {
            let t = items[pos].time;
            let cens_start = pos;
            while pos < m && items[pos].time == t && !items[pos].event {
                pos += 1;
            }
            let cens_end = pos;
            let ev_start = pos;
            while pos < m && items[pos].time == t && items[pos].event {
                pos += 1;
            }
            let ev_end = pos;
            blocks.push(CoxTimeBlock {
                cens_start,
                cens_end,
                ev_start,
                ev_end,
                time: t,
            });
        }

        let n_chunks = if max_chunks > 1 && m >= 8_192 && blocks.len() >= 2 {
            max_chunks.min(blocks.len())
        } else {
            1
        };
        let mut chunks = Vec::with_capacity(n_chunks);
        if n_chunks == 1 {
            let mut n_ev = 0usize;
            let mut n_tie = 0usize;
            for blk in &blocks {
                if blk.ev_start < blk.ev_end {
                    n_ev += 1;
                    if ties == TieHandling::Efron && blk.ev_end - blk.ev_start > 1 {
                        n_tie += 1;
                    }
                }
            }
            chunks.push(ChunkBound {
                b_start: 0,
                b_end: blocks.len(),
                obs_start: 0,
                obs_end: m,
                n_ev_blocks: n_ev,
                n_tie_blocks: n_tie,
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
                let mut n_ev = 0usize;
                let mut n_tie = 0usize;
                for blk in &blocks[b_start..b_cur] {
                    if blk.ev_start < blk.ev_end {
                        n_ev += 1;
                        if ties == TieHandling::Efron && blk.ev_end - blk.ev_start > 1 {
                            n_tie += 1;
                        }
                    }
                }
                chunks.push(ChunkBound {
                    b_start,
                    b_end: b_cur,
                    obs_start,
                    obs_end,
                    n_ev_blocks: n_ev,
                    n_tie_blocks: n_tie,
                });
            }
        }

        Self {
            stratum_id,
            m,
            p,
            orig_indices,
            x_flat,
            stratum_mean_std,
            total_ev_wx,
            weights: w_sorted,
            offsets: o_sorted,
            blocks,
            chunks,
        }
    }
}

/// Compact per-event-block cache storing only $O(p)$ moments `(s0, s1, d0, d1)`
/// for exact Abel summation (7.3x smaller than storing `s2`/`d2` matrices).
struct EvBlockCache {
    ev_s0: Vec<f64>,
    ev_s1: Vec<f64>,
    ev_w: Vec<f64>,
    ev_eta: Vec<f64>,
    ev_d_count: Vec<usize>,
    ev_tie_idx: Vec<usize>,
    ev_d0: Vec<f64>,
    ev_d1: Vec<f64>,
    ev_blk_pos: Vec<usize>,
}

impl EvBlockCache {
    fn new(n_ev: usize, n_tie: usize, p: usize) -> Self {
        Self {
            ev_s0: vec![0.0; n_ev],
            ev_s1: vec![0.0; n_ev * p],
            ev_w: vec![0.0; n_ev],
            ev_eta: vec![0.0; n_ev],
            ev_d_count: vec![0usize; n_ev],
            ev_tie_idx: vec![usize::MAX; n_ev],
            ev_d0: vec![0.0; n_tie],
            ev_d1: vec![0.0; n_tie * p],
            ev_blk_pos: vec![0usize; n_ev],
        }
    }
}

/// Reusable per-chunk scratch buffers (zero heap allocations inside Newton iterations).
struct ChunkState {
    stratum_idx: usize,
    etas: Vec<f64>,
    r_vals: Vec<f64>,
    w_tilde: Vec<f64>,
    max_eta: f64,
    chunk_s0: f64,
    chunk_s1: Vec<f64>,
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
    neg_vecs: Vec<f64>,
    neg_ws: Vec<f64>,
    pos_s1: Vec<f64>,
    pos_s2: Vec<f64>,
    neg_s2: Vec<f64>,
    ll_out: f64,
    score_out: Vec<f64>,
    info_out: Vec<f64>,
    pos_info_out: Vec<f64>,
    neg_info_out: Vec<f64>,
    ev_cache: Option<EvBlockCache>,
}

impl ChunkState {
    fn new(stratum_idx: usize, count: usize, p: usize, ev_cache: Option<EvBlockCache>) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            stratum_idx,
            etas: vec![0.0; count],
            r_vals: vec![0.0; count],
            w_tilde: vec![0.0; count],
            max_eta: f64::NEG_INFINITY,
            chunk_s0: 0.0,
            chunk_s1: vec![0.0; p],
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
            neg_vecs: vec![0.0; 64 * p],
            neg_ws: vec![0.0; 64],
            pos_s1: vec![0.0; p],
            pos_s2: vec![0.0; tri_len],
            neg_s2: vec![0.0; tri_len],
            ll_out: 0.0,
            score_out: vec![0.0; p],
            info_out: vec![0.0; tri_len],
            pos_info_out: vec![0.0; tri_len],
            neg_info_out: vec![0.0; tri_len],
            ev_cache,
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

#[inline]
fn fill_r_slice(etas: &[f64], weights: Option<&[f64]>, max_eta: f64, r_out: &mut [f64]) {
    match weights {
        Some(ws) => {
            for ((r_slot, &eta), &w) in r_out.iter_mut().zip(etas.iter()).zip(ws.iter()) {
                *r_slot = w * (eta - max_eta).exp();
            }
        }
        None => {
            for (r_slot, &eta) in r_out.iter_mut().zip(etas.iter()) {
                *r_slot = (eta - max_eta).exp();
            }
        }
    }
}

/// Evaluates an event block's partial log-likelihood, score, and Fisher information contribution
/// given risk-set moments `(s0_val, s1_vals, s2_vals)` and event aggregates.
#[allow(clippy::too_many_arguments)]
#[inline]
fn add_event_block_contribution(
    ties: TieHandling,
    d_count: usize,
    w_ev: f64,
    sum_w_eta_shifted: f64,
    sum_w_x: &[f64],
    s0_val: f64,
    s1_vals: &[f64],
    s2_vals: &[f64],
    d0: f64,
    d1: &[f64],
    d2: &[f64],
    p: usize,
    tri_len: usize,
    xbar: &mut [f64],
    delta_x: &mut [f64],
    ll: &mut NeumaierSum,
    score_acc: &mut [NeumaierSum],
    info_acc: &mut [NeumaierSum],
) -> bool {
    if !s0_val.is_finite() || s0_val <= 0.0 {
        return false;
    }

    if ties == TieHandling::Breslow || d_count == 1 {
        ll.add(sum_w_eta_shifted - w_ev * s0_val.ln());
        let inv_s0 = 1.0 / s0_val;
        for j in 0..p {
            let xbj = s1_vals[j] * inv_s0;
            xbar[j] = xbj;
            score_acc[j].add(sum_w_x[j] - w_ev * xbj);
        }
        let mut t_idx = 0usize;
        for j in 0..p {
            let xbj = xbar[j];
            for &xbk in &xbar[j..p] {
                let cov_jk = s2_vals[t_idx] * inv_s0 - xbj * xbk;
                info_acc[t_idx].add(w_ev * cov_jk);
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

    let rho = d0 / s0_val;
    if d_count >= 3 && rho <= 0.5 {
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
            let xs_j = s1_vals[j] * inv_s0;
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
                let first = c0 * s2_vals[t_idx] - c1 * d2[t_idx];
                let second = d_f * xs_j * xs_k - a1_sum * (xs_j * del_k + del_j * xs_k)
                    + a2_sum * del_j * del_k;
                info_acc[t_idx].add(w_bar * (first - second));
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
                let xbj = (s1_vals[j] - phi * d1[j]) * inv_a0;
                xbar[j] = xbj;
                score_acc[j].add(-w_bar * xbj);
            }
            let mut t_idx = 0usize;
            for j in 0..p {
                let xbj = xbar[j];
                for &xbk in &xbar[j..p] {
                    let a2_jk = s2_vals[t_idx] - phi * d2[t_idx];
                    info_acc[t_idx].add(w_bar * (a2_jk * inv_a0 - xbj * xbk));
                    t_idx += 1;
                }
            }
        }
    }
    let _ = tri_len;
    true
}

/// Evaluates a chunk of blocks inline in a single pass using 4-row register-tiled kernels.
fn eval_chunk_blocks_full_direct(
    prep: &PreparedStratum,
    bound: ChunkBound,
    beta: Option<&[f64]>,
    ties: TieHandling,
    cs: &mut ChunkState,
    global_max_eta: f64,
) -> bool {
    let p = prep.p;
    let tri_len = p * (p + 1) / 2;
    let obs_base = bound.obs_start;
    let x_chunk = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
    let w_chunk = prep
        .weights
        .as_deref()
        .map(|w| &w[bound.obs_start..bound.obs_end]);
    let off_chunk = prep
        .offsets
        .as_deref()
        .map(|o| &o[bound.obs_start..bound.obs_end]);

    let max_eta = if let Some(b) = beta {
        let Some(m_eta) = compute_etas_slice(x_chunk, off_chunk, b, p, &mut cs.etas) else {
            return false;
        };
        cs.max_eta = m_eta;
        fill_r_slice(&cs.etas, w_chunk, m_eta, &mut cs.r_vals);
        m_eta
    } else {
        global_max_eta
    };

    let mut s0 = NeumaierSum::new();
    s0.add(cs.init_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_s1[j]);
        cs.s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(cs.init_s2[k]);
        cs.s2[k] = acc;
    }

    let mut ll = NeumaierSum::new();
    cs.score_acc.fill(NeumaierSum::new());
    cs.info_acc.fill(NeumaierSum::new());

    for blk in &prep.blocks[bound.b_start..bound.b_end] {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;
        let mut cur = c_start;
        while cur < c_end {
            let batch_end = (cur + 64).min(c_end);
            let mut c0 = 0.0;
            cs.c1.fill(0.0);
            cs.c2.fill(0.0);
            accum_batch_s0_s1_s2_upper(
                &x_chunk[cur * p..batch_end * p],
                &cs.r_vals[cur..batch_end],
                p,
                &mut c0,
                &mut cs.c1,
                &mut cs.c2,
            );
            s0.add(c0);
            for j in 0..p {
                cs.s1[j].add(cs.c1[j]);
            }
            for k in 0..tri_len {
                cs.s2[k].add(cs.c2[k]);
            }
            cur = batch_end;
        }

        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        if e_start < e_end {
            let d_count = e_end - e_start;
            let mut w_ev = 0.0;
            let mut sum_w_eta_shifted = 0.0;
            cs.sum_w_x.fill(0.0);
            match w_chunk {
                Some(ws) => {
                    for pos in e_start..e_end {
                        let w = ws[pos];
                        w_ev += w;
                        sum_w_eta_shifted += w * (cs.etas[pos] - max_eta);
                        axpy_unrolled4(&mut cs.sum_w_x, w, &x_chunk[pos * p..(pos + 1) * p]);
                    }
                }
                None => {
                    w_ev = d_count as f64;
                    for pos in e_start..e_end {
                        sum_w_eta_shifted += cs.etas[pos] - max_eta;
                        axpy_unrolled4(&mut cs.sum_w_x, 1.0, &x_chunk[pos * p..(pos + 1) * p]);
                    }
                }
            }

            let mut d0 = 0.0;
            cs.d1.fill(0.0);
            cs.d2.fill(0.0);
            let mut cur = e_start;
            while cur < e_end {
                let batch_end = (cur + 64).min(e_end);
                let mut b0 = 0.0;
                cs.c1.fill(0.0);
                cs.c2.fill(0.0);
                accum_batch_s0_s1_s2_upper(
                    &x_chunk[cur * p..batch_end * p],
                    &cs.r_vals[cur..batch_end],
                    p,
                    &mut b0,
                    &mut cs.c1,
                    &mut cs.c2,
                );
                d0 += b0;
                for j in 0..p {
                    cs.d1[j] += cs.c1[j];
                }
                for k in 0..tri_len {
                    cs.d2[k] += cs.c2[k];
                }
                cur = batch_end;
            }

            s0.add(d0);
            for j in 0..p {
                cs.s1[j].add(cs.d1[j]);
                cs.s1_vals[j] = cs.s1[j].total();
            }
            for k in 0..tri_len {
                cs.s2[k].add(cs.d2[k]);
                cs.s2_vals[k] = cs.s2[k].total();
            }

            if !add_event_block_contribution(
                ties,
                d_count,
                w_ev,
                sum_w_eta_shifted,
                &cs.sum_w_x,
                s0.total(),
                &cs.s1_vals,
                &cs.s2_vals,
                d0,
                &cs.d1,
                &cs.d2,
                p,
                tri_len,
                &mut cs.xbar,
                &mut cs.delta_x,
                &mut ll,
                &mut cs.score_acc,
                &mut cs.info_acc,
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
        let v = cs.info_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        cs.info_out[k] = v;
    }
    true
}

/// Computes scalar Efron/Breslow Abel coefficients `(c0, c1, a0, a1, a2)` and accumulates
/// partial log-likelihood for one event block using only `s0` and `d0` (no `s1`/`s2` loops).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_event_block_abel_scalars(
    ties: TieHandling,
    d_count: usize,
    w_ev: f64,
    sum_w_eta_shifted: f64,
    s0_val: f64,
    d0: f64,
    ll: &mut NeumaierSum,
) -> Option<(f64, f64, f64, f64, f64)> {
    if !s0_val.is_finite() || s0_val <= 0.0 {
        return None;
    }
    if ties == TieHandling::Breslow || d_count == 1 {
        ll.add(sum_w_eta_shifted - w_ev * s0_val.ln());
        let inv_s0 = 1.0 / s0_val;
        let c0 = w_ev * inv_s0;
        let a0 = c0 * inv_s0;
        return Some((c0, 0.0, a0, 0.0, 0.0));
    }

    let inv_d = 1.0 / (d_count as f64);
    let w_bar = w_ev * inv_d;
    ll.add(sum_w_eta_shifted);
    let rho = d0 / s0_val;
    if d_count >= 3 && rho <= 0.5 {
        let inv_s0 = 1.0 / s0_val;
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
            let psi = phi * inv_rel;
            ll_tie_corr += (-prod).ln_1p();
            c0_sum += inv_rel;
            c1_sum += psi;
            a0_sum += inv_rel_2;
            a1_sum += phi * inv_rel_2;
            a2_sum += phi * phi * inv_rel_2;
        }
        ll.add(-w_bar * ((d_count as f64) * s0_val.ln() + ll_tie_corr));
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
            let a0_l = s0_val - phi * d0;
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

/// Flushes buffered negative PSD vectors via 4-row register-tiled `accum_batch_s2_upper`.
#[inline]
fn flush_neg_batch(
    neg_vecs: &[f64],
    neg_ws: &[f64],
    count: &mut usize,
    p: usize,
    neg_s2: &mut [f64],
) {
    if *count > 0 {
        accum_batch_s2_upper(&neg_vecs[..*count * p], &neg_ws[..*count], p, neg_s2);
        *count = 0;
    }
}

/// Pushes one weighted event-block negative PSD vector into the reusable batch buffer.
#[inline]
fn push_neg_vec(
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
        flush_neg_batch(neg_vecs, neg_ws, count, p, neg_s2);
    }
}

/// Evaluates `pos_s1`, `pos_s2` over contiguous `x_chunk` using precomputed scalar `w_tilde`
/// weights in 256-row cache-friendly aligned tiles flushed into `NeumaierSum` accumulators.
#[allow(clippy::too_many_arguments)]
fn accum_abel_pos_contiguous(
    x_chunk: &[f64],
    w_tilde: &[f64],
    p: usize,
    tri_len: usize,
    pos_s1_tmp: &mut [f64],
    pos_s2_tmp: &mut [f64],
    pos_s1_acc: &mut [NeumaierSum],
    pos_s2_acc: &mut [NeumaierSum],
) {
    let count = w_tilde.len();
    pos_s1_acc.fill(NeumaierSum::new());
    pos_s2_acc.fill(NeumaierSum::new());
    let mut cur = 0usize;
    while cur < count {
        let end = (cur + 256).min(count);
        pos_s1_tmp.fill(0.0);
        pos_s2_tmp.fill(0.0);
        accum_batch_s1_s2_upper_tiled(
            &x_chunk[cur * p..end * p],
            &w_tilde[cur..end],
            p,
            pos_s1_tmp,
            pos_s2_tmp,
        );
        for j in 0..p {
            pos_s1_acc[j].add(pos_s1_tmp[j]);
        }
        for k in 0..tri_len {
            pos_s2_acc[k].add(pos_s2_tmp[k]);
        }
        cur = end;
    }
}

/// Evaluates a single chunk (serial or 1-chunk-per-stratum parallel) in pure `O(N p)` +
/// one contiguous 4-row-tiled Gram pass via exact Abel summation (zero `EvBlockCache` overhead).
fn eval_chunk_abel_single(
    prep: &PreparedStratum,
    bound: ChunkBound,
    beta: &[f64],
    ties: TieHandling,
    cs: &mut ChunkState,
) -> bool {
    let p = prep.p;
    let tri_len = p * (p + 1) / 2;
    let obs_base = bound.obs_start;
    let x_chunk = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
    let w_chunk = prep
        .weights
        .as_deref()
        .map(|w| &w[bound.obs_start..bound.obs_end]);
    let off_chunk = prep
        .offsets
        .as_deref()
        .map(|o| &o[bound.obs_start..bound.obs_end]);

    let Some(max_eta) = compute_etas_slice(x_chunk, off_chunk, beta, p, &mut cs.etas) else {
        return false;
    };
    cs.max_eta = max_eta;
    fill_r_slice(&cs.etas, w_chunk, max_eta, &mut cs.r_vals);

    // Ensure compact local event cache exists once (zero allocations after first call).
    let n_ev = bound.n_ev_blocks;
    let n_tie = bound.n_tie_blocks;
    if cs.ev_cache.is_none() {
        cs.ev_cache = Some(EvBlockCache::new(n_ev, n_tie, p));
    }
    let cache = match cs.ev_cache.as_mut() {
        Some(c) => c,
        None => return false,
    };

    // Pass 1 (O(N p)): accumulate s0, s1 (no s2!) and snapshot compact event scalars + s1/d1.
    let mut s0 = NeumaierSum::new();
    cs.s1.fill(NeumaierSum::new());
    let mut ll = NeumaierSum::new();
    let mut ev_idx = 0usize;
    let mut tie_idx = 0usize;
    let mut neg_cnt = 0usize;
    cs.neg_s2.fill(0.0);

    for blk in &prep.blocks[bound.b_start..bound.b_end] {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;
        if c_start < c_end {
            let mut c0 = 0.0;
            cs.c1.fill(0.0);
            accum_batch_s0_s1(
                &x_chunk[c_start * p..c_end * p],
                &cs.r_vals[c_start..c_end],
                p,
                &mut c0,
                &mut cs.c1,
            );
            s0.add(c0);
            for j in 0..p {
                cs.s1[j].add(cs.c1[j]);
            }
        }

        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        if e_start < e_end {
            let d_count = e_end - e_start;
            let mut w_ev = 0.0;
            let mut sum_w_eta = 0.0;
            match w_chunk {
                Some(ws) => {
                    for pos in e_start..e_end {
                        let w = ws[pos];
                        w_ev += w;
                        sum_w_eta += w * (cs.etas[pos] - max_eta);
                    }
                }
                None => {
                    w_ev = d_count as f64;
                    for &eta in &cs.etas[e_start..e_end] {
                        sum_w_eta += eta - max_eta;
                    }
                }
            }

            let is_efron_tie = ties == TieHandling::Efron && d_count > 1;
            let mut d0 = 0.0;
            if is_efron_tie {
                cs.d1.fill(0.0);
                accum_batch_s0_s1(
                    &x_chunk[e_start * p..e_end * p],
                    &cs.r_vals[e_start..e_end],
                    p,
                    &mut d0,
                    &mut cs.d1,
                );
                s0.add(d0);
                for j in 0..p {
                    cs.s1[j].add(cs.d1[j]);
                    cs.s1_vals[j] = cs.s1[j].total();
                }
            } else {
                let mut b0 = 0.0;
                cs.c1.fill(0.0);
                accum_batch_s0_s1(
                    &x_chunk[e_start * p..e_end * p],
                    &cs.r_vals[e_start..e_end],
                    p,
                    &mut b0,
                    &mut cs.c1,
                );
                s0.add(b0);
                for j in 0..p {
                    cs.s1[j].add(cs.c1[j]);
                    cs.s1_vals[j] = cs.s1[j].total();
                }
            }
            let s0_val = s0.total();
            let Some((c0, c1, a0, a1, a2)) =
                eval_event_block_abel_scalars(ties, d_count, w_ev, sum_w_eta, s0_val, d0, &mut ll)
            else {
                return false;
            };
            cache.ev_s0[ev_idx] = c0;
            cache.ev_w[ev_idx] = c1;
            ev_idx += 1;

            if is_efron_tie {
                let alpha = a1 / a0;
                for j in 0..p {
                    cs.delta_x[j] = cs.s1_vals[j] - alpha * cs.d1[j];
                }
                push_neg_vec(
                    &cs.delta_x,
                    a0,
                    p,
                    &mut cs.neg_vecs,
                    &mut cs.neg_ws,
                    &mut neg_cnt,
                    &mut cs.neg_s2,
                );
                let w2 = (a2 - a1 * alpha).max(0.0);
                push_neg_vec(
                    &cs.d1,
                    w2,
                    p,
                    &mut cs.neg_vecs,
                    &mut cs.neg_ws,
                    &mut neg_cnt,
                    &mut cs.neg_s2,
                );
                let _ = tie_idx;
                tie_idx += 1;
            } else {
                push_neg_vec(
                    &cs.s1_vals,
                    a0,
                    p,
                    &mut cs.neg_vecs,
                    &mut cs.neg_ws,
                    &mut neg_cnt,
                    &mut cs.neg_s2,
                );
            }
        }
    }
    flush_neg_batch(&cs.neg_vecs, &cs.neg_ws, &mut neg_cnt, p, &mut cs.neg_s2);

    // Pass 2 (scalar O(N)): reverse sweep fills exact effective weights `w_tilde[pos]`.
    let mut h_strict = NeumaierSum::new();
    let mut rev_ev = ev_idx;
    for blk in prep.blocks[bound.b_start..bound.b_end].iter().rev() {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;
        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        let h_prev = h_strict.total();
        if e_start < e_end {
            rev_ev -= 1;
            let c0 = cache.ev_s0[rev_ev];
            let c1 = cache.ev_w[rev_ev];
            let h_c = h_prev + c0;
            let h_e = h_prev + (c0 - c1);
            for pos in c_start..c_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_c;
            }
            for pos in e_start..e_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_e;
            }
            h_strict.add(c0);
        } else {
            for pos in c_start..c_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_prev;
            }
        }
    }

    // Pass 3 (contiguous 4-row-tiled Gram pass): ZERO block breaks, 100% SIMD utilization.
    accum_abel_pos_contiguous(
        x_chunk,
        &cs.w_tilde,
        p,
        tri_len,
        &mut cs.pos_s1,
        &mut cs.pos_s2,
        &mut cs.score_acc,
        &mut cs.info_acc,
    );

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
        let pos_v = cs.info_acc[k].total();
        let neg_v = cs.neg_s2[k];
        if !pos_v.is_finite() || !neg_v.is_finite() {
            return false;
        }
        cs.pos_info_out[k] = pos_v;
        cs.neg_info_out[k] = neg_v;
        cs.info_out[k] = pos_v - neg_v;
    }
    true
}

/// Phase 2 (1-pass `O(N p)`): computes `r_vals`, chunk totals `(chunk_s0, chunk_s1)`,
/// and snapshots compact per-event-block `(s0, s1, d0, d1)` moments (NO `s2`/`d2`!).
fn phase2_scan_chunk(
    prep: &PreparedStratum,
    bound: ChunkBound,
    max_eta: f64,
    ties: TieHandling,
    cs: &mut ChunkState,
) {
    let p = prep.p;
    let obs_base = bound.obs_start;
    let x_chunk = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
    let w_chunk = prep
        .weights
        .as_deref()
        .map(|w| &w[bound.obs_start..bound.obs_end]);

    fill_r_slice(&cs.etas, w_chunk, max_eta, &mut cs.r_vals);

    let mut s0 = NeumaierSum::new();
    cs.s1.fill(NeumaierSum::new());

    if let Some(ref mut cache) = cs.ev_cache {
        let mut ev_idx = 0usize;
        let mut tie_idx = 0usize;
        for blk in &prep.blocks[bound.b_start..bound.b_end] {
            let c_start = blk.cens_start - obs_base;
            let c_end = blk.cens_end - obs_base;
            if c_start < c_end {
                let mut c0 = 0.0;
                cs.c1.fill(0.0);
                accum_batch_s0_s1(
                    &x_chunk[c_start * p..c_end * p],
                    &cs.r_vals[c_start..c_end],
                    p,
                    &mut c0,
                    &mut cs.c1,
                );
                s0.add(c0);
                for j in 0..p {
                    cs.s1[j].add(cs.c1[j]);
                }
            }

            let e_start = blk.ev_start - obs_base;
            let e_end = blk.ev_end - obs_base;
            if e_start < e_end {
                let d_count = e_end - e_start;
                let mut w_ev = 0.0;
                let mut sum_w_eta = 0.0;
                match w_chunk {
                    Some(ws) => {
                        for pos in e_start..e_end {
                            let w = ws[pos];
                            w_ev += w;
                            sum_w_eta += w * (cs.etas[pos] - max_eta);
                        }
                    }
                    None => {
                        w_ev = d_count as f64;
                        for &eta in &cs.etas[e_start..e_end] {
                            sum_w_eta += eta - max_eta;
                        }
                    }
                }

                let is_efron_tie = ties == TieHandling::Efron && d_count > 1;
                if is_efron_tie {
                    let mut d0 = 0.0;
                    let d1_dst = &mut cache.ev_d1[tie_idx * p..(tie_idx + 1) * p];
                    d1_dst.fill(0.0);
                    accum_batch_s0_s1(
                        &x_chunk[e_start * p..e_end * p],
                        &cs.r_vals[e_start..e_end],
                        p,
                        &mut d0,
                        d1_dst,
                    );
                    s0.add(d0);
                    for j in 0..p {
                        cs.s1[j].add(d1_dst[j]);
                    }
                    cache.ev_d0[tie_idx] = d0;
                    cache.ev_tie_idx[ev_idx] = tie_idx;
                    tie_idx += 1;
                } else {
                    let mut b0 = 0.0;
                    cs.c1.fill(0.0);
                    accum_batch_s0_s1(
                        &x_chunk[e_start * p..e_end * p],
                        &cs.r_vals[e_start..e_end],
                        p,
                        &mut b0,
                        &mut cs.c1,
                    );
                    s0.add(b0);
                    for j in 0..p {
                        cs.s1[j].add(cs.c1[j]);
                    }
                    cache.ev_tie_idx[ev_idx] = usize::MAX;
                }

                cache.ev_s0[ev_idx] = s0.total();
                let s1_dst = &mut cache.ev_s1[ev_idx * p..(ev_idx + 1) * p];
                for j in 0..p {
                    s1_dst[j] = cs.s1[j].total();
                }
                cache.ev_w[ev_idx] = w_ev;
                cache.ev_eta[ev_idx] = sum_w_eta;
                cache.ev_d_count[ev_idx] = d_count;
                cache.ev_blk_pos[ev_idx] = 0;
                ev_idx += 1;
            }
        }
    } else {
        let count = bound.obs_end - bound.obs_start;
        let mut c0 = 0.0;
        cs.c1.fill(0.0);
        accum_batch_s0_s1(x_chunk, &cs.r_vals[..count], p, &mut c0, &mut cs.c1);
        s0.add(c0);
        for j in 0..p {
            cs.s1[j].add(cs.c1[j]);
        }
    }

    cs.chunk_s0 = s0.total();
    for j in 0..p {
        cs.chunk_s1[j] = cs.s1[j].total();
    }
}

/// Phase 2.5 (L1-resident, zero `x_flat` reads): computes exact `ll`, Abel scalars
/// `(c0, c1)` (saved in-place over `ev_w`/`ev_eta`), `chunk_h_tot`, and the chunk's
/// negative PSD matrix `neg_info_out`.
fn phase2b_abel_scalars(p: usize, ties: TieHandling, cs: &mut ChunkState) -> Option<f64> {
    let tri_len = p * (p + 1) / 2;
    let cache = cs.ev_cache.as_mut()?;
    let n_ev = cache.ev_s0.len();
    let mut ll = NeumaierSum::new();
    let mut h_tot = NeumaierSum::new();
    let mut neg_cnt = 0usize;
    cs.neg_s2.fill(0.0);

    for ev_idx in 0..n_ev {
        let s0_val = cs.init_s0 + cache.ev_s0[ev_idx];
        let s1_off = ev_idx * p;
        for j in 0..p {
            cs.s1_vals[j] = cs.init_s1[j] + cache.ev_s1[s1_off + j];
        }
        let d_count = cache.ev_d_count[ev_idx];
        let tie_idx = cache.ev_tie_idx[ev_idx];
        let is_efron_tie = tie_idx != usize::MAX;
        let d0 = if is_efron_tie {
            cache.ev_d0[tie_idx]
        } else {
            0.0
        };
        let (c0, c1, a0, a1, a2) = eval_event_block_abel_scalars(
            ties,
            d_count,
            cache.ev_w[ev_idx],
            cache.ev_eta[ev_idx],
            s0_val,
            d0,
            &mut ll,
        )?;
        // Reuse ev_w/ev_eta slots for c0/c1 so zero extra cache memory is allocated.
        cache.ev_w[ev_idx] = c0;
        cache.ev_eta[ev_idx] = c1;
        h_tot.add(c0);

        if is_efron_tie {
            let d1_slice = &cache.ev_d1[tie_idx * p..(tie_idx + 1) * p];
            let alpha = a1 / a0;
            for j in 0..p {
                cs.delta_x[j] = cs.s1_vals[j] - alpha * d1_slice[j];
            }
            push_neg_vec(
                &cs.delta_x,
                a0,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
            let w2 = (a2 - a1 * alpha).max(0.0);
            push_neg_vec(
                d1_slice,
                w2,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
        } else {
            push_neg_vec(
                &cs.s1_vals,
                a0,
                p,
                &mut cs.neg_vecs,
                &mut cs.neg_ws,
                &mut neg_cnt,
                &mut cs.neg_s2,
            );
        }
    }
    flush_neg_batch(&cs.neg_vecs, &cs.neg_ws, &mut neg_cnt, p, &mut cs.neg_s2);

    let ll_val = ll.total();
    if !ll_val.is_finite() {
        return None;
    }
    cs.ll_out = ll_val;
    for k in 0..tri_len {
        if !cs.neg_s2[k].is_finite() {
            return None;
        }
        cs.neg_info_out[k] = cs.neg_s2[k];
    }
    Some(h_tot.total())
}

/// Phase 3 (contiguous 4-row-tiled Gram pass): shifts by `init_h_strict`, writes exact
/// scalar weights `w_tilde[pos]`, and computes `pos_s1` and `pos_s2` with zero block breaks.
fn phase3_abel_pos(
    prep: &PreparedStratum,
    bound: ChunkBound,
    init_h_strict: f64,
    cs: &mut ChunkState,
) -> bool {
    let p = prep.p;
    let tri_len = p * (p + 1) / 2;
    let obs_base = bound.obs_start;
    let x_chunk = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
    let Some(ref cache) = cs.ev_cache else {
        return false;
    };

    let mut h_strict = NeumaierSum::new();
    h_strict.add(init_h_strict);
    let mut rev_ev = cache.ev_s0.len();

    for blk in prep.blocks[bound.b_start..bound.b_end].iter().rev() {
        let c_start = blk.cens_start - obs_base;
        let c_end = blk.cens_end - obs_base;
        let e_start = blk.ev_start - obs_base;
        let e_end = blk.ev_end - obs_base;
        let h_prev = h_strict.total();
        if e_start < e_end {
            rev_ev -= 1;
            let c0 = cache.ev_w[rev_ev];
            let c1 = cache.ev_eta[rev_ev];
            let h_c = h_prev + c0;
            let h_e = h_prev + (c0 - c1);
            for pos in c_start..c_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_c;
            }
            for pos in e_start..e_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_e;
            }
            h_strict.add(c0);
        } else {
            for pos in c_start..c_end {
                cs.w_tilde[pos] = cs.r_vals[pos] * h_prev;
            }
        }
    }

    accum_abel_pos_contiguous(
        x_chunk,
        &cs.w_tilde,
        p,
        tri_len,
        &mut cs.pos_s1,
        &mut cs.pos_s2,
        &mut cs.score_acc,
        &mut cs.info_acc,
    );

    for j in 0..p {
        let v = cs.score_acc[j].total();
        if !v.is_finite() {
            return false;
        }
        cs.score_out[j] = v;
    }
    for k in 0..tri_len {
        let v = cs.info_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        cs.pos_info_out[k] = v;
        cs.info_out[k] = v - cs.neg_info_out[k];
    }
    true
}

fn eval_chunk_blocks_ll(
    prep: &PreparedStratum,
    bound: ChunkBound,
    max_eta: f64,
    init_s0: f64,
    ties: TieHandling,
    etas_chunk: &[f64],
    r_chunk: &[f64],
) -> Option<f64> {
    let obs_base = bound.obs_start;
    let w_chunk = prep
        .weights
        .as_deref()
        .map(|w| &w[bound.obs_start..bound.obs_end]);
    let mut s0 = NeumaierSum::new();
    s0.add(init_s0);
    let mut ll = NeumaierSum::new();

    for blk in &prep.blocks[bound.b_start..bound.b_end] {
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
            match w_chunk {
                Some(ws) => {
                    for pos in e_start..e_end {
                        let w = ws[pos];
                        w_ev += w;
                        sum_w_eta_shifted += w * (etas_chunk[pos] - max_eta);
                        d0 += r_chunk[pos];
                    }
                }
                None => {
                    w_ev = d_count as f64;
                    for pos in e_start..e_end {
                        sum_w_eta_shifted += etas_chunk[pos] - max_eta;
                        d0 += r_chunk[pos];
                    }
                }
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
    ll_val.is_finite().then_some(ll_val)
}

#[derive(Clone, Copy)]
enum CoxCmd {
    SingleFull,
    SingleExactFallback,
    MultiPhase1,
    MultiPhase2,
    MultiPhase2b,
    MultiPhase3,
    MultiExactPhase2,
    MultiExactPhase3,
    LlSingle,
    LlPhase1,
    LlPhase2,
    LlPhase3,
    Stop,
}

struct CoxShared {
    cmd: CoxCmd,
    beta: Vec<f64>,
    strata_max_eta: Vec<f64>,
    chunk_max_eta: Vec<f64>,
    chunk_ok: Vec<bool>,
    chunk_s0: Vec<f64>,
    chunk_s1: Vec<f64>,
    chunk_s2: Vec<f64>,
    init_s0: Vec<f64>,
    init_s1: Vec<f64>,
    init_s2: Vec<f64>,
    chunk_h_tot: Vec<f64>,
    init_h_strict: Vec<f64>,
    chunk_ll: Vec<f64>,
    chunk_score: Vec<f64>,
    chunk_info: Vec<f64>,
    chunk_pos_info: Vec<f64>,
    chunk_neg_info: Vec<f64>,
}

impl CoxShared {
    fn new(n_strata: usize, n_chunks: usize, p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            cmd: CoxCmd::Stop,
            beta: vec![0.0; p],
            strata_max_eta: vec![f64::NEG_INFINITY; n_strata],
            chunk_max_eta: vec![f64::NEG_INFINITY; n_chunks],
            chunk_ok: vec![true; n_chunks],
            chunk_s0: vec![0.0; n_chunks],
            chunk_s1: vec![0.0; n_chunks * p],
            chunk_s2: vec![0.0; n_chunks * tri_len],
            init_s0: vec![0.0; n_chunks],
            init_s1: vec![0.0; n_chunks * p],
            init_s2: vec![0.0; n_chunks * tri_len],
            chunk_h_tot: vec![0.0; n_chunks],
            init_h_strict: vec![0.0; n_chunks],
            chunk_ll: vec![0.0; n_chunks],
            chunk_score: vec![0.0; n_chunks * p],
            chunk_info: vec![0.0; n_chunks * tri_len],
            chunk_pos_info: vec![0.0; n_chunks * tri_len],
            chunk_neg_info: vec![0.0; n_chunks * tri_len],
        }
    }
}

/// Checks whether ANY diagonal entry of `pos_info - neg_info` suffers >= 4 digits of cancellation.
#[inline]
fn has_info_cancellation(pos_upper: &[f64], neg_upper: &[f64], p: usize) -> bool {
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

/// Exact fallback `Phase 2` computing chunk totals `(chunk_s0, chunk_s1, chunk_s2)` on demand.
fn phase2_exact_totals(
    prep: &PreparedStratum,
    bound: ChunkBound,
    max_eta: f64,
    cs: &mut ChunkState,
) -> (f64, Vec<f64>, Vec<f64>) {
    let p = prep.p;
    let tri_len = p * (p + 1) / 2;
    let x_chunk = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
    let w_chunk = prep
        .weights
        .as_deref()
        .map(|w| &w[bound.obs_start..bound.obs_end]);
    fill_r_slice(&cs.etas, w_chunk, max_eta, &mut cs.r_vals);

    let mut s0 = NeumaierSum::new();
    cs.s1.fill(NeumaierSum::new());
    cs.s2.fill(NeumaierSum::new());
    let count = bound.obs_end - bound.obs_start;
    let mut cur = 0usize;
    while cur < count {
        let batch_end = (cur + 64).min(count);
        let mut c0 = 0.0;
        cs.c1.fill(0.0);
        cs.c2.fill(0.0);
        accum_batch_s0_s1_s2_upper(
            &x_chunk[cur * p..batch_end * p],
            &cs.r_vals[cur..batch_end],
            p,
            &mut c0,
            &mut cs.c1,
            &mut cs.c2,
        );
        s0.add(c0);
        for j in 0..p {
            cs.s1[j].add(cs.c1[j]);
        }
        for k in 0..tri_len {
            cs.s2[k].add(cs.c2[k]);
        }
        cur = batch_end;
    }
    let out1: Vec<f64> = cs.s1.iter().copied().map(NeumaierSum::total).collect();
    let out2: Vec<f64> = cs.s2.iter().copied().map(NeumaierSum::total).collect();
    (s0.total(), out1, out2)
}

#[allow(clippy::too_many_arguments)]
fn run_cox_worker_cmd(
    cid: usize,
    cmd: CoxCmd,
    prep: &PreparedStratum,
    bound: ChunkBound,
    p: usize,
    ties: TieHandling,
    shared: &Mutex<CoxShared>,
    cs: &mut ChunkState,
) {
    let tri_len = p * (p + 1) / 2;
    match cmd {
        CoxCmd::SingleFull => {
            let beta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.beta.clone()
            };
            let ok = eval_chunk_abel_single(prep, bound, &beta, ties, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            g.chunk_max_eta[cid] = cs.max_eta;
            g.strata_max_eta[cs.stratum_idx] = cs.max_eta;
            if ok {
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_pos_info[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.pos_info_out);
                g.chunk_neg_info[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.neg_info_out);
            }
        }
        CoxCmd::SingleExactFallback => {
            let beta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.beta.clone()
            };
            cs.init_s0 = 0.0;
            cs.init_s1.fill(0.0);
            cs.init_s2.fill(0.0);
            let ok = eval_chunk_blocks_full_direct(prep, bound, Some(&beta), ties, cs, 0.0);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            g.chunk_max_eta[cid] = cs.max_eta;
            g.strata_max_eta[cs.stratum_idx] = cs.max_eta;
            if ok {
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_info[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.info_out);
            }
        }
        CoxCmd::MultiPhase1 | CoxCmd::LlPhase1 => {
            let beta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.beta.clone()
            };
            let x_slice = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
            let off_slice = prep
                .offsets
                .as_deref()
                .map(|o| &o[bound.obs_start..bound.obs_end]);
            let res = compute_etas_slice(x_slice, off_slice, &beta, p, &mut cs.etas);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m_eta) = res {
                cs.max_eta = m_eta;
                g.chunk_max_eta[cid] = m_eta;
                g.chunk_ok[cid] = true;
            } else {
                g.chunk_ok[cid] = false;
            }
        }
        CoxCmd::MultiPhase2 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.strata_max_eta[cs.stratum_idx]
            };
            phase2_scan_chunk(prep, bound, max_eta, ties, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_s0[cid] = cs.chunk_s0;
            g.chunk_s1[cid * p..(cid + 1) * p].copy_from_slice(&cs.chunk_s1);
        }
        CoxCmd::MultiPhase2b => {
            {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                cs.init_s0 = g.init_s0[cid];
                cs.init_s1
                    .copy_from_slice(&g.init_s1[cid * p..(cid + 1) * p]);
            }
            let h_opt = phase2b_abel_scalars(p, ties, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(h_tot) = h_opt {
                g.chunk_ok[cid] = true;
                g.chunk_h_tot[cid] = h_tot;
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_neg_info[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.neg_info_out);
            } else {
                g.chunk_ok[cid] = false;
            }
        }
        CoxCmd::MultiPhase3 => {
            let init_h = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.init_h_strict[cid]
            };
            let ok = phase3_abel_pos(prep, bound, init_h, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            if ok {
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_pos_info[cid * tri_len..(cid + 1) * tri_len]
                    .copy_from_slice(&cs.pos_info_out);
            }
        }
        CoxCmd::MultiExactPhase2 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.strata_max_eta[cs.stratum_idx]
            };
            let (s0, s1, s2) = phase2_exact_totals(prep, bound, max_eta, cs);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_s0[cid] = s0;
            g.chunk_s1[cid * p..(cid + 1) * p].copy_from_slice(&s1);
            g.chunk_s2[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&s2);
        }
        CoxCmd::MultiExactPhase3 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                cs.init_s0 = g.init_s0[cid];
                cs.init_s1
                    .copy_from_slice(&g.init_s1[cid * p..(cid + 1) * p]);
                cs.init_s2
                    .copy_from_slice(&g.init_s2[cid * tri_len..(cid + 1) * tri_len]);
                g.strata_max_eta[cs.stratum_idx]
            };
            let ok = eval_chunk_blocks_full_direct(prep, bound, None, ties, cs, max_eta);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_ok[cid] = ok;
            if ok {
                g.chunk_ll[cid] = cs.ll_out;
                g.chunk_score[cid * p..(cid + 1) * p].copy_from_slice(&cs.score_out);
                g.chunk_info[cid * tri_len..(cid + 1) * tri_len].copy_from_slice(&cs.info_out);
            }
        }
        CoxCmd::LlSingle => {
            let beta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.beta.clone()
            };
            let x_slice = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
            let w_slice = prep
                .weights
                .as_deref()
                .map(|w| &w[bound.obs_start..bound.obs_end]);
            let off_slice = prep
                .offsets
                .as_deref()
                .map(|o| &o[bound.obs_start..bound.obs_end]);
            let ll_opt =
                compute_etas_slice(x_slice, off_slice, &beta, p, &mut cs.etas).and_then(|m_eta| {
                    cs.max_eta = m_eta;
                    fill_r_slice(&cs.etas, w_slice, m_eta, &mut cs.r_vals);
                    eval_chunk_blocks_ll(prep, bound, m_eta, 0.0, ties, &cs.etas, &cs.r_vals)
                });
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ll_v) = ll_opt {
                g.chunk_ll[cid] = ll_v;
                g.chunk_ok[cid] = true;
            } else {
                g.chunk_ok[cid] = false;
            }
        }
        CoxCmd::LlPhase2 => {
            let max_eta = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.strata_max_eta[cs.stratum_idx]
            };
            let w_slice = prep
                .weights
                .as_deref()
                .map(|w| &w[bound.obs_start..bound.obs_end]);
            fill_r_slice(&cs.etas, w_slice, max_eta, &mut cs.r_vals);
            let mut s0 = NeumaierSum::new();
            for &r in &cs.r_vals {
                s0.add(r);
            }
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.chunk_s0[cid] = s0.total();
        }
        CoxCmd::LlPhase3 => {
            let (max_eta, init_s0) = {
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                (g.strata_max_eta[cs.stratum_idx], g.init_s0[cid])
            };
            let ll_opt =
                eval_chunk_blocks_ll(prep, bound, max_eta, init_s0, ties, &cs.etas, &cs.r_vals);
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ll_v) = ll_opt {
                g.chunk_ll[cid] = ll_v;
                g.chunk_ok[cid] = true;
            } else {
                g.chunk_ok[cid] = false;
            }
        }
        CoxCmd::Stop => {}
    }
}

/// Computes baseline hazards directly from converged chunk risk vectors `r_vals` and `strata_max_eta`.
fn compute_baseline_hazards_from_chunks(
    prepared: &[PreparedStratum],
    chunk_r_slices: &[&[f64]],
    chunk_ranges: &[Vec<usize>],
    strata_max_eta: &[f64],
    mean_shift_global: f64,
    beta_std: &[f64],
    ties: TieHandling,
) -> Vec<BaselineHazardStratum> {
    let mut out = Vec::with_capacity(prepared.len());
    for (s_idx, prep) in prepared.iter().enumerate() {
        let max_eta_orig = strata_max_eta[s_idx]
            + mean_shift_global
            + dot_unrolled4(&prep.stratum_mean_std, beta_std);
        let inv_shift = (-max_eta_orig).exp();
        let use_mul = inv_shift.is_finite() && inv_shift > 0.0;
        let weights = prep.weights.as_deref();

        let mut s0 = NeumaierSum::new();
        let mut rev_times = Vec::new();
        let mut rev_jumps = Vec::new();

        for (c_idx, &cid) in chunk_ranges[s_idx].iter().enumerate() {
            let bound = prep.chunks[c_idx];
            let obs_base = bound.obs_start;
            let r_vals = chunk_r_slices[cid];

            for blk in &prep.blocks[bound.b_start..bound.b_end] {
                let mut c0 = 0.0;
                for &r in &r_vals[(blk.cens_start - obs_base)..(blk.cens_end - obs_base)] {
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
                        w_ev += weights.map_or(1.0, |ws| ws[pos]);
                        d0 += r_vals[pos - obs_base];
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
                    rev_times.push(blk.time);
                    rev_jumps.push(jump);
                }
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
            stratum: prep.stratum_id,
            times: rev_times,
            cum_hazard,
            survival,
        });
    }
    out
}

fn compute_baseline_hazards_prepared(
    prepared: &[PreparedStratum],
    linear_predictors: &[f64],
    ties: TieHandling,
) -> Vec<BaselineHazardStratum> {
    let mut out = Vec::with_capacity(prepared.len());
    for prep in prepared {
        let weights = prep.weights.as_deref();
        let mut max_eta = f64::NEG_INFINITY;
        for &orig in &prep.orig_indices {
            if linear_predictors[orig] > max_eta {
                max_eta = linear_predictors[orig];
            }
        }
        let inv_shift = (-max_eta).exp();
        let use_mul = inv_shift.is_finite() && inv_shift > 0.0;
        let mut s0 = NeumaierSum::new();
        let mut rev_times = Vec::new();
        let mut rev_jumps = Vec::new();

        for blk in &prep.blocks {
            let mut c0 = 0.0;
            for pos in blk.cens_start..blk.cens_end {
                let orig = prep.orig_indices[pos];
                let w = weights.map_or(1.0, |ws| ws[pos]);
                c0 += w * (linear_predictors[orig] - max_eta).exp();
            }
            if c0 != 0.0 {
                s0.add(c0);
            }
            if blk.ev_start < blk.ev_end {
                let d_count = blk.ev_end - blk.ev_start;
                let mut w_ev = 0.0;
                let mut d0 = 0.0;
                for pos in blk.ev_start..blk.ev_end {
                    let orig = prep.orig_indices[pos];
                    let w = weights.map_or(1.0, |ws| ws[pos]);
                    w_ev += w;
                    d0 += w * (linear_predictors[orig] - max_eta).exp();
                }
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
                rev_times.push(blk.time);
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
            stratum: prep.stratum_id,
            times: rev_times,
            cum_hazard,
            survival,
        });
    }
    out
}

/// Computes the per-stratum Lin-Wei (1989) score-residual meat matrix directly over
/// contiguous standardized `PreparedStratum` storage using 4-row tiled `S0/S1` updates.
fn robust_meat_stratum(
    prep: &PreparedStratum,
    beta_std: &[f64],
    ties: TieHandling,
    meat_out: &mut [f64],
) {
    let m = prep.m;
    let p = prep.p;
    let tri_len = p * (p + 1) / 2;
    let x_flat = &prep.x_flat;
    let weights = prep.weights.as_deref();
    let offsets = prep.offsets.as_deref();

    let mut etas = vec![0.0; m];
    let Some(max_eta) = compute_etas_slice(x_flat, offsets, beta_std, p, &mut etas) else {
        meat_out.fill(0.0);
        return;
    };
    let mut r_unit = vec![0.0; m];
    let mut r_w = vec![0.0; m];
    for i in 0..m {
        let ru = (etas[i] - max_eta).exp();
        r_unit[i] = ru;
        r_w[i] = weights.map_or(ru, |ws| ws[i] * ru);
    }

    let mut s0 = NeumaierSum::new();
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
    let mut meat_acc = vec![NeumaierSum::new(); tri_len];

    let n_ev_est = prep.blocks.len();
    let mut blk_h_full = Vec::with_capacity(n_ev_est);
    let mut blk_h_ev = Vec::with_capacity(n_ev_est);
    let mut blk_xbar_flat = Vec::with_capacity(n_ev_est * p);
    let mut blk_g_full_flat = Vec::with_capacity(n_ev_est * p);
    let mut blk_g_ev_flat = Vec::with_capacity(n_ev_est * p);
    let mut blk_ev_id = vec![usize::MAX; prep.blocks.len()];

    for (b_idx, blk) in prep.blocks.iter().enumerate() {
        let mut cur = blk.cens_start;
        while cur < blk.cens_end {
            let batch_end = (cur + 64).min(blk.cens_end);
            let mut c0 = 0.0;
            c1.fill(0.0);
            accum_batch_s0_s1(
                &x_flat[cur * p..batch_end * p],
                &r_w[cur..batch_end],
                p,
                &mut c0,
                &mut c1,
            );
            s0.add(c0);
            for j in 0..p {
                s1[j].add(c1[j]);
            }
            cur = batch_end;
        }

        if blk.ev_start < blk.ev_end {
            let d_count = blk.ev_end - blk.ev_start;
            let w_ev: f64 = match weights {
                Some(ws) => ws[blk.ev_start..blk.ev_end].iter().sum(),
                None => d_count as f64,
            };
            let mut d0 = 0.0;
            d1.fill(0.0);
            let mut cur = blk.ev_start;
            while cur < blk.ev_end {
                let batch_end = (cur + 64).min(blk.ev_end);
                let mut b0 = 0.0;
                c1.fill(0.0);
                accum_batch_s0_s1(
                    &x_flat[cur * p..batch_end * p],
                    &r_w[cur..batch_end],
                    p,
                    &mut b0,
                    &mut c1,
                );
                d0 += b0;
                for j in 0..p {
                    d1[j] += c1[j];
                }
                cur = batch_end;
            }
            s0.add(d0);
            for j in 0..p {
                s1[j].add(d1[j]);
                s1_vals[j] = s1[j].total();
            }
            let s0_val = s0.total();

            let ev_id = blk_h_full.len();
            blk_ev_id[b_idx] = ev_id;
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

    // Reverse sweep over blocks (ascending time order).
    let mut cum_h_strict = NeumaierSum::new();
    let mut cum_g_strict = vec![NeumaierSum::new(); p];
    let mut batch_count = 0usize;
    batch_meat.fill(0.0);

    for (b_idx, blk) in prep.blocks.iter().enumerate().rev() {
        let ev_id = blk_ev_id[b_idx];
        let h_prev = cum_h_strict.total();
        for j in 0..p {
            g_prev[j] = cum_g_strict[j].total();
        }

        if ev_id != usize::MAX {
            let off = ev_id * p;
            let h_c = h_prev + blk_h_full[ev_id];
            let h_e = h_prev + blk_h_ev[ev_id];
            for pos in blk.cens_start..blk.cens_end {
                let w = weights.map_or(1.0, |ws| ws[pos]);
                let ru = r_unit[pos];
                let row = &x_flat[pos * p..(pos + 1) * p];
                for j in 0..p {
                    let g_tot = g_prev[j] + blk_g_full_flat[off + j];
                    u_i[j] = -ru * (row[j] * h_c - g_tot);
                }
                add_outer_upper_unrolled4(&mut batch_meat, w * w, &u_i);
                batch_count += 1;
                if batch_count == 64 {
                    for k in 0..tri_len {
                        meat_acc[k].add(batch_meat[k]);
                    }
                    batch_meat.fill(0.0);
                    batch_count = 0;
                }
            }
            for pos in blk.ev_start..blk.ev_end {
                let w = weights.map_or(1.0, |ws| ws[pos]);
                let ru = r_unit[pos];
                let row = &x_flat[pos * p..(pos + 1) * p];
                for j in 0..p {
                    let g_tot = g_prev[j] + blk_g_ev_flat[off + j];
                    u_i[j] = (row[j] - blk_xbar_flat[off + j]) - ru * (row[j] * h_e - g_tot);
                }
                add_outer_upper_unrolled4(&mut batch_meat, w * w, &u_i);
                batch_count += 1;
                if batch_count == 64 {
                    for k in 0..tri_len {
                        meat_acc[k].add(batch_meat[k]);
                    }
                    batch_meat.fill(0.0);
                    batch_count = 0;
                }
            }
            cum_h_strict.add(blk_h_full[ev_id]);
            for j in 0..p {
                cum_g_strict[j].add(blk_g_full_flat[off + j]);
            }
        } else {
            for pos in blk.cens_start..blk.cens_end {
                let w = weights.map_or(1.0, |ws| ws[pos]);
                let ru = r_unit[pos];
                let row = &x_flat[pos * p..(pos + 1) * p];
                for j in 0..p {
                    u_i[j] = -ru * (row[j] * h_prev - g_prev[j]);
                }
                add_outer_upper_unrolled4(&mut batch_meat, w * w, &u_i);
                batch_count += 1;
                if batch_count == 64 {
                    for k in 0..tri_len {
                        meat_acc[k].add(batch_meat[k]);
                    }
                    batch_meat.fill(0.0);
                    batch_count = 0;
                }
            }
        }
    }
    if batch_count > 0 {
        for k in 0..tri_len {
            meat_acc[k].add(batch_meat[k]);
        }
    }
    for (slot, acc) in meat_out.iter_mut().zip(meat_acc) {
        *slot = acc.total();
    }
}

/// Computes the Lin-Wei (1989) robust sandwich covariance $\mathcal{I}^{-1} B \mathcal{I}^{-1}$
/// in parallel across strata directly over contiguous standardized `PreparedStratum` storage.
fn compute_robust_covariance_prepared(
    prepared: &[PreparedStratum],
    beta_std: &[f64],
    cov_model: &Matrix,
    ties: TieHandling,
    workers: usize,
) -> Result<Matrix> {
    let p = beta_std.len();
    let tri_len = p * (p + 1) / 2;
    let n_strata = prepared.len();
    let mut meat_parts = vec![0.0; n_strata * tri_len];

    if n_strata >= 2 && workers > 1 {
        let active = workers.min(n_strata);
        let chunk_s = n_strata.div_ceil(active);
        std::thread::scope(|scope| {
            for (p_chunk, m_chunk) in prepared
                .chunks(chunk_s)
                .zip(meat_parts.chunks_mut(chunk_s * tri_len))
            {
                scope.spawn(move || {
                    for (prep, out_slice) in p_chunk.iter().zip(m_chunk.chunks_mut(tri_len)) {
                        robust_meat_stratum(prep, beta_std, ties, out_slice);
                    }
                });
            }
        });
    } else {
        for (prep, out_slice) in prepared.iter().zip(meat_parts.chunks_mut(tri_len)) {
            robust_meat_stratum(prep, beta_std, ties, out_slice);
        }
    }

    let mut meat_upper = vec![NeumaierSum::new(); tri_len];
    for part in meat_parts.chunks_exact(tri_len) {
        for k in 0..tri_len {
            meat_upper[k].add(part[k]);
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

/// Computes per-stratum concordance numerator and denominator using a single Fenwick query
/// per event (paired with a direct `rank_weight` frequency table for exact tie counts).
fn concordance_stratum(prep: &PreparedStratum, linear_predictors: &[f64]) -> (f64, f64) {
    let m = prep.m;
    if m < 2 {
        return (0.0, 0.0);
    }
    let weights = prep.weights.as_deref();
    let mut lp_pairs: Vec<(f64, usize)> = Vec::with_capacity(m);
    for (local_pos, &orig_idx) in prep.orig_indices.iter().enumerate() {
        lp_pairs.push((linear_predictors[orig_idx], local_pos));
    }
    lp_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut ranks = vec![0usize; m];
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
    let mut rank_weight = vec![0.0; cur_rank + 1];
    let mut total_in_tree = 0.0;
    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();

    for blk in &prep.blocks {
        match weights {
            Some(ws) => {
                for pos in blk.cens_start..blk.cens_end {
                    let w = ws[pos];
                    let r = ranks[pos];
                    bit.add(r, w);
                    rank_weight[r] += w;
                    total_in_tree += w;
                }
                for pos in blk.ev_start..blk.ev_end {
                    let w = ws[pos];
                    let r = ranks[pos];
                    let less_w = bit.prefix_sum(r - 1);
                    let tie_w = rank_weight[r];
                    num.add(w * (less_w + 0.5 * tie_w));
                    den.add(w * total_in_tree);
                }
                for pos in blk.ev_start..blk.ev_end {
                    let w = ws[pos];
                    let r = ranks[pos];
                    bit.add(r, w);
                    rank_weight[r] += w;
                    total_in_tree += w;
                }
            }
            None => {
                for &r in &ranks[blk.cens_start..blk.cens_end] {
                    bit.add(r, 1.0);
                    rank_weight[r] += 1.0;
                    total_in_tree += 1.0;
                }
                for &r in &ranks[blk.ev_start..blk.ev_end] {
                    let less_w = bit.prefix_sum(r - 1);
                    let tie_w = rank_weight[r];
                    num.add(less_w + 0.5 * tie_w);
                    den.add(total_in_tree);
                }
                for &r in &ranks[blk.ev_start..blk.ev_end] {
                    bit.add(r, 1.0);
                    rank_weight[r] += 1.0;
                    total_in_tree += 1.0;
                }
            }
        }
    }

    (num.total(), den.total())
}

/// Computes Harrell's concordance index ($C$-index) within strata in parallel ($O(N \log N)$).
fn compute_concordance_prepared(
    prepared: &[PreparedStratum],
    linear_predictors: &[f64],
    workers: usize,
) -> Option<f64> {
    let n_strata = prepared.len();
    let results: Vec<(f64, f64)> = if n_strata >= 2 && workers > 1 {
        let mut out = vec![(0.0, 0.0); n_strata];
        let active = workers.min(n_strata);
        let chunk_s = n_strata.div_ceil(active);
        std::thread::scope(|scope| {
            for (p_chunk, o_chunk) in prepared.chunks(chunk_s).zip(out.chunks_mut(chunk_s)) {
                scope.spawn(move || {
                    for (prep, slot) in p_chunk.iter().zip(o_chunk.iter_mut()) {
                        *slot = concordance_stratum(prep, linear_predictors);
                    }
                });
            }
        });
        out
    } else {
        prepared
            .iter()
            .map(|prep| concordance_stratum(prep, linear_predictors))
            .collect()
    };

    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();
    for (n_s, d_s) in results {
        num.add(n_s);
        den.add(d_s);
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
    let (means, scales) = column_stats_strict_parallel(x, &data.covariate_names, workers)?;
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    let x_orig_slice = x.as_slice();

    let raw_strata = partition_items_by_stratum(data);
    let n_strata = raw_strata.len();
    let per_stratum_chunks = if n_strata == 1 {
        workers
    } else if workers > n_strata {
        (workers / n_strata).max(1)
    } else {
        1
    };

    // Sort strata and fuse standardization directly into contiguous `x_flat` buffers in parallel.
    let prepared: Vec<PreparedStratum> = if n_strata >= 2 && n >= 2_048 && workers > 1 {
        let mut slots: Vec<Option<PreparedStratum>> = (0..n_strata).map(|_| None).collect();
        let active = workers.min(n_strata);
        let chunk_s = n_strata.div_ceil(active);
        let means_ref = &means;
        let inv_ref = &inv_scales;
        let weights_ref = data.weights.as_deref();
        let offsets_ref = data.offsets.as_deref();
        std::thread::scope(|scope| {
            let mut raw_iter = raw_strata.into_iter();
            let mut slot_rest = slots.as_mut_slice();
            while !slot_rest.is_empty() {
                let take = chunk_s.min(slot_rest.len());
                let (s_chunk, s_next) = slot_rest.split_at_mut(take);
                slot_rest = s_next;
                let batch: Vec<(usize, Vec<CoxSortItem>)> = raw_iter.by_ref().take(take).collect();
                scope.spawn(move || {
                    for ((sid, items), slot) in batch.into_iter().zip(s_chunk.iter_mut()) {
                        *slot = Some(PreparedStratum::build_fused(
                            sid,
                            items,
                            x_orig_slice,
                            means_ref,
                            inv_ref,
                            p,
                            weights_ref,
                            offsets_ref,
                            per_stratum_chunks,
                            config.ties,
                        ));
                    }
                });
            }
        });
        slots.into_iter().flatten().collect()
    } else {
        raw_strata
            .into_iter()
            .map(|(sid, items)| {
                PreparedStratum::build_fused(
                    sid,
                    items,
                    x_orig_slice,
                    &means,
                    &inv_scales,
                    p,
                    data.weights.as_deref(),
                    data.offsets.as_deref(),
                    per_stratum_chunks,
                    config.ties,
                )
            })
            .collect()
    };

    let tri_len = p * (p + 1) / 2;
    let mut global_ev_wx_acc = vec![NeumaierSum::new(); p];
    for prep in &prepared {
        for (acc, &v) in global_ev_wx_acc.iter_mut().zip(prep.total_ev_wx.iter()) {
            acc.add(v);
        }
    }
    let global_ev_wx: Vec<f64> = global_ev_wx_acc
        .into_iter()
        .map(NeumaierSum::total)
        .collect();

    let mut chunk_tasks: Vec<(usize, usize)> = Vec::new();
    let mut stratum_chunk_ids: Vec<Vec<usize>> = Vec::with_capacity(n_strata);
    let mut total_ev_blocks = 0usize;
    let mut total_tie_blocks = 0usize;
    let mut max_chunks_in_stratum = 1usize;

    for (s_idx, prep) in prepared.iter().enumerate() {
        let nc = prep.chunks.len();
        if nc > max_chunks_in_stratum {
            max_chunks_in_stratum = nc;
        }
        let mut ids = Vec::with_capacity(nc);
        for (c_idx, cb) in prep.chunks.iter().enumerate() {
            ids.push(chunk_tasks.len());
            chunk_tasks.push((s_idx, c_idx));
            total_ev_blocks += cb.n_ev_blocks;
            total_tie_blocks += cb.n_tie_blocks;
        }
        stratum_chunk_ids.push(ids);
    }
    let total_chunks = chunk_tasks.len();
    let use_ev_cache = max_chunks_in_stratum > 1 && {
        // Compact O(p) Abel cache: zero s2/d2/sum_wx arrays!
        let bytes_per_ev = (5 + p) * 8;
        let bytes_per_tie = (1 + p) * 8;
        total_ev_blocks
            .saturating_mul(bytes_per_ev)
            .saturating_add(total_tie_blocks.saturating_mul(bytes_per_tie))
            <= MAX_EV_CACHE_BYTES
    };
    let use_parallel = workers > 1 && total_chunks >= 2 && n >= 2_048;
    let all_single_chunk = max_chunks_in_stratum == 1;

    let mut chunk_states: Vec<ChunkState> = chunk_tasks
        .iter()
        .map(|&(s_idx, c_idx)| {
            let cb = prepared[s_idx].chunks[c_idx];
            let count = cb.obs_end - cb.obs_start;
            let cache = if use_ev_cache && prepared[s_idx].chunks.len() > 1 {
                Some(EvBlockCache::new(cb.n_ev_blocks, cb.n_tie_blocks, p))
            } else {
                None
            };
            ChunkState::new(s_idx, count, p, cache)
        })
        .collect();

    // Shared Newton state populated inside the single persistent worker scope.
    let zero_beta = vec![0.0; p];
    let init_beta_std: Vec<f64> = match &config.init_beta {
        Some(init) => init
            .iter()
            .zip(scales.iter())
            .map(|(&b, &s)| b * s)
            .collect(),
        None => vec![0.0; p],
    };
    let mut beta_std = init_beta_std.clone();
    let mut ll_null = 0.0;
    let mut score_test = ChiSquareTest {
        statistic: 0.0,
        df: p,
        p_value: 1.0,
    };
    let mut ll = 0.0;
    let mut score = vec![0.0; p];
    let mut info = Matrix::zeros(p, p);
    let mut iterations = 0usize;
    let mut converged = false;
    let mut ws_matches_beta = true;
    let mut last_delta = f64::INFINITY;
    let mut strata_max_eta_final = vec![f64::NEG_INFINITY; n_strata];

    let reduce_abel = |shared_ref: &CoxShared| -> Result<Option<(f64, Vec<f64>, Matrix)>> {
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
            let i_off = cid * tri_len;
            for k in 0..tri_len {
                pos_acc[k].add(shared_ref.chunk_pos_info[i_off + k]);
                neg_acc[k].add(shared_ref.chunk_neg_info[i_off + k]);
            }
        }
        let pos_vec: Vec<f64> = pos_acc.into_iter().map(NeumaierSum::total).collect();
        let neg_vec: Vec<f64> = neg_acc.into_iter().map(NeumaierSum::total).collect();
        if has_info_cancellation(&pos_vec, &neg_vec, p) {
            return Err(CoxphError::SingularMatrix {
                context: "abel_cancel".to_string(),
                min_pivot: 0.0,
            });
        }
        let sc_vec: Vec<f64> = global_ev_wx
            .iter()
            .zip(pos_s1_acc)
            .map(|(&ev, ps)| ev - ps.total())
            .collect();
        let in_vec: Vec<f64> = pos_vec
            .iter()
            .zip(neg_vec.iter())
            .map(|(&pv, &nv)| pv - nv)
            .collect();
        let mat = match Matrix::from_symmetric_upper(p, &in_vec) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        Ok(Some((ll_sum.total(), sc_vec, mat)))
    };

    let reduce_full_exact = |shared_ref: &CoxShared| -> Option<(f64, Vec<f64>, Matrix)> {
        let mut ll_sum = NeumaierSum::new();
        let mut sc_acc = vec![NeumaierSum::new(); p];
        let mut in_acc = vec![NeumaierSum::new(); tri_len];
        for cid in 0..total_chunks {
            if !shared_ref.chunk_ok[cid] {
                return None;
            }
            ll_sum.add(shared_ref.chunk_ll[cid]);
            let s_off = cid * p;
            for j in 0..p {
                sc_acc[j].add(shared_ref.chunk_score[s_off + j]);
            }
            let i_off = cid * tri_len;
            for k in 0..tri_len {
                in_acc[k].add(shared_ref.chunk_info[i_off + k]);
            }
        }
        let sc_vec: Vec<f64> = sc_acc.into_iter().map(NeumaierSum::total).collect();
        let in_vec: Vec<f64> = in_acc.into_iter().map(NeumaierSum::total).collect();
        let mat = Matrix::from_symmetric_upper(p, &in_vec).ok()?;
        Some((ll_sum.total(), sc_vec, mat))
    };

    let newton_result: Result<()> = if use_parallel {
        let b_start = Barrier::new(total_chunks);
        let b_end = Barrier::new(total_chunks);
        let shared = Mutex::new(CoxShared::new(n_strata, total_chunks, p));

        std::thread::scope(|scope| {
            let mut cs_iter = chunk_states.iter_mut();
            let cs0 = match cs_iter.next() {
                Some(c) => c,
                None => return Err(CoxphError::EmptyData),
            };
            let rest_cs: Vec<&mut ChunkState> = cs_iter.collect();

            for (offset, cs_w) in rest_cs.into_iter().enumerate() {
                let cid = offset + 1;
                let (s_idx, c_idx) = chunk_tasks[cid];
                let prep_ref = &prepared[s_idx];
                let bound = prep_ref.chunks[c_idx];
                let b_start_ref = &b_start;
                let b_end_ref = &b_end;
                let shared_ref = &shared;
                let ties = config.ties;
                scope.spawn(move || loop {
                    b_start_ref.wait();
                    let cmd = {
                        let g = shared_ref.lock().unwrap_or_else(|e| e.into_inner());
                        g.cmd
                    };
                    if matches!(cmd, CoxCmd::Stop) {
                        break;
                    }
                    run_cox_worker_cmd(cid, cmd, prep_ref, bound, p, ties, shared_ref, cs_w);
                    b_end_ref.wait();
                });
            }

            let (s0_idx, c0_idx) = chunk_tasks[0];
            let prep0 = &prepared[s0_idx];
            let bound0 = prep0.chunks[c0_idx];
            let dispatch = |cmd: CoxCmd, cs0_ref: &mut ChunkState| {
                {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.cmd = cmd;
                }
                b_start.wait();
                run_cox_worker_cmd(0, cmd, prep0, bound0, p, config.ties, &shared, cs0_ref);
                b_end.wait();
            };

            let eval_full_pool =
                |beta_cand: &[f64], cs0_ref: &mut ChunkState| -> Option<(f64, Vec<f64>, Matrix)> {
                    {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        g.beta.copy_from_slice(beta_cand);
                    }
                    if all_single_chunk {
                        dispatch(CoxCmd::SingleFull, cs0_ref);
                        let res = {
                            let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            reduce_abel(&g)
                        };
                        match res {
                            Ok(opt) => opt,
                            Err(_) => {
                                dispatch(CoxCmd::SingleExactFallback, cs0_ref);
                                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                                reduce_full_exact(&g)
                            }
                        }
                    } else if use_ev_cache {
                        dispatch(CoxCmd::MultiPhase1, cs0_ref);
                        let p1_ok = {
                            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            let mut ok = true;
                            for (s_i, cids) in stratum_chunk_ids.iter().enumerate() {
                                let mut m_eta = f64::NEG_INFINITY;
                                for &cid in cids {
                                    if !g.chunk_ok[cid] {
                                        ok = false;
                                        break;
                                    }
                                    if g.chunk_max_eta[cid] > m_eta {
                                        m_eta = g.chunk_max_eta[cid];
                                    }
                                }
                                if !ok {
                                    break;
                                }
                                g.strata_max_eta[s_i] = m_eta;
                            }
                            ok
                        };
                        if !p1_ok {
                            return None;
                        }

                        dispatch(CoxCmd::MultiPhase2, cs0_ref);
                        {
                            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            let mut pref_s1 = vec![NeumaierSum::new(); p];
                            for cids in &stratum_chunk_ids {
                                let mut pref_s0 = NeumaierSum::new();
                                pref_s1.fill(NeumaierSum::new());
                                for &cid in cids {
                                    g.init_s0[cid] = pref_s0.total();
                                    let off1 = cid * p;
                                    for j in 0..p {
                                        g.init_s1[off1 + j] = pref_s1[j].total();
                                        pref_s1[j].add(g.chunk_s1[off1 + j]);
                                    }
                                    pref_s0.add(g.chunk_s0[cid]);
                                }
                            }
                        }

                        dispatch(CoxCmd::MultiPhase2b, cs0_ref);
                        let p2b_ok = {
                            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            let mut ok = true;
                            for cids in &stratum_chunk_ids {
                                let mut suff_h = NeumaierSum::new();
                                for &cid in cids.iter().rev() {
                                    if !g.chunk_ok[cid] {
                                        ok = false;
                                        break;
                                    }
                                    g.init_h_strict[cid] = suff_h.total();
                                    suff_h.add(g.chunk_h_tot[cid]);
                                }
                                if !ok {
                                    break;
                                }
                            }
                            ok
                        };
                        if !p2b_ok {
                            return None;
                        }

                        dispatch(CoxCmd::MultiPhase3, cs0_ref);
                        let res = {
                            let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            reduce_abel(&g)
                        };
                        match res {
                            Ok(opt) => opt,
                            Err(_) => {
                                dispatch(CoxCmd::MultiExactPhase2, cs0_ref);
                                {
                                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                                    let mut pref_s1 = vec![NeumaierSum::new(); p];
                                    let mut pref_s2 = vec![NeumaierSum::new(); tri_len];
                                    for cids in &stratum_chunk_ids {
                                        let mut pref_s0 = NeumaierSum::new();
                                        pref_s1.fill(NeumaierSum::new());
                                        pref_s2.fill(NeumaierSum::new());
                                        for &cid in cids {
                                            g.init_s0[cid] = pref_s0.total();
                                            let off1 = cid * p;
                                            for j in 0..p {
                                                g.init_s1[off1 + j] = pref_s1[j].total();
                                                pref_s1[j].add(g.chunk_s1[off1 + j]);
                                            }
                                            let off2 = cid * tri_len;
                                            for k in 0..tri_len {
                                                g.init_s2[off2 + k] = pref_s2[k].total();
                                                pref_s2[k].add(g.chunk_s2[off2 + k]);
                                            }
                                            pref_s0.add(g.chunk_s0[cid]);
                                        }
                                    }
                                }
                                dispatch(CoxCmd::MultiExactPhase3, cs0_ref);
                                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                                reduce_full_exact(&g)
                            }
                        }
                    } else {
                        dispatch(CoxCmd::MultiPhase1, cs0_ref);
                        let p1_ok = {
                            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            let mut ok = true;
                            for (s_i, cids) in stratum_chunk_ids.iter().enumerate() {
                                let mut m_eta = f64::NEG_INFINITY;
                                for &cid in cids {
                                    if !g.chunk_ok[cid] {
                                        ok = false;
                                        break;
                                    }
                                    if g.chunk_max_eta[cid] > m_eta {
                                        m_eta = g.chunk_max_eta[cid];
                                    }
                                }
                                if !ok {
                                    break;
                                }
                                g.strata_max_eta[s_i] = m_eta;
                            }
                            ok
                        };
                        if !p1_ok {
                            return None;
                        }
                        dispatch(CoxCmd::MultiExactPhase2, cs0_ref);
                        {
                            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                            let mut pref_s1 = vec![NeumaierSum::new(); p];
                            let mut pref_s2 = vec![NeumaierSum::new(); tri_len];
                            for cids in &stratum_chunk_ids {
                                let mut pref_s0 = NeumaierSum::new();
                                pref_s1.fill(NeumaierSum::new());
                                pref_s2.fill(NeumaierSum::new());
                                for &cid in cids {
                                    g.init_s0[cid] = pref_s0.total();
                                    let off1 = cid * p;
                                    for j in 0..p {
                                        g.init_s1[off1 + j] = pref_s1[j].total();
                                        pref_s1[j].add(g.chunk_s1[off1 + j]);
                                    }
                                    let off2 = cid * tri_len;
                                    for k in 0..tri_len {
                                        g.init_s2[off2 + k] = pref_s2[k].total();
                                        pref_s2[k].add(g.chunk_s2[off2 + k]);
                                    }
                                    pref_s0.add(g.chunk_s0[cid]);
                                }
                            }
                        }
                        dispatch(CoxCmd::MultiExactPhase3, cs0_ref);
                        let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        reduce_full_exact(&g)
                    }
                };

            let eval_ll_pool = |beta_cand: &[f64], cs0_ref: &mut ChunkState| -> Option<f64> {
                {
                    let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.beta.copy_from_slice(beta_cand);
                }
                if all_single_chunk {
                    dispatch(CoxCmd::LlSingle, cs0_ref);
                } else {
                    dispatch(CoxCmd::LlPhase1, cs0_ref);
                    let p1_ok = {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        let mut ok = true;
                        for (s_i, cids) in stratum_chunk_ids.iter().enumerate() {
                            let mut m_eta = f64::NEG_INFINITY;
                            for &cid in cids {
                                if !g.chunk_ok[cid] {
                                    ok = false;
                                    break;
                                }
                                if g.chunk_max_eta[cid] > m_eta {
                                    m_eta = g.chunk_max_eta[cid];
                                }
                            }
                            if !ok {
                                break;
                            }
                            g.strata_max_eta[s_i] = m_eta;
                        }
                        ok
                    };
                    if !p1_ok {
                        return None;
                    }

                    dispatch(CoxCmd::LlPhase2, cs0_ref);
                    {
                        let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        for cids in &stratum_chunk_ids {
                            let mut pref_s0 = NeumaierSum::new();
                            for &cid in cids {
                                g.init_s0[cid] = pref_s0.total();
                                pref_s0.add(g.chunk_s0[cid]);
                            }
                        }
                    }

                    dispatch(CoxCmd::LlPhase3, cs0_ref);
                }
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                let mut total = NeumaierSum::new();
                for cid in 0..total_chunks {
                    if !g.chunk_ok[cid] {
                        return None;
                    }
                    total.add(g.chunk_ll[cid]);
                }
                let v = total.total();
                v.is_finite().then_some(v)
            };

            let run_res: Result<()> = (|| {
                let (ln0, sc0, in0) =
                    eval_full_pool(&zero_beta, cs0).ok_or_else(|| CoxphError::SingularMatrix {
                        context: "fit_coxph (null evaluation)".to_string(),
                        min_pivot: 0.0,
                    })?;
                ll_null = ln0;
                let inv_u = solve_spd_or_pivoted(&in0, &sc0, config.singular_tol)?;
                let score_stat = dot_unrolled4(&sc0, &inv_u).max(0.0);
                score_test = ChiSquareTest {
                    statistic: score_stat,
                    df: p,
                    p_value: chi2_sf(score_stat, p)?,
                };

                if config.init_beta.is_none() {
                    ll = ln0;
                    score = sc0;
                    info = in0;
                } else {
                    let (li, si, ii) = eval_full_pool(&beta_std, cs0).ok_or_else(|| {
                        CoxphError::InvalidParameter {
                            name: "init_beta".to_string(),
                            reason: "initial parameter vector produced non-finite likelihood"
                                .to_string(),
                        }
                    })?;
                    ll = li;
                    score = si;
                    info = ii;
                }

                let mut candidate = vec![0.0; p];
                for iter in 1..=config.max_iter {
                    iterations = iter;
                    let (delta, damping) = solve_spd_damped(&info, &score, config.singular_tol)?;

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
                        alpha_step = 0.5;
                        for _ in 1..=config.max_step_halvings {
                            for j in 0..p {
                                candidate[j] = beta_std[j] + alpha_step * delta[j];
                            }
                            if let Some(next_ll) = eval_ll_pool(&candidate, cs0) {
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
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                strata_max_eta_final.copy_from_slice(&g.strata_max_eta);
                Ok(())
            })();

            // Always release all spawned worker threads before leaving `std::thread::scope`.
            {
                let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                g.cmd = CoxCmd::Stop;
            }
            b_start.wait();
            run_res
        })
    } else {
        // Serial single-pass path (zero Barrier/Mutex/spawn overhead) using exact Abel summation.
        let eval_full_serial = |beta_cand: &[f64],
                                states: &mut [ChunkState],
                                max_etas_out: &mut [f64]|
         -> Option<(f64, Vec<f64>, Matrix)> {
            let mut ll_sum = NeumaierSum::new();
            let mut pos_s1_acc = vec![NeumaierSum::new(); p];
            let mut pos_acc = vec![NeumaierSum::new(); tri_len];
            let mut neg_acc = vec![NeumaierSum::new(); tri_len];
            for cid in 0..total_chunks {
                let (s_idx, c_idx) = chunk_tasks[cid];
                let prep = &prepared[s_idx];
                let bound = prep.chunks[c_idx];
                let cs = &mut states[cid];
                if !eval_chunk_abel_single(prep, bound, beta_cand, config.ties, cs) {
                    return None;
                }
                max_etas_out[s_idx] = cs.max_eta;
                ll_sum.add(cs.ll_out);
                for j in 0..p {
                    pos_s1_acc[j].add(cs.score_out[j]);
                }
                for k in 0..tri_len {
                    pos_acc[k].add(cs.pos_info_out[k]);
                    neg_acc[k].add(cs.neg_info_out[k]);
                }
            }
            let pos_vec: Vec<f64> = pos_acc.into_iter().map(NeumaierSum::total).collect();
            let neg_vec: Vec<f64> = neg_acc.into_iter().map(NeumaierSum::total).collect();
            if has_info_cancellation(&pos_vec, &neg_vec, p) {
                let mut ll_ex = NeumaierSum::new();
                let mut sc_ex = vec![NeumaierSum::new(); p];
                let mut in_ex = vec![NeumaierSum::new(); tri_len];
                for cid in 0..total_chunks {
                    let (s_idx, c_idx) = chunk_tasks[cid];
                    let prep = &prepared[s_idx];
                    let bound = prep.chunks[c_idx];
                    let cs = &mut states[cid];
                    cs.init_s0 = 0.0;
                    cs.init_s1.fill(0.0);
                    cs.init_s2.fill(0.0);
                    if !eval_chunk_blocks_full_direct(
                        prep,
                        bound,
                        Some(beta_cand),
                        config.ties,
                        cs,
                        0.0,
                    ) {
                        return None;
                    }
                    max_etas_out[s_idx] = cs.max_eta;
                    ll_ex.add(cs.ll_out);
                    for j in 0..p {
                        sc_ex[j].add(cs.score_out[j]);
                    }
                    for k in 0..tri_len {
                        in_ex[k].add(cs.info_out[k]);
                    }
                }
                let sc_vec: Vec<f64> = sc_ex.into_iter().map(NeumaierSum::total).collect();
                let in_vec: Vec<f64> = in_ex.into_iter().map(NeumaierSum::total).collect();
                let mat = Matrix::from_symmetric_upper(p, &in_vec).ok()?;
                return Some((ll_ex.total(), sc_vec, mat));
            }
            let sc_vec: Vec<f64> = global_ev_wx
                .iter()
                .zip(pos_s1_acc)
                .map(|(&ev, ps)| ev - ps.total())
                .collect();
            let in_vec: Vec<f64> = pos_vec
                .iter()
                .zip(neg_vec.iter())
                .map(|(&pv, &nv)| pv - nv)
                .collect();
            let mat = Matrix::from_symmetric_upper(p, &in_vec).ok()?;
            Some((ll_sum.total(), sc_vec, mat))
        };

        let eval_ll_serial = |beta_cand: &[f64], states: &mut [ChunkState]| -> Option<f64> {
            let mut total = NeumaierSum::new();
            for cid in 0..total_chunks {
                let (s_idx, c_idx) = chunk_tasks[cid];
                let prep = &prepared[s_idx];
                let bound = prep.chunks[c_idx];
                let cs = &mut states[cid];
                let x_slice = &prep.x_flat[bound.obs_start * p..bound.obs_end * p];
                let w_slice = prep
                    .weights
                    .as_deref()
                    .map(|w| &w[bound.obs_start..bound.obs_end]);
                let off_slice = prep
                    .offsets
                    .as_deref()
                    .map(|o| &o[bound.obs_start..bound.obs_end]);
                let m_eta = compute_etas_slice(x_slice, off_slice, beta_cand, p, &mut cs.etas)?;
                fill_r_slice(&cs.etas, w_slice, m_eta, &mut cs.r_vals);
                total.add(eval_chunk_blocks_ll(
                    prep,
                    bound,
                    m_eta,
                    0.0,
                    config.ties,
                    &cs.etas,
                    &cs.r_vals,
                )?);
            }
            let v = total.total();
            v.is_finite().then_some(v)
        };

        let (ln0, sc0, in0) =
            eval_full_serial(&zero_beta, &mut chunk_states, &mut strata_max_eta_final).ok_or_else(
                || CoxphError::SingularMatrix {
                    context: "fit_coxph (null evaluation)".to_string(),
                    min_pivot: 0.0,
                },
            )?;
        ll_null = ln0;
        let inv_u = solve_spd_or_pivoted(&in0, &sc0, config.singular_tol)?;
        let score_stat = dot_unrolled4(&sc0, &inv_u).max(0.0);
        score_test = ChiSquareTest {
            statistic: score_stat,
            df: p,
            p_value: chi2_sf(score_stat, p)?,
        };

        if config.init_beta.is_none() {
            ll = ln0;
            score = sc0;
            info = in0;
        } else {
            let (li, si, ii) =
                eval_full_serial(&beta_std, &mut chunk_states, &mut strata_max_eta_final)
                    .ok_or_else(|| CoxphError::InvalidParameter {
                        name: "init_beta".to_string(),
                        reason: "initial parameter vector produced non-finite likelihood"
                            .to_string(),
                    })?;
            ll = li;
            score = si;
            info = ii;
        }

        let mut candidate = vec![0.0; p];
        for iter in 1..=config.max_iter {
            iterations = iter;
            let (delta, damping) = solve_spd_damped(&info, &score, config.singular_tol)?;

            let mut alpha_step = 1.0;
            for j in 0..p {
                candidate[j] = beta_std[j] + delta[j];
            }
            let mut next_full =
                eval_full_serial(&candidate, &mut chunk_states, &mut strata_max_eta_final);
            let mut accepted = match &next_full {
                Some((next_ll, _, _)) => *next_ll >= ll - 1e-13 * (1.0 + ll.abs()),
                None => false,
            };

            if !accepted {
                alpha_step = 0.5;
                for _ in 1..=config.max_step_halvings {
                    for j in 0..p {
                        candidate[j] = beta_std[j] + alpha_step * delta[j];
                    }
                    if let Some(next_ll) = eval_ll_serial(&candidate, &mut chunk_states) {
                        if next_ll >= ll - 1e-13 * (1.0 + ll.abs()) {
                            next_full = eval_full_serial(
                                &candidate,
                                &mut chunk_states,
                                &mut strata_max_eta_final,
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
        Ok(())
    };
    newton_result?;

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

    // Linear predictors on original scale: x_i^T beta_hat + offset_i.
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

    // Optional Lin-Wei robust sandwich covariance (parallel across strata on contiguous x_flat).
    let (robust_covariance_std, robust_covariance, robust_std_errors) = if config.compute_robust_se
    {
        let rcov_std = compute_robust_covariance_prepared(
            &prepared,
            &beta_std,
            &cov_std,
            config.ties,
            workers,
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
        compute_concordance_prepared(&prepared, &linear_predictors, workers)
    } else {
        None
    };

    let baseline_hazards = if config.compute_baseline_hazard {
        if ws_matches_beta {
            let mean_shift = dot_unrolled4(&means, &coefficients);
            let r_slices: Vec<&[f64]> =
                chunk_states.iter().map(|cs| cs.r_vals.as_slice()).collect();
            compute_baseline_hazards_from_chunks(
                &prepared,
                &r_slices,
                &stratum_chunk_ids,
                &strata_max_eta_final,
                mean_shift,
                &beta_std,
                config.ties,
            )
        } else {
            compute_baseline_hazards_prepared(&prepared, &linear_predictors, config.ties)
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
        n_strata,
        ties: config.ties,
        iterations,
        converged,
    })
}
