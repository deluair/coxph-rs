//! Fine & Gray (1999) subdistribution hazards competing-risks regression with IPCW weights.
//!
//! Uses exact algebraic factorization of IPCW weights $w_j(t) = \hat{G}(t^-) / \hat{G}(T_j^-)$
//! with contiguous ascending-time storage, zero-allocation Newton workspaces, 4x-unrolled
//! SIMD reductions, and multi-core `std::thread::scope` parallel prefix/suffix scans to
//! evaluate the pseudo-partial log-likelihood, score, observed information, and
//! Fine-Gray asymptotic sandwich variance in $O(N \log N + N p^2)$.

use crate::cox::{resolve_threads, ChiSquareTest, TieHandling};
use crate::data::{CompetingRisksData, SurvivalData};
use crate::error::{CoxphError, Result};
use crate::linalg::{
    add_outer_upper_unrolled4, axpy_unrolled4, dot_unrolled4, invert_symmetric, solve_spd_damped,
    solve_spd_or_pivoted, standardize_columns_strict_parallel, Matrix,
};
use crate::nonparametric::{kaplan_meier, NonparametricConfig};
use crate::stats::{chi2_sf, normal_quantile, normal_two_sided_p, NeumaierSum};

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
struct TimeBlock {
    time: f64,
    g_left: f64,
    inv_g_left: f64,
    start: usize,
    end: usize,
    primary_idx: Option<usize>,
}

#[derive(Clone, Copy)]
struct FgChunk {
    b_start: usize,
    b_end: usize,
    obs_start: usize,
    obs_end: usize,
    pm_start: usize,
    pm_end: usize,
}

struct FgWorkerScratch {
    max_eta: f64,
    ok: bool,
    chunk_comp_s0: f64,
    chunk_comp_s1: Vec<f64>,
    chunk_comp_s2: Vec<f64>,
    chunk_act_s0: f64,
    chunk_act_s1: Vec<f64>,
    chunk_act_s2: Vec<f64>,
    init_comp_s0: f64,
    init_comp_s1: Vec<f64>,
    init_comp_s2: Vec<f64>,
    init_act_s0: f64,
    init_act_s1: Vec<f64>,
    init_act_s2: Vec<f64>,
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
    score_acc: Vec<NeumaierSum>,
    omega_acc: Vec<NeumaierSum>,
    ll_out: f64,
    score_out: Vec<f64>,
    omega_out: Vec<f64>,
}

impl FgWorkerScratch {
    fn new(p: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            max_eta: f64::NEG_INFINITY,
            ok: true,
            chunk_comp_s0: 0.0,
            chunk_comp_s1: vec![0.0; p],
            chunk_comp_s2: vec![0.0; tri_len],
            chunk_act_s0: 0.0,
            chunk_act_s1: vec![0.0; p],
            chunk_act_s2: vec![0.0; tri_len],
            init_comp_s0: 0.0,
            init_comp_s1: vec![0.0; p],
            init_comp_s2: vec![0.0; tri_len],
            init_act_s0: 0.0,
            init_act_s1: vec![0.0; p],
            init_act_s2: vec![0.0; tri_len],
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
            score_acc: vec![NeumaierSum::new(); p],
            omega_acc: vec![NeumaierSum::new(); tri_len],
            ll_out: 0.0,
            score_out: vec![0.0; p],
            omega_out: vec![0.0; tri_len],
        }
    }
}

struct FgWorkspace {
    etas: Vec<f64>,
    r_vals: Vec<f64>,
    max_eta: f64,
    comp_s0: Vec<f64>,
    comp_s1: Vec<f64>,
    comp_s2: Vec<f64>,
    pref_c1: Vec<NeumaierSum>,
    pref_c2: Vec<NeumaierSum>,
    suff_a1: Vec<NeumaierSum>,
    suff_a2: Vec<NeumaierSum>,
    red_score: Vec<NeumaierSum>,
    red_omega: Vec<NeumaierSum>,
    workers: Vec<FgWorkerScratch>,
}

impl FgWorkspace {
    fn new(n: usize, m_primary: usize, p: usize, n_chunks: usize) -> Self {
        let tri_len = p * (p + 1) / 2;
        Self {
            etas: vec![0.0; n],
            r_vals: vec![0.0; n],
            max_eta: f64::NEG_INFINITY,
            comp_s0: vec![0.0; m_primary],
            comp_s1: vec![0.0; m_primary * p],
            comp_s2: vec![0.0; m_primary * tri_len],
            pref_c1: vec![NeumaierSum::new(); p],
            pref_c2: vec![NeumaierSum::new(); tri_len],
            suff_a1: vec![NeumaierSum::new(); p],
            suff_a2: vec![NeumaierSum::new(); tri_len],
            red_score: vec![NeumaierSum::new(); p],
            red_omega: vec![NeumaierSum::new(); tri_len],
            workers: (0..n_chunks.max(1))
                .map(|_| FgWorkerScratch::new(p))
                .collect(),
        }
    }
}

/// Evaluates a contiguous chunk of Fine-Gray time blocks (both forward competing snapshot
/// and backward active sweep + likelihood/score/information), reusing `wb` with zero allocations.
#[allow(clippy::too_many_arguments)]
fn eval_fg_chunk_full(
    blocks: &[TimeBlock],
    obs_base: usize,
    pm_base: usize,
    status_chunk: &[u8],
    weights_chunk: Option<&[f64]>,
    x_chunk: &[f64],
    etas_chunk: &[f64],
    r_chunk: &[f64],
    max_eta: f64,
    p: usize,
    target_cause: u8,
    ties: TieHandling,
    comp_s0_slice: &mut [f64],
    comp_s1_slice: &mut [f64],
    comp_s2_slice: &mut [f64],
    wb: &mut FgWorkerScratch,
) -> bool {
    let tri_len = p * (p + 1) / 2;

    // 1. Forward pass (ascending time): snapshot prior competing-event sums at each primary block.
    let mut comp_s0 = NeumaierSum::new();
    comp_s0.add(wb.init_comp_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_comp_s1[j]);
        wb.comp_s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_comp_s2[k]);
        wb.comp_s2[k] = acc;
    }

    for blk in blocks {
        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            comp_s0_slice[pm] = comp_s0.total();
            let s1_off = pm * p;
            for j in 0..p {
                comp_s1_slice[s1_off + j] = wb.comp_s1[j].total();
            }
            let s2_off = pm * tri_len;
            for k in 0..tri_len {
                comp_s2_slice[s2_off + k] = wb.comp_s2[k].total();
            }
        }

        if blk.inv_g_left > 0.0 {
            let inv_g = blk.inv_g_left;
            let b_start = blk.start - obs_base;
            let b_end = blk.end - obs_base;
            let mut cur = b_start;
            while cur < b_end {
                let batch_end = (cur + 64).min(b_end);
                let mut c0 = 0.0;
                let mut any_comp = false;
                for pos in cur..batch_end {
                    let st = status_chunk[pos];
                    if st != 0 && st != target_cause {
                        if !any_comp {
                            wb.c1.fill(0.0);
                            wb.c2.fill(0.0);
                            any_comp = true;
                        }
                        let r_tilde = r_chunk[pos] * inv_g;
                        let row = &x_chunk[pos * p..(pos + 1) * p];
                        c0 += r_tilde;
                        axpy_unrolled4(&mut wb.c1, r_tilde, row);
                        add_outer_upper_unrolled4(&mut wb.c2, r_tilde, row);
                    }
                }
                if any_comp {
                    comp_s0.add(c0);
                    for j in 0..p {
                        wb.comp_s1[j].add(wb.c1[j]);
                    }
                    for k in 0..tri_len {
                        wb.comp_s2[k].add(wb.c2[k]);
                    }
                }
                cur = batch_end;
            }
        }
    }

    // 2. Backward pass (descending time): accumulate active risk set T_j >= t_m and combine.
    let mut act_s0 = NeumaierSum::new();
    act_s0.add(wb.init_act_s0);
    for j in 0..p {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_act_s1[j]);
        wb.act_s1[j] = acc;
    }
    for k in 0..tri_len {
        let mut acc = NeumaierSum::new();
        acc.add(wb.init_act_s2[k]);
        wb.act_s2[k] = acc;
    }

    let mut ll = NeumaierSum::new();
    wb.score_acc.fill(NeumaierSum::new());
    wb.omega_acc.fill(NeumaierSum::new());

    for blk in blocks.iter().rev() {
        let b_start = blk.start - obs_base;
        let b_end = blk.end - obs_base;
        let has_primary = blk.primary_idx.is_some();

        let mut d_count = 0usize;
        let mut w_ev = 0.0;
        let mut sum_w_eta_shifted = 0.0;
        let mut d0 = 0.0;
        if has_primary {
            wb.d1.fill(0.0);
            wb.d2.fill(0.0);
            wb.sum_w_x.fill(0.0);
        }

        let mut cur = b_start;
        while cur < b_end {
            let batch_end = (cur + 64).min(b_end);
            let mut a0 = 0.0;
            wb.a1.fill(0.0);
            wb.a2.fill(0.0);
            for pos in cur..batch_end {
                let r = r_chunk[pos];
                let row = &x_chunk[pos * p..(pos + 1) * p];
                a0 += r;
                axpy_unrolled4(&mut wb.a1, r, row);
                add_outer_upper_unrolled4(&mut wb.a2, r, row);

                if has_primary && status_chunk[pos] == target_cause {
                    let w = weights_chunk.map_or(1.0, |ws| ws[pos]);
                    d_count += 1;
                    w_ev += w;
                    sum_w_eta_shifted += w * (etas_chunk[pos] - max_eta);
                    d0 += r;
                    axpy_unrolled4(&mut wb.sum_w_x, w, row);
                    axpy_unrolled4(&mut wb.d1, r, row);
                    add_outer_upper_unrolled4(&mut wb.d2, r, row);
                }
            }
            act_s0.add(a0);
            for j in 0..p {
                wb.act_s1[j].add(wb.a1[j]);
            }
            for k in 0..tri_len {
                wb.act_s2[k].add(wb.a2[k]);
            }
            cur = batch_end;
        }

        if let Some(pm_global) = blk.primary_idx {
            let pm = pm_global - pm_base;
            let g_m = blk.g_left;
            let s0_tilde = act_s0.total() + g_m * comp_s0_slice[pm];
            if !s0_tilde.is_finite() || s0_tilde <= 0.0 {
                return false;
            }
            let s1_off = pm * p;
            let s2_off = pm * tri_len;

            if ties == TieHandling::Breslow || d_count == 1 {
                ll.add(sum_w_eta_shifted - w_ev * s0_tilde.ln());
                let inv_s0 = 1.0 / s0_tilde;
                for j in 0..p {
                    let s1_val = wb.act_s1[j].total() + g_m * comp_s1_slice[s1_off + j];
                    wb.xbar[j] = s1_val * inv_s0;
                    wb.score_acc[j].add(wb.sum_w_x[j] - w_ev * wb.xbar[j]);
                }
                let mut t_idx = 0usize;
                for j in 0..p {
                    let xbj = wb.xbar[j];
                    for k in j..p {
                        let s2_val = wb.act_s2[t_idx].total() + g_m * comp_s2_slice[s2_off + t_idx];
                        wb.omega_acc[t_idx].add(w_ev * (s2_val * inv_s0 - xbj * wb.xbar[k]));
                        t_idx += 1;
                    }
                }
            } else {
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                ll.add(sum_w_eta_shifted);
                for j in 0..p {
                    wb.score_acc[j].add(wb.sum_w_x[j]);
                    wb.s1_t[j] = wb.act_s1[j].total() + g_m * comp_s1_slice[s1_off + j];
                }
                for k in 0..tri_len {
                    wb.s2_t[k] = wb.act_s2[k].total() + g_m * comp_s2_slice[s2_off + k];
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
                        let xs_j = wb.s1_t[j] * inv_s0;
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
                            let first = c0 * wb.s2_t[t_idx] - c1 * wb.d2[t_idx];
                            let second = d_f * xs_j * xs_k - a1_sum * (xs_j * del_k + del_j * xs_k)
                                + a2_sum * del_j * del_k;
                            wb.omega_acc[t_idx].add(w_bar * (first - second));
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
                            wb.xbar[j] = (wb.s1_t[j] - phi * wb.d1[j]) * inv_a0;
                            wb.score_acc[j].add(-w_bar * wb.xbar[j]);
                        }
                        let mut t_idx = 0usize;
                        for j in 0..p {
                            let xbj = wb.xbar[j];
                            for k in j..p {
                                let a2_jk = wb.s2_t[t_idx] - phi * wb.d2[t_idx];
                                wb.omega_acc[t_idx]
                                    .add(w_bar * (a2_jk * inv_a0 - xbj * wb.xbar[k]));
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
        let v = wb.omega_acc[k].total();
        if !v.is_finite() {
            return false;
        }
        wb.omega_out[k] = v;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_fg_full(
    blocks: &[TimeBlock],
    chunks: &[FgChunk],
    status_sorted: &[u8],
    weights_sorted: Option<&[f64]>,
    x_sorted: &[f64],
    p: usize,
    beta: &[f64],
    target_cause: u8,
    ties: TieHandling,
    ws: &mut FgWorkspace,
) -> Option<(f64, Vec<f64>, Matrix)> {
    let n = status_sorted.len();
    let tri_len = p * (p + 1) / 2;
    let n_chunks = chunks.len();

    if n_chunks == 1 {
        let mut max_eta = f64::NEG_INFINITY;
        for i in 0..n {
            let row = &x_sorted[i * p..(i + 1) * p];
            let eta = dot_unrolled4(row, beta);
            if !eta.is_finite() {
                return None;
            }
            if eta > max_eta {
                max_eta = eta;
            }
            ws.etas[i] = eta;
        }
        ws.max_eta = max_eta;

        match weights_sorted {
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
        wb.init_comp_s0 = 0.0;
        wb.init_comp_s1.fill(0.0);
        wb.init_comp_s2.fill(0.0);
        wb.init_act_s0 = 0.0;
        wb.init_act_s1.fill(0.0);
        wb.init_act_s2.fill(0.0);

        if !eval_fg_chunk_full(
            blocks,
            0,
            0,
            status_sorted,
            weights_sorted,
            x_sorted,
            &ws.etas,
            &ws.r_vals,
            max_eta,
            p,
            target_cause,
            ties,
            &mut ws.comp_s0,
            &mut ws.comp_s1,
            &mut ws.comp_s2,
            wb,
        ) {
            return None;
        }
        let omega = Matrix::from_symmetric_upper(p, &wb.omega_out).ok()?;
        return Some((wb.ll_out, wb.score_out.clone(), omega));
    }

    // Parallel Fine-Gray evaluation via 3-phase prefix/suffix scan across chunks.
    // Phase 1: Parallel linear predictors + chunk max_eta.
    std::thread::scope(|scope| {
        let mut eta_rest = ws.etas.as_mut_slice();
        for (chunk, wb) in chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (eta_slice, next_eta) = eta_rest.split_at_mut(count);
            eta_rest = next_eta;
            let x_slice = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];
            scope.spawn(move || {
                let mut m_eta = f64::NEG_INFINITY;
                let mut ok = true;
                for (i, slot) in eta_slice.iter_mut().enumerate() {
                    let row = &x_slice[i * p..(i + 1) * p];
                    let eta = dot_unrolled4(row, beta);
                    if !eta.is_finite() {
                        ok = false;
                        break;
                    }
                    if eta > m_eta {
                        m_eta = eta;
                    }
                    *slot = eta;
                }
                wb.max_eta = m_eta;
                wb.ok = ok;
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
    ws.max_eta = max_eta;

    // Phase 2: Parallel exp() + chunk totals for both active (backward) and competing (forward).
    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_mut_slice();
        let mut eta_rest = ws.etas.as_slice();
        for (chunk, wb) in chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let (r_slice, next_r) = r_rest.split_at_mut(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            r_rest = next_r;
            eta_rest = next_eta;
            let blk_slice = &blocks[chunk.b_start..chunk.b_end];
            let obs_base = chunk.obs_start;
            let st_slice = &status_sorted[chunk.obs_start..chunk.obs_end];
            let w_slice = weights_sorted.map(|w| &w[chunk.obs_start..chunk.obs_end]);
            let x_slice = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];

            scope.spawn(move || {
                let mut comp_s0 = NeumaierSum::new();
                wb.comp_s1.fill(NeumaierSum::new());
                wb.comp_s2.fill(NeumaierSum::new());
                let mut act_s0 = NeumaierSum::new();
                wb.act_s1.fill(NeumaierSum::new());
                wb.act_s2.fill(NeumaierSum::new());

                for blk in blk_slice {
                    let b_start = blk.start - obs_base;
                    let b_end = blk.end - obs_base;
                    let inv_g = blk.inv_g_left;
                    let mut cur = b_start;
                    while cur < b_end {
                        let batch_end = (cur + 64).min(b_end);
                        let mut a0 = 0.0;
                        wb.a1.fill(0.0);
                        wb.a2.fill(0.0);
                        let mut c0 = 0.0;
                        let mut any_comp = false;
                        for pos in cur..batch_end {
                            let w = w_slice.map_or(1.0, |ws| ws[pos]);
                            let r = w * (eta_slice[pos] - max_eta).exp();
                            r_slice[pos] = r;
                            let row = &x_slice[pos * p..(pos + 1) * p];
                            a0 += r;
                            axpy_unrolled4(&mut wb.a1, r, row);
                            add_outer_upper_unrolled4(&mut wb.a2, r, row);

                            if inv_g > 0.0 {
                                let st = st_slice[pos];
                                if st != 0 && st != target_cause {
                                    if !any_comp {
                                        wb.c1.fill(0.0);
                                        wb.c2.fill(0.0);
                                        any_comp = true;
                                    }
                                    let r_tilde = r * inv_g;
                                    c0 += r_tilde;
                                    axpy_unrolled4(&mut wb.c1, r_tilde, row);
                                    add_outer_upper_unrolled4(&mut wb.c2, r_tilde, row);
                                }
                            }
                        }
                        act_s0.add(a0);
                        for j in 0..p {
                            wb.act_s1[j].add(wb.a1[j]);
                        }
                        for k in 0..tri_len {
                            wb.act_s2[k].add(wb.a2[k]);
                        }
                        if any_comp {
                            comp_s0.add(c0);
                            for j in 0..p {
                                wb.comp_s1[j].add(wb.c1[j]);
                            }
                            for k in 0..tri_len {
                                wb.comp_s2[k].add(wb.c2[k]);
                            }
                        }
                        cur = batch_end;
                    }
                }

                wb.chunk_comp_s0 = comp_s0.total();
                for j in 0..p {
                    wb.chunk_comp_s1[j] = wb.comp_s1[j].total();
                }
                for k in 0..tri_len {
                    wb.chunk_comp_s2[k] = wb.comp_s2[k].total();
                }
                wb.chunk_act_s0 = act_s0.total();
                for j in 0..p {
                    wb.chunk_act_s1[j] = wb.act_s1[j].total();
                }
                for k in 0..tri_len {
                    wb.chunk_act_s2[k] = wb.act_s2[k].total();
                }
            });
        }
    });

    // Forward prefix scan for competing totals, backward suffix scan for active totals (zero allocs).
    let mut pref_c0 = NeumaierSum::new();
    ws.pref_c1.fill(NeumaierSum::new());
    ws.pref_c2.fill(NeumaierSum::new());
    for wb in &mut ws.workers[..n_chunks] {
        wb.init_comp_s0 = pref_c0.total();
        for j in 0..p {
            wb.init_comp_s1[j] = ws.pref_c1[j].total();
            ws.pref_c1[j].add(wb.chunk_comp_s1[j]);
        }
        for k in 0..tri_len {
            wb.init_comp_s2[k] = ws.pref_c2[k].total();
            ws.pref_c2[k].add(wb.chunk_comp_s2[k]);
        }
        pref_c0.add(wb.chunk_comp_s0);
    }

    let mut suff_a0 = NeumaierSum::new();
    ws.suff_a1.fill(NeumaierSum::new());
    ws.suff_a2.fill(NeumaierSum::new());
    for wb in ws.workers[..n_chunks].iter_mut().rev() {
        wb.init_act_s0 = suff_a0.total();
        for j in 0..p {
            wb.init_act_s1[j] = ws.suff_a1[j].total();
            ws.suff_a1[j].add(wb.chunk_act_s1[j]);
        }
        for k in 0..tri_len {
            wb.init_act_s2[k] = ws.suff_a2[k].total();
            ws.suff_a2[k].add(wb.chunk_act_s2[k]);
        }
        suff_a0.add(wb.chunk_act_s0);
    }

    // Phase 3: Parallel chunk evaluation using disjoint slices of comp_s0/s1/s2.
    std::thread::scope(|scope| {
        let mut r_rest = ws.r_vals.as_slice();
        let mut eta_rest = ws.etas.as_slice();
        let mut cs0_rest = ws.comp_s0.as_mut_slice();
        let mut cs1_rest = ws.comp_s1.as_mut_slice();
        let mut cs2_rest = ws.comp_s2.as_mut_slice();

        for (chunk, wb) in chunks.iter().zip(ws.workers.iter_mut()) {
            let count = chunk.obs_end - chunk.obs_start;
            let pm_count = chunk.pm_end - chunk.pm_start;
            let (r_slice, next_r) = r_rest.split_at(count);
            let (eta_slice, next_eta) = eta_rest.split_at(count);
            let (cs0_slice, next_cs0) = cs0_rest.split_at_mut(pm_count);
            let (cs1_slice, next_cs1) = cs1_rest.split_at_mut(pm_count * p);
            let (cs2_slice, next_cs2) = cs2_rest.split_at_mut(pm_count * tri_len);
            r_rest = next_r;
            eta_rest = next_eta;
            cs0_rest = next_cs0;
            cs1_rest = next_cs1;
            cs2_rest = next_cs2;

            let blk_slice = &blocks[chunk.b_start..chunk.b_end];
            let obs_base = chunk.obs_start;
            let pm_base = chunk.pm_start;
            let st_slice = &status_sorted[chunk.obs_start..chunk.obs_end];
            let w_slice = weights_sorted.map(|w| &w[chunk.obs_start..chunk.obs_end]);
            let x_slice = &x_sorted[chunk.obs_start * p..chunk.obs_end * p];

            scope.spawn(move || {
                wb.ok = eval_fg_chunk_full(
                    blk_slice,
                    obs_base,
                    pm_base,
                    st_slice,
                    w_slice,
                    x_slice,
                    eta_slice,
                    r_slice,
                    max_eta,
                    p,
                    target_cause,
                    ties,
                    cs0_slice,
                    cs1_slice,
                    cs2_slice,
                    wb,
                );
            });
        }
    });

    // Deterministic chunk-order reduction (zero accumulator allocs).
    let mut ll_sum = NeumaierSum::new();
    ws.red_score.fill(NeumaierSum::new());
    ws.red_omega.fill(NeumaierSum::new());
    for wb in &ws.workers[..n_chunks] {
        if !wb.ok {
            return None;
        }
        ll_sum.add(wb.ll_out);
        for j in 0..p {
            ws.red_score[j].add(wb.score_out[j]);
        }
        for k in 0..tri_len {
            ws.red_omega[k].add(wb.omega_out[k]);
        }
    }
    let ll_val = ll_sum.total();
    if !ll_val.is_finite() {
        return None;
    }
    let score_vec: Vec<f64> = ws.red_score.iter().map(|&a| a.total()).collect();
    let omega_vals: Vec<f64> = ws.red_omega.iter().map(|&a| a.total()).collect();
    let omega = Matrix::from_symmetric_upper(p, &omega_vals).ok()?;
    Some((ll_val, score_vec, omega))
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
    ws: &mut FgWorkspace,
) -> Option<f64> {
    let n = status_sorted.len();
    let mut max_eta = f64::NEG_INFINITY;
    for i in 0..n {
        let row = &x_sorted[i * p..(i + 1) * p];
        let eta = dot_unrolled4(row, beta);
        if !eta.is_finite() {
            return None;
        }
        if eta > max_eta {
            max_eta = eta;
        }
        ws.etas[i] = eta;
    }

    let mut comp_s0 = NeumaierSum::new();
    for blk in blocks {
        if let Some(pm) = blk.primary_idx {
            ws.comp_s0[pm] = comp_s0.total();
        }
        let inv_g = blk.inv_g_left;
        for pos in blk.start..blk.end {
            let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
            let r = w * (ws.etas[pos] - max_eta).exp();
            ws.r_vals[pos] = r;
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
        let mut sum_w_eta_shifted = 0.0;
        let mut d0 = 0.0;

        for pos in blk.start..blk.end {
            let r = ws.r_vals[pos];
            act_s0.add(r);
            if status_sorted[pos] == target_cause {
                let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
                d_count += 1;
                w_ev += w;
                sum_w_eta_shifted += w * (ws.etas[pos] - max_eta);
                d0 += r;
            }
        }

        if let Some(pm) = blk.primary_idx {
            let s0_tilde = act_s0.total() + blk.g_left * ws.comp_s0[pm];
            if !s0_tilde.is_finite() || s0_tilde <= 0.0 {
                return None;
            }
            if ties == TieHandling::Breslow || d_count == 1 {
                ll.add(sum_w_eta_shifted - w_ev * s0_tilde.ln());
            } else {
                let inv_d = 1.0 / (d_count as f64);
                let w_bar = w_ev * inv_d;
                ll.add(sum_w_eta_shifted);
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
    if ll_val.is_finite() {
        Some(ll_val)
    } else {
        None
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

    // Reuse precomputed r_weighted_sorted = w_i * exp(eta_orig - max_eta_orig).
    // For unit-weight influence vectors, divide by w_i only when weights are present.
    let r_unit_owned: Option<Vec<f64>> = weights_sorted.map(|ws| {
        r_weighted_sorted
            .iter()
            .zip(ws.iter())
            .map(|(&rw, &w)| rw / w)
            .collect()
    });
    let r_unit_vec: &[f64] = r_unit_owned.as_deref().unwrap_or(r_weighted_sorted);

    let m_primary = blocks.iter().filter(|b| b.primary_idx.is_some()).count();

    // Forward pass: snapshot prior competing-event S^(0) and S^(1) on original x.
    let mut comp_s0_snap = vec![0.0; m_primary];
    let mut comp_s1_snap = vec![0.0; m_primary * p];
    let mut comp_s0 = NeumaierSum::new();
    let mut comp_s1 = vec![NeumaierSum::new(); p];
    let mut c1 = vec![0.0; p];

    for blk in blocks {
        if let Some(pm) = blk.primary_idx {
            comp_s0_snap[pm] = comp_s0.total();
            for j in 0..p {
                comp_s1_snap[pm * p + j] = comp_s1[j].total();
            }
        }
        if blk.inv_g_left > 0.0 {
            let inv_g = blk.inv_g_left;
            let mut cur = blk.start;
            while cur < blk.end {
                let batch_end = (cur + 64).min(blk.end);
                let mut c0 = 0.0;
                let mut any_comp = false;
                for pos in cur..batch_end {
                    let st = status_sorted[pos];
                    if st != 0 && st != target_cause {
                        if !any_comp {
                            c1.fill(0.0);
                            any_comp = true;
                        }
                        let r_tilde = r_weighted_sorted[pos] * inv_g;
                        let row = &x_orig_sorted[pos * p..(pos + 1) * p];
                        c0 += r_tilde;
                        axpy_unrolled4(&mut c1, r_tilde, row);
                    }
                }
                if any_comp {
                    comp_s0.add(c0);
                    for j in 0..p {
                        comp_s1[j].add(c1[j]);
                    }
                }
                cur = batch_end;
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
        let has_primary = blk.primary_idx.is_some();
        let mut d_count = 0usize;
        let mut w_ev = 0.0;
        let mut d0 = 0.0;
        if has_primary {
            d1.fill(0.0);
        }

        let mut cur = blk.start;
        while cur < blk.end {
            let batch_end = (cur + 64).min(blk.end);
            let mut a0 = 0.0;
            a1.fill(0.0);
            for pos in cur..batch_end {
                let r = r_weighted_sorted[pos];
                let row = &x_orig_sorted[pos * p..(pos + 1) * p];
                a0 += r;
                axpy_unrolled4(&mut a1, r, row);
                if has_primary && status_sorted[pos] == target_cause {
                    let w = weights_sorted.map_or(1.0, |ws| ws[pos]);
                    d_count += 1;
                    w_ev += w;
                    d0 += r;
                    axpy_unrolled4(&mut d1, r, row);
                }
            }
            act_s0.add(a0);
            for j in 0..p {
                act_s1[j].add(a1[j]);
            }
            cur = batch_end;
        }

        if let Some(pm) = blk.primary_idx {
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

    // Prefix sums over primary event times (for t_m <= T_i or t_m < T_i).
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

    // Suffix sums over primary event times (for t_m > T_i or t_m > c_r).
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
                    // Exact Fine & Gray (1999, eq. 9) censoring-martingale influence weight:
                    // q(u) = -sum_j int (x_j - xbar(t)) w_j(t) I(t > u >= T_j) dM_{j1}(t),
                    // where dM_{j1}(t) = -e^{eta_j} dLambda_{10}(t) for competing-risk subjects,
                    // cancelling the leading minus sign to yield +(c1 * ag - c0 * bg).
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

    // Accumulate Sigma = sum_{i=1}^N (w_i * (eta_i + psi_i)) (w_i * (eta_i + psi_i))^T
    // (parallelized across chunks via std::thread::scope for large N).
    let accumulate_sigma_chunk = |blk_slice: &[TimeBlock], out: &mut [f64]| {
        let mut sigma_local = vec![NeumaierSum::new(); tri_len];
        let mut batch_sigma = vec![0.0; tri_len];
        let mut batch_cnt = 0usize;
        let mut infl = vec![0.0; p];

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

                add_outer_upper_unrolled4(&mut batch_sigma, 1.0, &infl);
                batch_cnt += 1;
                if batch_cnt == 64 {
                    for k in 0..tri_len {
                        sigma_local[k].add(batch_sigma[k]);
                    }
                    batch_sigma.fill(0.0);
                    batch_cnt = 0;
                }
            }
        }
        if batch_cnt > 0 {
            for k in 0..tri_len {
                sigma_local[k].add(batch_sigma[k]);
            }
        }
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

    // 2. Standardize covariates in parallel (reject constant columns).
    let std_x = standardize_columns_strict_parallel(x, &data.covariate_names, workers)?;
    let x_std_slice = std_x.matrix.as_slice();
    let scales = &std_x.scales;

    // 3. Sort observations ascending by time and pack into contiguous sorted flat arrays.
    let mut order_asc: Vec<usize> = (0..n).collect();
    order_asc.sort_unstable_by(|&a, &b| {
        data.times[a]
            .total_cmp(&data.times[b])
            .then_with(|| a.cmp(&b))
    });

    let mut x_std_sorted = vec![0.0; n * p];
    let mut status_sorted = vec![0u8; n];
    for (pos, &idx) in order_asc.iter().enumerate() {
        x_std_sorted[pos * p..(pos + 1) * p].copy_from_slice(&x_std_slice[idx * p..(idx + 1) * p]);
        status_sorted[pos] = data.status[idx];
    }
    let weights_sorted = data
        .weights
        .as_deref()
        .map(|ws| order_asc.iter().map(|&idx| ws[idx]).collect::<Vec<f64>>());

    let mut blocks: Vec<TimeBlock> = Vec::new();
    let mut m_primary = 0usize;
    let mut pos = 0;
    while pos < n {
        let t = data.times[order_asc[pos]];
        let start = pos;
        let mut has_primary = false;
        while pos < n && data.times[order_asc[pos]] == t {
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
        });
    }

    // Partition blocks into contiguous chunks for multi-core prefix/suffix evaluation.
    let n_chunks = if workers > 1 && n >= 8_192 && blocks.len() >= 2 {
        workers.min(blocks.len())
    } else {
        1
    };
    let mut chunks = Vec::with_capacity(n_chunks);
    if n_chunks == 1 {
        chunks.push(FgChunk {
            b_start: 0,
            b_end: blocks.len(),
            obs_start: 0,
            obs_end: n,
            pm_start: 0,
            pm_end: m_primary,
        });
    } else {
        let mut b_cur = 0usize;
        let mut pm_cur = 0usize;
        for c in 0..n_chunks {
            if b_cur >= blocks.len() {
                break;
            }
            let target_obs = ((c + 1) * n) / n_chunks;
            let b_start = b_cur;
            let obs_start = blocks[b_start].start;
            let pm_start = pm_cur;
            if c + 1 == n_chunks {
                while b_cur < blocks.len() {
                    if blocks[b_cur].primary_idx.is_some() {
                        pm_cur += 1;
                    }
                    b_cur += 1;
                }
            } else {
                while b_cur < blocks.len() && blocks[b_cur].end < target_obs {
                    if blocks[b_cur].primary_idx.is_some() {
                        pm_cur += 1;
                    }
                    b_cur += 1;
                }
                if b_cur == b_start {
                    if blocks[b_cur].primary_idx.is_some() {
                        pm_cur += 1;
                    }
                    b_cur += 1;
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
            });
        }
    }

    let weights_ref = weights_sorted.as_deref();
    let mut ws = FgWorkspace::new(n, m_primary, p, chunks.len());

    // 4. Null evaluation at beta = 0.
    let zero_beta = vec![0.0; p];
    let (ll_null, score_null, omega_null) = eval_fg_full(
        &blocks,
        &chunks,
        &status_sorted,
        weights_ref,
        &x_std_sorted,
        p,
        &zero_beta,
        config.target_cause,
        config.ties,
        &mut ws,
    )
    .ok_or_else(|| CoxphError::SingularMatrix {
        context: "fit_fine_gray (null evaluation)".to_string(),
        min_pivot: 0.0,
    })?;

    // Reject rank-deficient / collinear design matrices immediately before Newton iterations.
    let _ = solve_spd_or_pivoted(&omega_null, &score_null, config.singular_tol)?;

    let mut beta_std = match &config.init_beta {
        Some(init) => init
            .iter()
            .zip(scales.iter())
            .map(|(&b, &s)| b * s)
            .collect::<Vec<f64>>(),
        None => vec![0.0; p],
    };

    let (mut ll, mut score, mut omega) = if config.init_beta.is_none() {
        (ll_null, score_null, omega_null)
    } else {
        eval_fg_full(
            &blocks,
            &chunks,
            &status_sorted,
            weights_ref,
            &x_std_sorted,
            p,
            &beta_std,
            config.target_cause,
            config.ties,
            &mut ws,
        )
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "init_beta".to_string(),
            reason: "initial parameter vector produced non-finite pseudo-likelihood".to_string(),
        })?
    };

    // 5. Newton-Raphson with optimistic full step + step-halving line search.
    let mut iterations = 0usize;
    let mut converged = false;
    let mut ws_matches_beta = true;
    let mut last_delta = f64::INFINITY;
    let mut candidate = vec![0.0; p];

    for iter in 1..=config.max_iter {
        iterations = iter;
        let (delta, damping) = solve_spd_damped(&omega, &score, config.singular_tol)?;

        let mut alpha_step = 1.0;
        for j in 0..p {
            candidate[j] = beta_std[j] + delta[j];
        }
        let mut next_full = eval_fg_full(
            &blocks,
            &chunks,
            &status_sorted,
            weights_ref,
            &x_std_sorted,
            p,
            &candidate,
            config.target_cause,
            config.ties,
            &mut ws,
        );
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
                if let Some(next_ll) = eval_fg_ll_only(
                    &blocks,
                    &status_sorted,
                    weights_ref,
                    &x_std_sorted,
                    p,
                    &candidate,
                    config.target_cause,
                    config.ties,
                    &mut ws,
                ) {
                    if next_ll >= ll - 1e-13 * (1.0 + ll.abs()) {
                        next_full = eval_fg_full(
                            &blocks,
                            &chunks,
                            &status_sorted,
                            weights_ref,
                            &x_std_sorted,
                            p,
                            &candidate,
                            config.target_cause,
                            config.ties,
                            &mut ws,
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

    // 7. Compute Fine-Gray sandwich covariance in standardized coordinates (eliminating
    //    both the N*p unstandardization pass and catastrophic cancellation on large-mean
    //    predictors), then map back via D^{-1} V_std D^{-1}.
    let max_eta_orig = if ws_matches_beta {
        ws.max_eta + dot_unrolled4(&std_x.means, &coefficients)
    } else {
        let mut max_eta_std = f64::NEG_INFINITY;
        for i in 0..n {
            let row = &x_std_sorted[i * p..(i + 1) * p];
            let eta = dot_unrolled4(row, &beta_std);
            if eta > max_eta_std {
                max_eta_std = eta;
            }
            ws.etas[i] = eta;
        }
        match weights_ref {
            Some(weights) => {
                for ((r_slot, &eta), &w) in
                    ws.r_vals.iter_mut().zip(ws.etas.iter()).zip(weights.iter())
                {
                    *r_slot = w * (eta - max_eta_std).exp();
                }
            }
            None => {
                for (r_slot, &eta) in ws.r_vals.iter_mut().zip(ws.etas.iter()) {
                    *r_slot = (eta - max_eta_std).exp();
                }
            }
        }
        max_eta_std + dot_unrolled4(&std_x.means, &coefficients)
    };

    let (covariance_std, baseline_times, baseline_cum_subhazard) = compute_variance_and_baseline(
        &blocks,
        &chunks,
        &status_sorted,
        weights_ref,
        &x_std_sorted,
        p,
        max_eta_orig,
        &ws.r_vals,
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

    // Scale-invariant global Wald statistic computed in standardized coordinates.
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
