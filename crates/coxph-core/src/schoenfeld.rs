//! Schoenfeld residuals and Grambsch & Therneau (1994) proportional hazards tests.

use crate::cox::{partition_and_sort_strata, ChiSquareTest, CoxFit, TieHandling};
use crate::data::SurvivalData;
use crate::error::{CoxphError, Result};
use crate::linalg::{
    add_outer_upper_unrolled4, axpy_unrolled4, dot_unrolled4, solve_spd_or_pivoted,
    standardize_columns, Matrix,
};
use crate::nonparametric::{kaplan_meier, NonparametricConfig};
use crate::stats::{chi2_sf, mid_ranks, pearson_correlation, NeumaierSum};

/// Time transformation $g(t)$ for proportional hazards testing (matching `survival::cox.zph`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchoenfeldTransform {
    /// Kaplan-Meier transform $g(t) = 1 - \hat{S}_{\text{KM}}(t^-)$ (left-continuous KM, matching `survival::cox.zph`).
    Km,
    /// Identity transform $g(t) = t$.
    Identity,
    /// Natural logarithm transform $g(t) = \ln(t)$ (requires all event times $> 0$).
    Log,
    /// Mid-rank transform among event times.
    Rank,
}

/// Per-covariate proportional hazards test result.
#[derive(Debug, Clone)]
pub struct CovariatePhTest {
    /// Covariate name.
    pub name: String,
    /// Correlation $\rho_j = \operatorname{corr}(\tilde{g}, r_{\cdot, j}^*)$ between transformed time and scaled residuals.
    pub rho: f64,
    /// Chi-square test statistic ($\text{df} = 1$).
    pub chi2: f64,
    /// Upper-tail $p$-value $P(\chi^2_1 \ge \chi^2)$.
    pub p_value: f64,
}

/// Complete Schoenfeld residuals and Grambsch-Therneau PH test output.
#[derive(Debug, Clone)]
pub struct SchoenfeldTestResult {
    /// Event times $t_1 \le \dots \le t_D$ corresponding to residual rows.
    pub event_times: Vec<f64>,
    /// Transformed event times $g(t_k)$ (length $D$).
    pub transformed_times: Vec<f64>,
    /// Unscaled Schoenfeld residuals $r_k = x_k - \bar{x}(t_k)$ ($D \times p$).
    pub unscaled_residuals: Matrix,
    /// Scaled Schoenfeld residuals $r_k^* = \hat{\beta} + D \, \mathcal{I}(\hat{\beta})^{-1} r_k$ ($D \times p$).
    pub scaled_residuals: Matrix,
    /// Per-covariate proportional hazards tests (length $p$).
    pub covariate_tests: Vec<CovariatePhTest>,
    /// Global proportional hazards test ($\text{df} = p$).
    pub global_test: ChiSquareTest,
    /// Time transformation applied.
    pub transform: SchoenfeldTransform,
}

#[derive(Clone, Copy)]
struct EventResidualRef {
    time: f64,
    stratum: usize,
    orig_idx: usize,
    weight: f64,
    block_id: usize,
}

/// Computes unscaled/scaled Schoenfeld residuals and Grambsch & Therneau (1994) PH tests.
pub fn schoenfeld_test(
    data: &SurvivalData,
    fit: &CoxFit,
    transform: SchoenfeldTransform,
) -> Result<SchoenfeldTestResult> {
    data.validate()?;
    let x = data
        .covariates
        .as_ref()
        .ok_or_else(|| CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "Schoenfeld diagnostics require covariates".to_string(),
        })?;
    let p = x.ncols();
    if p == 0
        || p != fit.coefficients.len()
        || fit.covariance.nrows() != p
        || fit.covariance.ncols() != p
    {
        return Err(CoxphError::DimensionMismatch {
            context: "schoenfeld_test".to_string(),
            expected: fit.coefficients.len(),
            actual: p,
        });
    }
    let d_expected = data.n_events();
    if d_expected == 0 {
        return Err(CoxphError::NoEvents {
            context: "schoenfeld_test".to_string(),
        });
    }

    let n = data.n_obs();
    // Standardize covariates internally to prevent catastrophic cancellation in
    // s2/s0 - xbar * xbar^T and extreme-scale ill-conditioning in I_g.
    let std_x = standardize_columns(x)?;
    let x_data = std_x.matrix.as_slice();
    let scales = &std_x.scales;
    let weights = data.weights.as_deref();
    let offsets = data.offsets.as_deref();
    let tri_len = p * (p + 1) / 2;

    // Evaluate linear predictors in standardized coordinates (exact additive shift from
    // original linear predictors, invariant inside exp(eta - max_eta)).
    let beta_std: Vec<f64> = fit
        .coefficients
        .iter()
        .zip(scales.iter())
        .map(|(&b, &s)| b * s)
        .collect();
    let mut lp_buf = Vec::with_capacity(n);
    for i in 0..n {
        let row = &x_data[i * p..(i + 1) * p];
        let eta = offsets.map_or(0.0, |o| o[i]) + dot_unrolled4(row, &beta_std);
        lp_buf.push(eta);
    }
    let lp: &[f64] = &lp_buf;

    let mut cov_std = Matrix::zeros(p, p);
    for r in 0..p {
        for c in 0..p {
            let v = fit.covariance.get(r, c).unwrap_or(0.0) * scales[r] * scales[c];
            cov_std.set(r, c, v)?;
        }
    }
    cov_std.symmetrize()?;

    let strata = partition_and_sort_strata(data);
    // Flat contiguous block buffers (zero per-event Vec allocations).
    let mut records: Vec<EventResidualRef> = Vec::with_capacity(d_expected);
    let mut block_xbar_flat: Vec<f64> = Vec::new();
    let mut block_cov_flat: Vec<f64> = Vec::new();
    let mut n_blocks = 0usize;

    // Reusable workspace buffers across strata and time blocks.
    let mut s1 = vec![NeumaierSum::new(); p];
    let mut s2 = vec![NeumaierSum::new(); tri_len];
    let mut s1_vals = vec![0.0; p];
    let mut s2_vals = vec![0.0; tri_len];
    let mut c1 = vec![0.0; p];
    let mut c2 = vec![0.0; tri_len];
    let mut d1 = vec![0.0; p];
    let mut d2 = vec![0.0; tri_len];
    let mut xbar = vec![0.0; p];
    let mut xbar_l = vec![0.0; p];
    let mut v_upper = vec![0.0; tri_len];

    for (stratum_id, indices_desc) in &strata {
        let m = indices_desc.len();
        let mut max_eta = f64::NEG_INFINITY;
        for &idx in indices_desc {
            if lp[idx] > max_eta {
                max_eta = lp[idx];
            }
        }

        let mut s0 = NeumaierSum::new();
        s1.fill(NeumaierSum::new());
        s2.fill(NeumaierSum::new());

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
                    c2.fill(0.0);
                    for &idx in &indices_desc[cur..batch_end] {
                        let w = weights.map_or(1.0, |ws| ws[idx]);
                        let r = w * (lp[idx] - max_eta).exp();
                        let row = &x_data[idx * p..(idx + 1) * p];
                        c0 += r;
                        axpy_unrolled4(&mut c1, r, row);
                        add_outer_upper_unrolled4(&mut c2, r, row);
                    }
                    s0.add(c0);
                    for j in 0..p {
                        s1[j].add(c1[j]);
                    }
                    for k in 0..tri_len {
                        s2[k].add(c2[k]);
                    }
                    cur = batch_end;
                }
            }

            let ev_start = pos;
            if pos < m && data.times[indices_desc[pos]] == t && data.events[indices_desc[pos]] {
                let mut d_count = 0usize;
                let mut d0 = 0.0;
                d1.fill(0.0);
                d2.fill(0.0);
                while pos < m
                    && data.times[indices_desc[pos]] == t
                    && data.events[indices_desc[pos]]
                {
                    let idx = indices_desc[pos];
                    let w = weights.map_or(1.0, |ws| ws[idx]);
                    let r = w * (lp[idx] - max_eta).exp();
                    let row = &x_data[idx * p..(idx + 1) * p];
                    d_count += 1;
                    d0 += r;
                    axpy_unrolled4(&mut d1, r, row);
                    add_outer_upper_unrolled4(&mut d2, r, row);
                    pos += 1;
                }

                s0.add(d0);
                for j in 0..p {
                    s1[j].add(d1[j]);
                    s1_vals[j] = s1[j].total();
                }
                for k in 0..tri_len {
                    s2[k].add(d2[k]);
                    s2_vals[k] = s2[k].total();
                }
                let s0_val = s0.total();
                if !s0_val.is_finite() || s0_val <= 0.0 {
                    return Err(CoxphError::SingularMatrix {
                        context: "schoenfeld_test (risk set underflow)".to_string(),
                        min_pivot: s0_val,
                    });
                }

                xbar.fill(0.0);
                v_upper.fill(0.0);

                if fit.ties == TieHandling::Breslow || d_count == 1 {
                    let inv_s0 = 1.0 / s0_val;
                    for j in 0..p {
                        xbar[j] = s1_vals[j] * inv_s0;
                    }
                    let mut t_idx = 0;
                    for j in 0..p {
                        let xbj = xbar[j];
                        for &xbk in &xbar[j..p] {
                            v_upper[t_idx] = s2_vals[t_idx] * inv_s0 - xbj * xbk;
                            t_idx += 1;
                        }
                    }
                } else {
                    let inv_d = 1.0 / (d_count as f64);
                    for l in 0..d_count {
                        let phi = (l as f64) * inv_d;
                        let a0 = s0_val - phi * d0;
                        if !a0.is_finite() || a0 <= 0.0 {
                            return Err(CoxphError::SingularMatrix {
                                context: "schoenfeld_test (Efron risk set underflow)".to_string(),
                                min_pivot: a0,
                            });
                        }
                        let inv_a0 = 1.0 / a0;
                        for j in 0..p {
                            xbar_l[j] = (s1_vals[j] - phi * d1[j]) * inv_a0;
                            xbar[j] += xbar_l[j] * inv_d;
                        }
                        let mut t_idx = 0;
                        for j in 0..p {
                            let xbl_j = xbar_l[j];
                            for &xbl_k in &xbar_l[j..p] {
                                let a2_jk = s2_vals[t_idx] - phi * d2[t_idx];
                                v_upper[t_idx] += (a2_jk * inv_a0 - xbl_j * xbl_k) * inv_d;
                                t_idx += 1;
                            }
                        }
                    }
                }

                let block_id = n_blocks;
                n_blocks += 1;
                block_xbar_flat.extend_from_slice(&xbar);
                block_cov_flat.extend_from_slice(&v_upper);

                for &idx in &indices_desc[ev_start..pos] {
                    let w = weights.map_or(1.0, |ws| ws[idx]);
                    records.push(EventResidualRef {
                        time: t,
                        stratum: *stratum_id,
                        orig_idx: idx,
                        weight: w,
                        block_id,
                    });
                }
            }
        }
    }

    // Order all event records ascending by event time (tie-break by stratum, orig_idx).
    records.sort_unstable_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| a.stratum.cmp(&b.stratum))
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });

    let d_total = records.len();
    let event_times: Vec<f64> = records.iter().map(|r| r.time).collect();

    // Compute transformed event times g(t_k).
    // Note: R's survival::cox.zph(transform = "km") uses left-continuous KM 1 - S_KM(t^-).
    let transformed_times: Vec<f64> = match transform {
        SchoenfeldTransform::Km => {
            let km = kaplan_meier(data, &NonparametricConfig::default())?;
            event_times
                .iter()
                .map(|&t| 1.0 - km.survival_left(t))
                .collect()
        }
        SchoenfeldTransform::Identity => event_times.clone(),
        SchoenfeldTransform::Log => {
            let mut out = Vec::with_capacity(d_total);
            for &t in &event_times {
                if t <= 0.0 {
                    return Err(CoxphError::InvalidParameter {
                        name: "transform".to_string(),
                        reason: format!("log transform requires all event times > 0 (got {t})"),
                    });
                }
                out.push(t.ln());
            }
            out
        }
        SchoenfeldTransform::Rank => mid_ranks(&event_times),
    };

    // Total effective event count D_eff = sum_k w_k.
    let mut w_sum = NeumaierSum::new();
    let mut wg_sum = NeumaierSum::new();
    for (rec, &gt) in records.iter().zip(transformed_times.iter()) {
        w_sum.add(rec.weight);
        wg_sum.add(rec.weight * gt);
    }
    let d_eff = w_sum.total();
    let g_mean = wg_sum.total() / d_eff;
    let g_centered: Vec<f64> = transformed_times.iter().map(|&gt| gt - g_mean).collect();

    // Build unscaled (D x p) and scaled (D x p) Schoenfeld residual matrices using flat workspaces,
    // accumulating score vector u_g and profile information I_g in standardized coordinates.
    let mut unscaled_flat = vec![0.0; d_total * p];
    let mut scaled_flat = vec![0.0; d_total * p];

    let mut u_g = vec![NeumaierSum::new(); p];
    let mut a_upper = vec![NeumaierSum::new(); tri_len];
    let mut b_upper = vec![NeumaierSum::new(); tri_len];
    let mut r_std = vec![0.0; p];
    let mut inv_i_r_std = vec![0.0; p];

    for (k, (rec, &gt)) in records.iter().zip(g_centered.iter()).enumerate() {
        let row = &x_data[rec.orig_idx * p..(rec.orig_idx + 1) * p];
        let xb = &block_xbar_flat[rec.block_id * p..(rec.block_id + 1) * p];
        let u_dst = &mut unscaled_flat[k * p..(k + 1) * p];
        for j in 0..p {
            let rj = row[j] - xb[j];
            r_std[j] = rj;
            u_dst[j] = rj * scales[j];
        }

        cov_std.matvec_into(&r_std, &mut inv_i_r_std)?;
        let s_dst = &mut scaled_flat[k * p..(k + 1) * p];
        for j in 0..p {
            s_dst[j] = fit.coefficients[j] + (d_eff * inv_i_r_std[j]) / scales[j];
        }

        let w_gt = rec.weight * gt;
        let w_gt2 = w_gt * gt;
        for j in 0..p {
            u_g[j].add(w_gt * r_std[j]);
        }
        let cov_blk = &block_cov_flat[rec.block_id * tri_len..(rec.block_id + 1) * tri_len];
        for idx in 0..tri_len {
            let v_val = cov_blk[idx];
            a_upper[idx].add(w_gt2 * v_val);
            b_upper[idx].add(w_gt * v_val);
        }
    }

    let unscaled_residuals = Matrix::from_row_major(d_total, p, unscaled_flat)?;
    let scaled_residuals = Matrix::from_row_major(d_total, p, scaled_flat)?;

    let u_vec: Vec<f64> = u_g.into_iter().map(NeumaierSum::total).collect();
    let a_vals: Vec<f64> = a_upper.into_iter().map(NeumaierSum::total).collect();
    let b_vals: Vec<f64> = b_upper.into_iter().map(NeumaierSum::total).collect();

    let a_mat = Matrix::from_symmetric_upper(p, &a_vals)?;
    let b_mat = Matrix::from_symmetric_upper(p, &b_vals)?;
    let b_cov_b = b_mat.matmul(&cov_std)?.matmul(&b_mat)?;

    let mut i_g = Matrix::zeros(p, p);
    for r in 0..p {
        for c in 0..p {
            let val = a_mat.get(r, c).unwrap_or(0.0) - b_cov_b.get(r, c).unwrap_or(0.0);
            i_g.set(r, c, val)?;
        }
    }
    i_g.symmetrize()?;

    // Global PH score test: T_global = u_g^T I_g^{-1} u_g ~ chi^2_p.
    let z_vec = solve_spd_or_pivoted(&i_g, &u_vec, 1e-12)?;
    let global_stat = dot_unrolled4(&u_vec, &z_vec).max(0.0);
    let global_test = ChiSquareTest {
        statistic: global_stat,
        df: p,
        p_value: chi2_sf(global_stat, p)?,
    };

    // Per-covariate tests and correlations rho_j = corr(g_tilde, r^*_{., j}).
    let mut covariate_tests = Vec::with_capacity(p);
    let mut col_scaled = vec![0.0; d_total];
    for (j, &u_j) in u_vec.iter().enumerate() {
        for (k, slot) in col_scaled.iter_mut().enumerate() {
            *slot = scaled_residuals.get(k, j).unwrap_or(0.0);
        }
        let rho = pearson_correlation(&g_centered, &col_scaled)?;
        let diag_j = i_g.get(j, j).unwrap_or(0.0);
        let chi2_j = if diag_j > 1e-15 {
            (u_j * u_j / diag_j).max(0.0)
        } else {
            0.0
        };
        let p_val = chi2_sf(chi2_j, 1)?;
        let name = fit
            .covariate_names
            .get(j)
            .cloned()
            .unwrap_or_else(|| format!("x{j}"));
        covariate_tests.push(CovariatePhTest {
            name,
            rho,
            chi2: chi2_j,
            p_value: p_val,
        });
    }

    Ok(SchoenfeldTestResult {
        event_times,
        transformed_times,
        unscaled_residuals,
        scaled_residuals,
        covariate_tests,
        global_test,
        transform,
    })
}
