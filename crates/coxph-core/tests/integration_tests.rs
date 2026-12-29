//! Comprehensive integration and property test suite for `coxph-core`.
//!
//! Covers:
//! 1. Exact closed-form analytical solutions (checked to <= 1e-10).
//! 2. Central finite-difference verification of every analytical gradient,
//!    Hessian, Jacobian, and special-function derivative.
//! 3. Monte Carlo unbiasedness and 95% confidence-interval coverage on
//!    synthetic Cox PH, Kaplan-Meier / RMST, and Fine-Gray DGPs.
//! 4. Numerical invariance (covariate scaling/shift, row permutation,
//!    monotone/linear time transforms, weight/offset shifts) and
//!    single-vs-multi-thread determinism.
//! 5. Edge-case and error-path robustness (rank deficiency, NaN/Inf rejection,
//!    tiny N, extreme covariates, boundary parameters, malformed CSV/JSON).

use std::io::Cursor;
use std::path::PathBuf;

use coxph_core::io::{
    parse_csv_line, read_competing_risks_csv, read_survival_csv, CsvStreamReader, CsvTable,
    JsonValue,
};
use coxph_core::linalg::{
    cholesky_decompose, cholesky_solve_with_factor, invert_symmetric, lu_decompose, qr_decompose,
    qr_solve_least_squares, solve_linear_complete_pivoted, solve_linear_pivoted, symmetric_eigen,
    Matrix,
};
use coxph_core::stats::{
    chi2_cdf, chi2_quantile, chi2_sf, erf, erfc, f_cdf, f_sf, ln_gamma, normal_cdf,
    normal_quantile, normal_two_sided_p, regularized_incomplete_beta, student_t_cdf,
    student_t_quantile, student_t_two_sided_p,
};
use coxph_core::{
    aalen_johansen_cif, bootstrap_coxph, bootstrap_rmst, fit_coxph, fit_fine_gray, kaplan_meier,
    nelson_aalen, rmst, rmst_compare, rmst_from_km, schoenfeld_test, BootstrapConfig,
    CompetingRisksData, ConfidenceTransform, CoxConfig, CoxphError, FineGrayConfig,
    NonparametricConfig, RmstConfig, Rng, SchoenfeldTransform, SurvivalData, TieHandling,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_abs_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn cox_ll_at_beta(data: &SurvivalData, beta: &[f64], ties: TieHandling) -> f64 {
    let x = data.covariates.as_ref().expect("covariates");
    let n = data.n_obs();
    let p = x.ncols();
    let mut offsets = vec![0.0; n];
    let base_off = data.offsets.as_deref();
    let x_slice = x.as_slice();
    for i in 0..n {
        let mut s = base_off.map_or(0.0, |o| o[i]);
        for j in 0..p {
            s += x_slice[i * p + j] * beta[j];
        }
        offsets[i] = s;
    }
    let shifted = data.clone().with_offsets(offsets).expect("shifted offsets");
    let fit = fit_coxph(
        &shifted,
        &CoxConfig {
            ties,
            compute_concordance: false,
            compute_baseline_hazard: false,
            n_threads: 1,
            ..CoxConfig::default()
        },
    )
    .expect("cox fit at offset beta");
    fit.log_likelihood_null
}

/// Independent textbook Fine-Gray pseudo-partial log-likelihood evaluator using
/// exact IPCW weights w_j(t) = G_hat(t-) / G_hat(T_j-) for finite-difference checks.
fn reference_fine_gray_ll(
    cr: &CompetingRisksData,
    beta: &[f64],
    target_cause: u8,
    ties: TieHandling,
) -> f64 {
    let n = cr.n_obs();
    let x = cr.covariates.as_ref().expect("covariates");
    let p = x.ncols();
    let x_slice = x.as_slice();

    let censor_events: Vec<bool> = cr.status.iter().map(|&s| s == 0).collect();
    let mut c_surv = SurvivalData::new(cr.times.clone(), censor_events).expect("c_surv");
    if let Some(ref ws) = cr.weights {
        c_surv = c_surv.with_weights(ws.clone()).expect("weights");
    }
    let g_km = kaplan_meier(&c_surv, &NonparametricConfig::default()).expect("g_km");

    let mut etas = vec![0.0; n];
    for i in 0..n {
        let mut eta = 0.0;
        for j in 0..p {
            eta += x_slice[i * p + j] * beta[j];
        }
        etas[i] = eta;
    }

    let mut primary_times: Vec<f64> = cr
        .times
        .iter()
        .zip(cr.status.iter())
        .filter_map(|(&t, &s)| if s == target_cause { Some(t) } else { None })
        .collect();
    primary_times.sort_by(f64::total_cmp);
    primary_times.dedup();

    let mut ll = 0.0;
    for &t in &primary_times {
        let g_t_left = g_km.survival_left(t);
        let mut d_indices = Vec::new();
        let mut s0 = 0.0;
        let mut d0 = 0.0;
        for i in 0..n {
            let w_base = cr.weights.as_ref().map_or(1.0, |ws| ws[i]);
            let t_i = cr.times[i];
            let st_i = cr.status[i];
            let in_risk = t_i >= t || (st_i != 0 && st_i != target_cause && t_i < t);
            if !in_risk {
                continue;
            }
            let ipcw = if t_i < t {
                let g_ti_left = g_km.survival_left(t_i);
                if g_ti_left > 0.0 {
                    g_t_left / g_ti_left
                } else {
                    0.0
                }
            } else {
                1.0
            };
            let r_i = w_base * ipcw * etas[i].exp();
            s0 += r_i;
            if t_i == t && st_i == target_cause {
                d_indices.push(i);
                d0 += r_i;
            }
        }
        let d_count = d_indices.len();
        let mut w_sum = 0.0;
        for &i in &d_indices {
            let w_base = cr.weights.as_ref().map_or(1.0, |ws| ws[i]);
            w_sum += w_base;
            ll += w_base * etas[i];
        }
        if ties == TieHandling::Breslow || d_count == 1 {
            ll -= w_sum * s0.ln();
        } else {
            let w_bar = w_sum / (d_count as f64);
            for l in 0..d_count {
                let phi = (l as f64) / (d_count as f64);
                ll -= w_bar * (s0 - phi * d0).ln();
            }
        }
    }
    ll
}

fn simulate_cox_dataset(
    rng: &mut Rng,
    n: usize,
    beta_true: &[f64],
    censor_rate: f64,
) -> SurvivalData {
    let p = beta_true.len();
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for &b in beta_true {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp += v * b;
        }
        let t_ev = rng.next_exp(0.25 * lp.exp());
        let t_c = rng.next_exp(censor_rate);
        times.push(t_ev.min(t_c));
        events.push(t_ev <= t_c);
    }
    let x = Matrix::from_row_major(n, p, x_flat).expect("x");
    SurvivalData::with_covariates(times, events, x, None).expect("surv")
}

// ============================================================================
// 1. Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn analytical_cox_golden_ratio_mle() {
    // T = [1, 2, 3, 4], events = [1, 1, 1, 1], X = [1, 0, 0, 1]
    // Let u = exp(beta). Partial log-likelihood:
    //   l(beta) = 2*beta - ln(2u + 2) - ln(u + 2) - ln(u + 1) - ln(u)
    //           = beta - ln(2u + 2) - ln(u + 2) - ln(u + 1)
    // Score U(beta) = (1 - u)/(u + 1) - u/(u + 2) = 0 => u^2 + u - 1 = 0
    // Exact root: u* = (sqrt(5) - 1) / 2, beta* = ln((sqrt(5) - 1) / 2).
    let data = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true, true, true, true],
        Matrix::from_row_major(4, 1, vec![1.0, 0.0, 0.0, 1.0]).expect("x"),
        Some(vec!["x".to_string()]),
    )
    .expect("data");

    let fit = fit_coxph(&data, &CoxConfig::default()).expect("fit");
    assert!(fit.converged);

    let u_star = (5.0_f64.sqrt() - 1.0) * 0.5;
    let beta_exact = u_star.ln();
    let ll_exact =
        |u: f64| -> f64 { u.ln() - (2.0 * u + 2.0).ln() - (u + 2.0).ln() - (u + 1.0).ln() };
    let info_exact = 2.0 * u_star / (u_star + 1.0).powi(2) + 2.0 * u_star / (u_star + 2.0).powi(2);
    let se_exact = (1.0 / info_exact).sqrt();

    let u_0 = 1.0_f64;
    let score_0 = (1.0 - u_0) / (u_0 + 1.0) - u_0 / (u_0 + 2.0);
    let info_0 = 2.0 * u_0 / (u_0 + 1.0).powi(2) + 2.0 * u_0 / (u_0 + 2.0).powi(2);

    assert_close(fit.coefficients[0], beta_exact, 1e-12, "golden ratio beta");
    assert_close(
        fit.information.get(0, 0).expect("info"),
        info_exact,
        1e-12,
        "info",
    );
    assert_close(fit.std_errors[0], se_exact, 1e-12, "se");
    assert_close(fit.log_likelihood, ll_exact(u_star), 1e-12, "ll(beta*)");
    assert_close(fit.log_likelihood_null, ll_exact(1.0), 1e-12, "ll(0)");
    assert_close(
        fit.score_test.statistic,
        score_0 * score_0 / info_0,
        1e-12,
        "score test",
    );
    assert_close(
        fit.lrt_test.statistic,
        2.0 * (ll_exact(u_star) - ll_exact(1.0)),
        1e-12,
        "lrt",
    );
    assert_close(
        fit.wald_test.statistic,
        beta_exact * beta_exact * info_exact,
        1e-12,
        "wald",
    );
}

#[test]
fn analytical_cox_symmetric_ties_breslow_and_efron() {
    // T = [1, 1, 2, 3], events = [1, 1, 0, 0], X = [1, 0, 1, 0]
    // Breslow: l(b) = b - 2*ln(2e^b + 2), beta* = 0, l(0) = -2*ln(4) = -ln(16), I(0) = 0.5, SE = sqrt(2)
    // Efron:   l(b) = b - ln(2(e^b+1)) - ln(1.5(e^b+1)), beta* = 0, l(0) = -ln(4)-ln(3) = -ln(12), I(0) = 0.5
    let data = SurvivalData::with_covariates(
        vec![1.0, 1.0, 2.0, 3.0],
        vec![true, true, false, false],
        Matrix::from_row_major(4, 1, vec![1.0, 0.0, 1.0, 0.0]).expect("x"),
        None,
    )
    .expect("data");

    let breslow = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Breslow,
            ..CoxConfig::default()
        },
    )
    .expect("breslow");
    assert_abs_close(breslow.coefficients[0], 0.0, 1e-12, "breslow beta");
    assert_close(breslow.std_errors[0], 2.0_f64.sqrt(), 1e-12, "breslow se");
    assert_close(
        breslow.log_likelihood,
        -(16.0_f64.ln()),
        1e-12,
        "breslow ll",
    );
    assert_close(
        breslow.log_likelihood_null,
        -(16.0_f64.ln()),
        1e-12,
        "breslow ll0",
    );

    let efron = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Efron,
            ..CoxConfig::default()
        },
    )
    .expect("efron");
    assert_abs_close(efron.coefficients[0], 0.0, 1e-12, "efron beta");
    assert_close(efron.std_errors[0], 2.0_f64.sqrt(), 1e-12, "efron se");
    assert_close(efron.log_likelihood, -(12.0_f64.ln()), 1e-12, "efron ll");
    assert_close(
        efron.log_likelihood_null,
        -(12.0_f64.ln()),
        1e-12,
        "efron ll0",
    );
}

#[test]
fn analytical_cox_asymmetric_ties_efron_vs_breslow() {
    // T = [1, 1, 2, 3], events = [1, 1, 1, 0], X = [1, 0, 0, 1]
    // Let u = exp(beta). At t=1: S0 = 2u + 2, D0 = u + 1. At t=2: S0 = u + 1.
    // Breslow: l(b) = b - 2*ln(2u+2) - ln(u+1) = b - 2*ln(2) - 3*ln(u+1).
    //   Score: 1 - 3u/(u+1) = 0 => u* = 1/2 => beta* = -ln(2)!
    //   Info:  3u/(u+1)^2 at u=1/2 => (3/2)/(9/4) = 2/3, SE = sqrt(3/2).
    // Efron:   l(b) = b - ln(2u+2) - ln(1.5*(u+1)) - ln(u+1) = b - ln(3) - 3*ln(u+1).
    //   Notice here the tie weights still simplify to beta* = -ln(2), SE = sqrt(3/2),
    //   with exact ll difference ln(4/3).
    // Also test a split-x tie where Efron and Breslow betas genuinely differ:
    // T = [1, 1, 2, 3], events = [1, 1, 1, 0], X = [1, 1, 0, 0]
    // At t=1: S0 = 2u+2, D0 = 2u. At t=2: S0 = 2.
    // Breslow: l(b) = 2b - 2*ln(2u+2) - ln(2) => Score = 2 - 2u/(u+1) = 2/(u+1) > 0 (monotone).
    // With X = [1, 1, 0, 1]: at t=1: S0 = 3u+1, D0 = 2u; at t=2: S0 = u+1.
    //   Breslow: l(b) = 2b - 2*ln(3u+1) - ln(u+1), Score = 2 - 6u/(3u+1) - u/(u+1) = 0
    //     => 2(3u+1)(u+1) - 6u(u+1) - u(3u+1) = 2(3u^2+4u+1) - 6u^2-6u - 3u^2-u = -3u^2 + u + 2 = 0
    //     => (3u + 2)(1 - u) = 0 => u* = 1 => beta* = 0!
    //   Efron: l(b) = 2b - ln(3u+1) - ln(2u+1) - ln(u+1).
    //     Score at u=1: 2 - 3/4 - 2/3 - 1/2 = 1/12 != 0! Exact quadratic/cubic root u* > 1.
    let d1 = SurvivalData::with_covariates(
        vec![1.0, 1.0, 2.0, 3.0],
        vec![true, true, true, false],
        Matrix::from_row_major(4, 1, vec![1.0, 0.0, 0.0, 1.0]).expect("x1"),
        None,
    )
    .expect("d1");
    let f_b = fit_coxph(
        &d1,
        &CoxConfig {
            ties: TieHandling::Breslow,
            ..CoxConfig::default()
        },
    )
    .expect("f_b");
    let f_e = fit_coxph(
        &d1,
        &CoxConfig {
            ties: TieHandling::Efron,
            ..CoxConfig::default()
        },
    )
    .expect("f_e");

    let beta_exact = -std::f64::consts::LN_2;
    let se_exact = 1.5_f64.sqrt();
    let ll_b_exact = beta_exact - 2.0 * std::f64::consts::LN_2 - 3.0 * (1.5_f64).ln();
    let ll_e_exact = beta_exact - 3.0_f64.ln() - 3.0 * (1.5_f64).ln();
    assert_close(f_b.coefficients[0], beta_exact, 1e-12, "breslow -ln2");
    assert_close(f_b.std_errors[0], se_exact, 1e-12, "breslow se");
    assert_close(f_b.log_likelihood, ll_b_exact, 1e-12, "breslow ll");
    assert_close(f_e.coefficients[0], beta_exact, 1e-12, "efron -ln2");
    assert_close(f_e.std_errors[0], se_exact, 1e-12, "efron se");
    assert_close(f_e.log_likelihood, ll_e_exact, 1e-12, "efron ll");

    let d2 = SurvivalData::with_covariates(
        vec![1.0, 1.0, 2.0, 3.0],
        vec![true, true, true, false],
        Matrix::from_row_major(4, 1, vec![1.0, 1.0, 0.0, 1.0]).expect("x2"),
        None,
    )
    .expect("d2");
    let f2_b = fit_coxph(
        &d2,
        &CoxConfig {
            ties: TieHandling::Breslow,
            ..CoxConfig::default()
        },
    )
    .expect("f2_b");
    let f2_e = fit_coxph(
        &d2,
        &CoxConfig {
            ties: TieHandling::Efron,
            ..CoxConfig::default()
        },
    )
    .expect("f2_e");
    assert_abs_close(f2_b.coefficients[0], 0.0, 1e-12, "d2 breslow beta=0");
    // Exact Efron score equation: 2 - 3u/(3u+1) - 2u/(2u+1) - u/(u+1) = 0
    // => (3u+1)(2u+1)(u+1)*2 - 3u(2u+1)(u+1) - 2u(3u+1)(u+1) - u(3u+1)(2u+1) = 0
    // => 2(6u^3+11u^2+6u+1) - 3u(2u^2+3u+1) - 2u(3u^2+4u+1) - u(6u^2+5u+1) = 0
    // => -6u^3 + 0*u^2 + 6u + 2 = 0 => 3u^3 - 3u - 1 = 0!
    let u_efron = f2_e.coefficients[0].exp();
    let cubic = 3.0 * u_efron.powi(3) - 3.0 * u_efron - 1.0;
    assert_abs_close(
        cubic,
        0.0,
        1e-12,
        "d2 efron exact cubic root 3u^3 - 3u - 1 = 0",
    );
}

#[test]
fn analytical_cox_stratified_independent_sum() {
    // Combine the golden-ratio stratum (stratum 0) and symmetric stratum (stratum 1).
    let d0 = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true, true, true, true],
        Matrix::from_row_major(4, 1, vec![1.0, 0.0, 0.0, 1.0]).expect("x0"),
        None,
    )
    .expect("d0");
    let d1 = SurvivalData::with_covariates(
        vec![1.0, 1.0, 2.0, 3.0],
        vec![true, true, false, false],
        Matrix::from_row_major(4, 1, vec![1.0, 0.0, 1.0, 0.0]).expect("x1"),
        None,
    )
    .expect("d1");
    let d_comb = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 2.0, 3.0],
        vec![true, true, true, true, true, true, false, false],
        Matrix::from_row_major(8, 1, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]).expect("xc"),
        None,
    )
    .expect("dc")
    .with_strata(vec![0, 0, 0, 0, 1, 1, 1, 1])
    .expect("strata");

    let f0 = fit_coxph(&d0, &CoxConfig::default()).expect("f0");
    let f1 = fit_coxph(&d1, &CoxConfig::default()).expect("f1");
    let fc = fit_coxph(&d_comb, &CoxConfig::default()).expect("fc");

    assert_close(
        fc.log_likelihood_null,
        f0.log_likelihood_null + f1.log_likelihood_null,
        1e-12,
        "stratified null ll sum",
    );
    // At beta_hat of combined fit, combined ll == ll_0(beta_hat) + ll_1(beta_hat)
    let ll0_at_c = cox_ll_at_beta(&d0, &fc.coefficients, TieHandling::Efron);
    let ll1_at_c = cox_ll_at_beta(&d1, &fc.coefficients, TieHandling::Efron);
    assert_close(
        fc.log_likelihood,
        ll0_at_c + ll1_at_c,
        1e-12,
        "stratified ll additive",
    );
}

#[test]
fn analytical_kaplan_meier_uncensored_binomial_identity() {
    let n = 10usize;
    let times: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let events = vec![true; n];
    let data = SurvivalData::new(times, events).expect("uncensored");

    let km = kaplan_meier(&data, &NonparametricConfig::default()).expect("km");
    let na = nelson_aalen(&data).expect("na");

    assert_eq!(km.times.len(), n);
    let mut h_exact = 0.0;
    let mut h_var_exact = 0.0;
    for k in 0..n {
        let m = k + 1;
        let s_exact = ((n - m) as f64) / (n as f64);
        let se_exact = (s_exact * (1.0 - s_exact) / (n as f64)).sqrt();
        assert_close(km.survival[k], s_exact, 1e-14, "uncensored KM == 1 - F_n");
        assert_close(km.std_err[k], se_exact, 1e-14, "Greenwood == binomial SE");

        let y = (n - k) as f64;
        h_exact += 1.0 / y;
        h_var_exact += 1.0 / (y * y);
        assert_close(na.cum_hazard[k], h_exact, 1e-14, "Nelson-Aalen sum");
        assert_close(na.variance[k], h_var_exact, 1e-14, "Aalen variance sum");
    }
}

#[test]
fn analytical_kaplan_meier_weighted_and_ci_transforms() {
    // Weighted KM: weights [2, 1, 3, 2], times [1, 2, 2, 4], events [1, 1, 0, 1]
    // t=1: Y=8, d=2 => S=6/8=3/4, gw=2/(8*6)=1/24
    // t=2: Y=6, d=1, c=3 => S=3/4 * 5/6 = 5/8, gw=1/24 + 1/(6*5)=3/40
    // t=4: Y=2, d=2 => S=0
    let data = SurvivalData::new(vec![1.0, 2.0, 2.0, 4.0], vec![true, true, false, true])
        .expect("data")
        .with_weights(vec![2.0, 1.0, 3.0, 2.0])
        .expect("weights");

    let z = normal_quantile(0.975).expect("z");
    for &tr in &[
        ConfidenceTransform::Log,
        ConfidenceTransform::LogLog,
        ConfidenceTransform::Plain,
    ] {
        let km = kaplan_meier(
            &data,
            &NonparametricConfig {
                alpha: 0.05,
                ci_transform: tr,
            },
        )
        .expect("km");
        assert_close(km.survival[0], 0.75, 1e-14, "w S(1)");
        assert_close(km.survival[1], 0.625, 1e-14, "w S(2)");
        assert_close(km.survival[2], 0.0, 1e-14, "w S(4)");
        assert_close(km.greenwood_cum_var[1], 3.0 / 40.0, 1e-14, "w gw(2)");
        let s = 0.625_f64;
        let sig = (3.0_f64 / 40.0).sqrt();
        let (exp_lo, exp_hi) = match tr {
            ConfidenceTransform::Log => ((s * (-z * sig).exp()), (s * (z * sig).exp()).min(1.0)),
            ConfidenceTransform::LogLog => {
                let w = (z * sig / (-s.ln())).exp();
                (s.powf(w), s.powf(1.0 / w))
            }
            ConfidenceTransform::Plain => (s - z * s * sig, s + z * s * sig),
        };
        assert_close(km.lower_ci[1], exp_lo, 1e-13, "w km lower_ci");
        assert_close(km.upper_ci[1], exp_hi, 1e-13, "w km upper_ci");
    }
}

#[test]
fn analytical_aalen_johansen_cif_and_partition_of_unity() {
    // 5 subjects: times [1, 2, 3, 4, 5], status [1, 2, 0, 1, 2]
    // t=1: Y=5, d1=1, d_all=1 => S_all(1)=4/5, F1(1)=1/5, F2(1)=0
    // t=2: Y=4, d2=1, d_all=1 => S_all(2)=4/5 * 3/4 = 3/5, F1(2)=1/5, F2(2)=4/5 * 1/4 = 1/5
    // t=4: Y=2, d1=1, d_all=1 => S_all(4)=3/5 * 1/2 = 3/10, F1(4)=1/5 + 3/5 * 1/2 = 1/2, F2(4)=1/5
    // t=5: Y=1, d2=1, d_all=1 => S_all(5)=0, F1(5)=1/2, F2(5)=1/5 + 3/10 * 1 = 1/2
    let cr =
        CompetingRisksData::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![1, 2, 0, 1, 2]).expect("cr");
    let f1 = aalen_johansen_cif(&cr, 1, 0.05).expect("f1");
    let f2 = aalen_johansen_cif(&cr, 2, 0.05).expect("f2");

    assert_eq!(f1.times, vec![1.0, 2.0, 4.0, 5.0]);
    let exp_f1 = [0.2, 0.2, 0.5, 0.5];
    let exp_f2 = [0.0, 0.2, 0.2, 0.5];
    let exp_s = [0.8, 0.6, 0.3, 0.0];
    for m in 0..4 {
        assert_close(f1.cif[m], exp_f1[m], 1e-14, "F1(t_m)");
        assert_close(f2.cif[m], exp_f2[m], 1e-14, "F2(t_m)");
        assert_close(f1.overall_survival[m], exp_s[m], 1e-14, "S_all(t_m)");
        assert_close(
            f1.cif[m] + f2.cif[m] + f1.overall_survival[m],
            1.0,
            1e-14,
            "partition of 1",
        );
    }
    assert_close(f1.cif_at(3.5), 0.2, 1e-14, "cif_at step");
    assert_close(f1.cif_at(0.5), 0.0, 1e-14, "cif_at before first");
}

#[test]
fn analytical_rmst_and_two_sample_comparison() {
    // Arm 0: T=[1, 3, 5], E=[true, true, true] -> S(t): 1 on [0,1), 2/3 on [1,3), 1/3 on [3,5)
    //   RMST(4) = 1*1 + (2/3)*2 + (1/3)*1 = 1 + 4/3 + 1/3 = 8/3
    //   Greenwood: t=1: g=1/(3*2)=1/6, A1=(2/3)*2+(1/3)*1=5/3; t=3: g=1/(2*1)=1/2, A2=1/3
    //   Var0(4) = (1/6)*(25/9) + (1/2)*(1/9) = 25/54 + 3/54 = 28/54 = 14/27
    // Arm 1: T=[2, 4, 6], E=[true, true, true] -> S(t): 1 on [0,2), 2/3 on [2,4), 1/3 on [4,6)
    //   RMST(4) = 1*2 + (2/3)*2 = 10/3
    //   Greenwood: t=2: g=1/6, A1=4/3 => Var1(4) = (1/6)*(16/9) = 8/27
    let a0 = SurvivalData::new(vec![1.0, 3.0, 5.0], vec![true, true, true]).expect("a0");
    let a1 = SurvivalData::new(vec![2.0, 4.0, 6.0], vec![true, true, true]).expect("a1");

    let cmp = rmst_compare(&a0, &a1, &RmstConfig::new(4.0)).expect("cmp");
    assert_close(cmp.arm0.rmst, 8.0 / 3.0, 1e-14, "arm0 rmst");
    assert_close(cmp.arm0.variance, 14.0 / 27.0, 1e-14, "arm0 var");
    assert_close(cmp.arm1.rmst, 10.0 / 3.0, 1e-14, "arm1 rmst");
    assert_close(cmp.arm1.variance, 8.0 / 27.0, 1e-14, "arm1 var");
    assert_close(cmp.diff, 2.0 / 3.0, 1e-14, "diff");
    assert_close(cmp.diff_se, (22.0 / 27.0_f64).sqrt(), 1e-14, "diff_se");
    assert_close(cmp.ratio, 1.25, 1e-14, "ratio");

    let km0 = kaplan_meier(&a0, &NonparametricConfig::default()).expect("km0");
    let r_from_km = rmst_from_km(&km0, &RmstConfig::new(4.0)).expect("rmst_from_km");
    assert_close(r_from_km.rmst, cmp.arm0.rmst, 1e-15, "rmst_from_km");
}

#[test]
fn analytical_fine_gray_hand_solved_ipcw() {
    // Compare fit_fine_gray on competing-risks dataset against direct independent
    // O(N^2) mathematical reference evaluator at MLE + exact score = 0 optimality.
    let cr = CompetingRisksData::with_covariates(
        vec![1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        vec![1, 2, 0, 1, 2, 0, 1, 2],
        Matrix::from_row_major(8, 1, vec![0.8, -0.4, 0.2, 0.5, -0.9, 0.1, 1.1, -0.6]).expect("x"),
        None,
    )
    .expect("cr");

    for &ties in &[TieHandling::Breslow, TieHandling::Efron] {
        let fit = fit_fine_gray(
            &cr,
            &FineGrayConfig {
                ties,
                ..FineGrayConfig::default()
            },
        )
        .expect("fg");
        let ll_ref_0 = reference_fine_gray_ll(&cr, &[0.0], 1, ties);
        let ll_ref_hat = reference_fine_gray_ll(&cr, &fit.coefficients, 1, ties);
        assert_close(fit.log_likelihood_null, ll_ref_0, 1e-12, "FG ll(0) == ref");
        assert_close(fit.log_likelihood, ll_ref_hat, 1e-12, "FG ll(hat) == ref");
    }
}

#[test]
fn analytical_linalg_tridiagonal_eigenvalues() {
    // n x n symmetric tridiagonal matrix with 2 on diagonal and -1 on sub/super-diagonal:
    // Exact eigenvalues: lambda_k = 2 - 2 cos(k * pi / (n + 1)) for k = 1..=n.
    let n = 8usize;
    let mut flat = vec![0.0; n * n];
    for i in 0..n {
        flat[i * n + i] = 2.0;
        if i + 1 < n {
            flat[i * n + (i + 1)] = -1.0;
            flat[(i + 1) * n + i] = -1.0;
        }
    }
    let a = Matrix::from_row_major(n, n, flat).expect("tridiag");
    let eig = symmetric_eigen(&a, 200, 1e-14).expect("eigen");

    let mut exact: Vec<f64> = (1..=n)
        .map(|k| 2.0 - 2.0 * ((k as f64) * std::f64::consts::PI / ((n + 1) as f64)).cos())
        .collect();
    exact.sort_by(|x, y| y.total_cmp(x)); // descending

    for i in 0..n {
        assert_close(eig.eigenvalues[i], exact[i], 1e-12, "tridiag eigenvalue");
    }

    // Cholesky, LU, QR, Complete-Pivoted Linear Solve
    let rhs = vec![1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0];
    let chol = cholesky_decompose(&a, 1e-12).expect("chol");
    let x_c = cholesky_solve_with_factor(&chol, &rhs).expect("chol solve");
    let x_lu = solve_linear_pivoted(&a, &rhs, 1e-12).expect("lu solve");
    let x_cp = solve_linear_complete_pivoted(&a, &rhs, 1e-12).expect("cp solve");
    let x_qr = qr_solve_least_squares(&a, &rhs, 1e-12).expect("qr solve");
    let a_inv = invert_symmetric(&a, 1e-12).expect("inv");
    let lu = lu_decompose(&a, 1e-12).expect("lu");
    // Determinant of n x n (-1, 2, -1) tridiagonal is n + 1 = 9.
    assert_close(
        lu.determinant(),
        (n + 1) as f64,
        1e-11,
        "tridiag det == n+1",
    );

    let qr = qr_decompose(&a).expect("qr");
    let recon = qr.q.matmul(&qr.r).expect("QR");
    let prod = a.matmul(&a_inv).expect("A A^-1");
    for i in 0..n {
        assert_close(x_c[i], x_lu[i], 1e-12, "chol vs lu");
        assert_close(x_c[i], x_cp[i], 1e-12, "chol vs cp");
        assert_close(x_c[i], x_qr[i], 1e-12, "chol vs qr");
        for j in 0..n {
            assert_abs_close(
                recon.get(i, j).unwrap(),
                a.get(i, j).unwrap(),
                1e-12,
                "QR recon",
            );
            assert_abs_close(
                prod.get(i, j).unwrap(),
                if i == j { 1.0 } else { 0.0 },
                1e-12,
                "A * A^-1 == I",
            );
        }
    }
}

#[test]
fn analytical_special_functions_identities() {
    assert_abs_close(erf(0.0), 0.0, 1e-15, "erf(0)");
    assert_abs_close(erfc(0.0), 1.0, 1e-15, "erfc(0)");
    assert_close(normal_cdf(0.0), 0.5, 1e-15, "Phi(0)");
    assert_close(normal_cdf(1.959963984540054), 0.975, 1e-13, "Phi(z0.975)");
    assert_close(
        normal_two_sided_p(1.959963984540054),
        0.05,
        1e-12,
        "2-sided p",
    );
    assert_close(
        chi2_sf(4.0, 2).expect("chi2 df=2"),
        (-2.0_f64).exp(),
        1e-14,
        "chi2 df=2",
    );
    assert_close(
        chi2_cdf(3.841458820694124, 1).expect("chi2 df=1"),
        0.95,
        1e-12,
        "chi2 df=1",
    );
    assert_close(
        chi2_quantile(0.95, 2).expect("q"),
        -2.0 * (0.05_f64).ln(),
        1e-12,
        "chi2 q df=2",
    );
    // Student-t df=2 exact CDF: 0.5 + x / (2 * sqrt(x^2 + 2))
    let t_x = 1.5_f64;
    let t2_exact = 0.5 + t_x / (2.0 * (t_x * t_x + 2.0).sqrt());
    assert_close(
        student_t_cdf(t_x, 2.0).expect("t2"),
        t2_exact,
        1e-13,
        "t df=2",
    );
    assert_close(
        student_t_two_sided_p(2.2621571627982067, 9.0).expect("tp"),
        0.05,
        1e-12,
        "t df=9 p",
    );
    assert_close(
        f_sf(2.2621571627982067_f64.powi(2), 1.0, 9.0).expect("f_sf"),
        0.05,
        1e-12,
        "F(1,9)",
    );
    assert_close(
        f_cdf(1.0, 4.0, 4.0).expect("f_cdf sym"),
        0.5,
        1e-14,
        "F(d,d) median=1",
    );
    assert_close(
        ln_gamma(0.5).expect("lg"),
        0.5 * std::f64::consts::PI.ln(),
        1e-14,
        "lg(0.5)",
    );
    assert_close(
        regularized_incomplete_beta(1.0, 3.0, 0.4).expect("ib"),
        1.0 - (0.6_f64).powi(3),
        1e-14,
        "I_x(1, b) = 1 - (1-x)^b",
    );
    assert_close(
        student_t_quantile(0.75, 1.0).expect("cauchy q"),
        1.0,
        1e-13,
        "Cauchy q=0.75",
    );
}

// ============================================================================
// 2. Finite-Difference Verification of Gradients, Jacobians & Hessians
// ============================================================================

#[test]
fn fd_cox_efron_gradient_and_hessian_via_offsets() {
    let mut rng = Rng::from_seed(101);
    let n = 80;
    let p = 3;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for j in 0..p {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp += v * [0.4, -0.3, 0.25][j];
        }
        let tev = rng.next_exp(0.3 * lp.exp());
        let tc = rng.next_exp(0.15);
        // Quantize to produce tied failure times so Efron tie branches are exercised
        let tobs = (tev.min(tc) * 8.0).ceil() / 8.0;
        times.push(tobs);
        events.push(tev <= tc);
    }
    let data = SurvivalData::with_covariates(
        times,
        events,
        Matrix::from_row_major(n, p, x_flat).expect("x"),
        None,
    )
    .expect("data");

    let fit = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Efron,
            ..CoxConfig::default()
        },
    )
    .expect("fit");

    let h_g = 1e-6;
    let h_h = 1e-4;
    let beta = &fit.coefficients;

    // 1. Score U(beta_hat) == 0 via central finite difference
    for j in 0..p {
        let mut bp = beta.clone();
        let mut bm = beta.clone();
        bp[j] += h_g;
        bm[j] -= h_g;
        let grad_j = (cox_ll_at_beta(&data, &bp, TieHandling::Efron)
            - cox_ll_at_beta(&data, &bm, TieHandling::Efron))
            / (2.0 * h_g);
        assert_abs_close(grad_j, 0.0, 1e-8, "FD Cox Efron score at MLE == 0");
    }

    // 2. Full p x p Hessian -nabla^2 l(beta_hat) == fit.information
    let f0 = fit.log_likelihood;
    for j in 0..p {
        for k in j..p {
            let info_fd = if j == k {
                let mut bp = beta.clone();
                let mut bm = beta.clone();
                bp[j] += h_h;
                bm[j] -= h_h;
                let fp = cox_ll_at_beta(&data, &bp, TieHandling::Efron);
                let fm = cox_ll_at_beta(&data, &bm, TieHandling::Efron);
                -(fp - 2.0 * f0 + fm) / (h_h * h_h)
            } else {
                let mut bpp = beta.clone();
                let mut bpm = beta.clone();
                let mut bmp = beta.clone();
                let mut bmm = beta.clone();
                bpp[j] += h_h;
                bpp[k] += h_h;
                bpm[j] += h_h;
                bpm[k] -= h_h;
                bmp[j] -= h_h;
                bmp[k] += h_h;
                bmm[j] -= h_h;
                bmm[k] -= h_h;
                -(cox_ll_at_beta(&data, &bpp, TieHandling::Efron)
                    - cox_ll_at_beta(&data, &bpm, TieHandling::Efron)
                    - cox_ll_at_beta(&data, &bmp, TieHandling::Efron)
                    + cox_ll_at_beta(&data, &bmm, TieHandling::Efron))
                    / (4.0 * h_h * h_h)
            };
            let analytical = fit.information.get(j, k).expect("info");
            assert_close(
                info_fd,
                analytical,
                1e-6,
                "FD Cox Efron Hessian vs analytical",
            );
        }
    }

    // 3. Score test statistic U(beta_0)^2 / I(beta_0) at non-MLE beta_0 on 1D slice
    let d1 = SurvivalData::with_covariates(
        data.times.clone(),
        data.events.clone(),
        Matrix::from_row_major(
            n,
            1,
            data.covariates
                .as_ref()
                .unwrap()
                .as_slice()
                .iter()
                .step_by(p)
                .copied()
                .collect(),
        )
        .expect("x1"),
        None,
    )
    .expect("d1");
    let beta0 = 0.27_f64;
    let x1_slice = d1.covariates.as_ref().unwrap().as_slice();
    let off0: Vec<f64> = x1_slice.iter().map(|&xi| xi * beta0).collect();
    let f_off = fit_coxph(
        &d1.clone().with_offsets(off0).unwrap(),
        &CoxConfig::default(),
    )
    .unwrap();
    let l0 = cox_ll_at_beta(&d1, &[beta0], TieHandling::Efron);
    let lp = cox_ll_at_beta(&d1, &[beta0 + h_h], TieHandling::Efron);
    let lm = cox_ll_at_beta(&d1, &[beta0 - h_h], TieHandling::Efron);
    let u_fd = (lp - lm) / (2.0 * h_h);
    let i_fd = -(lp - 2.0 * l0 + lm) / (h_h * h_h);
    assert_close(
        f_off.score_test.statistic,
        u_fd * u_fd / i_fd,
        1e-6,
        "score_test at beta0",
    );
}

#[test]
fn fd_cox_breslow_and_weighted_gradient_and_hessian() {
    let mut rng = Rng::from_seed(202);
    let n = 75;
    let p = 3;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for j in 0..p {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp += v * [-0.35, 0.25, 0.15][j];
        }
        let tev = rng.next_exp(0.35 * lp.exp());
        let tc = rng.next_exp(0.12);
        times.push((tev.min(tc) * 6.0).ceil() / 6.0);
        events.push(tev <= tc);
        weights.push(0.5 + rng.next_f64() * 1.5);
    }
    let data = SurvivalData::with_covariates(
        times,
        events,
        Matrix::from_row_major(n, p, x_flat).expect("x"),
        None,
    )
    .expect("data")
    .with_weights(weights)
    .expect("w");

    let fit = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Breslow,
            ..CoxConfig::default()
        },
    )
    .expect("fit");

    let h_g = 1e-5;
    let h_h = 1e-4;
    let beta = &fit.coefficients;
    for j in 0..p {
        let mut bp = beta.clone();
        let mut bm = beta.clone();
        bp[j] += h_g;
        bm[j] -= h_g;
        let grad_j = (cox_ll_at_beta(&data, &bp, TieHandling::Breslow)
            - cox_ll_at_beta(&data, &bm, TieHandling::Breslow))
            / (2.0 * h_g);
        assert_abs_close(grad_j, 0.0, 1e-8, "FD Cox Breslow weighted score == 0");
    }

    let f0 = fit.log_likelihood;
    for j in 0..p {
        for k in j..p {
            let info_fd = if j == k {
                let mut bp = beta.clone();
                let mut bm = beta.clone();
                bp[j] += h_h;
                bm[j] -= h_h;
                -(cox_ll_at_beta(&data, &bp, TieHandling::Breslow) - 2.0 * f0
                    + cox_ll_at_beta(&data, &bm, TieHandling::Breslow))
                    / (h_h * h_h)
            } else {
                let mut bpp = beta.clone();
                let mut bpm = beta.clone();
                let mut bmp = beta.clone();
                let mut bmm = beta.clone();
                bpp[j] += h_h;
                bpp[k] += h_h;
                bpm[j] += h_h;
                bpm[k] -= h_h;
                bmp[j] -= h_h;
                bmp[k] += h_h;
                bmm[j] -= h_h;
                bmm[k] -= h_h;
                -(cox_ll_at_beta(&data, &bpp, TieHandling::Breslow)
                    - cox_ll_at_beta(&data, &bpm, TieHandling::Breslow)
                    - cox_ll_at_beta(&data, &bmp, TieHandling::Breslow)
                    + cox_ll_at_beta(&data, &bmm, TieHandling::Breslow))
                    / (4.0 * h_h * h_h)
            };
            assert_close(
                info_fd,
                fit.information.get(j, k).expect("info"),
                1e-6,
                "FD Cox Breslow weighted Hessian",
            );
        }
    }
}

#[test]
fn fd_cox_stratified_hessian_via_offsets() {
    let mut rng = Rng::from_seed(303);
    let n = 90;
    let p = 2;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for i in 0..n {
        let s = i % 3;
        strata.push(s);
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_flat.push(x1);
        x_flat.push(x2);
        let rate = [0.2, 0.4, 0.7][s] * (0.5 * x1 - 0.35 * x2).exp();
        let tev = rng.next_exp(rate);
        let tc = rng.next_exp(0.15);
        times.push((tev.min(tc) * 10.0).ceil() / 10.0);
        events.push(tev <= tc);
    }
    let data = SurvivalData::with_covariates(
        times,
        events,
        Matrix::from_row_major(n, p, x_flat).expect("x"),
        None,
    )
    .expect("data")
    .with_strata(strata)
    .expect("strata");

    let fit = fit_coxph(&data, &CoxConfig::default()).expect("fit");
    let h = 1e-4;
    let beta = &fit.coefficients;
    let f0 = fit.log_likelihood;
    for j in 0..p {
        for k in j..p {
            let info_fd = if j == k {
                let mut bp = beta.clone();
                let mut bm = beta.clone();
                bp[j] += h;
                bm[j] -= h;
                -(cox_ll_at_beta(&data, &bp, TieHandling::Efron) - 2.0 * f0
                    + cox_ll_at_beta(&data, &bm, TieHandling::Efron))
                    / (h * h)
            } else {
                let mut bpp = beta.clone();
                let mut bpm = beta.clone();
                let mut bmp = beta.clone();
                let mut bmm = beta.clone();
                bpp[j] += h;
                bpp[k] += h;
                bpm[j] += h;
                bpm[k] -= h;
                bmp[j] -= h;
                bmp[k] += h;
                bmm[j] -= h;
                bmm[k] -= h;
                -(cox_ll_at_beta(&data, &bpp, TieHandling::Efron)
                    - cox_ll_at_beta(&data, &bpm, TieHandling::Efron)
                    - cox_ll_at_beta(&data, &bmp, TieHandling::Efron)
                    + cox_ll_at_beta(&data, &bmm, TieHandling::Efron))
                    / (4.0 * h * h)
            };
            assert_close(
                info_fd,
                fit.information.get(j, k).expect("info"),
                1e-6,
                "FD Stratified Cox Hessian",
            );
        }
    }
}

#[test]
fn fd_fine_gray_gradient_hessian_and_predict_cif_jacobian() {
    let mut rng = Rng::from_seed(404);
    let n = 60;
    let p = 2;
    let mut times = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_flat.push(x1);
        x_flat.push(x2);
        let t1 = rng.next_exp(0.25 * (0.4 * x1 - 0.3 * x2).exp());
        let t2 = rng.next_exp(0.15 * (-0.2 * x1 + 0.3 * x2).exp());
        let tc = rng.next_exp(0.12);
        let tm = t1.min(t2).min(tc);
        times.push((tm * 12.0).ceil() / 12.0);
        if t1 <= t2 && t1 <= tc {
            status.push(1);
        } else if t2 < t1 && t2 <= tc {
            status.push(2);
        } else {
            status.push(0);
        }
    }
    let cr = CompetingRisksData::with_covariates(
        times,
        status,
        Matrix::from_row_major(n, p, x_flat).expect("x"),
        None,
    )
    .expect("cr");

    for &ties in &[TieHandling::Breslow, TieHandling::Efron] {
        let fit = fit_fine_gray(
            &cr,
            &FineGrayConfig {
                ties,
                ..FineGrayConfig::default()
            },
        )
        .expect("fg");
        let omega = invert_symmetric(&fit.naive_covariance, 1e-12).expect("omega");
        let beta = &fit.coefficients;
        let f0 = reference_fine_gray_ll(&cr, beta, 1, ties);
        assert_close(fit.log_likelihood, f0, 1e-12, "FG ll == ref");

        let h_g = 1e-5;
        let h_h = 1e-4;
        for j in 0..p {
            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[j] += h_g;
            bm[j] -= h_g;
            let grad_j = (reference_fine_gray_ll(&cr, &bp, 1, ties)
                - reference_fine_gray_ll(&cr, &bm, 1, ties))
                / (2.0 * h_g);
            assert_abs_close(grad_j, 0.0, 1e-8, "FD Fine-Gray score at MLE == 0");
        }

        for j in 0..p {
            for k in j..p {
                let omega_fd = if j == k {
                    let mut bp = beta.clone();
                    let mut bm = beta.clone();
                    bp[j] += h_h;
                    bm[j] -= h_h;
                    -(reference_fine_gray_ll(&cr, &bp, 1, ties) - 2.0 * f0
                        + reference_fine_gray_ll(&cr, &bm, 1, ties))
                        / (h_h * h_h)
                } else {
                    let mut bpp = beta.clone();
                    let mut bpm = beta.clone();
                    let mut bmp = beta.clone();
                    let mut bmm = beta.clone();
                    bpp[j] += h_h;
                    bpp[k] += h_h;
                    bpm[j] += h_h;
                    bpm[k] -= h_h;
                    bmp[j] -= h_h;
                    bmp[k] += h_h;
                    bmm[j] -= h_h;
                    bmm[k] -= h_h;
                    -(reference_fine_gray_ll(&cr, &bpp, 1, ties)
                        - reference_fine_gray_ll(&cr, &bpm, 1, ties)
                        - reference_fine_gray_ll(&cr, &bmp, 1, ties)
                        + reference_fine_gray_ll(&cr, &bmm, 1, ties))
                        / (4.0 * h_h * h_h)
                };
                assert_close(
                    omega_fd,
                    omega.get(j, k).expect("omega"),
                    1e-6,
                    "FD Fine-Gray Hessian vs Omega",
                );
            }
        }
    }

    // Verify finite-difference Jacobian of predict_cif(x) wrt x
    let fit = fit_fine_gray(&cr, &FineGrayConfig::default()).expect("fg");
    let x0 = [0.35_f64, -0.45_f64];
    let cif0 = fit.predict_cif(&x0).expect("cif0");
    let lp = x0[0] * fit.coefficients[0] + x0[1] * fit.coefficients[1];
    let exp_lp = lp.exp();
    let h_x = 1e-6;
    for j in 0..p {
        let mut xp = x0;
        let mut xm = x0;
        xp[j] += h_x;
        xm[j] -= h_x;
        let cp = fit.predict_cif(&xp).expect("cp");
        let cm = fit.predict_cif(&xm).expect("cm");
        for m in 0..fit.baseline_times.len() {
            let jac_fd = (cp[m] - cm[m]) / (2.0 * h_x);
            let jac_exact =
                fit.coefficients[j] * fit.baseline_cum_subhazard[m] * exp_lp * (1.0 - cif0[m]);
            assert_close(jac_fd, jac_exact, 1e-8, "predict_cif FD Jacobian");
        }
    }
}

#[test]
fn fd_special_function_derivatives() {
    let h = 1e-6;
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();

    for &z in &[-2.1, -0.5, 0.0, 0.75, 2.3] {
        let d_phi = (normal_cdf(z + h) - normal_cdf(z - h)) / (2.0 * h);
        let pdf = inv_sqrt_2pi * (-0.5 * z * z).exp();
        assert_close(d_phi, pdf, 1e-9, "d/dz normal_cdf == normal pdf");
    }

    for &p in &[0.05, 0.25, 0.5, 0.85, 0.975] {
        let dq = (normal_quantile(p + h).unwrap() - normal_quantile(p - h).unwrap()) / (2.0 * h);
        let z = normal_quantile(p).unwrap();
        let inv_pdf = 1.0 / (inv_sqrt_2pi * (-0.5 * z * z).exp());
        assert_close(dq, inv_pdf, 1e-7, "d/dp normal_quantile == 1/phi(z)");
    }

    // chi2_cdf(x, df=4) PDF = (x / 4) * exp(-x / 2)
    for &x in &[0.5, 2.0, 6.0] {
        let d_chi = (chi2_cdf(x + h, 4).unwrap() - chi2_cdf(x - h, 4).unwrap()) / (2.0 * h);
        let pdf = 0.25 * x * (-0.5 * x).exp();
        assert_close(d_chi, pdf, 1e-8, "d/dx chi2_cdf(df=4)");
    }

    // student_t_cdf(t, df=4) PDF = Gamma(2.5)/(sqrt(4*pi)*Gamma(2)) * (1 + t^2/4)^(-2.5)
    let c4 = ((ln_gamma(2.5).unwrap() - ln_gamma(2.0).unwrap()).exp())
        / (4.0 * std::f64::consts::PI).sqrt();
    for &t in &[-1.5, -0.4, 0.4, 1.8] {
        let dt =
            (student_t_cdf(t + h, 4.0).unwrap() - student_t_cdf(t - h, 4.0).unwrap()) / (2.0 * h);
        let pdf = c4 * (1.0 + 0.25 * t * t).powf(-2.5);
        assert_close(dt, pdf, 1e-8, "d/dt student_t_cdf(df=4)");
    }
}

// ============================================================================
// 3. Monte Carlo Unbiasedness & Confidence Interval Coverage Tests
// ============================================================================

#[test]
fn monte_carlo_coxph_unbiasedness_and_coverage() {
    let mut rng = Rng::from_seed(2026_0001);
    let reps = 220usize;
    let n = 300usize;
    let beta_true = [0.55, -0.45, 0.30];
    let p = beta_true.len();

    let mut sum_est = vec![0.0; p];
    let mut covered = vec![0usize; p];
    let z_crit = normal_quantile(0.975).expect("z");

    let cfg = CoxConfig {
        ties: TieHandling::Efron,
        compute_concordance: false,
        compute_baseline_hazard: false,
        n_threads: 1,
        ..CoxConfig::default()
    };

    for _ in 0..reps {
        let data = simulate_cox_dataset(&mut rng, n, &beta_true, 0.10);
        let fit = fit_coxph(&data, &cfg).expect("mc cox fit");
        for j in 0..p {
            let b = fit.coefficients[j];
            let se = fit.std_errors[j];
            sum_est[j] += b;
            if (b - z_crit * se) <= beta_true[j] && beta_true[j] <= (b + z_crit * se) {
                covered[j] += 1;
            }
        }
    }

    for j in 0..p {
        let mean_est = sum_est[j] / (reps as f64);
        let bias = (mean_est - beta_true[j]).abs();
        let cov = (covered[j] as f64) / (reps as f64);
        assert!(
            bias < 0.04,
            "Cox MC bias for beta[{j}] too large: mean={mean_est:.4}, true={:.4}, bias={bias:.4}",
            beta_true[j]
        );
        assert!(
            (0.90..=0.99).contains(&cov),
            "Cox 95% CI coverage for beta[{j}] out of [0.90, 0.99]: cov={cov:.3}"
        );
    }
}

#[test]
fn monte_carlo_km_and_rmst_unbiasedness_and_coverage() {
    let mut rng = Rng::from_seed(2026_0002);
    let reps = 260usize;
    let n = 250usize;
    let lambda = 0.25_f64;
    let censor_rate = 0.08_f64;
    let tau = 4.0_f64;
    let t0 = 2.0_f64;

    let true_s_t0 = (-lambda * t0).exp();
    let true_rmst = (1.0 - (-lambda * tau).exp()) / lambda;

    let mut sum_s = 0.0;
    let mut cov_s = 0usize;
    let mut sum_rmst = 0.0;
    let mut cov_rmst = 0usize;
    let mut rmst_cfg = RmstConfig::new(tau);
    rmst_cfg.allow_extrapolation = true;

    for _ in 0..reps {
        let mut times = Vec::with_capacity(n);
        let mut events = Vec::with_capacity(n);
        for _ in 0..n {
            let tev = rng.next_exp(lambda);
            let tc = rng.next_exp(censor_rate);
            times.push(tev.min(tc));
            events.push(tev <= tc);
        }
        let data = SurvivalData::new(times, events).expect("data");
        let km = kaplan_meier(&data, &NonparametricConfig::default()).expect("km");
        let idx = km.times.partition_point(|&tm| tm <= t0);
        assert!(idx > 0);
        sum_s += km.survival[idx - 1];
        if km.lower_ci[idx - 1] <= true_s_t0 && true_s_t0 <= km.upper_ci[idx - 1] {
            cov_s += 1;
        }

        let r = rmst_from_km(&km, &rmst_cfg).expect("rmst");
        sum_rmst += r.rmst;
        if r.lower_ci <= true_rmst && true_rmst <= r.upper_ci {
            cov_rmst += 1;
        }
    }

    let mean_s = sum_s / (reps as f64);
    let mean_rmst = sum_rmst / (reps as f64);
    let cov_rate_s = (cov_s as f64) / (reps as f64);
    let cov_rate_rmst = (cov_rmst as f64) / (reps as f64);

    assert!(
        (mean_s - true_s_t0).abs() < 0.02,
        "KM MC bias too large: mean={mean_s:.4}, true={true_s_t0:.4}"
    );
    assert!(
        (mean_rmst - true_rmst).abs() < 0.04,
        "RMST MC bias too large: mean={mean_rmst:.4}, true={true_rmst:.4}"
    );
    assert!(
        (0.90..=0.99).contains(&cov_rate_s),
        "KM 95% CI coverage out of [0.90, 0.99]: {cov_rate_s:.3}"
    );
    assert!(
        (0.90..=0.99).contains(&cov_rate_rmst),
        "RMST 95% CI coverage out of [0.90, 0.99]: {cov_rate_rmst:.3}"
    );
}

#[test]
fn monte_carlo_fine_gray_unbiasedness_and_coverage() {
    // Exact Fine & Gray (1999) Section 5 subdistribution hazards DGP:
    // F_1(t | x) = 1 - [1 - p0 * (1 - exp(-t))]^(exp(x^T beta1))
    let mut rng = Rng::from_seed(2026_0003);
    let reps = 180usize;
    let n = 350usize;
    let p0 = 0.45_f64;
    let beta1_true = [0.50, -0.40];
    let beta2_true = [-0.25, 0.30];
    let p = beta1_true.len();
    let z_crit = normal_quantile(0.975).expect("z");

    let mut sum_est = vec![0.0; p];
    let mut covered = vec![0usize; p];

    for _ in 0..reps {
        let mut times = Vec::with_capacity(n);
        let mut status = Vec::with_capacity(n);
        let mut x_flat = Vec::with_capacity(n * p);
        for _ in 0..n {
            let x1 = rng.next_standard_normal();
            let x2 = rng.next_standard_normal();
            x_flat.push(x1);
            x_flat.push(x2);
            let lp1 = x1 * beta1_true[0] + x2 * beta1_true[1];
            let lp2 = x1 * beta2_true[0] + x2 * beta2_true[1];
            let exp_lp1 = lp1.exp();
            let pi1 = 1.0 - (1.0 - p0).powf(exp_lp1);
            let u1 = rng.next_open01();
            let (t_ev, cause) = if u1 < pi1 {
                let u2 = rng.next_open01();
                let inner = (1.0 - u2 * pi1).powf((-lp1).exp());
                let one_minus_exp_t = (1.0 - inner) / p0;
                let t = -(1.0 - one_minus_exp_t).clamp(1e-12, 1.0).ln();
                (t, 1u8)
            } else {
                (rng.next_exp(lp2.exp()), 2u8)
            };
            let t_c = rng.next_exp(0.22);
            if t_ev <= t_c {
                times.push(t_ev);
                status.push(cause);
            } else {
                times.push(t_c);
                status.push(0);
            }
        }
        let cr = CompetingRisksData::with_covariates(
            times,
            status,
            Matrix::from_row_major(n, p, x_flat).expect("x"),
            None,
        )
        .expect("cr");
        let fit = fit_fine_gray(
            &cr,
            &FineGrayConfig {
                n_threads: 1,
                ..FineGrayConfig::default()
            },
        )
        .expect("fg");
        for j in 0..p {
            let b = fit.coefficients[j];
            let se = fit.std_errors[j];
            sum_est[j] += b;
            if (b - z_crit * se) <= beta1_true[j] && beta1_true[j] <= (b + z_crit * se) {
                covered[j] += 1;
            }
        }
    }

    for j in 0..p {
        let mean_est = sum_est[j] / (reps as f64);
        let bias = (mean_est - beta1_true[j]).abs();
        let cov = (covered[j] as f64) / (reps as f64);
        assert!(
            bias < 0.05,
            "Fine-Gray MC bias for beta[{j}] too large: mean={mean_est:.4}, true={:.4}, bias={bias:.4}",
            beta1_true[j]
        );
        assert!(
            (0.90..=0.99).contains(&cov),
            "Fine-Gray 95% CI coverage for beta[{j}] out of [0.90, 0.99]: cov={cov:.3}"
        );
    }
}

// ============================================================================
// 4. Numerical Invariance & Multi-Thread Determinism Tests
// ============================================================================

#[test]
fn invariance_covariate_affine_scaling_and_shift() {
    let mut rng = Rng::from_seed(505);
    let n = 150;
    let p = 3;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_raw = Vec::with_capacity(n * p);
    for _ in 0..n {
        let x0 = rng.next_standard_normal();
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_raw.extend_from_slice(&[x0, x1, x2]);
        let t1 = rng.next_exp(0.2 * (0.4 * x0 - 0.3 * x1 + 0.2 * x2).exp());
        let t2 = rng.next_exp(0.08 * (-0.2 * x0 + 0.1 * x1).exp());
        let tc = rng.next_exp(0.10);
        let t_obs = (t1.min(t2).min(tc) * 20.0).ceil() / 20.0;
        times.push(t_obs);
        if t1 <= t2 && t1 <= tc {
            events.push(true);
            status.push(1);
        } else if t2 < t1 && t2 <= tc {
            events.push(false);
            status.push(2);
        } else {
            events.push(false);
            status.push(0);
        }
    }

    let scales = [1e4_f64, -1e-3_f64, 25.0_f64];
    let shifts = [1000.0_f64, -500.0_f64, 42.0_f64];
    let mut x_aff = Vec::with_capacity(n * p);
    for i in 0..n {
        for j in 0..p {
            x_aff.push(x_raw[i * p + j] * scales[j] + shifts[j]);
        }
    }

    let m_raw = Matrix::from_row_major(n, p, x_raw).unwrap();
    let m_aff = Matrix::from_row_major(n, p, x_aff).unwrap();

    // Cox PH
    let d_raw =
        SurvivalData::with_covariates(times.clone(), events.clone(), m_raw.clone(), None).unwrap();
    let d_aff = SurvivalData::with_covariates(times.clone(), events, m_aff.clone(), None).unwrap();
    let c_raw = fit_coxph(
        &d_raw,
        &CoxConfig {
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    let c_aff = fit_coxph(
        &d_aff,
        &CoxConfig {
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_close(
        c_raw.log_likelihood,
        c_aff.log_likelihood,
        1e-11,
        "cox affine ll",
    );
    assert_close(
        c_raw.lrt_test.statistic,
        c_aff.lrt_test.statistic,
        1e-11,
        "cox affine lrt",
    );
    assert_close(
        c_raw.wald_test.statistic,
        c_aff.wald_test.statistic,
        1e-11,
        "cox affine wald",
    );
    assert_close(
        c_raw.score_test.statistic,
        c_aff.score_test.statistic,
        1e-11,
        "cox affine score",
    );
    assert_close(
        c_raw.concordance.unwrap(),
        c_aff.concordance.unwrap(),
        1e-12,
        "cox affine C",
    );
    for j in 0..p {
        assert_close(
            c_aff.coefficients[j] * scales[j],
            c_raw.coefficients[j],
            1e-10,
            "cox affine beta",
        );
        assert_close(
            c_aff.std_errors[j] * scales[j].abs(),
            c_raw.std_errors[j],
            1e-10,
            "cox affine se",
        );
    }

    // Fine-Gray
    let fg_raw_d =
        CompetingRisksData::with_covariates(times.clone(), status.clone(), m_raw, None).unwrap();
    let fg_aff_d = CompetingRisksData::with_covariates(times, status, m_aff, None).unwrap();
    let fg_raw = fit_fine_gray(&fg_raw_d, &FineGrayConfig::default()).unwrap();
    let fg_aff = fit_fine_gray(&fg_aff_d, &FineGrayConfig::default()).unwrap();
    assert_close(
        fg_raw.log_likelihood,
        fg_aff.log_likelihood,
        1e-11,
        "fg affine ll",
    );
    assert_close(
        fg_raw.wald_test.statistic,
        fg_aff.wald_test.statistic,
        1e-10,
        "fg affine wald",
    );
    for j in 0..p {
        assert_close(
            fg_aff.coefficients[j] * scales[j],
            fg_raw.coefficients[j],
            1e-10,
            "fg affine beta",
        );
        assert_close(
            fg_aff.std_errors[j] * scales[j].abs(),
            fg_raw.std_errors[j],
            1e-10,
            "fg affine se",
        );
    }
}

#[test]
fn invariance_row_permutation_all_estimators() {
    let mut rng = Rng::from_seed(606);
    let n = 120;
    let p = 3;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for i in 0..n {
        strata.push(i % 3);
        let x0 = rng.next_standard_normal();
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_flat.extend_from_slice(&[x0, x1, x2]);
        let t1 = rng.next_exp(0.2 * (0.4 * x0 - 0.3 * x1 + 0.2 * x2).exp());
        let t2 = rng.next_exp(0.08 * (-0.2 * x0).exp());
        let tc = rng.next_exp(0.10);
        let tobs = (t1.min(t2).min(tc) * 15.0).ceil() / 15.0;
        times.push(tobs);
        if t1 <= t2 && t1 <= tc {
            events.push(true);
            status.push(1);
        } else if t2 < t1 && t2 <= tc {
            events.push(false);
            status.push(2);
        } else {
            events.push(false);
            status.push(0);
        }
    }

    // Fisher-Yates shuffle
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize(i + 1);
        perm.swap(i, j);
    }

    let p_times: Vec<f64> = perm.iter().map(|&idx| times[idx]).collect();
    let p_events: Vec<bool> = perm.iter().map(|&idx| events[idx]).collect();
    let p_status: Vec<u8> = perm.iter().map(|&idx| status[idx]).collect();
    let p_strata: Vec<usize> = perm.iter().map(|&idx| strata[idx]).collect();
    let mut p_x_flat = Vec::with_capacity(n * p);
    for &idx in &perm {
        p_x_flat.extend_from_slice(&x_flat[idx * p..(idx + 1) * p]);
    }

    let d1 = SurvivalData::with_covariates(
        times.clone(),
        events.clone(),
        Matrix::from_row_major(n, p, x_flat).unwrap(),
        None,
    )
    .unwrap()
    .with_strata(strata)
    .unwrap();
    let d2 = SurvivalData::with_covariates(
        p_times.clone(),
        p_events.clone(),
        Matrix::from_row_major(n, p, p_x_flat.clone()).unwrap(),
        None,
    )
    .unwrap()
    .with_strata(p_strata)
    .unwrap();

    let c1 = fit_coxph(
        &d1,
        &CoxConfig {
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    let c2 = fit_coxph(
        &d2,
        &CoxConfig {
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .unwrap();
    assert_close(c1.log_likelihood, c2.log_likelihood, 1e-12, "perm cox ll");
    assert_close(
        c1.concordance.unwrap(),
        c2.concordance.unwrap(),
        1e-12,
        "perm cox C",
    );
    for j in 0..p {
        assert_close(
            c1.coefficients[j],
            c2.coefficients[j],
            1e-12,
            "perm cox beta",
        );
        assert_close(c1.std_errors[j], c2.std_errors[j], 1e-12, "perm cox se");
        assert_close(
            c1.robust_std_errors.as_ref().unwrap()[j],
            c2.robust_std_errors.as_ref().unwrap()[j],
            1e-12,
            "perm cox rse",
        );
    }

    // Schoenfeld PH test permutation invariance
    let z1 = schoenfeld_test(&d1, &c1, SchoenfeldTransform::Km).unwrap();
    let z2 = schoenfeld_test(&d2, &c2, SchoenfeldTransform::Km).unwrap();
    assert_close(
        z1.global_test.statistic,
        z2.global_test.statistic,
        1e-12,
        "perm schoenfeld chi2",
    );

    // KM, RMST, AJ CIF, Fine-Gray
    let km1 = kaplan_meier(&d1, &NonparametricConfig::default()).unwrap();
    let km2 = kaplan_meier(&d2, &NonparametricConfig::default()).unwrap();
    assert_eq!(km1.times, km2.times);
    for m in 0..km1.times.len() {
        assert_close(km1.survival[m], km2.survival[m], 1e-12, "perm km survival");
    }
    let tau = km1.max_time * 0.5;
    let r1 = rmst_from_km(&km1, &RmstConfig::new(tau)).unwrap();
    let r2 = rmst_from_km(&km2, &RmstConfig::new(tau)).unwrap();
    assert_close(r1.rmst, r2.rmst, 1e-12, "perm rmst");
    assert_close(r1.std_err, r2.std_err, 1e-12, "perm rmst se");

    let cr1 = CompetingRisksData::with_covariates(
        times,
        status,
        Matrix::from_row_major(n, p, d1.covariates.as_ref().unwrap().as_slice().to_vec()).unwrap(),
        None,
    )
    .unwrap();
    let cr2 = CompetingRisksData::with_covariates(
        p_times,
        p_status,
        Matrix::from_row_major(n, p, p_x_flat).unwrap(),
        None,
    )
    .unwrap();
    let fg1 = fit_fine_gray(&cr1, &FineGrayConfig::default()).unwrap();
    let fg2 = fit_fine_gray(&cr2, &FineGrayConfig::default()).unwrap();
    assert_close(fg1.log_likelihood, fg2.log_likelihood, 1e-12, "perm fg ll");
    for j in 0..p {
        assert_close(
            fg1.coefficients[j],
            fg2.coefficients[j],
            1e-12,
            "perm fg beta",
        );
        assert_close(fg1.std_errors[j], fg2.std_errors[j], 1e-12, "perm fg se");
    }
    let aj1 = aalen_johansen_cif(&cr1, 1, 0.05).unwrap();
    let aj2 = aalen_johansen_cif(&cr2, 1, 0.05).unwrap();
    for m in 0..aj1.times.len() {
        assert_close(aj1.cif[m], aj2.cif[m], 1e-12, "perm aj cif");
    }
}

#[test]
fn invariance_time_scaling_and_monotone_transform() {
    let mut rng = Rng::from_seed(707);
    let d_base = simulate_cox_dataset(&mut rng, 100, &[0.5, -0.4], 0.15);

    // Linear time unit scaling T -> 365.25 * T
    let scale = 365.25_f64;
    let scaled_times: Vec<f64> = d_base.times.iter().map(|&t| t * scale).collect();
    let d_scaled = SurvivalData::with_covariates(
        scaled_times,
        d_base.events.clone(),
        d_base.covariates.as_ref().unwrap().clone(),
        None,
    )
    .unwrap();

    // Monotone non-linear transform T -> T^2 + 0.1 * T (for T > 0)
    let mono_times: Vec<f64> = d_base.times.iter().map(|&t| t * t + 0.1 * t).collect();
    let d_mono = SurvivalData::with_covariates(
        mono_times,
        d_base.events.clone(),
        d_base.covariates.as_ref().unwrap().clone(),
        None,
    )
    .unwrap();

    let f_base = fit_coxph(&d_base, &CoxConfig::default()).unwrap();
    let f_scaled = fit_coxph(&d_scaled, &CoxConfig::default()).unwrap();
    let f_mono = fit_coxph(&d_mono, &CoxConfig::default()).unwrap();

    assert_close(
        f_base.log_likelihood,
        f_scaled.log_likelihood,
        1e-12,
        "time scale ll",
    );
    assert_close(
        f_base.log_likelihood,
        f_mono.log_likelihood,
        1e-12,
        "monotone T ll",
    );
    assert_close(
        f_base.concordance.unwrap(),
        f_mono.concordance.unwrap(),
        1e-12,
        "mono C",
    );
    for j in 0..2 {
        assert_close(
            f_base.coefficients[j],
            f_scaled.coefficients[j],
            1e-12,
            "scale beta",
        );
        assert_close(
            f_base.coefficients[j],
            f_mono.coefficients[j],
            1e-12,
            "mono beta",
        );
        assert_close(f_base.std_errors[j], f_mono.std_errors[j], 1e-12, "mono se");
    }

    let tau = 2.0;
    let r_base = rmst(&d_base, &RmstConfig::new(tau)).unwrap();
    let r_scaled = rmst(&d_scaled, &RmstConfig::new(tau * scale)).unwrap();
    assert_close(
        r_scaled.rmst,
        r_base.rmst * scale,
        1e-12,
        "RMST scales linearly",
    );
    assert_close(
        r_scaled.std_err,
        r_base.std_err * scale,
        1e-12,
        "RMST SE scales linearly",
    );
}

#[test]
fn determinism_multithread_vs_single_thread() {
    let mut rng = Rng::from_seed(808);
    let n = 10_000;
    let p = 6;
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for j in 0..p {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp += v * [0.3, -0.2, 0.15, -0.1, 0.08, -0.05][j];
        }
        let t1 = rng.next_exp(0.18 * lp.exp());
        let t2 = rng.next_exp(0.06);
        let tc = rng.next_exp(0.10);
        times.push((t1.min(t2).min(tc) * 365.0).ceil() / 365.0);
        if t1 <= t2 && t1 <= tc {
            events.push(true);
            status.push(1);
        } else if t2 < t1 && t2 <= tc {
            events.push(false);
            status.push(2);
        } else {
            events.push(false);
            status.push(0);
        }
    }
    let mat = Matrix::from_row_major(n, p, x_flat).unwrap();
    let surv = SurvivalData::with_covariates(times.clone(), events, mat.clone(), None).unwrap();
    let cr = CompetingRisksData::with_covariates(times, status, mat, None).unwrap();

    for &ties in &[TieHandling::Efron, TieHandling::Breslow] {
        let c1 = fit_coxph(
            &surv,
            &CoxConfig {
                ties,
                n_threads: 1,
                ..CoxConfig::default()
            },
        )
        .unwrap();
        let c4 = fit_coxph(
            &surv,
            &CoxConfig {
                ties,
                n_threads: 4,
                ..CoxConfig::default()
            },
        )
        .unwrap();
        assert_close(
            c1.log_likelihood,
            c4.log_likelihood,
            1e-12,
            "cox 1t vs 4t ll",
        );
        for j in 0..p {
            assert_close(
                c1.coefficients[j],
                c4.coefficients[j],
                1e-12,
                "cox 1t vs 4t beta",
            );
            assert_close(c1.std_errors[j], c4.std_errors[j], 1e-12, "cox 1t vs 4t se");
        }
    }

    let fg1 = fit_fine_gray(
        &cr,
        &FineGrayConfig {
            n_threads: 1,
            ..FineGrayConfig::default()
        },
    )
    .unwrap();
    let fg4 = fit_fine_gray(
        &cr,
        &FineGrayConfig {
            n_threads: 4,
            ..FineGrayConfig::default()
        },
    )
    .unwrap();
    assert_close(
        fg1.log_likelihood,
        fg4.log_likelihood,
        1e-12,
        "fg 1t vs 4t ll",
    );
    for j in 0..p {
        assert_close(
            fg1.coefficients[j],
            fg4.coefficients[j],
            1e-12,
            "fg 1t vs 4t beta",
        );
        assert_close(
            fg1.std_errors[j],
            fg4.std_errors[j],
            1e-12,
            "fg 1t vs 4t se",
        );
    }

    // Bootstrap bit-exact determinism
    let b1 = bootstrap_coxph(
        &surv,
        &CoxConfig::default(),
        &BootstrapConfig {
            n_replicates: 12,
            seed: 99,
            alpha: 0.05,
            n_threads: 1,
        },
    )
    .unwrap();
    let b4 = bootstrap_coxph(
        &surv,
        &CoxConfig::default(),
        &BootstrapConfig {
            n_replicates: 12,
            seed: 99,
            alpha: 0.05,
            n_threads: 4,
        },
    )
    .unwrap();
    for j in 0..p {
        assert_eq!(
            b1.bootstrap_std_errors[j].to_bits(),
            b4.bootstrap_std_errors[j].to_bits()
        );
    }

    let r1 = bootstrap_rmst(
        &surv,
        &RmstConfig::new(2.0),
        &BootstrapConfig {
            n_replicates: 16,
            seed: 99,
            alpha: 0.05,
            n_threads: 1,
        },
    )
    .unwrap();
    let r4 = bootstrap_rmst(
        &surv,
        &RmstConfig::new(2.0),
        &BootstrapConfig {
            n_replicates: 16,
            seed: 99,
            alpha: 0.05,
            n_threads: 4,
        },
    )
    .unwrap();
    assert_eq!(
        r1.bootstrap_std_err.to_bits(),
        r4.bootstrap_std_err.to_bits()
    );
}

// ============================================================================
// 5. Edge-Case, Robustness & Error-Handling Tests (ZERO Panics!)
// ============================================================================

#[test]
fn edge_collinear_and_rank_deficient_rejection() {
    // 1. Constant column
    let d_const = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true, true, false, true],
        Matrix::from_row_major(4, 1, vec![3.0; 4]).unwrap(),
        None,
    )
    .unwrap();
    assert!(matches!(
        fit_coxph(&d_const, &CoxConfig::default()),
        Err(CoxphError::SingularMatrix { .. })
    ));

    // 2. Exact linear combination x3 = 2*x1 - 3*x2 in Cox PH and Fine-Gray
    let mut x_col = Vec::new();
    let x1 = [0.2, -0.5, 1.1, 0.7, -1.2, 0.4, 0.9, -0.3];
    let x2 = [1.0, 0.3, -0.4, 0.8, 0.1, -0.7, 0.5, 1.2];
    for i in 0..8 {
        x_col.extend_from_slice(&[x1[i], x2[i], 2.0 * x1[i] - 3.0 * x2[i]]);
    }
    let mat_col = Matrix::from_row_major(8, 3, x_col).unwrap();
    let d_col = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![true, true, false, true, true, false, true, true],
        mat_col.clone(),
        None,
    )
    .unwrap();
    assert!(matches!(
        fit_coxph(&d_col, &CoxConfig::default()),
        Err(CoxphError::SingularMatrix { .. })
    ));

    let cr_col = CompetingRisksData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![1, 2, 0, 1, 2, 0, 1, 1],
        mat_col,
        None,
    )
    .unwrap();
    assert!(matches!(
        fit_fine_gray(&cr_col, &FineGrayConfig::default()),
        Err(CoxphError::SingularMatrix { .. })
    ));

    // 3. p > N (3 rows, 5 covariates) -> rank-deficient information matrix
    let mat_wide = Matrix::from_row_major(
        3,
        5,
        vec![
            1.0, 0.0, 2.0, -1.0, 0.5, //
            0.0, 1.0, -1.0, 2.0, 0.3, //
            -1.0, 2.0, 0.5, 0.1, -0.8,
        ],
    )
    .unwrap();
    let d_wide =
        SurvivalData::with_covariates(vec![1.0, 2.0, 3.0], vec![true, true, true], mat_wide, None)
            .unwrap();
    assert!(fit_coxph(&d_wide, &CoxConfig::default()).is_err());
}

#[test]
fn edge_nan_and_inf_rejection_everywhere() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            SurvivalData::new(vec![1.0, bad], vec![true, false]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            CompetingRisksData::new(vec![bad, 2.0], vec![1, 0]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            Matrix::from_row_major(2, 1, vec![1.0, bad]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            Matrix::from_symmetric_upper(2, &[1.0, bad, 1.0]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        let ok_surv = SurvivalData::new(vec![1.0, 2.0], vec![true, false]).unwrap();
        assert!(matches!(
            ok_surv.clone().with_weights(vec![1.0, bad]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            ok_surv.clone().with_offsets(vec![bad, 0.0]),
            Err(CoxphError::NonFiniteValue { .. })
        ));
        assert!(rmst(&ok_surv, &RmstConfig::new(bad)).is_err());
        assert!(kaplan_meier(
            &ok_surv,
            &NonparametricConfig {
                alpha: bad,
                ci_transform: ConfidenceTransform::Log
            }
        )
        .is_err());
    }

    let ok_mat = Matrix::from_row_major(4, 1, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let d_ok = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true, true, false, true],
        ok_mat.clone(),
        None,
    )
    .unwrap();
    assert!(matches!(
        fit_coxph(
            &d_ok,
            &CoxConfig {
                init_beta: Some(vec![f64::NAN]),
                ..CoxConfig::default()
            }
        ),
        Err(CoxphError::NonFiniteValue { .. })
    ));

    let cr_ok = CompetingRisksData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1, 2, 0, 1],
        ok_mat,
        None,
    )
    .unwrap();
    let fg = fit_fine_gray(&cr_ok, &FineGrayConfig::default()).unwrap();
    assert!(matches!(
        fg.predict_cif(&[f64::INFINITY]),
        Err(CoxphError::NonFiniteValue { .. })
    ));
}

#[test]
fn edge_tiny_n_all_tied_single_event_and_negative_times() {
    // N = 1 (single event)
    let d1 = SurvivalData::new(vec![3.5], vec![true]).unwrap();
    let km1 = kaplan_meier(&d1, &NonparametricConfig::default()).unwrap();
    assert_eq!(km1.survival, vec![0.0]);
    let na1 = nelson_aalen(&d1).unwrap();
    assert_close(na1.cum_hazard[0], 1.0, 1e-14, "N=1 NA");
    let r1 = rmst(&d1, &RmstConfig::new(3.5)).unwrap();
    assert_close(r1.rmst, 3.5, 1e-14, "N=1 RMST");

    let cr1 = CompetingRisksData::new(vec![3.5], vec![1]).unwrap();
    let aj1 = aalen_johansen_cif(&cr1, 1, 0.05).unwrap();
    assert_close(aj1.cif[0], 1.0, 1e-14, "N=1 AJ CIF");

    // N = 2 (1 event, 1 censored) with 1 covariate: finite score/info check
    let d2 = SurvivalData::with_covariates(
        vec![1.0, 2.0],
        vec![true, false],
        Matrix::from_row_major(2, 1, vec![0.0, 1.0]).unwrap(),
        None,
    )
    .unwrap();
    // Note: with 1 event at t=1 and x=[0,1], score = -u/(1+u) < 0 so monotone likelihood -> Ok or Err, never panic.
    let _ = fit_coxph(&d2, &CoxConfig::default());

    // All 6 observations tied at t = 1.0 (3 events, 3 censored)
    let d_all_tied = SurvivalData::with_covariates(
        vec![1.0; 6],
        vec![true, true, true, false, false, false],
        Matrix::from_row_major(6, 1, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap(),
        None,
    )
    .unwrap();
    for &ties in &[TieHandling::Breslow, TieHandling::Efron] {
        let f = fit_coxph(
            &d_all_tied,
            &CoxConfig {
                ties,
                ..CoxConfig::default()
            },
        )
        .unwrap();
        assert!(f.converged);
        assert!(f.coefficients[0].is_finite());
    }

    // Negative survival times work cleanly in KM & Cox PH, while Log transform rejects <= 0
    let d_neg = SurvivalData::with_covariates(
        vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        vec![true, false, true, true, false, true],
        Matrix::from_row_major(6, 1, vec![1.0, -1.0, 0.5, -0.5, 0.2, 0.8]).unwrap(),
        None,
    )
    .unwrap();
    let f_neg = fit_coxph(&d_neg, &CoxConfig::default()).unwrap();
    assert!(schoenfeld_test(&d_neg, &f_neg, SchoenfeldTransform::Identity).is_ok());
    assert!(matches!(
        schoenfeld_test(&d_neg, &f_neg, SchoenfeldTransform::Log),
        Err(CoxphError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_extreme_covariates_step_halving_and_monotone_likelihood() {
    // Extreme covariate scales (1e5 and 1e-4) converge cleanly;
    // ultra-extreme scales (1e7 and 1e-7) return Ok or clean ConvergenceFailed without panicking.
    let d_ext = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![true, true, false, true, true, false, true, true],
        Matrix::from_row_major(
            8,
            2,
            vec![
                1e5, 1e-4, -1e5, 2e-4, 2e5, -1e-4, -2e5, 3e-4, //
                0.5e5, -2e-4, -0.5e5, 1e-4, 1.5e5, -3e-4, -1.5e5, 2e-4,
            ],
        )
        .unwrap(),
        None,
    )
    .unwrap();
    let fit = fit_coxph(&d_ext, &CoxConfig::default()).unwrap();
    assert!(fit.converged);
    assert!(fit.coefficients.iter().all(|v| v.is_finite()));

    let d_ultra = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![true, true, false, true, true, false, true, true],
        Matrix::from_row_major(
            8,
            2,
            vec![
                1e7, 1e-7, -1e7, 2e-7, 2e7, -1e-7, -2e7, 3e-7, //
                0.5e7, -2e-7, -0.5e7, 1e-7, 1.5e7, -3e-7, -1.5e7, 2e-7,
            ],
        )
        .unwrap(),
        None,
    )
    .unwrap();
    let res_ultra = fit_coxph(&d_ultra, &CoxConfig::default());
    assert!(
        res_ultra.is_ok()
            || matches!(
                res_ultra,
                Err(CoxphError::ConvergenceFailed { .. } | CoxphError::SingularMatrix { .. })
            )
    );

    // Complete separation / monotone likelihood (X strictly increasing with event times):
    // must never panic, either converges or returns clean ConvergenceFailed / SingularMatrix.
    let d_sep = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![true, true, true, true, true],
        Matrix::from_row_major(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
        None,
    )
    .unwrap();
    let res_sep = fit_coxph(
        &d_sep,
        &CoxConfig {
            max_iter: 15,
            ..CoxConfig::default()
        },
    );
    assert!(
        res_sep.is_ok()
            || matches!(
                res_sep,
                Err(CoxphError::ConvergenceFailed { .. } | CoxphError::SingularMatrix { .. })
            )
    );
}

#[test]
fn edge_boundary_parameters_and_invalid_configs() {
    let surv = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![true, true, false, true, true],
        Matrix::from_row_major(5, 1, vec![0.1, -0.2, 0.5, -0.4, 0.3]).unwrap(),
        None,
    )
    .unwrap();
    let cr = CompetingRisksData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1, 2, 0, 1, 2],
        Matrix::from_row_major(5, 1, vec![0.1, -0.2, 0.5, -0.4, 0.3]).unwrap(),
        None,
    )
    .unwrap();

    // Invalid alphas
    for bad_alpha in [0.0, 1.0, -0.1, 1.2] {
        assert!(fit_coxph(
            &surv,
            &CoxConfig {
                alpha: bad_alpha,
                ..CoxConfig::default()
            }
        )
        .is_err());
        assert!(fit_fine_gray(
            &cr,
            &FineGrayConfig {
                alpha: bad_alpha,
                ..FineGrayConfig::default()
            }
        )
        .is_err());
        assert!(aalen_johansen_cif(&cr, 1, bad_alpha).is_err());
        assert!(rmst(
            &surv,
            &RmstConfig {
                tau: 3.0,
                alpha: bad_alpha,
                allow_extrapolation: false
            }
        )
        .is_err());
    }

    // max_iter = 0 -> InvalidParameter; max_iter = 1 on multi-step data -> ConvergenceFailed
    assert!(matches!(
        fit_coxph(
            &surv,
            &CoxConfig {
                max_iter: 0,
                ..CoxConfig::default()
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));
    assert!(matches!(
        fit_fine_gray(
            &cr,
            &FineGrayConfig {
                max_iter: 0,
                ..FineGrayConfig::default()
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));
    assert!(matches!(
        fit_coxph(
            &surv,
            &CoxConfig {
                max_iter: 1,
                rel_tol: 1e-15,
                beta_tol: 1e-15,
                grad_tol: 1e-15,
                ..CoxConfig::default()
            }
        ),
        Err(CoxphError::ConvergenceFailed { .. })
    ));

    // target_cause = 0 or absent cause 9
    assert!(matches!(
        fit_fine_gray(
            &cr,
            &FineGrayConfig {
                target_cause: 0,
                ..FineGrayConfig::default()
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));
    assert!(matches!(
        fit_fine_gray(
            &cr,
            &FineGrayConfig {
                target_cause: 9,
                ..FineGrayConfig::default()
            }
        ),
        Err(CoxphError::NoEvents { .. })
    ));
    assert!(matches!(
        aalen_johansen_cif(&cr, 0, 0.05),
        Err(CoxphError::InvalidParameter { .. })
    ));

    // RMST tau <= 0 and extrapolation disabled
    assert!(rmst(&surv, &RmstConfig::new(0.0)).is_err());
    assert!(rmst(&surv, &RmstConfig::new(-1.0)).is_err());
    assert!(rmst(&surv, &RmstConfig::new(10.0)).is_err());

    // RMST compare with zero-RMST arm (all events at t=0 -> RMST=0)
    let arm_zero = SurvivalData::new(vec![0.0, 0.0], vec![true, true]).unwrap();
    let arm_pos = SurvivalData::new(vec![1.0, 2.0], vec![true, true]).unwrap();
    assert!(matches!(
        rmst_compare(
            &arm_zero,
            &arm_pos,
            &RmstConfig {
                tau: 1.0,
                alpha: 0.05,
                allow_extrapolation: true
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));

    // Bootstrap invalid n_replicates
    assert!(matches!(
        bootstrap_coxph(
            &surv,
            &CoxConfig::default(),
            &BootstrapConfig {
                n_replicates: 1,
                ..BootstrapConfig::default()
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));
    assert!(matches!(
        bootstrap_rmst(
            &surv,
            &RmstConfig::new(3.0),
            &BootstrapConfig {
                n_replicates: 1,
                ..BootstrapConfig::default()
            }
        ),
        Err(CoxphError::InvalidParameter { .. })
    ));

    // Dimension mismatches
    let fit = fit_coxph(&surv, &CoxConfig::default()).unwrap();
    let surv_2col = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0],
        vec![true, true, false],
        Matrix::from_row_major(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        None,
    )
    .unwrap();
    assert!(matches!(
        schoenfeld_test(&surv_2col, &fit, SchoenfeldTransform::Km),
        Err(CoxphError::DimensionMismatch { .. })
    ));
}

#[test]
fn edge_csv_and_json_malformed_inputs() {
    assert!(matches!(
        CsvStreamReader::from_buf_read(Cursor::new(b"")),
        Err(CoxphError::EmptyData)
    ));
    assert!(matches!(
        parse_csv_line("a,\"unclosed"),
        Err(CoxphError::IoParse { .. })
    ));

    let bad_rows = "time,event,x1\n1.0,1,0.5\n2.0,0\n";
    assert!(matches!(
        read_survival_csv(
            Cursor::new(bad_rows.as_bytes()),
            "time",
            "event",
            &["x1"],
            None,
            None,
            None,
        ),
        Err(CoxphError::DimensionMismatch { .. } | CoxphError::IoParse { .. })
    ));

    let bad_event = "time,event,x1\n1.0,maybe,0.5\n";
    assert!(matches!(
        read_survival_csv(
            Cursor::new(bad_event.as_bytes()),
            "time",
            "event",
            &["x1"],
            None,
            None,
            None,
        ),
        Err(CoxphError::IoParse { .. })
    ));

    let bad_status = "time,status,x1\n1.0,-1,0.5\n";
    assert!(matches!(
        read_competing_risks_csv(
            Cursor::new(bad_status.as_bytes()),
            "time",
            "status",
            &["x1"],
            None,
        ),
        Err(CoxphError::IoParse { .. })
    ));

    assert!(CsvTable::from_buf_read(Cursor::new(b"time,x1\n1.0,nan\n")).is_err());
    let jv = JsonValue::Object(vec![("inf".to_string(), JsonValue::Float(f64::INFINITY))]);
    assert_eq!(jv.to_compact_string(), "{\"inf\":null}");
}

#[test]
fn real_data_anchored_parity_csv_end_to_end() {
    let parity_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/parity.csv");
    if !parity_path.exists() {
        return;
    }

    let covs = [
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
    ];
    let file = std::fs::File::open(&parity_path).expect("open parity.csv");
    let surv = read_survival_csv(
        std::io::BufReader::new(file),
        "time",
        "event",
        &covs,
        Some("stratum"),
        None,
        None,
    )
    .expect("read parity survival");
    assert_eq!(surv.n_obs(), 2000);
    assert_eq!(surv.n_covariates(), 12);

    let fit_1t = fit_coxph(
        &surv,
        &CoxConfig {
            ties: TieHandling::Efron,
            compute_robust_se: true,
            n_threads: 1,
            ..CoxConfig::default()
        },
    )
    .expect("cox 1t");
    let fit_4t = fit_coxph(
        &surv,
        &CoxConfig {
            ties: TieHandling::Efron,
            compute_robust_se: true,
            n_threads: 4,
            ..CoxConfig::default()
        },
    )
    .expect("cox 4t");

    assert!(fit_1t.converged);
    assert_eq!(fit_1t.n_strata, 4);
    assert_close(
        fit_1t.log_likelihood,
        fit_4t.log_likelihood,
        1e-12,
        "real-anchored ll",
    );
    for j in 0..12 {
        assert_close(
            fit_1t.coefficients[j],
            fit_4t.coefficients[j],
            1e-12,
            "real-anchored beta",
        );
        assert_close(
            fit_1t.std_errors[j],
            fit_4t.std_errors[j],
            1e-12,
            "real-anchored se",
        );
    }

    let zph = schoenfeld_test(&surv, &fit_1t, SchoenfeldTransform::Km).expect("zph");
    assert_eq!(zph.event_times.len(), fit_1t.n_events);
    assert!(zph.global_test.p_value.is_finite());

    let file2 = std::fs::File::open(&parity_path).expect("open parity.csv");
    let cr = read_competing_risks_csv(
        std::io::BufReader::new(file2),
        "time",
        "status",
        &covs,
        None,
    )
    .expect("read parity cr");
    let fg = fit_fine_gray(&cr, &FineGrayConfig::default()).expect("fg");
    assert!(fg.converged);
    let aj1 = aalen_johansen_cif(&cr, 1, 0.05).expect("aj1");
    let aj2 = aalen_johansen_cif(&cr, 2, 0.05).expect("aj2");
    for m in 0..aj1.times.len() {
        assert_close(
            aj1.cif[m] + aj2.cif[m] + aj1.overall_survival[m],
            1.0,
            1e-12,
            "real-anchored F1+F2+S==1",
        );
    }
}

#[test]
fn invariance_weight_scaling_km_rmst_and_cox() {
    let times = vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
    let events = vec![true, true, false, true, true, false, true, true];
    let x = Matrix::from_row_major(
        8,
        2,
        vec![
            0.5, 1.0, -0.3, 0.0, 1.2, 1.0, -0.8, 0.0, 0.2, 1.0, -0.4, 0.0, 0.9, 1.0, -0.1, 0.0,
        ],
    )
    .unwrap();
    let base_w = vec![1.0, 1.5, 0.8, 2.0, 1.2, 0.9, 1.7, 1.1];
    let scale_w = 3.0_f64;
    let scaled_w: Vec<f64> = base_w.iter().map(|&w| w * scale_w).collect();

    let d1 = SurvivalData::with_covariates(times.clone(), events.clone(), x.clone(), None)
        .unwrap()
        .with_weights(base_w)
        .unwrap();
    let d3 = SurvivalData::with_covariates(times, events, x, None)
        .unwrap()
        .with_weights(scaled_w)
        .unwrap();

    let km1 = kaplan_meier(&d1, &NonparametricConfig::default()).unwrap();
    let km3 = kaplan_meier(&d3, &NonparametricConfig::default()).unwrap();
    for m in 0..km1.times.len() {
        assert_close(km1.survival[m], km3.survival[m], 1e-13, "KM weight scale S");
        assert_close(
            km3.std_err[m],
            km1.std_err[m] / scale_w.sqrt(),
            1e-13,
            "KM weight scale SE / sqrt(c)",
        );
    }

    let r1 = rmst(&d1, &RmstConfig::new(5.0)).unwrap();
    let r3 = rmst(&d3, &RmstConfig::new(5.0)).unwrap();
    assert_close(r1.rmst, r3.rmst, 1e-13, "RMST weight scale");
    assert_close(
        r3.std_err,
        r1.std_err / scale_w.sqrt(),
        1e-13,
        "RMST weight scale SE",
    );

    let c1 = fit_coxph(&d1, &CoxConfig::default()).unwrap();
    let c3 = fit_coxph(&d3, &CoxConfig::default()).unwrap();
    assert_close(
        c3.lrt_test.statistic,
        scale_w * c1.lrt_test.statistic,
        1e-11,
        "Cox 3x weight LRT",
    );
    for j in 0..2 {
        assert_close(
            c1.coefficients[j],
            c3.coefficients[j],
            1e-11,
            "Cox weight scale beta",
        );
        assert_close(
            c3.std_errors[j],
            c1.std_errors[j] / scale_w.sqrt(),
            1e-11,
            "Cox weight scale SE",
        );
    }
}

#[test]
fn analytical_schoenfeld_residuals_zero_sum_and_transforms() {
    let data = SurvivalData::with_covariates(
        vec![1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        vec![true, true, false, true, true, false, true, false],
        Matrix::from_row_major(
            8,
            2,
            vec![
                1.0, 0.2, -0.5, 1.1, 0.3, -0.4, 0.8, 0.6, //
                -1.1, -0.2, 0.4, 0.9, 0.7, -0.8, -0.2, 0.1,
            ],
        )
        .unwrap(),
        Some(vec!["a".to_string(), "b".to_string()]),
    )
    .unwrap();

    for &ties in &[TieHandling::Efron, TieHandling::Breslow] {
        let fit = fit_coxph(
            &data,
            &CoxConfig {
                ties,
                ..CoxConfig::default()
            },
        )
        .unwrap();
        let zph = schoenfeld_test(&data, &fit, SchoenfeldTransform::Rank).unwrap();
        // Verify tied event times [1.0, 1.0, 3.0, 4.0, 6.0] receive mid-ranks [1.5, 1.5, 3.0, 4.0, 5.0]
        assert_eq!(zph.transformed_times, vec![1.5, 1.5, 3.0, 4.0, 5.0]);
        for j in 0..2 {
            let mut sum_r = 0.0;
            for k in 0..zph.event_times.len() {
                sum_r += zph.unscaled_residuals.get(k, j).unwrap();
            }
            assert_abs_close(sum_r, 0.0, 1e-10, "sum unscaled Schoenfeld == 0");
        }
    }
}

#[test]
fn fd_rmst_ratio_delta_method_variance() {
    let a0 = SurvivalData::new(
        vec![1.0, 2.0, 3.0, 5.0, 6.0],
        vec![true, true, false, true, true],
    )
    .unwrap();
    let a1 = SurvivalData::new(
        vec![2.0, 3.5, 4.0, 5.5, 7.0],
        vec![true, false, true, true, true],
    )
    .unwrap();
    let cmp = rmst_compare(&a0, &a1, &RmstConfig::new(5.0)).unwrap();

    // Check log(RMST_1 / RMST_0) CI bounds match delta method exp(ln(R) +/- z * se_log)
    let z = normal_quantile(0.975).unwrap();
    let g_ln_r = (cmp.ratio_upper_ci / cmp.ratio_lower_ci).ln() / (2.0 * z);
    // Finite-difference partial derivatives of f(r0, r1) = ln(r1 / r0)
    let h = 1e-7;
    let d_r0 = ((cmp.arm1.rmst / (cmp.arm0.rmst + h)).ln()
        - (cmp.arm1.rmst / (cmp.arm0.rmst - h)).ln())
        / (2.0 * h);
    let d_r1 = (((cmp.arm1.rmst + h) / cmp.arm0.rmst).ln()
        - ((cmp.arm1.rmst - h) / cmp.arm0.rmst).ln())
        / (2.0 * h);
    let se_fd = (d_r0 * d_r0 * cmp.arm0.variance + d_r1 * d_r1 * cmp.arm1.variance).sqrt();
    assert_close(g_ln_r, se_fd, 1e-8, "FD delta method log RMST ratio SE");
}

#[test]
fn edge_zero_events_and_zero_covariates_across_estimators() {
    // All censored dataset
    let x = Matrix::from_row_major(4, 1, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let surv_0 = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![false, false, false, false],
        x.clone(),
        None,
    )
    .unwrap();
    assert!(matches!(
        fit_coxph(&surv_0, &CoxConfig::default()),
        Err(CoxphError::NoEvents { .. })
    ));

    let cr_0 =
        CompetingRisksData::with_covariates(vec![1.0, 2.0, 3.0, 4.0], vec![0, 0, 0, 0], x, None)
            .unwrap();
    assert!(matches!(
        fit_fine_gray(&cr_0, &FineGrayConfig::default()),
        Err(CoxphError::NoEvents { .. })
    ));
    // Nonparametric KM, AJ CIF, and RMST handle zero events cleanly
    // (S(t) = 1.0, F(t) = 0.0, RMST(tau) = tau, SE = 0)
    let aj_0 = aalen_johansen_cif(&cr_0, 1, 0.05).unwrap();
    assert!(aj_0.times.is_empty());
    assert_abs_close(aj_0.cif_at(3.0), 0.0, 1e-15, "zero-event AJ CIF==0");

    let km_0 = kaplan_meier(&surv_0, &NonparametricConfig::default()).unwrap();
    assert!(km_0.times.is_empty());
    assert_close(km_0.survival_at(3.0), 1.0, 1e-15, "zero-event KM S(t)==1");
    let r_0 = rmst(&surv_0, &RmstConfig::new(3.0)).unwrap();
    assert_close(r_0.rmst, 3.0, 1e-15, "zero-event RMST==tau");
    assert_abs_close(r_0.std_err, 0.0, 1e-15, "zero-event RMST SE==0");

    // Zero-covariate SurvivalData rejected cleanly by Cox PH & Schoenfeld
    let surv_nocov = SurvivalData::new(vec![1.0, 2.0, 3.0], vec![true, true, false]).unwrap();
    assert!(matches!(
        fit_coxph(&surv_nocov, &CoxConfig::default()),
        Err(CoxphError::InvalidParameter { .. })
    ));
}

#[test]
fn fd_fine_gray_influence_function_sign_verification() {
    // Verify the exact Fine & Gray (1999, eq. 9) censoring-martingale sign (+) directly
    // against empirical influence functions d(beta_hat)/d(w_i) via central finite differences
    // on observation weights w_i = 1 +/- eps (which perturb BOTH the partial likelihood AND
    // the IPCW censoring KM estimator G_hat(t)).
    let mut rng = Rng::from_seed(2026_7777);
    let n = 120usize;
    let mut times = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        x_flat.push(x1);
        let t1 = rng.next_exp(0.22 * (0.45 * x1).exp());
        let t2 = rng.next_exp(0.18 * (-0.35 * x1).exp());
        let tc = rng.next_exp(0.20);
        let tm = t1.min(t2).min(tc);
        times.push((tm * 30.0).ceil() / 30.0);
        if t1 <= t2 && t1 <= tc {
            status.push(1);
        } else if t2 < t1 && t2 <= tc {
            status.push(2);
        } else {
            status.push(0);
        }
    }
    let cr = CompetingRisksData::with_covariates(
        times,
        status,
        Matrix::from_row_major(n, 1, x_flat).expect("x"),
        None,
    )
    .expect("cr");

    let cfg = FineGrayConfig {
        n_threads: 1,
        ..FineGrayConfig::default()
    };
    let base_fit = fit_fine_gray(&cr, &cfg).expect("base fg");

    let eps = 1e-5;
    let mut sum_if_sq = 0.0;
    for i in 0..n {
        let mut wp = vec![1.0; n];
        let mut wm = vec![1.0; n];
        wp[i] += eps;
        wm[i] -= eps;
        let mut cr_p = cr.clone();
        cr_p.weights = Some(wp);
        let mut cr_m = cr.clone();
        cr_m.weights = Some(wm);
        let bp = fit_fine_gray(&cr_p, &cfg).expect("fg +eps").coefficients[0];
        let bm = fit_fine_gray(&cr_m, &cfg).expect("fg -eps").coefficients[0];
        let if_i = (bp - bm) / (2.0 * eps);
        sum_if_sq += if_i * if_i;
    }
    let se_if = sum_if_sq.sqrt();
    // Asymptotic Fine-Gray SE drops only the O(1/N) factor 1/(1 - h_r^C), so at N=120
    // it agrees closely with exact weight-perturbation IF SE (within ~1%).
    let rel_diff = (base_fit.std_errors[0] - se_if).abs() / se_if;
    assert!(
        rel_diff < 0.015,
        "FG SE={:.8} vs exact weight-perturbation IF SE={:.8} (rel_diff={:.4e})",
        base_fit.std_errors[0],
        se_if,
        rel_diff
    );
}

#[test]
fn edge_nan_tolerance_and_invalid_config_rejection() {
    let a = Matrix::from_row_major(2, 2, vec![4.0, 1.0, 1.0, 3.0]).expect("spd");
    let b = vec![1.0, 2.0];
    for bad_tol in [f64::NAN, f64::INFINITY, -1e-6] {
        assert!(matches!(
            cholesky_decompose(&a, bad_tol),
            Err(CoxphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            lu_decompose(&a, bad_tol),
            Err(CoxphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            solve_linear_complete_pivoted(&a, &b, bad_tol),
            Err(CoxphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            qr_solve_least_squares(&a, &b, bad_tol),
            Err(CoxphError::InvalidParameter { .. })
        ));
    }

    let surv = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![true, true, false, true, true],
        Matrix::from_row_major(5, 1, vec![0.1, -0.2, 0.5, -0.4, 0.3]).expect("x"),
        None,
    )
    .expect("surv");
    let cr = CompetingRisksData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1, 2, 0, 1, 2],
        Matrix::from_row_major(5, 1, vec![0.1, -0.2, 0.5, -0.4, 0.3]).expect("x"),
        None,
    )
    .expect("cr");

    for bad_tol in [f64::NAN, -1e-8] {
        assert!(matches!(
            fit_coxph(
                &surv,
                &CoxConfig {
                    singular_tol: bad_tol,
                    ..CoxConfig::default()
                }
            ),
            Err(CoxphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            fit_coxph(
                &surv,
                &CoxConfig {
                    rel_tol: bad_tol,
                    ..CoxConfig::default()
                }
            ),
            Err(CoxphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            fit_fine_gray(
                &cr,
                &FineGrayConfig {
                    singular_tol: bad_tol,
                    ..FineGrayConfig::default()
                }
            ),
            Err(CoxphError::InvalidParameter { .. })
        ));
    }
}
