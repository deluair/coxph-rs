//! Comprehensive mathematical verification suite for `coxph-core`.
//!
//! Tests special functions, numerical linear algebra, deterministic RNG,
//! Kaplan-Meier, Nelson-Aalen, Aalen-Johansen CIF, RMST/RMTL, Cox PH
//! (Breslow, Efron, stratified, weighted, offset, Lin-Wei robust SE,
//! Harrell concordance, parallel determinism), Schoenfeld PH tests,
//! Fine & Gray competing risks (IPCW + asymptotic variance), streaming CSV/JSON I/O,
//! edge-case error handling, and large-cohort scaling.

use std::io::Cursor;

use coxph_core::io::{
    parse_csv_line, read_competing_risks_csv, read_survival_csv, CsvStreamReader, CsvTable,
    JsonValue,
};
use coxph_core::linalg::{
    cholesky_decompose, cholesky_solve_with_factor, dot_compensated, invert_symmetric,
    lu_decompose, qr_decompose, qr_solve_least_squares, solve_linear_complete_pivoted,
    solve_linear_pivoted, symmetric_eigen, Matrix,
};
use coxph_core::stats::{
    chi2_cdf, chi2_quantile, chi2_sf, erf, erfc, f_cdf, f_sf, ln_gamma, log_sum_exp, mid_ranks,
    normal_cdf, normal_quantile, normal_two_sided_p, pearson_correlation,
    regularized_incomplete_beta, student_t_cdf, student_t_quantile, student_t_two_sided_p,
    NeumaierSum, Welford,
};
use coxph_core::{
    aalen_johansen_cif, bootstrap_coxph, bootstrap_rmst, fit_coxph, fit_fine_gray, kaplan_meier,
    nelson_aalen, rmst, rmst_compare, schoenfeld_test, BootstrapConfig, CompetingRisksData,
    ConfidenceTransform, CoxConfig, CoxphError, FineGrayConfig, NonparametricConfig, RmstConfig,
    Rng, SchoenfeldTransform, SurvivalData, TieHandling,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={:.3e}",
        tol * scale
    );
}

// ============================================================================
// 1. Special Functions & Numerical Stability
// ============================================================================

#[test]
fn special_functions_ieee754_accuracy() {
    // erf / erfc identities
    assert_close(erf(0.0), 0.0, 1e-15, "erf(0)");
    assert_close(erfc(0.0), 1.0, 1e-15, "erfc(0)");
    assert_close(erf(1.0), 0.842_700_792_949_714_9, 1e-14, "erf(1)");
    assert_close(erfc(1.0), 0.157_299_207_050_285_13, 1e-14, "erfc(1)");
    assert_close(erfc(5.0), 1.537_459_794_428_035e-12, 1e-13, "erfc(5)");
    assert_close(erf(-0.3) + erf(0.3), 0.0, 1e-15, "erf symmetry");

    // Normal CDF and quantile round-trip across body and deep tails
    for &p in &[
        1e-12,
        1e-6,
        0.001,
        0.025,
        0.1,
        0.5,
        0.9,
        0.975,
        0.999,
        1.0 - 1e-6,
    ] {
        let z = normal_quantile(p).expect("valid p");
        let p_back = normal_cdf(z);
        assert_close(p_back, p, 1e-12, "normal_cdf(normal_quantile(p))");
    }
    assert_close(
        normal_quantile(0.975).expect("z0.975"),
        1.959963984540054,
        1e-13,
        "z_0.975",
    );
    assert_close(
        normal_two_sided_p(1.959963984540054),
        0.05,
        1e-12,
        "2-sided p",
    );

    // ln_gamma exact identities: Gamma(0.5)=sqrt(pi), Gamma(n)=(n-1)!
    assert_close(
        ln_gamma(0.5).expect("lg(0.5)"),
        0.5 * std::f64::consts::PI.ln(),
        1e-14,
        "ln Gamma(0.5)",
    );
    assert_close(
        ln_gamma(6.0).expect("lg(6)"),
        120.0_f64.ln(),
        1e-14,
        "ln Gamma(6)",
    );

    // Chi-square exact closed forms: df=1 => erfc(sqrt(x/2)), df=2 => exp(-x/2)
    for &x in &[0.1, 1.0, 3.841458820694124, 10.0, 25.0] {
        let sf1 = chi2_sf(x, 1).expect("chi2 df=1");
        let ref1 = erfc((0.5 * x).sqrt());
        assert_close(sf1, ref1, 1e-13, "chi2_sf(df=1)");

        let sf2 = chi2_sf(x, 2).expect("chi2 df=2");
        let ref2 = (-0.5 * x).exp();
        assert_close(sf2, ref2, 1e-13, "chi2_sf(df=2)");

        let cdf5 = chi2_cdf(x, 5).expect("cdf5");
        let sf5 = chi2_sf(x, 5).expect("sf5");
        assert_close(cdf5 + sf5, 1.0, 1e-14, "chi2 cdf + sf");
    }

    // Chi-square quantile round-trip
    for &df in &[1usize, 2, 3, 12, 40] {
        for &p in &[0.05, 0.5, 0.95, 0.99] {
            let q = chi2_quantile(p, df).expect("chi2_quantile");
            let p_back = chi2_cdf(q, df).expect("chi2_cdf");
            assert_close(p_back, p, 1e-12, "chi2 round-trip");
        }
    }

    // Student-t exact identities (df=1 Cauchy, df=2 closed form) & F(1, d) = T_d^2
    assert_close(
        student_t_cdf(1.0, 1.0).expect("t df=1"),
        0.75,
        1e-13,
        "Cauchy CDF(1)",
    );
    let t_val = 2.2621571627982067; // exact t_{0.975, df=9}
    assert_close(
        student_t_two_sided_p(t_val, 9.0).expect("t_p"),
        0.05,
        1e-12,
        "t two-sided p df=9",
    );
    assert_close(
        f_sf(t_val * t_val, 1.0, 9.0).expect("f_sf"),
        0.05,
        1e-12,
        "F(1,9) == T_9^2",
    );
    assert_close(
        f_cdf(t_val * t_val, 1.0, 9.0).expect("f_cdf"),
        0.95,
        1e-12,
        "F cdf",
    );
    for &df in &[1.0, 2.0, 5.0, 30.0] {
        for &p in &[0.025, 0.25, 0.975] {
            let q = student_t_quantile(p, df).expect("t_quantile");
            let p_back = student_t_cdf(q, df).expect("t_cdf");
            assert_close(p_back, p, 1e-12, "student_t round-trip");
        }
    }

    // Incomplete beta symmetry I_x(a, b) + I_{1-x}(b, a) = 1
    let ib1 = regularized_incomplete_beta(2.5, 4.0, 0.35).expect("ib1");
    let ib2 = regularized_incomplete_beta(4.0, 2.5, 0.65).expect("ib2");
    assert_close(ib1 + ib2, 1.0, 1e-14, "ibeta symmetry");

    // Neumaier, Welford, log_sum_exp, mid_ranks, Pearson correlation
    let mut ns = NeumaierSum::new();
    ns.add(1.0);
    ns.add(1e100);
    ns.add(1.0);
    ns.add(-1e100);
    assert_close(ns.total(), 2.0, 1e-14, "Neumaier cancellation");

    let mut wf = Welford::new();
    for &v in &[10.0, 12.0, 14.0, 16.0] {
        wf.push(v);
    }
    assert_close(wf.mean(), 13.0, 1e-15, "Welford mean");
    assert_close(wf.population_variance(), 5.0, 1e-15, "Welford pop var");

    let lse = log_sum_exp(&[1000.0, 1000.0]).expect("lse");
    assert_close(lse, 1000.0 + 2.0_f64.ln(), 1e-14, "log_sum_exp");

    let ranks = mid_ranks(&[3.0, 1.0, 2.0, 2.0, 5.0]);
    assert_eq!(ranks, vec![4.0, 1.0, 2.5, 2.5, 5.0]);

    let r = pearson_correlation(&[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0, 6.0, 8.0]).expect("corr");
    assert_close(r, 1.0, 1e-15, "perfect positive corr");
}

// ============================================================================
// 2. Pure-Rust Numerical Linear Algebra
// ============================================================================

#[test]
fn linalg_factorizations_and_solvers() {
    // 4x4 SPD matrix
    let a = Matrix::from_row_major(
        4,
        4,
        vec![
            10.0, 2.0, 1.0, 0.5, //
            2.0, 8.0, 1.5, 1.0, //
            1.0, 1.5, 6.0, 0.8, //
            0.5, 1.0, 0.8, 5.0,
        ],
    )
    .expect("spd");
    let b = vec![1.0, -2.0, 3.0, 0.5];

    let l = cholesky_decompose(&a, 1e-12).expect("chol");
    let x_chol = cholesky_solve_with_factor(&l, &b).expect("chol solve");
    let x_lu = solve_linear_pivoted(&a, &b, 1e-12).expect("lu solve");
    let x_cp = solve_linear_complete_pivoted(&a, &b, 1e-12).expect("cp solve");

    let ax = a.matvec(&x_chol).expect("matvec");
    for i in 0..4 {
        assert_close(ax[i], b[i], 1e-13, "A x_chol == b");
        assert_close(x_chol[i], x_lu[i], 1e-13, "chol vs lu");
        assert_close(x_chol[i], x_cp[i], 1e-13, "chol vs complete pivot");
    }

    // Symmetric inverse check: A * A^{-1} == I
    let a_inv = invert_symmetric(&a, 1e-12).expect("inv");
    let prod = a.matmul(&a_inv).expect("A * A^-1");
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).unwrap_or(0.0), expected, 1e-13, "A * A^-1");
        }
    }

    // LU determinant vs product of eigenvalues from Jacobi eigensolver
    let lu = lu_decompose(&a, 1e-12).expect("lu");
    let eig = symmetric_eigen(&a, 100, 1e-14).expect("eigen");
    let det_eig: f64 = eig.eigenvalues.iter().product();
    assert_close(lu.determinant(), det_eig, 1e-12, "det(LU) == prod(eig)");

    // Verify V^T V == I and A V == V diag(lambda)
    let vt = eig.eigenvectors.transpose();
    let vtv = vt.matmul(&eig.eigenvectors).expect("V^T V");
    let av = a.matmul(&eig.eigenvectors).expect("A V");
    for i in 0..4 {
        for j in 0..4 {
            let id = if i == j { 1.0 } else { 0.0 };
            assert_close(vtv.get(i, j).unwrap_or(0.0), id, 1e-12, "V^T V == I");
            let rhs = eig.eigenvectors.get(i, j).unwrap_or(0.0) * eig.eigenvalues[j];
            assert_close(av.get(i, j).unwrap_or(0.0), rhs, 1e-12, "A V == V Lambda");
        }
    }

    // Householder QR overdetermined least squares
    let x_ls = Matrix::from_row_major(5, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0])
        .expect("design");
    let y_ls = vec![2.0, 4.1, 5.9, 8.2, 9.8];
    let qr = qr_decompose(&x_ls).expect("qr");
    let recon = qr.q.matmul(&qr.r).expect("Q R");
    for i in 0..5 {
        for j in 0..2 {
            assert_close(
                recon.get(i, j).unwrap_or(0.0),
                x_ls.get(i, j).unwrap_or(0.0),
                1e-13,
                "Q R == X",
            );
        }
    }
    let beta_ls = qr_solve_least_squares(&x_ls, &y_ls, 1e-12).expect("qr ls");
    // Normal equations check: X^T (y - X beta) == 0
    let pred = x_ls.matvec(&beta_ls).expect("pred");
    let resid: Vec<f64> = y_ls.iter().zip(pred.iter()).map(|(y, p)| y - p).collect();
    let grad = x_ls.transpose().matvec(&resid).expect("X^T r");
    assert_close(grad[0], 0.0, 1e-12, "LS normal eq 0");
    assert_close(grad[1], 0.0, 1e-12, "LS normal eq 1");
    assert_close(
        dot_compensated(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).expect("dot"),
        32.0,
        1e-15,
        "dot",
    );
}

// ============================================================================
// 3. Deterministic RNG Samplers
// ============================================================================

#[test]
fn rng_determinism_and_moments() {
    let mut r1 = Rng::from_seed(42);
    let mut r2 = Rng::from_seed(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    let n = 40_000;
    let mut w_gamma = Welford::new();
    let mut w_gamma_small = Welford::new();
    let mut w_beta = Welford::new();
    for _ in 0..n {
        w_gamma.push(r1.next_gamma(3.5, 2.0).expect("gamma")); // mean = 7.0, var = 14.0
        w_gamma_small.push(r1.next_gamma(0.4, 1.5).expect("gamma<1")); // mean = 0.6, var = 0.9
        w_beta.push(r1.next_beta(2.0, 5.0).expect("beta")); // mean = 2/7
    }
    assert!((w_gamma.mean() - 7.0).abs() < 0.15, "gamma mean");
    assert!((w_gamma_small.mean() - 0.6).abs() < 0.05, "gamma<1 mean");
    assert!((w_beta.mean() - 2.0 / 7.0).abs() < 0.01, "beta mean");

    let dir = r1.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert_close(dir.iter().sum::<f64>(), 1.0, 1e-14, "dirichlet sum");
    assert!(r1.next_student_t(5.0).expect("t").is_finite());
    assert!(r1.next_weibull(1.5, 2.0).expect("weibull") > 0.0);
}

// ============================================================================
// 4. Nonparametric Estimators: Kaplan-Meier, Nelson-Aalen, Aalen-Johansen CIF
// ============================================================================

#[test]
fn kaplan_meier_and_nelson_aalen_exact_hand_calculation() {
    // 6 observations: times [1, 2, 2, 3, 4, 5], events [1, 1, 0, 1, 0, 1]
    // t=1: Y=6, d=1 => S(1)=5/6, H(1)=1/6, gw=1/(6*5)=1/30
    // t=2: Y=5, d=1, c=1 => S(2)=5/6 * 4/5 = 2/3, H(2)=1/6+1/5=11/30, gw=1/30 + 1/(5*4)=1/12
    // t=3: Y=3, d=1 => S(3)=2/3 * 2/3 = 4/9, H(3)=11/30+1/3=7/10, gw=1/12 + 1/(3*2)=1/4
    // t=4: censored (c=1 added to interval [3, 5))
    // t=5: Y=1, d=1 => S(5)=0, H(5)=7/10+1=1.7, se(5)=0
    let data = SurvivalData::new(
        vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0],
        vec![true, true, false, true, false, true],
    )
    .expect("valid data");

    let km = kaplan_meier(&data, &NonparametricConfig::default()).expect("km");
    assert_eq!(km.times, vec![1.0, 2.0, 3.0, 5.0]);
    assert_eq!(km.n_risk, vec![6.0, 5.0, 3.0, 1.0]);
    assert_eq!(km.n_event, vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(km.n_censor, vec![0.0, 1.0, 1.0, 0.0]);

    assert_close(km.survival[0], 5.0 / 6.0, 1e-14, "S(1)");
    assert_close(km.survival[1], 2.0 / 3.0, 1e-14, "S(2)");
    assert_close(km.survival[2], 4.0 / 9.0, 1e-14, "S(3)");
    assert_close(km.survival[3], 0.0, 1e-14, "S(5)");

    assert_close(
        km.std_err[0],
        (5.0 / 6.0) * (1.0_f64 / 30.0).sqrt(),
        1e-14,
        "SE(1)",
    );
    assert_close(
        km.std_err[1],
        (2.0 / 3.0) * (1.0_f64 / 12.0).sqrt(),
        1e-14,
        "SE(2)",
    );
    assert_close(
        km.std_err[2],
        (4.0 / 9.0) * (0.25_f64).sqrt(),
        1e-14,
        "SE(3)",
    );
    assert_close(km.std_err[3], 0.0, 1e-14, "SE(5)");

    // Step function & left-limit queries
    assert_close(km.survival_at(0.5), 1.0, 1e-15, "S(0.5)");
    assert_close(km.survival_at(2.0), 2.0 / 3.0, 1e-14, "S(2.0)");
    assert_close(km.survival_left(2.0), 5.0 / 6.0, 1e-14, "S(2.0-)");
    assert_close(km.survival_at(4.5), 4.0 / 9.0, 1e-14, "S(4.5)");

    // Check LogLog and Plain CI bounds lie cleanly in [0, 1] and bracket survival
    for &tr in &[
        ConfidenceTransform::Log,
        ConfidenceTransform::LogLog,
        ConfidenceTransform::Plain,
    ] {
        let cfg = NonparametricConfig {
            alpha: 0.05,
            ci_transform: tr,
        };
        let c = kaplan_meier(&data, &cfg).expect("km ci");
        for m in 0..c.times.len() {
            assert!(c.lower_ci[m] >= 0.0 && c.lower_ci[m] <= c.survival[m] + 1e-14);
            assert!(c.upper_ci[m] >= c.survival[m] - 1e-14 && c.upper_ci[m] <= 1.0);
        }
    }

    // Nelson-Aalen check
    let na = nelson_aalen(&data).expect("na");
    assert_close(na.cum_hazard[0], 1.0 / 6.0, 1e-14, "H(1)");
    assert_close(na.cum_hazard[1], 11.0 / 30.0, 1e-14, "H(2)");
    assert_close(na.cum_hazard[2], 0.7, 1e-14, "H(3)");
    assert_close(na.cum_hazard[3], 1.7, 1e-14, "H(5)");
    assert_close(
        na.variance[2],
        1.0 / 36.0 + 1.0 / 25.0 + 1.0 / 9.0,
        1e-14,
        "Var H(3)",
    );
}

#[test]
fn aalen_johansen_cif_identities_and_bruteforce_variance() {
    // 1. Single-cause identity: K=1 AJ CIF == 1 - KM, and AJ variance == Greenwood variance!
    let times = vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let events = vec![true, true, false, true, false, true, false, true];
    let status: Vec<u8> = events.iter().map(|&e| if e { 1 } else { 0 }).collect();

    let surv = SurvivalData::new(times.clone(), events).expect("surv");
    let cr1 = CompetingRisksData::new(times, status).expect("cr1");
    let km = kaplan_meier(&surv, &NonparametricConfig::default()).expect("km");
    let cif1 = aalen_johansen_cif(&cr1, 1, 0.05).expect("cif1");

    assert_eq!(km.times, cif1.times);
    for m in 0..km.times.len() {
        assert_close(cif1.cif[m], 1.0 - km.survival[m], 1e-14, "K=1 CIF == 1-S");
        assert_close(
            cif1.std_err[m],
            km.std_err[m],
            1e-13,
            "K=1 AJ SE == Greenwood SE",
        );
    }

    // 2. Multi-cause competing risks: F_1(t) + F_2(t) + S_all(t) == 1 identically,
    //    and O(M) prefix-sum variance matches direct O(M^2) textbook formula to 1e-14!
    let cr = CompetingRisksData::new(
        vec![1.0, 1.5, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        vec![1, 2, 1, 0, 2, 1, 0, 2, 1, 0],
    )
    .expect("cr");

    let f1 = aalen_johansen_cif(&cr, 1, 0.05).expect("f1");
    let f2 = aalen_johansen_cif(&cr, 2, 0.05).expect("f2");

    for m in 0..f1.times.len() {
        assert_close(
            f1.cif[m] + f2.cif[m] + f1.overall_survival[m],
            1.0,
            1e-14,
            "F1 + F2 + S_all == 1",
        );

        // Direct O(M^2) Aalen (1978) variance at time index m
        let mut var_direct = 0.0;
        let f_t = f1.cif[m];
        for k in 0..=m {
            let y_k = f1.n_risk[k];
            let d_all = f1.n_event_all[k];
            let d_c = f1.n_event_cause[k];
            let s_prev = if k == 0 {
                1.0
            } else {
                f1.overall_survival[k - 1]
            };
            let diff = f_t - f1.cif[k];
            let term1 = if y_k > d_all {
                diff * diff * d_all / (y_k * (y_k - d_all))
            } else {
                0.0
            };
            let term2 = s_prev * s_prev * d_c * (y_k - d_c) / (y_k * y_k * y_k);
            let term3 = -2.0 * diff * s_prev * d_c / (y_k * y_k);
            var_direct += term1 + term2 + term3;
        }
        assert_close(
            f1.variance[m],
            var_direct,
            1e-14,
            "O(M) vs O(M^2) AJ variance",
        );
    }
}

// ============================================================================
// 5. RMST & Two-Sample Comparison
// ============================================================================

#[test]
fn rmst_exact_and_uncensored_identities() {
    // 1. Uncensored identity: RMST(tau >= max T) == sample mean(T),
    //    Greenwood variance == population variance(T) / N.
    let times = vec![2.0, 5.0, 7.0, 10.0, 16.0];
    let events = vec![true; 5];
    let data = SurvivalData::new(times.clone(), events).expect("uncensored");
    let res = rmst(&data, &RmstConfig::new(16.0)).expect("rmst");

    let mean: f64 = times.iter().sum::<f64>() / 5.0; // 8.0
    let pop_var: f64 = times.iter().map(|&t| (t - mean).powi(2)).sum::<f64>() / 5.0;
    assert_close(res.rmst, mean, 1e-14, "uncensored RMST == mean");
    assert_close(
        res.variance,
        pop_var / 5.0,
        1e-14,
        "uncensored RMST var == pop_var/N",
    );
    assert_close(res.rmst + res.rmtl, 16.0, 1e-14, "RMST + RMTL == tau");

    // 2. Censored RMST at tau=4.0 on hand-checked KM curve from test above
    // S(t)=1 on [0,1), 5/6 on [1,2), 2/3 on [2,3), 4/9 on [3,4)
    // RMST(4) = 1*1 + 5/6*1 + 2/3*1 + 4/9*1 = (18+15+12+8)/18 = 53/18
    // Tail areas: A_1 = 5/6 + 2/3 + 4/9 = 35/18; A_2 = 2/3 + 4/9 = 10/9; A_3 = 4/9
    // Greenwood jumps: g_1 = 1/30, g_2 = 1/20, g_3 = 1/6
    // Var = (1/30)*(35/18)^2 + (1/20)*(10/9)^2 + (1/6)*(4/9)^2
    let data_c = SurvivalData::new(
        vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0],
        vec![true, true, false, true, false, true],
    )
    .expect("censored");
    let res_c = rmst(&data_c, &RmstConfig::new(4.0)).expect("rmst censored");
    let expected_rmst = 53.0 / 18.0;
    let expected_var = (1.0 / 30.0) * (35.0_f64 / 18.0).powi(2)
        + (1.0 / 20.0) * (10.0_f64 / 9.0).powi(2)
        + (1.0 / 6.0) * (4.0_f64 / 9.0).powi(2);
    assert_close(res_c.rmst, expected_rmst, 1e-14, "censored RMST(4)");
    assert_close(res_c.variance, expected_var, 1e-14, "censored RMST var(4)");

    // 3. Two-sample comparison
    let arm1 = SurvivalData::new(
        vec![2.0, 3.0, 3.5, 4.0, 5.0, 6.0],
        vec![true, false, true, true, false, true],
    )
    .expect("arm1");
    let cmp = rmst_compare(&data_c, &arm1, &RmstConfig::new(4.0)).expect("rmst_compare");
    assert_close(cmp.diff, cmp.arm1.rmst - cmp.arm0.rmst, 1e-14, "diff");
    assert_close(
        cmp.diff_se,
        (cmp.arm0.variance + cmp.arm1.variance).sqrt(),
        1e-14,
        "diff_se",
    );
    assert_close(cmp.ratio, cmp.arm1.rmst / cmp.arm0.rmst, 1e-14, "ratio");
    assert!(cmp.ratio_lower_ci < cmp.ratio && cmp.ratio < cmp.ratio_upper_ci);
}

// ============================================================================
// 6. Cox PH: Classic test1 Parity, Brute-Force O(N^2), Robust SE, Strata, C-index
// ============================================================================

#[test]
fn coxph_classic_test1_exact_parity() {
    // Therneau & Grambsch / R survival::coxph `test1` dataset
    let times = vec![4.0, 3.0, 1.0, 1.0, 2.0, 2.0, 3.0];
    let events = vec![true, true, true, false, true, true, false];
    let x = Matrix::from_row_major(7, 1, vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0]).expect("x");
    let data = SurvivalData::with_covariates(times, events, x, Some(vec!["x".to_string()]))
        .expect("test1");

    // Efron ties (default)
    let fit_efron = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Efron,
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .expect("efron fit");
    assert!(fit_efron.converged);
    assert_close(
        fit_efron.coefficients[0],
        0.460777654358129,
        1e-11,
        "efron beta",
    );
    assert_close(
        fit_efron.std_errors[0],
        0.562799593101398,
        1e-11,
        "efron se",
    );
    assert_close(
        fit_efron.log_likelihood_null,
        -6.040254711277414,
        1e-11,
        "efron ll0",
    );
    assert_close(
        fit_efron.log_likelihood,
        -5.711785578305997,
        1e-11,
        "efron ll",
    );
    assert_close(
        fit_efron.score_test.statistic,
        0.705894132430469,
        1e-11,
        "efron score",
    );
    assert_close(
        fit_efron.lrt_test.statistic,
        2.0 * (fit_efron.log_likelihood - fit_efron.log_likelihood_null),
        1e-12,
        "efron lrt",
    );

    // Breslow ties
    let fit_breslow = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Breslow,
            compute_robust_se: true,
            ..CoxConfig::default()
        },
    )
    .expect("breslow fit");
    assert!(fit_breslow.converged);
    assert_close(
        fit_breslow.coefficients[0],
        0.483893272136668,
        1e-11,
        "breslow beta",
    );
    assert_close(
        fit_breslow.std_errors[0],
        0.571273660988629,
        1e-11,
        "breslow se",
    );
    assert_close(
        fit_breslow.log_likelihood_null,
        -6.263398262591624,
        1e-11,
        "breslow ll0",
    );
    assert_close(
        fit_breslow.log_likelihood,
        -5.911984689383804,
        1e-11,
        "breslow ll",
    );
    assert_close(
        fit_breslow.score_test.statistic,
        0.757403111353712,
        1e-11,
        "breslow score",
    );

    // Verify Harrell's C-index against O(N^2) direct pair count
    let c_idx = fit_efron.concordance.expect("concordance");
    let lp = &fit_efron.linear_predictors;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..data.n_obs() {
        if !data.events[i] {
            continue;
        }
        for j in 0..data.n_obs() {
            if i == j {
                continue;
            }
            let comparable = data.times[i] < data.times[j]
                || (data.times[i] == data.times[j] && !data.events[j]);
            if comparable {
                den += 1.0;
                if lp[i] > lp[j] {
                    num += 1.0;
                } else if (lp[i] - lp[j]).abs() <= 1e-15 {
                    num += 0.5;
                }
            }
        }
    }
    assert_close(c_idx, num / den, 1e-14, "Fenwick vs O(N^2) concordance");
}

#[test]
fn coxph_stratified_parallel_determinism_and_parameter_recovery() {
    // Simulate N=4,000 across 4 strata with p=4 covariates and ties; verify recovery + thread determinism
    let mut rng = Rng::from_seed(20261229);
    let n = 4000;
    let p = 4;
    let true_beta = [0.6, -0.45, 0.35, -0.25];
    let stratum_rates = [0.08, 0.14, 0.22, 0.35];

    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);

    for i in 0..n {
        let s = i % 4;
        strata.push(s);
        let mut lp = 0.0;
        for &tb in &true_beta {
            let xij = rng.next_standard_normal();
            x_flat.push(xij);
            lp += xij * tb;
        }
        let rate = stratum_rates[s] * lp.exp();
        let t_ev = rng.next_exp(rate);
        let t_cens = rng.next_exp(0.12);
        // Round to 0.05 to create realistic ties
        let t_obs = (t_ev.min(t_cens) * 20.0).ceil() / 20.0;
        times.push(t_obs);
        events.push(t_ev <= t_cens);
    }

    let x = Matrix::from_row_major(n, p, x_flat).expect("x");
    let data = SurvivalData::with_covariates(times, events, x, None)
        .expect("data")
        .with_strata(strata)
        .expect("strata");

    let fit_1t = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Efron,
            compute_robust_se: true,
            n_threads: 1,
            ..CoxConfig::default()
        },
    )
    .expect("1-thread fit");

    let fit_4t = fit_coxph(
        &data,
        &CoxConfig {
            ties: TieHandling::Efron,
            compute_robust_se: true,
            n_threads: 4,
            ..CoxConfig::default()
        },
    )
    .expect("4-thread fit");

    assert_eq!(fit_1t.n_strata, 4);
    assert_eq!(fit_1t.baseline_hazards.len(), 4);
    assert_close(
        fit_1t.log_likelihood,
        fit_4t.log_likelihood,
        1e-14,
        "1t vs 4t ll",
    );

    for j in 0..p {
        // Bitwise/exact determinism across threads
        assert_close(
            fit_1t.coefficients[j],
            fit_4t.coefficients[j],
            1e-14,
            "1t vs 4t beta",
        );
        assert_close(
            fit_1t.std_errors[j],
            fit_4t.std_errors[j],
            1e-14,
            "1t vs 4t se",
        );
        // True parameter lies within 3.5 SE of estimate
        assert!(
            (fit_1t.coefficients[j] - true_beta[j]).abs() < 3.5 * fit_1t.std_errors[j],
            "beta[{j}] recovery: est={}, true={}, se={}",
            fit_1t.coefficients[j],
            true_beta[j],
            fit_1t.std_errors[j]
        );
        // Under well-specified model, robust SE closely matches model SE
        let rse = fit_1t.robust_std_errors.as_ref().expect("rse")[j];
        assert!(
            (rse / fit_1t.std_errors[j] - 1.0).abs() < 0.15,
            "robust SE vs model SE ratio out of range"
        );
    }

    // Concordance should be substantially above 0.5
    let c = fit_1t.concordance.expect("c-index");
    assert!(c > 0.65 && c < 0.85, "unexpected concordance {c}");
}

// ============================================================================
// 7. Schoenfeld Residuals & Grambsch-Therneau PH Tests
// ============================================================================

#[test]
fn schoenfeld_zero_sum_and_ph_violation_detection() {
    let mut rng = Rng::from_seed(99911);
    let n = 1500;

    // 1. Proportional hazards hold: expect non-significant global test
    let mut t_ph = Vec::with_capacity(n);
    let mut e_ph = Vec::with_capacity(n);
    let mut x_ph = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        x_ph.push(x1);
        x_ph.push(x2);
        let rate = 0.2 * (0.5 * x1 - 0.4 * x2).exp();
        let tev = rng.next_exp(rate);
        let tc = rng.next_exp(0.1);
        t_ph.push(tev.min(tc));
        e_ph.push(tev <= tc);
    }
    let data_ph = SurvivalData::with_covariates(
        t_ph,
        e_ph,
        Matrix::from_row_major(n, 2, x_ph).expect("x_ph"),
        Some(vec!["x1".to_string(), "x2".to_string()]),
    )
    .expect("data_ph");
    let fit_ph = fit_coxph(&data_ph, &CoxConfig::default()).expect("fit_ph");

    for &tr in &[
        SchoenfeldTransform::Km,
        SchoenfeldTransform::Identity,
        SchoenfeldTransform::Log,
        SchoenfeldTransform::Rank,
    ] {
        let zph = schoenfeld_test(&data_ph, &fit_ph, tr).expect("zph");
        assert_eq!(zph.event_times.len(), fit_ph.n_events);
        assert_eq!(zph.unscaled_residuals.nrows(), fit_ph.n_events);
        assert_eq!(zph.scaled_residuals.nrows(), fit_ph.n_events);

        // Fundamental identity: sum of unscaled Schoenfeld residuals == U(beta_hat) == 0!
        for j in 0..2 {
            let mut s = 0.0;
            for k in 0..zph.event_times.len() {
                s += zph.unscaled_residuals.get(k, j).unwrap_or(0.0);
            }
            assert_close(s, 0.0, 1e-8, "sum unscaled Schoenfeld == 0");
        }
        assert!(
            zph.global_test.p_value > 0.01,
            "PH true model unexpectedly rejected (transform={tr:?}, p={})",
            zph.global_test.p_value
        );
    }

    // 2. Strong non-proportional hazards: hazard flips sign at t = 2.0
    let mut t_nph = Vec::with_capacity(n);
    let mut e_nph = Vec::with_capacity(n);
    let mut x_nph = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        x_nph.push(x1);
        // Piecewise exponential: early high hazard for x1=1, late low hazard for x1=1
        let h_early = if x1 > 0.5 { 0.6 } else { 0.15 };
        let h_late = if x1 > 0.5 { 0.1 } else { 0.6 };
        let u = rng.next_open01();
        let neg_ln_u = -u.ln();
        let tev = if neg_ln_u <= h_early * 2.0 {
            neg_ln_u / h_early
        } else {
            2.0 + (neg_ln_u - h_early * 2.0) / h_late
        };
        let tc = rng.next_exp(0.08);
        t_nph.push(tev.min(tc));
        e_nph.push(tev <= tc);
    }
    let data_nph = SurvivalData::with_covariates(
        t_nph,
        e_nph,
        Matrix::from_row_major(n, 1, x_nph).expect("x_nph"),
        Some(vec!["trt".to_string()]),
    )
    .expect("data_nph");
    let fit_nph = fit_coxph(&data_nph, &CoxConfig::default()).expect("fit_nph");
    let zph_nph = schoenfeld_test(&data_nph, &fit_nph, SchoenfeldTransform::Km).expect("zph_nph");
    assert!(
        zph_nph.global_test.p_value < 1e-6,
        "PH violation must be strongly detected (got p={})",
        zph_nph.global_test.p_value
    );
    assert!(
        zph_nph.covariate_tests[0].rho < -0.1,
        "Decreasing log-HR over time must produce negative rho (got {})",
        zph_nph.covariate_tests[0].rho
    );
}

// ============================================================================
// 8. Fine & Gray (1999) Competing Risks Regression
// ============================================================================

#[test]
fn fine_gray_exact_reference_and_cox_reduction_identity() {
    // 1. Exact O(N^2) textbook reference parity (with censoring, competing events, and ties)
    let times = vec![
        1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0,
    ];
    let status = vec![1, 2, 0, 1, 2, 1, 0, 2, 1, 0, 1, 2, 0, 1, 0, 1];
    let x_vals = vec![
        1.2, -0.5, 0.3, 0.8, -1.1, 0.4, 0.1, -0.7, 0.9, -0.2, 0.6, -0.9, 0.2, 1.0, -0.4, 0.5,
    ];
    let x = Matrix::from_row_major(16, 1, x_vals).expect("fg x");
    let cr = CompetingRisksData::with_covariates(times, status, x, Some(vec!["x".to_string()]))
        .expect("cr");

    let fg = fit_fine_gray(&cr, &FineGrayConfig::default()).expect("fg fit");
    assert!(fg.converged);
    assert_eq!(fg.n_events_primary, 7);
    assert_eq!(fg.n_events_competing, 4);
    assert_eq!(fg.n_censored, 5);

    assert_close(fg.coefficients[0], 3.071876208873348, 1e-11, "FG beta");
    assert_close(
        fg.naive_std_errors[0],
        1.320_942_898_966_37,
        1e-11,
        "FG naive SE",
    );
    assert_close(
        fg.std_errors[0],
        0.994070902836331,
        1e-11,
        "FG asymptotic SE",
    );
    assert_close(fg.log_likelihood_null, -15.062456184113708, 1e-11, "FG ll0");
    assert_close(fg.log_likelihood, -8.750660211104998, 1e-11, "FG ll");

    // Predicted CIF is monotone in [0, 1]
    let cif_pred = fg.predict_cif(&[0.0]).expect("predict_cif");
    assert_eq!(cif_pred.len(), fg.baseline_times.len());
    for w in cif_pred.windows(2) {
        assert!(w[0] >= 0.0 && w[0] <= w[1] && w[1] <= 1.0);
    }

    // 2. Zero-competing-events identity: Fine-Gray == Cox PH (coefficients, ll, naive SE == model SE,
    //    FG sandwich SE == Cox Lin-Wei robust SE) for BOTH Breslow and Efron!
    let mut rng = Rng::from_seed(777);
    let n = 120;
    let p = 3;
    let mut t2 = Vec::with_capacity(n);
    let mut e2 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for j in 0..p {
            let v = rng.next_standard_normal();
            x2.push(v);
            lp += v * [0.4, -0.3, 0.25][j];
        }
        let tev = rng.next_exp(0.2 * lp.exp());
        let tc = rng.next_exp(0.12);
        let t_obs = (tev.min(tc) * 5.0).ceil() / 5.0; // create ties
        let ev = tev <= tc;
        t2.push(t_obs);
        e2.push(ev);
        s2.push(if ev { 1 } else { 0 });
    }
    let mat2 = Matrix::from_row_major(n, p, x2).expect("mat2");
    let surv2 = SurvivalData::with_covariates(t2.clone(), e2, mat2.clone(), None).expect("surv2");
    let cr2 = CompetingRisksData::with_covariates(t2, s2, mat2, None).expect("cr2");

    for &ties in &[TieHandling::Breslow, TieHandling::Efron] {
        let cox_fit = fit_coxph(
            &surv2,
            &CoxConfig {
                ties,
                compute_robust_se: true,
                ..CoxConfig::default()
            },
        )
        .expect("cox");
        let fg_fit = fit_fine_gray(
            &cr2,
            &FineGrayConfig {
                ties,
                ..FineGrayConfig::default()
            },
        )
        .expect("fg");

        assert_close(
            fg_fit.log_likelihood,
            cox_fit.log_likelihood,
            1e-11,
            "FG == Cox ll",
        );
        let cox_rse = cox_fit.robust_std_errors.as_ref().expect("cox rse");
        for j in 0..p {
            assert_close(
                fg_fit.coefficients[j],
                cox_fit.coefficients[j],
                1e-10,
                "FG == Cox beta",
            );
            assert_close(
                fg_fit.naive_std_errors[j],
                cox_fit.std_errors[j],
                1e-10,
                "FG naive SE == Cox model SE",
            );
            assert_close(
                fg_fit.std_errors[j],
                cox_rse[j],
                1e-10,
                "FG sandwich SE == Cox Lin-Wei robust SE",
            );
        }
    }
}

// ============================================================================
// 9. Streaming CSV & JSON I/O
// ============================================================================

#[test]
fn streaming_csv_and_json_io() {
    // Quoted commas, escaped quotes, UTF-8 BOM, mixed string/i64/f64
    let raw = "\u{feff}id,label,time,event,x1,stratum\n\
               1,\"patient, \"\"A\"\"\",2.5,1,0.75,ward_a\n\
               2,\"patient, B\",4.0,0,-1.25,ward_b\n\
               3,patient_c,1.5,1,0.50,ward_a\n";

    let fields = parse_csv_line("1,\"patient, \"\"A\"\"\",2.5,1,0.75,ward_a").expect("parse");
    assert_eq!(fields[1], "patient, \"A\"");

    let mut reader = CsvStreamReader::from_buf_read(Cursor::new(raw.as_bytes())).expect("reader");
    assert_eq!(
        reader.headers(),
        &["id", "label", "time", "event", "x1", "stratum"]
    );
    let row1 = reader.next_row().expect("r1").expect("some r1");
    assert_eq!(row1.get_i64(0).expect("id"), 1);
    assert_eq!(row1.get_str(1).expect("label"), "patient, \"A\"");
    assert_close(row1.get_f64(2).expect("time"), 2.5, 1e-15, "csv time");
    assert!(row1.get_event_bool(3).expect("event"));

    // Direct survival CSV loader with string strata
    let surv = read_survival_csv(
        Cursor::new(raw.as_bytes()),
        "time",
        "event",
        &["x1"],
        Some("stratum"),
        None,
        None,
    )
    .expect("read_survival_csv");
    assert_eq!(surv.n_obs(), 3);
    assert_eq!(surv.n_events(), 2);
    assert_eq!(surv.strata.as_ref().expect("strata").len(), 3);

    // Competing risks CSV loader + numeric CsvTable compatibility
    let cr_csv = "time,status,x1\n1.0,1,0.5\n2.0,2,-0.5\n3.0,0,0.2\n";
    let cr = read_competing_risks_csv(
        Cursor::new(cr_csv.as_bytes()),
        "time",
        "status",
        &["x1"],
        None,
    )
    .expect("read_cr");
    assert_eq!(cr.count_cause(1), 1);
    assert_eq!(cr.count_cause(2), 1);
    assert_eq!(cr.count_cause(0), 1);

    let tbl = CsvTable::from_buf_read(Cursor::new(cr_csv.as_bytes())).expect("CsvTable");
    assert_eq!(tbl.rows.len(), 3);
    assert_eq!(tbl.column_index("status"), Some(1));

    // JsonValue serialization
    let jv = JsonValue::Object(vec![
        ("name".to_string(), JsonValue::Str("cox\"test".to_string())),
        ("ok".to_string(), JsonValue::Bool(true)),
        ("n".to_string(), JsonValue::UInt(3)),
        ("vals".to_string(), JsonValue::float_array(&[1.0, f64::NAN])),
    ]);
    let compact = jv.to_compact_string();
    assert!(compact.contains("\"cox\\\"test\""));
    assert!(compact.contains("null"));
    assert!(jv.to_pretty_string().contains('\n'));
}

// ============================================================================
// 10. Error Handling & Edge Cases
// ============================================================================

#[test]
fn error_paths_return_typed_errors_without_panicking() {
    assert!(matches!(
        SurvivalData::new(vec![], vec![]),
        Err(CoxphError::EmptyData)
    ));
    assert!(matches!(
        SurvivalData::new(vec![1.0, f64::NAN], vec![true, false]),
        Err(CoxphError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        SurvivalData::new(vec![1.0, 2.0], vec![true, false])
            .expect("ok")
            .with_weights(vec![1.0, 0.0]),
        Err(CoxphError::InvalidParameter { .. })
    ));

    // Constant covariate rejected as SingularMatrix
    let const_x = Matrix::from_row_major(4, 1, vec![1.0, 1.0, 1.0, 1.0]).expect("const");
    let d_const = SurvivalData::with_covariates(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true, true, true, false],
        const_x,
        Some(vec!["const_col".to_string()]),
    )
    .expect("d_const");
    assert!(matches!(
        fit_coxph(&d_const, &CoxConfig::default()),
        Err(CoxphError::SingularMatrix { .. })
    ));

    // Zero events rejected
    let x_ok = Matrix::from_row_major(3, 1, vec![0.0, 1.0, 2.0]).expect("x_ok");
    let d_noev =
        SurvivalData::with_covariates(vec![1.0, 2.0, 3.0], vec![false, false, false], x_ok, None)
            .expect("d_noev");
    assert!(matches!(
        fit_coxph(&d_noev, &CoxConfig::default()),
        Err(CoxphError::NoEvents { .. })
    ));

    // RMST tau beyond max_time rejected when allow_extrapolation=false
    let d_small = SurvivalData::new(vec![1.0, 2.0, 3.0], vec![true, true, false]).expect("small");
    assert!(matches!(
        rmst(&d_small, &RmstConfig::new(5.0)),
        Err(CoxphError::InvalidHorizon { .. })
    ));
    let mut cfg_extrap = RmstConfig::new(5.0);
    cfg_extrap.allow_extrapolation = true;
    assert!(rmst(&d_small, &cfg_extrap).is_ok());
}

// ============================================================================
// 11. Clinical Cohort Scale Test (N=10,000, p=12, ties, censoring, competing death)
// ============================================================================

#[test]
fn clinical_cohort_scale_cox_and_fine_gray() {
    let mut rng = Rng::from_seed(123456789);
    let n = 10_000;
    let p = 12;
    let beta_true = [
        0.35, -0.25, 0.20, -0.15, 0.18, -0.12, 0.10, -0.08, 0.05, -0.05, 0.15, -0.20,
    ];

    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);

    for _ in 0..n {
        let mut lp1 = 0.0;
        let mut lp2 = 0.0;
        for &bt in &beta_true {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp1 += v * bt;
            lp2 += v * (-0.1 * bt);
        }
        let t1 = rng.next_exp(0.15 * lp1.exp());
        let t2 = rng.next_exp(0.06 * lp2.exp());
        let tc = rng.next_exp(0.11);
        let t_min = t1.min(t2).min(tc);
        // Quantize to daily clinical follow-up (ties)
        let t_obs = (t_min * 365.0).ceil() / 365.0;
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

    let x = Matrix::from_row_major(n, p, x_flat).expect("x");
    let surv = SurvivalData::with_covariates(times.clone(), events, x.clone(), None).expect("surv");
    let cr = CompetingRisksData::with_covariates(times, status, x, None).expect("cr");

    let cox = fit_coxph(&surv, &CoxConfig::default()).expect("cox 10k");
    assert!(cox.converged);
    assert!(cox.iterations <= 15);
    assert!(cox.concordance.expect("c") > 0.60);

    let fg = fit_fine_gray(&cr, &FineGrayConfig::default()).expect("fg 10k");
    assert!(fg.converged);
    assert!(fg.iterations <= 15);
    assert!(fg.std_errors.iter().all(|&se| se.is_finite() && se > 0.0));
}

#[test]
fn weight_scaling_and_offset_shift_invariance() {
    let times = vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let events = vec![true, true, false, true, true, false, true, true];
    let x = Matrix::from_row_major(
        8,
        2,
        vec![
            0.5, 1.0, -0.3, 0.0, 1.2, 1.0, -0.8, 0.0, 0.2, 1.0, -0.4, 0.0, 0.9, 1.0, -0.1, 0.0,
        ],
    )
    .expect("x");
    let offsets = vec![0.1, -0.2, 0.3, 0.0, 0.15, -0.1, 0.25, -0.05];
    let shifted_offsets: Vec<f64> = offsets.iter().map(|&o| o + 7.5).collect();

    let d_base = SurvivalData::with_covariates(times.clone(), events.clone(), x.clone(), None)
        .expect("base")
        .with_offsets(offsets)
        .expect("off");
    let d_shifted = SurvivalData::with_covariates(times.clone(), events.clone(), x.clone(), None)
        .expect("shifted")
        .with_offsets(shifted_offsets)
        .expect("off2");
    let d_weighted = SurvivalData::with_covariates(times, events, x, None)
        .expect("weighted")
        .with_offsets(d_base.offsets.clone().expect("off"))
        .expect("off3")
        .with_weights(vec![2.0; 8])
        .expect("w2");

    let f_base = fit_coxph(&d_base, &CoxConfig::default()).expect("f_base");
    let f_shifted = fit_coxph(&d_shifted, &CoxConfig::default()).expect("f_shifted");
    let f_weighted = fit_coxph(&d_weighted, &CoxConfig::default()).expect("f_weighted");

    assert_close(
        f_base.log_likelihood,
        f_shifted.log_likelihood,
        1e-12,
        "offset shift ll",
    );
    assert_close(
        f_weighted.log_likelihood,
        2.0 * f_base.log_likelihood - 2.0 * (f_base.n_events as f64) * std::f64::consts::LN_2,
        1e-12,
        "2x weight => exact weighted partial ll",
    );
    assert_close(
        f_weighted.lrt_test.statistic,
        2.0 * f_base.lrt_test.statistic,
        1e-12,
        "2x weight => 2x LRT",
    );
    for j in 0..2 {
        assert_close(
            f_base.coefficients[j],
            f_shifted.coefficients[j],
            1e-12,
            "offset shift beta",
        );
        assert_close(
            f_base.coefficients[j],
            f_weighted.coefficients[j],
            1e-12,
            "2x weight beta",
        );
        assert_close(
            f_weighted.std_errors[j],
            f_base.std_errors[j] / 2.0_f64.sqrt(),
            1e-12,
            "2x weight => SE / sqrt(2)",
        );
    }
}

#[test]
fn single_stratum_parallel_prefix_determinism_cox_and_fine_gray() {
    let mut rng = Rng::from_seed(314159265);
    let n = 18_000;
    let p = 12;
    let beta_true = [
        0.30, -0.25, 0.20, -0.15, 0.12, -0.10, 0.08, -0.06, 0.05, -0.04, 0.14, -0.18,
    ];
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp1 = 0.0;
        let mut lp2 = 0.0;
        for &bt in &beta_true {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp1 += v * bt;
            lp2 += v * (-0.15 * bt);
        }
        let t1 = rng.next_exp(0.14 * lp1.exp());
        let t2 = rng.next_exp(0.06 * lp2.exp());
        let tc = rng.next_exp(0.10);
        let t_obs = (t1.min(t2).min(tc) * 365.0).ceil() / 365.0;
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

    let x = Matrix::from_row_major(n, p, x_flat).expect("x");
    let surv = SurvivalData::with_covariates(times.clone(), events, x.clone(), None).expect("surv");
    let cr = CompetingRisksData::with_covariates(times, status, x, None).expect("cr");

    for &ties in &[TieHandling::Efron, TieHandling::Breslow] {
        let f1 = fit_coxph(
            &surv,
            &CoxConfig {
                ties,
                n_threads: 1,
                ..CoxConfig::default()
            },
        )
        .expect("cox 1t");
        let f4 = fit_coxph(
            &surv,
            &CoxConfig {
                ties,
                n_threads: 4,
                ..CoxConfig::default()
            },
        )
        .expect("cox 4t");
        assert_close(
            f1.log_likelihood,
            f4.log_likelihood,
            1e-12,
            "cox 1t vs 4t ll",
        );
        for j in 0..p {
            assert_close(
                f1.coefficients[j],
                f4.coefficients[j],
                1e-12,
                "cox 1t vs 4t beta",
            );
            assert_close(f1.std_errors[j], f4.std_errors[j], 1e-12, "cox 1t vs 4t se");
        }
    }

    let fg1 = fit_fine_gray(
        &cr,
        &FineGrayConfig {
            ties: TieHandling::Breslow,
            n_threads: 1,
            ..FineGrayConfig::default()
        },
    )
    .expect("fg 1t");
    let fg4 = fit_fine_gray(
        &cr,
        &FineGrayConfig {
            ties: TieHandling::Breslow,
            n_threads: 4,
            ..FineGrayConfig::default()
        },
    )
    .expect("fg 4t");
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
        assert_close(
            fg1.naive_std_errors[j],
            fg4.naive_std_errors[j],
            1e-12,
            "fg 1t vs 4t naive se",
        );
    }
}

#[test]
fn parallel_bootstrap_thread_invariant_determinism() {
    let mut rng = Rng::from_seed(555_123);
    let n = 400;
    let p = 3;
    let beta_true = [0.5, -0.35, 0.25];
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    for _ in 0..n {
        let mut lp = 0.0;
        for &b in &beta_true {
            let v = rng.next_standard_normal();
            x_flat.push(v);
            lp += v * b;
        }
        let tev = rng.next_exp(0.2 * lp.exp());
        let tc = rng.next_exp(0.1);
        times.push(tev.min(tc));
        events.push(tev <= tc);
    }
    let x = Matrix::from_row_major(n, p, x_flat).expect("x");
    let surv = SurvivalData::with_covariates(times, events, x, None).expect("surv");

    let b1 = bootstrap_coxph(
        &surv,
        &CoxConfig::default(),
        &BootstrapConfig {
            n_replicates: 24,
            seed: 42,
            alpha: 0.05,
            n_threads: 1,
        },
    )
    .expect("boot 1t");
    let b4 = bootstrap_coxph(
        &surv,
        &CoxConfig::default(),
        &BootstrapConfig {
            n_replicates: 24,
            seed: 42,
            alpha: 0.05,
            n_threads: 4,
        },
    )
    .expect("boot 4t");

    assert_eq!(b1.n_converged, b4.n_converged);
    for j in 0..p {
        assert_eq!(
            b1.bootstrap_std_errors[j].to_bits(),
            b4.bootstrap_std_errors[j].to_bits()
        );
        assert_eq!(b1.ci_lower[j].to_bits(), b4.ci_lower[j].to_bits());
        assert_eq!(b1.ci_upper[j].to_bits(), b4.ci_upper[j].to_bits());
    }

    let r1 = bootstrap_rmst(
        &surv,
        &RmstConfig::new(2.0),
        &BootstrapConfig {
            n_replicates: 32,
            seed: 42,
            alpha: 0.05,
            n_threads: 1,
        },
    )
    .expect("rmst boot 1t");
    let r4 = bootstrap_rmst(
        &surv,
        &RmstConfig::new(2.0),
        &BootstrapConfig {
            n_replicates: 32,
            seed: 42,
            alpha: 0.05,
            n_threads: 4,
        },
    )
    .expect("rmst boot 4t");
    assert_eq!(
        r1.bootstrap_std_err.to_bits(),
        r4.bootstrap_std_err.to_bits()
    );
    assert_eq!(r1.ci_lower.to_bits(), r4.ci_lower.to_bits());
    assert_eq!(r1.ci_upper.to_bits(), r4.ci_upper.to_bits());
}
