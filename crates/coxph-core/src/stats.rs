//! Numerical stability primitives and IEEE-754 special statistical functions.
//!
//! Provides compensated summation (Neumaier), online mean/variance (Welford),
//! log-sum-exp, error functions, standard normal CDF/PDF/quantile, incomplete
//! gamma & beta functions, chi-square, Student-t, and F distributions, plus
//! correlation and mid-rank utilities using pure Rust `std` with zero external crates.

use crate::error::{CoxphError, Result};

const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Neumaier (1974) compensated summation accumulator for reduced floating-point drift.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    /// Creates a new zero-initialized accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Adds `value` to the running compensated sum.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total.
    #[must_use]
    #[inline]
    pub fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Welford (1962) one-pass online mean and variance accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub struct Welford {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Welford {
    /// Creates an empty Welford accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates a new observation `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Number of observations accumulated.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Running arithmetic mean (0.0 if empty).
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Population variance $\frac{1}{N} \sum (x_i - \bar{x})^2$ (0.0 if empty).
    #[must_use]
    pub fn population_variance(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.m2 / (self.count as f64)
        }
    }

    /// Sample variance $\frac{1}{N - 1} \sum (x_i - \bar{x})^2$ (0.0 if fewer than 2 observations).
    #[must_use]
    pub fn sample_variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.m2 / ((self.count - 1) as f64)
        }
    }
}

/// Computes $\ln \sum_i \exp(x_i)$ stably by shifting by $\max_i x_i$.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(CoxphError::EmptyData);
    }
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoxphError::NonFiniteValue {
                field: "log_sum_exp".to_string(),
                index: idx,
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut acc = NeumaierSum::new();
    for &v in values {
        acc.add((v - max_val).exp());
    }
    Ok(max_val + acc.total().ln())
}

/// Error function $\operatorname{erf}(x)$ to full IEEE-754 `f64` precision (Cody, 1969).
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= 0.46875 {
        const A: [f64; 5] = [
            3.1611237438705655,
            113.86415415105016,
            377.485237685302,
            3209.3775891384694,
            0.18577770618460315,
        ];
        const B: [f64; 4] = [
            23.601290952344122,
            244.02463793444417,
            1282.6165260773723,
            2844.236833439171,
        ];
        let ysq = ax * ax;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        x * (xnum + A[3]) / (xden + B[3])
    } else {
        let res = 1.0 - erfc(ax);
        if x < 0.0 {
            -res
        } else {
            res
        }
    }
}

/// Complementary error function $\operatorname{erfc}(x)$ to IEEE-754 `f64` precision (Cody, 1969).
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x > 27.3 {
        return 0.0;
    }

    // Rational minimax coefficients from Cody (1969), Math. Comp. 23, 631-637.
    if x <= 0.46875 {
        1.0 - erf(x)
    } else if x <= 4.0 {
        const C: [f64; 9] = [
            0.5641884969886701,
            8.883149794388377,
            66.11919063714163,
            298.6351381974001,
            881.952221241769,
            1712.0476126340707,
            2051.0783778260716,
            1230.3393547979972,
            2.1531153547440383e-08,
        ];
        const D: [f64; 8] = [
            15.744926110709835,
            117.6939508913125,
            537.1811018620099,
            1621.3895745666903,
            3290.7992357334597,
            4362.619090143247,
            3439.3676741437216,
            1230.3393548037495,
        ];
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let result = (xnum + C[7]) / (xden + D[7]);
        let ysq = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq) * (x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * result
    } else {
        const P: [f64; 6] = [
            0.30532663496123236,
            0.36034489994980445,
            0.12578172611122926,
            0.016083785148742275,
            0.0006587491615298378,
            0.016315387137302097,
        ];
        const Q: [f64; 5] = [
            2.568520192289822,
            1.8729528499234604,
            0.5279051029514285,
            0.06051834131244132,
            0.0023352049762686918,
        ];
        const INV_SQRT_PI: f64 = 0.5641895835477563;
        let ysq = 1.0 / (x * x);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let result = ysq * (xnum + P[4]) / (xden + Q[4]);
        let result = (INV_SQRT_PI - result) / x;
        let ysq_t = (x * 16.0).trunc() / 16.0;
        let del = (x - ysq_t) * (x + ysq_t);
        (-ysq_t * ysq_t).exp() * (-del).exp() * result
    }
}

/// Standard normal probability density function $\phi(z)$.
#[must_use]
pub fn normal_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function $\Phi(z)$.
#[must_use]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// Two-sided standard normal p-value $2(1 - \Phi(|z|))$.
#[must_use]
pub fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    erfc(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal quantile $\Phi^{-1}(p)$ via Acklam's approximation + Halley refinement.
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "p".to_string(),
            reason: "probability must lie strictly in (0, 1)".to_string(),
        });
    }

    const A: [f64; 6] = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383_577_518_672_69e2,
        -3.066479806614716e01,
        2.506628277459239e00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full IEEE-754 double precision across tails.
    for _ in 0..2 {
        let e = normal_cdf(x) - p;
        let pdf = normal_pdf(x);
        if pdf > 0.0 {
            let u = e / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Natural logarithm of the Gamma function $\ln \Gamma(z)$ via Lanczos approximation ($g=7, n=9$).
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "z".to_string(),
            reason: "ln_gamma requires finite z > 0".to_string(),
        });
    }
    const COEFFS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-06,
        1.5056327351493116e-07,
    ];
    let z_minus = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_minus + i as f64);
    }
    let t = z_minus + 7.5;
    let half_ln_2pi = 0.9189385332046728;
    Ok(half_ln_2pi + (z_minus + 0.5) * t.ln() - t + x.ln())
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t} dt$.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "a".to_string(),
            reason: "gamma shape parameter must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "incomplete gamma argument must be finite and >= 0".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lg = ln_gamma(a)?;
    if x < a + 1.0 {
        Ok(gamma_series_p(a, x, lg).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - gamma_cf_q(a, x, lg)).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "a".to_string(),
            reason: "gamma shape parameter must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "incomplete gamma argument must be finite and >= 0".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let lg = ln_gamma(a)?;
    if x < a + 1.0 {
        Ok((1.0 - gamma_series_p(a, x, lg)).clamp(0.0, 1.0))
    } else {
        Ok(gamma_cf_q(a, x, lg).clamp(0.0, 1.0))
    }
}

fn gamma_series_p(a: f64, x: f64, lg: f64) -> f64 {
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..1000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            break;
        }
    }
    sum * (-x + a * x.ln() - lg).exp()
}

fn gamma_cf_q(a: f64, x: f64, lg: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=1000 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    (-x + a * x.ln() - lg).exp() * h
}

/// Chi-square upper-tail survival function $P(\chi^2_{\text{df}} \ge x) = Q(\text{df}/2, x/2)$.
pub fn chi2_sf(x: f64, df: usize) -> Result<f64> {
    if !x.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "chi-square statistic must be finite".to_string(),
        });
    }
    if df == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be >= 1".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_gamma_q(0.5 * (df as f64), 0.5 * x)
}

/// Chi-square cumulative distribution function $P(\chi^2_{\text{df}} \le x) = P(\text{df}/2, x/2)$.
pub fn chi2_cdf(x: f64, df: usize) -> Result<f64> {
    if !x.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "chi-square statistic must be finite".to_string(),
        });
    }
    if df == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be >= 1".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * (df as f64), 0.5 * x)
}

/// Chi-square quantile $F^{-1}_{\chi^2_{\text{df}}}(p)$ to $\le 10^{-12}$ accuracy.
pub fn chi2_quantile(p: f64, df: usize) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "p".to_string(),
            reason: "probability must lie strictly in (0, 1)".to_string(),
        });
    }
    if df == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be >= 1".to_string(),
        });
    }
    if df == 1 {
        let z = normal_quantile(0.5 * (1.0 + p))?;
        return Ok(z * z);
    }
    if df == 2 {
        return Ok(-2.0 * (1.0 - p).ln());
    }

    let k = df as f64;
    let a = 0.5 * k;
    let lg = ln_gamma(a)?;
    let z = normal_quantile(p)?;
    let wh = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
    let mut x = if wh > 0.0 {
        k * wh * wh * wh
    } else {
        (0.5 * k).max(1e-6)
    };
    if !x.is_finite() || x <= 0.0 {
        x = k;
    }

    // Establish tight bracket and run safeguarded Newton-Raphson on P(a, x/2) = p.
    let mut lo = 0.0_f64;
    let mut hi = x * 2.0 + 10.0;
    while regularized_gamma_p(a, 0.5 * hi)? < p {
        lo = hi;
        hi *= 2.0;
    }

    for _ in 0..100 {
        let cdf = regularized_gamma_p(a, 0.5 * x)?;
        let err = cdf - p;
        if err.abs() <= 1e-14 {
            break;
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - lg - std::f64::consts::LN_2;
        let pdf = log_pdf.exp();
        let next = if pdf > 1e-300 {
            let cand = x - err / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-13 * x.max(1.0) {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Regularized incomplete beta function $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1-t)^{b-1} dt$.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "a,b".to_string(),
            reason: "incomplete beta parameters must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "incomplete beta argument must lie in [0, 1]".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let lb = ln_beta(a, b)?;
    let bt = (a * x.ln() + b * (-x).ln_1p() - lb).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(a, b, x) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Student's $t$ cumulative distribution function $P(T_{\text{df}} \le t)$.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "t".to_string(),
            reason: "t statistic must be finite".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let x = df / (df + t * t);
    let ib = regularized_incomplete_beta(0.5 * df, 0.5, x)?;
    if t > 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Two-sided Student's $t$ p-value $P(|T_{\text{df}}| \ge |t|)$.
pub fn student_t_two_sided_p(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "t".to_string(),
            reason: "t statistic must be finite".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be finite and > 0".to_string(),
        });
    }
    let x = df / (df + t * t);
    regularized_incomplete_beta(0.5 * df, 0.5, x)
}

/// Student's $t$ quantile $F^{-1}_{T_{\text{df}}}(p)$ to $\le 10^{-12}$ accuracy.
pub fn student_t_quantile(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "p".to_string(),
            reason: "probability must lie strictly in (0, 1)".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "df".to_string(),
            reason: "degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    if (df - 1.0).abs() <= 1e-15 {
        return Ok((std::f64::consts::PI * (p - 0.5)).tan());
    }
    if (df - 2.0).abs() <= 1e-15 {
        let a = 2.0 * p - 1.0;
        return Ok(a * (2.0 / (1.0 - a * a)).sqrt());
    }

    let sign = if p < 0.5 { -1.0 } else { 1.0 };
    let p_upper = if p < 0.5 { 1.0 - p } else { p };
    let z = normal_quantile(p_upper)?;
    // Cornish-Fisher initial guess for t > 0
    let z2 = z * z;
    let mut x = z
        + (z2 * z + z) / (4.0 * df)
        + (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / (96.0 * df * df);
    if !x.is_finite() || x <= 0.0 {
        x = z.max(0.5);
    }

    let mut lo = 0.0_f64;
    let mut hi = x * 2.0 + 4.0;
    while student_t_cdf(hi, df)? < p_upper {
        lo = hi;
        hi *= 2.0;
    }

    let log_norm =
        ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * std::f64::consts::PI).ln();
    for _ in 0..100 {
        let cdf = student_t_cdf(x, df)?;
        let err = cdf - p_upper;
        if err.abs() <= 1e-14 {
            break;
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = (log_norm - 0.5 * (df + 1.0) * (x * x / df).ln_1p()).exp();
        let next = if pdf > 1e-300 {
            let cand = x - err / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-13 * x.max(1.0) {
            x = next;
            break;
        }
        x = next;
    }
    Ok(sign * x)
}

/// Snedecor's $F$ upper-tail survival function $P(F_{\text{df1}, \text{df2}} \ge x)$.
pub fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "F statistic must be finite".to_string(),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "df1,df2".to_string(),
            reason: "F degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let z = df2 / (df2 + df1 * x);
    regularized_incomplete_beta(0.5 * df2, 0.5 * df1, z)
}

/// Snedecor's $F$ cumulative distribution function $P(F_{\text{df1}, \text{df2}} \le x)$.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(CoxphError::InvalidParameter {
            name: "x".to_string(),
            reason: "F statistic must be finite".to_string(),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "df1,df2".to_string(),
            reason: "F degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let z = (df1 * x) / (df1 * x + df2);
    regularized_incomplete_beta(0.5 * df1, 0.5 * df2, z)
}

/// Pearson sample correlation coefficient between two equal-length slices.
///
/// Returns `0.0` if either slice has zero variance or fewer than 2 observations.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(CoxphError::DimensionMismatch {
            context: "pearson_correlation".to_string(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() < 2 {
        return Ok(0.0);
    }
    let mut mx = NeumaierSum::new();
    let mut my = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        mx.add(xi);
        my.add(yi);
    }
    let n = x.len() as f64;
    let mean_x = mx.total() / n;
    let mean_y = my.total() / n;
    let mut sxy = NeumaierSum::new();
    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mean_x;
        let dy = yi - mean_y;
        sxy.add(dx * dy);
        sxx.add(dx * dx);
        syy.add(dy * dy);
    }
    let denom = (sxx.total() * syy.total()).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        Ok(0.0)
    } else {
        Ok((sxy.total() / denom).clamp(-1.0, 1.0))
    }
}

/// Computes 1-based mid-ranks (average rank for ties, matching R's `rank(x, ties.method = "average")`).
#[must_use]
pub fn mid_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // Positions i..j (0-based) correspond to 1-based ranks (i+1)..=j.
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}
