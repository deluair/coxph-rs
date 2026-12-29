//! Restricted Mean Survival Time (RMST) and Restricted Mean Time Lost (RMTL)
//! with exact Greenwood variance and two-sample inference.

use crate::data::SurvivalData;
use crate::error::{CoxphError, Result};
use crate::nonparametric::{
    kaplan_meier, ConfidenceTransform, KaplanMeierCurve, NonparametricConfig,
};
use crate::stats::{normal_quantile, normal_two_sided_p, NeumaierSum};

/// Configuration for RMST estimation.
#[derive(Debug, Clone, Copy)]
pub struct RmstConfig {
    /// Truncation horizon $\tau > 0$.
    pub tau: f64,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Whether to allow $\tau > \max_i T_i$ by holding the final survival estimate constant (default `false`).
    pub allow_extrapolation: bool,
}

impl RmstConfig {
    /// Creates an [`RmstConfig`] at horizon `tau` with 95% CI and no extrapolation.
    #[must_use]
    pub const fn new(tau: f64) -> Self {
        Self {
            tau,
            alpha: 0.05,
            allow_extrapolation: false,
        }
    }
}

/// One-sample Restricted Mean Survival Time and Restricted Mean Time Lost estimates.
#[derive(Debug, Clone, Copy)]
pub struct RmstResult {
    /// Truncation horizon $\tau$.
    pub tau: f64,
    /// Point estimate $\widehat{\operatorname{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$.
    pub rmst: f64,
    /// Greenwood variance $\widehat{\operatorname{Var}}(\widehat{\operatorname{RMST}}(\tau))$.
    pub variance: f64,
    /// Standard error $\sqrt{\widehat{\operatorname{Var}}(\widehat{\operatorname{RMST}}(\tau))}$.
    pub std_err: f64,
    /// Lower $1-\alpha$ confidence bound for RMST.
    pub lower_ci: f64,
    /// Upper $1-\alpha$ confidence bound for RMST.
    pub upper_ci: f64,
    /// Restricted Mean Time Lost $\widehat{\operatorname{RMTL}}(\tau) = \tau - \widehat{\operatorname{RMST}}(\tau)$.
    pub rmtl: f64,
    /// Lower $1-\alpha$ confidence bound for RMTL.
    pub rmtl_lower_ci: f64,
    /// Upper $1-\alpha$ confidence bound for RMTL.
    pub rmtl_upper_ci: f64,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

/// Two-sample RMST comparison (Arm 1 minus Arm 0, and Arm 1 / Arm 0) at a common horizon $\tau$.
#[derive(Debug, Clone, Copy)]
pub struct RmstComparison {
    /// Common truncation horizon $\tau$.
    pub tau: f64,
    /// Arm 0 (reference / control) RMST estimate.
    pub arm0: RmstResult,
    /// Arm 1 (treatment) RMST estimate.
    pub arm1: RmstResult,
    /// Difference $\hat{\Delta}(\tau) = \widehat{\operatorname{RMST}}_1(\tau) - \widehat{\operatorname{RMST}}_0(\tau)$.
    pub diff: f64,
    /// Standard error $\sqrt{\widehat{V}_1 + \widehat{V}_0}$.
    pub diff_se: f64,
    /// Lower $1-\alpha$ confidence bound for the difference.
    pub diff_lower_ci: f64,
    /// Upper $1-\alpha$ confidence bound for the difference.
    pub diff_upper_ci: f64,
    /// Two-sided Wald $p$-value for $H_0: \Delta(\tau) = 0$.
    pub diff_p_value: f64,
    /// Ratio $\hat{R}(\tau) = \widehat{\operatorname{RMST}}_1(\tau) / \widehat{\operatorname{RMST}}_0(\tau)$.
    pub ratio: f64,
    /// Lower $1-\alpha$ confidence bound for the ratio (log-scale delta method).
    pub ratio_lower_ci: f64,
    /// Upper $1-\alpha$ confidence bound for the ratio (log-scale delta method).
    pub ratio_upper_ci: f64,
    /// Two-sided Wald $p$-value for $H_0: \ln R(\tau) = 0$.
    pub ratio_p_value: f64,
}

/// Computes RMST and its Greenwood variance directly from a precomputed [`KaplanMeierCurve`].
pub fn rmst_from_km(km: &KaplanMeierCurve, config: &RmstConfig) -> Result<RmstResult> {
    if !config.tau.is_finite() || config.tau <= 0.0 {
        return Err(CoxphError::InvalidHorizon {
            tau: config.tau,
            max_time: km.max_time,
            reason: "tau must be finite and strictly positive".to_string(),
        });
    }
    if !config.allow_extrapolation && config.tau > km.max_time {
        return Err(CoxphError::InvalidHorizon {
            tau: config.tau,
            max_time: km.max_time,
            reason: "tau exceeds maximum observed follow-up time and extrapolation is disabled"
                .to_string(),
        });
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }

    let tau = config.tau;
    let z = normal_quantile(1.0 - 0.5 * config.alpha)?;

    // Event times strictly in (0, tau).
    let start_idx = km.times.partition_point(|&t| t <= 0.0);
    let end_idx = km.times.partition_point(|&t| t < tau);
    let count = end_idx.saturating_sub(start_idx);

    // Step intervals: [t_0, t_1), [t_1, t_2), ..., [t_L, tau) with t_0 = 0.
    let s0 = km.survival_at(0.0);
    let mut step_areas = Vec::with_capacity(count + 1);
    let mut prev_t = 0.0;
    let mut prev_s = s0;

    for idx in start_idx..end_idx {
        let t = km.times[idx];
        step_areas.push(prev_s * (t - prev_t));
        prev_t = t;
        prev_s = km.survival[idx];
    }
    step_areas.push(prev_s * (tau - prev_t));

    // Backward suffix sum gives exact tail areas A_k = \int_{t_k}^\tau S(t) dt in O(L).
    let mut tail_areas = vec![0.0; count + 1];
    let mut area_acc = NeumaierSum::new();
    for k in (0..=count).rev() {
        area_acc.add(step_areas[k]);
        tail_areas[k] = area_acc.total();
    }
    let rmst_val = tail_areas[0];

    // Greenwood variance: sum_{t_k < tau} [ d_k / (Y_k * (Y_k - d_k)) ] * A_k^2.
    let mut var_acc = NeumaierSum::new();
    // Any events at t <= 0 shift the entire survival curve over [0, tau], multiplying A_0 = rmst_val.
    for idx in 0..start_idx {
        let y = km.n_risk[idx];
        let d = km.n_event[idx];
        if y > d && rmst_val > 0.0 {
            var_acc.add((d / (y * (y - d))) * rmst_val * rmst_val);
        }
    }
    for (offset, idx) in (start_idx..end_idx).enumerate() {
        let y = km.n_risk[idx];
        let d = km.n_event[idx];
        // Tail area starting at t_{offset+1} is tail_areas[offset + 1].
        let a_k = tail_areas[offset + 1];
        if y > d && a_k > 0.0 {
            var_acc.add((d / (y * (y - d))) * a_k * a_k);
        }
    }

    let variance = var_acc.total().max(0.0);
    let std_err = variance.sqrt();
    let lower_ci = rmst_val - z * std_err;
    let upper_ci = rmst_val + z * std_err;
    let rmtl = tau - rmst_val;
    let rmtl_lower_ci = rmtl - z * std_err;
    let rmtl_upper_ci = rmtl + z * std_err;

    Ok(RmstResult {
        tau,
        rmst: rmst_val,
        variance,
        std_err,
        lower_ci,
        upper_ci,
        rmtl,
        rmtl_lower_ci,
        rmtl_upper_ci,
        alpha: config.alpha,
    })
}

/// Computes one-sample RMST and Greenwood variance from [`SurvivalData`].
pub fn rmst(data: &SurvivalData, config: &RmstConfig) -> Result<RmstResult> {
    data.validate()?;
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }
    let km = kaplan_meier(
        data,
        &NonparametricConfig {
            alpha: config.alpha,
            ci_transform: ConfidenceTransform::Log,
        },
    )?;
    rmst_from_km(&km, config)
}

/// Compares RMST between two independent arms (`arm0` reference vs `arm1` treatment) at horizon $\tau$.
pub fn rmst_compare(
    arm0: &SurvivalData,
    arm1: &SurvivalData,
    config: &RmstConfig,
) -> Result<RmstComparison> {
    let r0 = rmst(arm0, config)?;
    let r1 = rmst(arm1, config)?;
    let z = normal_quantile(1.0 - 0.5 * config.alpha)?;

    let diff = r1.rmst - r0.rmst;
    let diff_se = (r1.variance + r0.variance).max(0.0).sqrt();
    let diff_lower_ci = diff - z * diff_se;
    let diff_upper_ci = diff + z * diff_se;
    let diff_p_value = if diff_se > 0.0 {
        normal_two_sided_p(diff / diff_se)
    } else if diff == 0.0 {
        1.0
    } else {
        0.0
    };

    if r0.rmst <= 0.0 || r1.rmst <= 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "rmst_ratio".to_string(),
            reason: "both arms must have strictly positive RMST to compute RMST ratio".to_string(),
        });
    }
    let ratio = r1.rmst / r0.rmst;
    let log_ratio_var = r1.variance / (r1.rmst * r1.rmst) + r0.variance / (r0.rmst * r0.rmst);
    let log_ratio_se = log_ratio_var.max(0.0).sqrt();
    let ratio_lower_ci = ratio * (-z * log_ratio_se).exp();
    let ratio_upper_ci = ratio * (z * log_ratio_se).exp();
    let ratio_p_value = if log_ratio_se > 0.0 {
        normal_two_sided_p(ratio.ln() / log_ratio_se)
    } else if (ratio - 1.0).abs() == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(RmstComparison {
        tau: config.tau,
        arm0: r0,
        arm1: r1,
        diff,
        diff_se,
        diff_lower_ci,
        diff_upper_ci,
        diff_p_value,
        ratio,
        ratio_lower_ci,
        ratio_upper_ci,
        ratio_p_value,
    })
}
