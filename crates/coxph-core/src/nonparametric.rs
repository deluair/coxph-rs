//! Nonparametric survival and competing-risks estimators:
//! Kaplan-Meier, Nelson-Aalen, and Aalen-Johansen Cumulative Incidence Function (CIF).

use crate::data::{CompetingRisksData, SurvivalData};
use crate::error::{CoxphError, Result};
use crate::stats::{normal_quantile, NeumaierSum};

/// Confidence interval transformation for survival probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfidenceTransform {
    /// Complementary log-log transform (Kalbfleisch-Prentice; bounded in `[0, 1]`).
    LogLog,
    /// Log transform (`survival::survfit` default; clamped to `[0, 1]`).
    Log,
    /// Plain linear Wald interval (clamped to `[0, 1]`).
    Plain,
}

/// Configuration for Kaplan-Meier and Nelson-Aalen estimation.
#[derive(Debug, Clone, Copy)]
pub struct NonparametricConfig {
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05` for 95% CI).
    pub alpha: f64,
    /// Confidence interval transformation for $\hat{S}(t)$.
    pub ci_transform: ConfidenceTransform,
}

impl Default for NonparametricConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            ci_transform: ConfidenceTransform::Log,
        }
    }
}

/// Kaplan-Meier product-limit survival curve with Greenwood variance and confidence bands.
#[derive(Debug, Clone)]
pub struct KaplanMeierCurve {
    /// Ordered distinct event times $t_1 < \dots < t_M$.
    pub times: Vec<f64>,
    /// Weighted risk-set size $Y(t_m)$ just prior to $t_m$.
    pub n_risk: Vec<f64>,
    /// Weighted event count $d_m$ at $t_m$.
    pub n_event: Vec<f64>,
    /// Weighted censoring count $c_m$ in $[t_m, t_{m+1})$.
    pub n_censor: Vec<f64>,
    /// Survival probability estimate $\hat{S}(t_m)$.
    pub survival: Vec<f64>,
    /// Greenwood standard error $\widehat{\operatorname{SE}}(\hat{S}(t_m))$.
    pub std_err: Vec<f64>,
    /// Cumulative Greenwood hazard variance $\sum_{t_k \le t_m} \frac{d_k}{Y(t_k)(Y(t_k)-d_k)}$.
    pub greenwood_cum_var: Vec<f64>,
    /// Lower confidence bound at level $1 - \alpha$.
    pub lower_ci: Vec<f64>,
    /// Upper confidence bound at level $1 - \alpha$.
    pub upper_ci: Vec<f64>,
    /// Significance level $\alpha$ used for confidence bounds.
    pub alpha: f64,
    /// Total observations $N$ in the sample.
    pub n_obs: usize,
    /// Total observed events $\sum_i \delta_i$.
    pub n_events_total: usize,
    /// Maximum observed follow-up time $\max_i T_i$.
    pub max_time: f64,
}

impl KaplanMeierCurve {
    /// Evaluates the right-continuous step function $\hat{S}(t)$ at arbitrary time $t$.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        let idx = self.times.partition_point(|&tm| tm <= t);
        if idx == 0 {
            1.0
        } else {
            self.survival[idx - 1]
        }
    }

    /// Evaluates the left-limit $\hat{S}(t^-)$ just prior to time $t$.
    #[must_use]
    pub fn survival_left(&self, t: f64) -> f64 {
        let idx = self.times.partition_point(|&tm| tm < t);
        if idx == 0 {
            1.0
        } else {
            self.survival[idx - 1]
        }
    }
}

/// Nelson-Aalen cumulative hazard curve with Aalen variance.
#[derive(Debug, Clone)]
pub struct NelsonAalenCurve {
    /// Ordered distinct event times $t_1 < \dots < t_M$.
    pub times: Vec<f64>,
    /// Weighted risk-set size $Y(t_m)$ at $t_m$.
    pub n_risk: Vec<f64>,
    /// Weighted event count $d_m$ at $t_m$.
    pub n_event: Vec<f64>,
    /// Cumulative hazard $\hat{H}(t_m) = \sum_{t_k \le t_m} d_k / Y(t_k)$.
    pub cum_hazard: Vec<f64>,
    /// Aalen variance $\sum_{t_k \le t_m} d_k / Y(t_k)^2$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\widehat{\operatorname{Var}}(\hat{H}(t_m))}$.
    pub std_err: Vec<f64>,
}

/// Aalen-Johansen Cumulative Incidence Function (CIF) for a target cause in competing risks.
#[derive(Debug, Clone)]
pub struct AalenJohansenCif {
    /// Target cause code $k^*$ whose cumulative incidence is estimated.
    pub target_cause: u8,
    /// Ordered distinct event times of *any* cause $t_1 < \dots < t_M$.
    pub times: Vec<f64>,
    /// Weighted risk-set size $Y(t_m)$ at $t_m$.
    pub n_risk: Vec<f64>,
    /// Weighted target-cause event count $d_{m, k^*}$ at $t_m$.
    pub n_event_cause: Vec<f64>,
    /// Weighted total event count across all causes $d_{m\bullet}$ at $t_m$.
    pub n_event_all: Vec<f64>,
    /// Overall event-free survival $\hat{S}_{\text{all}}(t_m)$.
    pub overall_survival: Vec<f64>,
    /// Cumulative incidence estimate $\hat{F}_{k^*}(t_m)$.
    pub cif: Vec<f64>,
    /// Aalen (1978) variance $\widehat{\operatorname{Var}}(\hat{F}_{k^*}(t_m))$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\widehat{\operatorname{Var}}(\hat{F}_{k^*}(t_m))}$.
    pub std_err: Vec<f64>,
    /// Lower confidence bound at level $1 - \alpha$.
    pub lower_ci: Vec<f64>,
    /// Upper confidence bound at level $1 - \alpha$.
    pub upper_ci: Vec<f64>,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

impl AalenJohansenCif {
    /// Evaluates the right-continuous step function $\hat{F}_{k^*}(t)$ at arbitrary time $t$.
    #[must_use]
    pub fn cif_at(&self, t: f64) -> f64 {
        let idx = self.times.partition_point(|&tm| tm <= t);
        if idx == 0 {
            0.0
        } else {
            self.cif[idx - 1]
        }
    }
}

fn suffix_weights(weights_sorted: &[f64]) -> Vec<f64> {
    let n = weights_sorted.len();
    let mut suffix = vec![0.0; n];
    let mut acc = NeumaierSum::new();
    for pos in (0..n).rev() {
        acc.add(weights_sorted[pos]);
        suffix[pos] = acc.total();
    }
    suffix
}

#[derive(Clone, Copy)]
struct KmSortItem {
    time: f64,
    event: bool,
    idx: usize,
}

/// Computes the Kaplan-Meier survival curve with Greenwood variance ($O(N \log N)$).
pub fn kaplan_meier(data: &SurvivalData, config: &NonparametricConfig) -> Result<KaplanMeierCurve> {
    data.validate()?;
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }

    let n = data.n_obs();
    let z = normal_quantile(1.0 - 0.5 * config.alpha)?;

    let weights = data.weights.as_deref();
    let mut items: Vec<KmSortItem> = Vec::with_capacity(n);
    for (idx, (&time, &event)) in data.times.iter().zip(data.events.iter()).enumerate() {
        items.push(KmSortItem { time, event, idx });
    }
    items.sort_unstable_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| b.event.cmp(&a.event))
            .then_with(|| a.idx.cmp(&b.idx))
    });

    let max_time = items[n - 1].time;
    let weights_sorted = weights.map(|ws| items.iter().map(|it| ws[it.idx]).collect::<Vec<f64>>());
    let risk_at = weights_sorted.as_deref().map(suffix_weights);

    let mut times = Vec::new();
    let mut n_risk = Vec::new();
    let mut n_event = Vec::new();
    let mut n_censor = Vec::new();
    let mut survival = Vec::new();
    let mut std_err = Vec::new();
    let mut greenwood_cum_var = Vec::new();
    let mut lower_ci = Vec::new();
    let mut upper_ci = Vec::new();

    let mut log_s = NeumaierSum::new();
    let mut gw_cum = NeumaierSum::new();
    let mut hit_zero = false;
    let mut n_events_total = 0usize;

    let mut i = 0;
    while i < n {
        let t = items[i].time;
        let y_t = match &risk_at {
            Some(r) => r[i],
            None => (n - i) as f64,
        };
        let mut d_t = NeumaierSum::new();
        let mut c_t = NeumaierSum::new();

        let mut j = i;
        if let Some(ws) = weights_sorted.as_deref() {
            while j < n && items[j].time == t {
                let w = ws[j];
                if items[j].event {
                    d_t.add(w);
                    n_events_total += 1;
                } else {
                    c_t.add(w);
                }
                j += 1;
            }
        } else {
            let mut d_cnt = 0usize;
            while j < n && items[j].time == t && items[j].event {
                d_cnt += 1;
                j += 1;
            }
            let c_start = j;
            while j < n && items[j].time == t {
                j += 1;
            }
            n_events_total += d_cnt;
            d_t.add(d_cnt as f64);
            c_t.add((j - c_start) as f64);
        }

        let d_val = d_t.total();
        let c_val = c_t.total();

        if d_val > 0.0 {
            let s_val = if hit_zero || d_val >= y_t {
                hit_zero = true;
                0.0
            } else {
                log_s.add((-d_val / y_t).ln_1p());
                log_s.total().exp().clamp(0.0, 1.0)
            };

            if !hit_zero && y_t > d_val {
                gw_cum.add(d_val / (y_t * (y_t - d_val)));
            }
            let cum_v = gw_cum.total().max(0.0);
            let sigma_log = cum_v.sqrt();
            let se = if hit_zero { 0.0 } else { s_val * sigma_log };

            let (lo, hi) = if hit_zero || s_val <= 0.0 {
                (0.0, 0.0)
            } else if s_val >= 1.0 || sigma_log == 0.0 {
                (s_val, s_val)
            } else {
                match config.ci_transform {
                    ConfidenceTransform::LogLog => {
                        let neg_ln_s = -s_val.ln();
                        let w = (z * sigma_log / neg_ln_s).exp();
                        (
                            s_val.powf(w).clamp(0.0, 1.0),
                            s_val.powf(1.0 / w).clamp(0.0, 1.0),
                        )
                    }
                    ConfidenceTransform::Log => (
                        (s_val * (-z * sigma_log).exp()).clamp(0.0, 1.0),
                        (s_val * (z * sigma_log).exp()).clamp(0.0, 1.0),
                    ),
                    ConfidenceTransform::Plain => (
                        (s_val - z * se).clamp(0.0, 1.0),
                        (s_val + z * se).clamp(0.0, 1.0),
                    ),
                }
            };

            times.push(t);
            n_risk.push(y_t);
            n_event.push(d_val);
            n_censor.push(c_val);
            survival.push(s_val);
            std_err.push(se);
            greenwood_cum_var.push(if hit_zero { 0.0 } else { cum_v });
            lower_ci.push(lo);
            upper_ci.push(hi);
        } else if let Some(last_c) = n_censor.last_mut() {
            *last_c += c_val;
        }

        i = j;
    }

    Ok(KaplanMeierCurve {
        times,
        n_risk,
        n_event,
        n_censor,
        survival,
        std_err,
        greenwood_cum_var,
        lower_ci,
        upper_ci,
        alpha: config.alpha,
        n_obs: n,
        n_events_total,
        max_time,
    })
}

/// Computes the Nelson-Aalen cumulative hazard estimator with Aalen variance ($O(N \log N)$).
pub fn nelson_aalen(data: &SurvivalData) -> Result<NelsonAalenCurve> {
    data.validate()?;
    let n = data.n_obs();

    let weights = data.weights.as_deref();
    let mut items: Vec<KmSortItem> = Vec::with_capacity(n);
    for (idx, (&time, &event)) in data.times.iter().zip(data.events.iter()).enumerate() {
        items.push(KmSortItem { time, event, idx });
    }
    items.sort_unstable_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| b.event.cmp(&a.event))
            .then_with(|| a.idx.cmp(&b.idx))
    });
    let weights_sorted = weights.map(|ws| items.iter().map(|it| ws[it.idx]).collect::<Vec<f64>>());
    let risk_at = weights_sorted.as_deref().map(suffix_weights);

    let mut times = Vec::new();
    let mut n_risk = Vec::new();
    let mut n_event = Vec::new();
    let mut cum_hazard = Vec::new();
    let mut variance = Vec::new();
    let mut std_err = Vec::new();

    let mut h_acc = NeumaierSum::new();
    let mut v_acc = NeumaierSum::new();

    let mut i = 0;
    while i < n {
        let t = items[i].time;
        let y_t = match &risk_at {
            Some(r) => r[i],
            None => (n - i) as f64,
        };
        let mut d_t = NeumaierSum::new();

        let mut j = i;
        if let Some(ws) = weights_sorted.as_deref() {
            while j < n && items[j].time == t {
                if items[j].event {
                    d_t.add(ws[j]);
                }
                j += 1;
            }
        } else {
            let mut d_cnt = 0usize;
            while j < n && items[j].time == t && items[j].event {
                d_cnt += 1;
                j += 1;
            }
            while j < n && items[j].time == t {
                j += 1;
            }
            d_t.add(d_cnt as f64);
        }

        let d_val = d_t.total();
        if d_val > 0.0 {
            h_acc.add(d_val / y_t);
            v_acc.add(d_val / (y_t * y_t));
            let v_val = v_acc.total().max(0.0);

            times.push(t);
            n_risk.push(y_t);
            n_event.push(d_val);
            cum_hazard.push(h_acc.total());
            variance.push(v_val);
            std_err.push(v_val.sqrt());
        }
        i = j;
    }

    Ok(NelsonAalenCurve {
        times,
        n_risk,
        n_event,
        cum_hazard,
        variance,
        std_err,
    })
}

/// Computes the Aalen-Johansen Cumulative Incidence Function for `target_cause` ($O(N \log N)$).
pub fn aalen_johansen_cif(
    data: &CompetingRisksData,
    target_cause: u8,
    alpha: f64,
) -> Result<AalenJohansenCif> {
    data.validate()?;
    if target_cause == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "target_cause".to_string(),
            reason: "cause 0 represents right-censoring; target_cause must be >= 1".to_string(),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(CoxphError::InvalidParameter {
            name: "alpha".to_string(),
            reason: "alpha must lie strictly in (0, 1)".to_string(),
        });
    }

    let n = data.n_obs();
    let z = normal_quantile(1.0 - 0.5 * alpha)?;

    #[derive(Clone, Copy)]
    struct CrSortItem {
        time: f64,
        status: u8,
        idx: usize,
    }
    let weights = data.weights.as_deref();
    let mut items: Vec<CrSortItem> = Vec::with_capacity(n);
    for (idx, (&time, &status)) in data.times.iter().zip(data.status.iter()).enumerate() {
        items.push(CrSortItem { time, status, idx });
    }
    items.sort_unstable_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| (b.status > 0).cmp(&(a.status > 0)))
            .then_with(|| a.idx.cmp(&b.idx))
    });
    let weights_sorted = weights.map(|ws| items.iter().map(|it| ws[it.idx]).collect::<Vec<f64>>());
    let risk_at = weights_sorted.as_deref().map(suffix_weights);

    let mut times = Vec::new();
    let mut n_risk = Vec::new();
    let mut n_event_cause = Vec::new();
    let mut n_event_all = Vec::new();
    let mut overall_survival = Vec::new();
    let mut cif = Vec::new();
    let mut variance = Vec::new();
    let mut std_err = Vec::new();
    let mut lower_ci = Vec::new();
    let mut upper_ci = Vec::new();

    let mut log_s_all = NeumaierSum::new();
    let mut hit_zero = false;
    let mut f_acc = NeumaierSum::new();

    // Exact O(M) prefix sums for Aalen (1978) CIF variance.
    let mut p0 = NeumaierSum::new();
    let mut p1 = NeumaierSum::new();
    let mut p2 = NeumaierSum::new();
    let mut q0 = NeumaierSum::new();
    let mut r0 = NeumaierSum::new();
    let mut r1 = NeumaierSum::new();

    let mut i = 0;
    while i < n {
        let t = items[i].time;
        let y_t = match &risk_at {
            Some(r) => r[i],
            None => (n - i) as f64,
        };
        let mut d_cause = NeumaierSum::new();
        let mut d_all = NeumaierSum::new();

        let mut j = i;
        if let Some(ws) = weights_sorted.as_deref() {
            while j < n && items[j].time == t {
                let st = items[j].status;
                if st != 0 {
                    let w = ws[j];
                    d_all.add(w);
                    if st == target_cause {
                        d_cause.add(w);
                    }
                }
                j += 1;
            }
        } else {
            let mut da_cnt = 0usize;
            let mut dc_cnt = 0usize;
            while j < n && items[j].time == t {
                let st = items[j].status;
                if st != 0 {
                    da_cnt += 1;
                    if st == target_cause {
                        dc_cnt += 1;
                    }
                }
                j += 1;
            }
            d_all.add(da_cnt as f64);
            d_cause.add(dc_cnt as f64);
        }

        let d_all_val = d_all.total();
        let d_cause_val = d_cause.total();

        if d_all_val > 0.0 {
            let s_prev = if hit_zero {
                0.0
            } else {
                log_s_all.total().exp().clamp(0.0, 1.0)
            };

            f_acc.add(s_prev * (d_cause_val / y_t));
            let f_val = f_acc.total().clamp(0.0, 1.0);

            let s_curr = if hit_zero || d_all_val >= y_t {
                hit_zero = true;
                0.0
            } else {
                log_s_all.add((-d_all_val / y_t).ln_1p());
                log_s_all.total().exp().clamp(0.0, 1.0)
            };

            let a_m = if !hit_zero && y_t > d_all_val {
                d_all_val / (y_t * (y_t - d_all_val))
            } else {
                0.0
            };
            let b_m = s_prev * s_prev * d_cause_val * (y_t - d_cause_val) / (y_t * y_t * y_t);
            let c_m = s_prev * d_cause_val / (y_t * y_t);

            p0.add(a_m);
            p1.add(f_val * a_m);
            p2.add(f_val * f_val * a_m);
            q0.add(b_m);
            r0.add(c_m);
            r1.add(f_val * c_m);

            let var =
                (f_val * f_val * p0.total() - 2.0 * f_val * p1.total() + p2.total() + q0.total()
                    - 2.0 * f_val * r0.total()
                    + 2.0 * r1.total())
                .max(0.0);
            let se = var.sqrt();

            // Log-log confidence interval on F_k(t) bounded in [0, 1] (Choudhury, 2002).
            let (lo, hi) = if f_val <= 0.0 {
                (0.0, 0.0)
            } else if f_val >= 1.0 || se <= 0.0 {
                (f_val, f_val)
            } else {
                let denom = f_val * (-f_val.ln());
                if denom > 0.0 {
                    let w = (z * se / denom).exp();
                    (
                        f_val.powf(w).clamp(0.0, 1.0),
                        f_val.powf(1.0 / w).clamp(0.0, 1.0),
                    )
                } else {
                    (
                        (f_val - z * se).clamp(0.0, 1.0),
                        (f_val + z * se).clamp(0.0, 1.0),
                    )
                }
            };

            times.push(t);
            n_risk.push(y_t);
            n_event_cause.push(d_cause_val);
            n_event_all.push(d_all_val);
            overall_survival.push(s_curr);
            cif.push(f_val);
            variance.push(var);
            std_err.push(se);
            lower_ci.push(lo);
            upper_ci.push(hi);
        }

        i = j;
    }

    Ok(AalenJohansenCif {
        target_cause,
        times,
        n_risk,
        n_event_cause,
        n_event_all,
        overall_survival,
        cif,
        variance,
        std_err,
        lower_ci,
        upper_ci,
        alpha,
    })
}
