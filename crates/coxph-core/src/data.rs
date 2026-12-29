//! Core survival and competing-risks data containers and input validation.

use crate::error::{CoxphError, Result};
use crate::linalg::Matrix;

/// Single-event right-censored survival dataset.
///
/// Stores $N$ observations with follow-up times $T_i$, binary event indicators
/// $\delta_i \in \{0, 1\}$, optional covariate matrix $X \in \mathbb{R}^{N \times p}$,
/// optional stratum labels $s_i$, optional positive case weights $w_i$, and optional offsets $o_i$.
#[derive(Debug, Clone)]
pub struct SurvivalData {
    /// Observed follow-up or event times $T_i$ (length $N$).
    pub times: Vec<f64>,
    /// Binary event indicator (`true` = event, `false` = right-censored; length $N$).
    pub events: Vec<bool>,
    /// Optional $N \times p$ covariate design matrix.
    pub covariates: Option<Matrix>,
    /// Optional covariate column names (length $p$ when covariates are present).
    pub covariate_names: Vec<String>,
    /// Optional stratum identifier per subject (length $N$).
    pub strata: Option<Vec<usize>>,
    /// Optional strictly positive observation weights $w_i > 0$ (length $N$).
    pub weights: Option<Vec<f64>>,
    /// Optional known linear predictor offsets $o_i$ (length $N$).
    pub offsets: Option<Vec<f64>>,
}

impl SurvivalData {
    /// Creates a new nonparametric (covariate-free) survival dataset and validates all entries.
    pub fn new(times: Vec<f64>, events: Vec<bool>) -> Result<Self> {
        let data = Self {
            times,
            events,
            covariates: None,
            covariate_names: Vec::new(),
            strata: None,
            weights: None,
            offsets: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Creates a survival dataset with a covariate design matrix and validates all entries.
    pub fn with_covariates(
        times: Vec<f64>,
        events: Vec<bool>,
        covariates: Matrix,
        covariate_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let p = covariates.ncols();
        let names = match covariate_names {
            Some(v) => {
                if v.len() != p {
                    return Err(CoxphError::DimensionMismatch {
                        context: "covariate_names".to_string(),
                        expected: p,
                        actual: v.len(),
                    });
                }
                v
            }
            None => (0..p).map(|j| format!("x{j}")).collect(),
        };
        let data = Self {
            times,
            events,
            covariates: Some(covariates),
            covariate_names: names,
            strata: None,
            weights: None,
            offsets: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Attaches stratum labels and validates length.
    pub fn with_strata(mut self, strata: Vec<usize>) -> Result<Self> {
        if strata.len() != self.times.len() {
            return Err(CoxphError::DimensionMismatch {
                context: "strata".to_string(),
                expected: self.times.len(),
                actual: strata.len(),
            });
        }
        self.strata = Some(strata);
        Ok(self)
    }

    /// Attaches positive observation weights and validates finiteness and positivity.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
        if weights.len() != self.times.len() {
            return Err(CoxphError::DimensionMismatch {
                context: "weights".to_string(),
                expected: self.times.len(),
                actual: weights.len(),
            });
        }
        for (idx, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "weights".to_string(),
                    index: idx,
                });
            }
            if w <= 0.0 {
                return Err(CoxphError::InvalidParameter {
                    name: "weights".to_string(),
                    reason: format!("weight at index {idx} must be > 0 (got {w})"),
                });
            }
        }
        self.weights = Some(weights);
        Ok(self)
    }

    /// Attaches linear predictor offsets and validates length and finiteness.
    pub fn with_offsets(mut self, offsets: Vec<f64>) -> Result<Self> {
        if offsets.len() != self.times.len() {
            return Err(CoxphError::DimensionMismatch {
                context: "offsets".to_string(),
                expected: self.times.len(),
                actual: offsets.len(),
            });
        }
        for (idx, &o) in offsets.iter().enumerate() {
            if !o.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "offsets".to_string(),
                    index: idx,
                });
            }
        }
        self.offsets = Some(offsets);
        Ok(self)
    }

    /// Validates internal invariants across all fields.
    pub fn validate(&self) -> Result<()> {
        let n = self.times.len();
        if n == 0 {
            return Err(CoxphError::EmptyData);
        }
        if self.events.len() != n {
            return Err(CoxphError::DimensionMismatch {
                context: "events".to_string(),
                expected: n,
                actual: self.events.len(),
            });
        }
        for (idx, &t) in self.times.iter().enumerate() {
            if !t.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "times".to_string(),
                    index: idx,
                });
            }
        }
        if let Some(ref x) = self.covariates {
            if x.nrows() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "covariates.nrows".to_string(),
                    expected: n,
                    actual: x.nrows(),
                });
            }
            if !self.covariate_names.is_empty() && self.covariate_names.len() != x.ncols() {
                return Err(CoxphError::DimensionMismatch {
                    context: "covariate_names".to_string(),
                    expected: x.ncols(),
                    actual: self.covariate_names.len(),
                });
            }
        }
        if let Some(ref s) = self.strata {
            if s.len() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "strata".to_string(),
                    expected: n,
                    actual: s.len(),
                });
            }
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "weights".to_string(),
                    expected: n,
                    actual: w.len(),
                });
            }
            for (idx, &val) in w.iter().enumerate() {
                if !val.is_finite() {
                    return Err(CoxphError::NonFiniteValue {
                        field: "weights".to_string(),
                        index: idx,
                    });
                }
                if val <= 0.0 {
                    return Err(CoxphError::InvalidParameter {
                        name: "weights".to_string(),
                        reason: format!("weight at index {idx} must be > 0 (got {val})"),
                    });
                }
            }
        }
        if let Some(ref o) = self.offsets {
            if o.len() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "offsets".to_string(),
                    expected: n,
                    actual: o.len(),
                });
            }
            for (idx, &val) in o.iter().enumerate() {
                if !val.is_finite() {
                    return Err(CoxphError::NonFiniteValue {
                        field: "offsets".to_string(),
                        index: idx,
                    });
                }
            }
        }
        Ok(())
    }

    /// Number of observations $N$.
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.times.len()
    }

    /// Number of observed events $\sum_i \delta_i$.
    #[must_use]
    pub fn n_events(&self) -> usize {
        self.events.iter().filter(|&&e| e).count()
    }

    /// Number of covariates $p$ (0 if no design matrix is attached).
    #[must_use]
    pub fn n_covariates(&self) -> usize {
        self.covariates.as_ref().map_or(0, Matrix::ncols)
    }
}

/// Multi-cause competing-risks survival dataset.
///
/// Event status codes follow the standard convention:
/// - `0`: right-censored
/// - `1, 2, ..., K`: distinct competing causes of failure.
#[derive(Debug, Clone)]
pub struct CompetingRisksData {
    /// Observed follow-up or failure times $T_i$ (length $N$).
    pub times: Vec<f64>,
    /// Cause indicator $\varepsilon_i \in \{0, 1, \dots, K\}$ (`0` = censored; length $N$).
    pub status: Vec<u8>,
    /// Optional $N \times p$ covariate design matrix.
    pub covariates: Option<Matrix>,
    /// Optional covariate column names (length $p$).
    pub covariate_names: Vec<String>,
    /// Optional positive observation weights $w_i > 0$ (length $N$).
    pub weights: Option<Vec<f64>>,
}

impl CompetingRisksData {
    /// Creates a nonparametric competing-risks dataset and validates all entries.
    pub fn new(times: Vec<f64>, status: Vec<u8>) -> Result<Self> {
        let data = Self {
            times,
            status,
            covariates: None,
            covariate_names: Vec::new(),
            weights: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Creates a competing-risks dataset with covariates for Fine-Gray regression.
    pub fn with_covariates(
        times: Vec<f64>,
        status: Vec<u8>,
        covariates: Matrix,
        covariate_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let p = covariates.ncols();
        let names = match covariate_names {
            Some(v) => {
                if v.len() != p {
                    return Err(CoxphError::DimensionMismatch {
                        context: "covariate_names".to_string(),
                        expected: p,
                        actual: v.len(),
                    });
                }
                v
            }
            None => (0..p).map(|j| format!("x{j}")).collect(),
        };
        let data = Self {
            times,
            status,
            covariates: Some(covariates),
            covariate_names: names,
            weights: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Validates lengths, finiteness, and weight positivity.
    pub fn validate(&self) -> Result<()> {
        let n = self.times.len();
        if n == 0 {
            return Err(CoxphError::EmptyData);
        }
        if self.status.len() != n {
            return Err(CoxphError::DimensionMismatch {
                context: "status".to_string(),
                expected: n,
                actual: self.status.len(),
            });
        }
        for (idx, &t) in self.times.iter().enumerate() {
            if !t.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "times".to_string(),
                    index: idx,
                });
            }
        }
        if let Some(ref x) = self.covariates {
            if x.nrows() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "covariates.nrows".to_string(),
                    expected: n,
                    actual: x.nrows(),
                });
            }
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(CoxphError::DimensionMismatch {
                    context: "weights".to_string(),
                    expected: n,
                    actual: w.len(),
                });
            }
            for (idx, &val) in w.iter().enumerate() {
                if !val.is_finite() {
                    return Err(CoxphError::NonFiniteValue {
                        field: "weights".to_string(),
                        index: idx,
                    });
                }
                if val <= 0.0 {
                    return Err(CoxphError::InvalidParameter {
                        name: "weights".to_string(),
                        reason: format!("weight at index {idx} must be > 0 (got {val})"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Number of observations $N$.
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.times.len()
    }

    /// Counts events with exact cause code `cause`.
    #[must_use]
    pub fn count_cause(&self, cause: u8) -> usize {
        self.status.iter().filter(|&&c| c == cause).count()
    }
}
