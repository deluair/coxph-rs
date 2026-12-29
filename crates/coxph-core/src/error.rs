//! Error types for `coxph-core`.

use std::fmt;

/// Result alias using [`CoxphError`].
pub type Result<T> = std::result::Result<T, CoxphError>;

/// Errors returned by survival estimation, linear algebra, and I/O routines.
#[derive(Debug, Clone, PartialEq)]
pub enum CoxphError {
    /// Dataset contains zero observations.
    EmptyData,
    /// Array or matrix dimensions do not match.
    DimensionMismatch {
        /// Descriptive context of the mismatch.
        context: String,
        /// Expected length or dimension.
        expected: usize,
        /// Actual length or dimension observed.
        actual: usize,
    },
    /// Non-finite (`NaN` or `±Inf`) value encountered in numeric input.
    NonFiniteValue {
        /// Field or column name where the value occurred.
        field: String,
        /// Zero-based observation or element index.
        index: usize,
    },
    /// Invalid parameter or configuration value.
    InvalidParameter {
        /// Parameter name.
        name: String,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// Dataset contains no events of the required type.
    NoEvents {
        /// Target cause or event description.
        context: String,
    },
    /// Design matrix or observed Fisher information matrix is singular or rank-deficient.
    SingularMatrix {
        /// Matrix or routine context.
        context: String,
        /// Smallest encountered pivot or diagonal element.
        min_pivot: f64,
    },
    /// Iterative optimizer (e.g., Newton-Raphson) failed to converge.
    ConvergenceFailed {
        /// Routine name.
        method: String,
        /// Number of iterations executed.
        iterations: usize,
        /// Last relative log-likelihood change or gradient norm.
        last_delta: f64,
    },
    /// Requested truncation horizon or evaluation time is out of valid support.
    InvalidHorizon {
        /// Requested horizon `tau`.
        tau: f64,
        /// Maximum observed follow-up time.
        max_time: f64,
        /// Explanation of the constraint violated.
        reason: String,
    },
    /// CSV or JSON parsing or serialization error.
    IoParse {
        /// Error message with line/field context.
        message: String,
    },
    /// Underlying standard I/O error formatted as a string.
    Io {
        /// Error description.
        message: String,
    },
    /// Functionality scaffolded in Stage 1 and pending implementation in a later stage.
    NotImplemented {
        /// Routine name.
        routine: &'static str,
    },
}

impl fmt::Display for CoxphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyData => write!(f, "input dataset is empty"),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::NonFiniteValue { field, index } => {
                write!(f, "non-finite value in {field} at index {index}")
            }
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter '{name}': {reason}")
            }
            Self::NoEvents { context } => write!(f, "no observed events in {context}"),
            Self::SingularMatrix { context, min_pivot } => write!(
                f,
                "singular or rank-deficient matrix in {context} (min pivot = {min_pivot:.3e})"
            ),
            Self::ConvergenceFailed {
                method,
                iterations,
                last_delta,
            } => write!(
                f,
                "{method} failed to converge after {iterations} iterations (last delta = {last_delta:.3e})"
            ),
            Self::InvalidHorizon {
                tau,
                max_time,
                reason,
            } => write!(
                f,
                "invalid horizon tau={tau} (max observed time={max_time}): {reason}"
            ),
            Self::IoParse { message } => write!(f, "parse error: {message}"),
            Self::Io { message } => write!(f, "I/O error: {message}"),
            Self::NotImplemented { routine } => {
                write!(f, "routine '{routine}' is not yet implemented")
            }
        }
    }
}

impl std::error::Error for CoxphError {}

impl From<std::io::Error> for CoxphError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}
