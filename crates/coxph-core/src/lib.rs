//! # `coxph-core`
//!
//! Pure base Rust survival analysis and competing-risks library with **zero external dependencies**.
//!
//! ## Included Estimators
//! - **Nonparametric survival & competing risks** ([`nonparametric`]):
//!   Kaplan-Meier survival curves with Greenwood variance, Nelson-Aalen cumulative hazard,
//!   and Aalen-Johansen Cumulative Incidence Function (CIF).
//! - **Cox Proportional Hazards** ([`cox`]):
//!   Cox (1972) partial likelihood MLE via Newton-Raphson with exact Breslow (1974) and
//!   Efron (1977) tie handling, stratified baselines, $O(N \log N)$ risk-set prefix sums,
//!   Lin-Wei robust sandwich covariance, and Harrell's concordance index.
//! - **Fine & Gray Competing Risks** ([`fine_gray`]):
//!   Fine & Gray (1999) subdistribution hazards regression with exact IPCW censoring weights
//!   and asymptotic variance accounting for censoring-distribution estimation uncertainty.
//! - **Schoenfeld Diagnostics** ([`schoenfeld`]):
//!   Unscaled/scaled Schoenfeld residuals and Grambsch & Therneau (1994) global and
//!   per-covariate proportional hazards tests.
//! - **Restricted Mean Survival Time** ([`mod@rmst`]):
//!   One-sample RMST/RMTL with Greenwood variance and two-sample difference/ratio inference.
//! - **Parallel Nonparametric Bootstrap** ([`bootstrap`]):
//!   Deterministic multi-threaded Cox PH and RMST bootstrap inference via `std::thread::scope`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bootstrap;
pub mod cox;
pub mod data;
pub mod error;
pub mod fine_gray;
pub mod io;
pub mod linalg;
pub mod nonparametric;
pub mod rmst;
pub mod rng;
pub mod schoenfeld;
pub mod stats;

pub use bootstrap::{
    bootstrap_coxph, bootstrap_rmst, BootstrapConfig, CoxBootstrapResult, RmstBootstrapResult,
};
pub use cox::{fit_coxph, BaselineHazardStratum, ChiSquareTest, CoxConfig, CoxFit, TieHandling};
pub use data::{CompetingRisksData, SurvivalData};
pub use error::{CoxphError, Result};
pub use fine_gray::{fit_fine_gray, FineGrayConfig, FineGrayFit};
pub use linalg::Matrix;
pub use nonparametric::{
    aalen_johansen_cif, kaplan_meier, nelson_aalen, AalenJohansenCif, ConfidenceTransform,
    KaplanMeierCurve, NelsonAalenCurve, NonparametricConfig,
};
pub use rmst::{rmst, rmst_compare, rmst_from_km, RmstComparison, RmstConfig, RmstResult};
pub use rng::Rng;
pub use schoenfeld::{schoenfeld_test, CovariatePhTest, SchoenfeldTestResult, SchoenfeldTransform};
