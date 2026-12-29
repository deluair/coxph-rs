# coxph-rs

**Cox Proportional Hazards, Fine-Gray Competing Risks, Kaplan-Meier & RMST in Pure Base Rust**

`coxph-rs` is a zero-dependency survival analysis and competing-risks engine written in pure base Rust (`std` only, `#![forbid(unsafe_code)]`). Across all 61 numerical parity checks on `parity.csv` (`N = 2,000`, `p = 12`) and all scale checks on `scale.csv` (`N = 100,000`, `p = 12`, 4 strata), it matches Python (`lifelines` / NumPy) and StataNow 19.5 SE to **`<= 3.001e-11`** on `parity.csv` and **`<= 6.403e-10`** on `scale.csv` log-likelihoods (`<= 5.107e-15` on coefficients)—well inside the `1e-8` target—while running **58.1×–129.9×** faster on warm stratified Cox PH fits and **17.2×–35.3×** faster on Fine-Gray competing risks on the same hardware.

## Why Pure Base Rust Matters

Clinical, health-policy, and financial-duration cohorts (`N >= 100,000`, `p >= 10`, stratified baselines, competing mortality) spend most compute inside iterative $O(N p^2)$ partial-likelihood risk-set sweeps and—when competing risks are present—naive $O(N^2)$ Fine-Gray inverse-probability-of-censoring (IPCW) summations.

`coxph-rs` removes both the algorithmic bottleneck and the dependency stack:

- **Zero external crates**: `crates/coxph-core/Cargo.toml` has an empty `[dependencies]` section; `crates/coxph-cli/Cargo.toml` depends solely on `coxph-core`. CLI argument parsing, streaming CSV I/O, JSON serialization, dense linear algebra, special functions ($\Phi$, $\Phi^{-1}$, $\chi^2$ survival), and PRNGs are implemented in `std` alone.
- **Zero ABI or BLAS drift**: compiles offline with `rustc` and `cargo` into a single reproducible binary—no `libgfortran`, OpenBLAS, LAPACK, or Python/R environment coupling in journal replication archives.
- **Memory safety and explicit errors**: `#![forbid(unsafe_code)]` across the workspace, zero `unwrap()`, `expect()`, or `panic!()` calls in library or CLI source; every validation, collinearity, or convergence failure returns `Result<T, CoxphError>`.
- **Deterministic multi-core parallelism**: uses `std::thread::scope` across strata, within large single-stratum prefix scans, and across nonparametric bootstrap replicates, reducing partial sums in fixed index order so Linux x86_64 and macOS ARM64 agree to `<= 4.441e-16` on Cox coefficients (`0.000e+00` on log-likelihoods).

---

## Live Measured Benchmarks

All figures below are populated exclusively from [`benchmarks/results.json`](benchmarks/results.json), measured at **`2026-12-29T17:56:40Z`** (primary host `b2`) on `benchmarks/data/scale.csv`:

- **Scale cohort**: `N = 100,000`, `p = 12` covariates, `4` strata, `41,772` primary events (41.77%), `23,228` competing deaths (23.23%), `35,000` right-censored (35.00%), daily clinical ties (`ceil(t * 365) / 365` years).
- **Empirical anchor**: covariates sampled from real CDC NCHS USALEEP (`20,000` census tracts across 14 states, 2010–2015) matched within state to CMS FY2024 Medicare Post-Acute Care SNF providers (`3,818` matched providers); see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md). A separate 100% real-data empirical study (`N = 871` Medicare-certified hospitals, zero simulation) is documented in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).
- **Timed workload**: stratified Cox PH (`4` strata, Efron ties, `6` Newton iterations; median of `3` warm runs plus cold CSV I/O end-to-end median), Fine & Gray (1999) IPCW competing risks (Breslow ties, `6` iterations), Kaplan-Meier with Greenwood SE/CI, and one-sample RMST at `tau = 4.328767123` years (`RMST = 3.2167255306`).

### Same-Host Head-to-Head (`N = 100,000`, `p = 12`, 4 strata)

| Host / Hardware | Engine | Cox Warm Median (ms) | Cox E2E Median (ms) | Cold I/O (ms) | Fine-Gray (ms) | Kaplan-Meier (ms) | RMST (ms) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`b2`** (AMD Ryzen 7 6800H, 16T Linux x86_64) | **Rust `coxph-cli` (16T)** | **22.07** | **83.15** | 61.08 | **38.03** | **5.37** | **0.0099** | —† |
| **`b2`** (AMD Ryzen 7 6800H, 16T Linux x86_64) | Python 3.12.3 (NumPy 2.6.0 / pandas 3.1.2 / `lifelines`) | 2,847.40 | 2,863.91 | 16.52 | 1,342.59 | 9.76 | 0.3103 | 615.47 |
| **`b2` speedup (Python / Rust)** | | **129.01×** | **34.44×** | — | **35.30×** | **1.82×** | **31.35×** | — |
| **`m4`** (Apple Silicon M4, 10T ARM64) | **Rust `coxph-cli` (10T)** | **10.84** | **42.23** | 31.38 | **18.31** | **4.58** | **0.0098** | —† |
| **`m4`** (Apple Silicon M4, 10T ARM64) | Python 3.12.13 (NumPy 2.6.0 / pandas 3.1.2 / `lifelines`) | 1,408.57 | 1,423.61 | 15.03 | 518.85 | 4.84 | 0.0740 | 759.98 |
| **`m4` speedup (Python / Rust)** | | **129.90×** | **33.71×** | — | **28.33×** | **1.06×** | **7.53×** | — |
| **`mm4`** (Mac Mini M4, 10T ARM64) | **Rust `coxph-cli` (10T)** | **13.30** | **63.83** | 50.53 | **18.97** | **4.21** | **0.0081** | —† |
| **`mm4`** (Mac Mini M4, 10T ARM64) | StataNow 19.5 SE (`stcox` / `sts` / Mata) | 773 | 1,063 | 290 | 327 | 132 | 1\* | — |
| **`mm4` speedup (StataNow / Rust)** | | **58.14×** | **16.65×** | — | **17.24×** | **31.36×** | **123.70×\*** | — |

Warm Cox run triples (`warm_runs_ms`): `b2` `[22.07, 24.68, 21.05]`, `m4` `[10.80, 10.99, 10.84]`, `mm4` `[13.30, 13.42, 13.30]`. Additional single-pass timings recorded in `benchmarks/results.json`: Schoenfeld PH (`481.13 ms` Python `b2`, `215.22 ms` Python `m4`, `346 ms` StataNow `mm4`) and Aalen-Johansen CIF (`37.14 ms` Python `b2`, `21.44 ms` Python `m4`, `48 ms` StataNow `mm4`).

### Additional Fleet Hosts & Failed/Skipped Engines

| Host / Hardware | Engine | Status in `results.json` | Cox Warm Median (ms) | Cox E2E Median (ms) | Cold I/O (ms) | Fine-Gray (ms) | Kaplan-Meier (ms) | RMST (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`ms5`** (Apple Silicon ARM64, 18T) | **Rust `coxph-cli` (18T)** | Measured (`[8.83, 8.61, 8.77]`) | **8.77** | **35.39** | 26.62 | **16.05** | **3.99** | **0.0061** |
| **`m5`** | R 4.6.2 (`r_m5`) | **`null` (`r_rc = -1`)** | — | — | — | — | — | — |
| **`m5`** | Rust (`rust_m5`) | **`null`** | — | — | — | — | — | — |

### Multi-Core Scaling (Rust Stratified Cox PH, `N = 100,000`, 4 strata)

| Host | 1-Thread Median (ms) | 1-Thread Runs (ms) | Max Threads | Multi-Thread Median (ms) | Thread Speedup |
|---|---:|---|---:|---:|---:|
| **`b2`** (AMD Ryzen 7 6800H) | 74.25 | `[74.25, 74.27, 73.06]` | 16 | **22.07** | **3.36×** |
| **`m4`** (Apple Silicon M4) | 35.20 | `[35.96, 35.20, 33.82]` | 10 | **10.84** | **3.25×** |
| **`mm4`** (Mac Mini M4) | 31.97 | `[32.20, 31.97, 31.48]` | 10 | **13.30** | **2.40×** |
| **`ms5`** (Apple Silicon ARM64) | 29.42 | `[29.79, 29.21, 29.42]` | 18 | **8.77** | **3.35×** |

> **Transparency Notes on `benchmarks/results.json`:**
> - **R 4.6.2 (`r_m5`) and `rust_m5` did not run**: `diagnostics.r_rc = -1` because staging `scale.csv` to `m5` failed (`rsync` error: `/Users/ratna/scratch/rust-econ-fleet/stage/coxph-rs/benchmarks/data/.scale.csv.*: No such file or directory`). Both entries are `null` in `benchmarks/results.json`; no R timings or parity figures are fabricated or carried over.
> - **`1*` (Stata integer-ms timer)**: Stata `timer` reports integer milliseconds, so `1 ms` on RMST reflects the `1 ms` timer floor rather than true sub-millisecond compute time.
> - **`†` (`peak_rss_mb`)**: `benchmarks/results.json` records `peak_rss_mb` only for Python (`615.47 MiB` on `b2`, `759.98 MiB` on `m4`); Rust and Stata RSS are omitted from `results.json`.

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, tie conventions, numerical linear algebra, and edge-case rules are specified in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Cox Proportional Hazards (Cox, 1972; Breslow, 1974; Efron, 1977)

For subject $i$ in stratum $s = s_i$ with covariates $x_i \in \mathbb{R}^p$, positive weight $w_i$, and optional offset $o_i$:

$$\lambda_i(t \mid x_i, s_i = s) = \lambda_{0s}(t)\exp(\eta_i), \qquad \eta_i = x_i^\top \beta + o_i.$$

Sorting each stratum once in $O(N \log N)$ by descending time (censored subjects ordered before tied events) evaluates risk-set and tied-event moments $(S^{(0)}_{s,m}, S^{(1)}_{s,m}, S^{(2)}_{s,m})$ and $(D^{(0)}_{s,m}, D^{(1)}_{s,m}, D^{(2)}_{s,m})$ in a single $O(N p^2)$ prefix-sum sweep per Newton-Raphson iteration:

- **Breslow (1974):**
  $$\ell_s^{\text{Breslow}}(\beta) = \sum_{m=1}^{M_s}\left[\sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - W_{s,m}\ln S^{(0)}_{s,m}(\beta)\right].$$
- **Efron (1977):** with $\phi_\ell = \ell / d_{s,m}$, $\bar{w}_{s,m} = W_{s,m} / d_{s,m}$, and $A^{(q)}_{s,m,\ell} = S^{(q)}_{s,m} - \phi_\ell D^{(q)}_{s,m}$,
  $$\ell_s^{\text{Efron}}(\beta) = \sum_{m=1}^{M_s}\left[\sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - \bar{w}_{s,m}\sum_{\ell=0}^{d_{s,m}-1}\ln A^{(0)}_{s,m,\ell}(\beta)\right].$$

Covariates are standardized via Welford's one-pass algorithm and linear predictors are shifted per stratum before exponentiation to prevent overflow/underflow. Post-estimation outputs include:
- Model-based covariance $\mathcal{I}(\hat{\beta})^{-1}$ and **Lin & Wei (1989)** robust sandwich covariance $\mathcal{I}(\hat{\beta})^{-1}\left(\sum_{i=1}^N w_i^2 u_i u_i^\top\right)\mathcal{I}(\hat{\beta})^{-1}$.
- Global LRT, Wald, and Score $\chi^2_p$ tests, hazard ratios with Wald CIs, and per-stratum Breslow/Efron baseline cumulative hazards $\hat{H}_{0s}(t)$.
- Harrell's concordance index ($C$-index) computed in $O(N \log N)$ via a Fenwick tree over rank-compressed linear predictors.

### 2. Fine & Gray (1999) Competing Risks

With cause indicator $\varepsilon_i \in \{0, 1, \dots, K\}$ and target cause $k^*$, the subdistribution hazard is:

$$\bar{\lambda}_{k^*}(t \mid x_i) = -\frac{d}{dt}\ln\bigl(1 - F_{k^*}(t \mid x_i)\bigr) = \bar{\lambda}_{0,k^*}(t)\exp(x_i^\top\beta).$$

Subjects failing from a competing cause ($\varepsilon_j \notin \{0, k^*\}$) remain in the subdistribution risk set weighted by IPCW $w_j(t_m) = \hat{G}(t_m^-)/\hat{G}(T_j^-)$, where $\hat{G}(t)$ is the reverse Kaplan-Meier censoring survival curve. Factorizing $w_j(t_m)e^{\eta_j} = \hat{G}(t_m^-)\cdot e^{\eta_j}/\hat{G}(T_j^-)$ yields an exact **$O(N \log N + N p^2)$** dual-sweep evaluation (Kawaguchi et al., 2020):

$$\widetilde{S}^{(q)}(t_m; \beta) = S^{(q)}_{\text{active}}(t_m; \beta) + \hat{G}(t_m^-) S^{(q)}_{\text{comp}}(t_m; \beta), \qquad q \in \{0, 1, 2\},$$

and the Fine & Gray (1999, Section 4) asymptotic sandwich covariance accounting for $\hat{G}(t)$ estimation uncertainty in **$O(N p)$**:

$$\widehat{\operatorname{Var}}_{\text{FG}}(\hat{\beta}) = \Omega(\hat{\beta})^{-1}\left(\sum_{i=1}^N (\hat{\eta}_i + \hat{\psi}_i)(\hat{\eta}_i + \hat{\psi}_i)^\top\right)\Omega(\hat{\beta})^{-1}.$$

### 3. Nonparametric Survival & Competing Risks

- **Kaplan-Meier (1958):** $\hat{S}(t) = \prod_{t_m \le t}(1 - d_m / Y(t_m))$ accumulated via `ln_1p`, Greenwood variance, and `log` / `log-log` / `plain` CIs.
- **Nelson-Aalen (1972; 1978):** $\hat{H}(t) = \sum_{t_m \le t} d_m / Y(t_m)$ with Aalen variance $\sum_{t_m \le t} d_m / Y(t_m)^2$.
- **Aalen-Johansen (1978) CIF:** $\hat{F}_k(t) = \sum_{t_m \le t}\hat{S}_{\text{all}}(t_m^-) d_{mk} / Y(t_m)$ with exact $O(M)$ prefix-sum Aalen variance and Choudhury (2002) log-log CIs.

### 4. Schoenfeld Residuals & Proportionality Tests (Grambsch & Therneau, 1994)

Unscaled residuals $r_i = x_i - \bar{x}_{s,m}(\hat{\beta})$ and scaled residuals $r_i^* = \hat{\beta} + D\mathcal{I}(\hat{\beta})^{-1}r_i$ are tested against centered transformed event times $\tilde{g}_k = g(t_k) - \bar{g}$ (`km`, `identity`, `log`, or `rank`). Using the exact Schur-complement score-test information:

$$I_g = \sum_{k=1}^D \tilde{g}_k^2 V_k - \left(\sum_{k=1}^D \tilde{g}_k V_k\right)\mathcal{I}(\hat{\beta})^{-1}\left(\sum_{k=1}^D \tilde{g}_k V_k\right),$$

the global test is $T_{\text{global}} = u_g^\top I_g^{-1} u_g \sim \chi^2_p$ and each covariate test is $T_j = u_{g,j}^2 / (I_g)_{jj} \sim \chi^2_1$, matching `survival::cox.zph` v3+.

### 5. Restricted Mean Survival Time (Irwin, 1949; Zhao et al., 2016)

For truncation horizon $\tau > 0$ with event times $0 = t_0 < t_1 < \dots < t_L < t_{L+1} = \tau$:

$$\widehat{\operatorname{RMST}}(\tau) = \sum_{\ell=0}^L \hat{S}(t_\ell)(t_{\ell+1} - t_\ell), \qquad \widehat{\operatorname{Var}}\!\left(\widehat{\operatorname{RMST}}(\tau)\right) = \sum_{k=1}^L \frac{d_k}{Y(t_k)\bigl(Y(t_k) - d_k\bigr)} A_k^2,$$

where $A_k = \int_{t_k}^\tau \hat{S}(t)\,dt$. Also computes RMTL ($\tau - \text{RMST}$) and two-sample difference and log-ratio Wald tests.

### 6. Parallel Nonparametric Bootstrap

Deterministic pairs bootstrap for Cox PH and RMST via `std::thread::scope` with thread-count-invariant per-replicate PRNG streams (`bootstrap_coxph`, `bootstrap_rmst`).

### Complexity Summary

| Estimator / Routine | Preprocessing | Per Iteration / Evaluation | Memory |
|---|---|---|---|
| Kaplan-Meier / Nelson-Aalen | $O(N \log N)$ | $O(N)$ | $O(N)$ |
| Aalen-Johansen CIF + Variance | $O(N \log N)$ | $O(N + M)$ | $O(N + M)$ |
| Cox PH (Breslow / Efron, $S$ strata) | $O(N \log N)$ | $O(N p^2 + p^3)$ | $O(N p + p^2)$ |
| Harrell's Concordance ($C$-index) | $O(N \log N)$ | $O(N \log N)$ | $O(N)$ |
| Fine-Gray Subdistribution MLE | $O(N \log N)$ | $O(N p^2 + p^3)$ | $O(N p + p^2)$ |
| Fine-Gray Asymptotic Variance | $O(N \log N)$ | $O(N p + p^3)$ | $O(N p + p^2)$ |
| Schoenfeld Residuals & PH Tests | $O(N \log N)$ | $O(D p^2 + p^3)$ | $O(D p + p^2)$ |
| RMST + Greenwood Variance | $O(N \log N)$ | $O(N)$ | $O(N)$ |

### Academic References

- **Cox, D. R. (1972).** Regression models and life-tables (with discussion). *Journal of the Royal Statistical Society: Series B (Methodological)*, 34(2), 187–220.
- **Breslow, N. (1974).** Covariance analysis of censored survival data. *Biometrics*, 30(1), 89–99.
- **Efron, B. (1977).** The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association*, 72(359), 557–565.
- **Fine, J. P., & Gray, R. J. (1999).** A proportional hazards model for the subdistribution of a competing risk. *Journal of the American Statistical Association*, 94(446), 496–509.
- **Grambsch, P. M., & Therneau, T. M. (1994).** Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526.
- **Kaplan, E. L., & Meier, P. (1958).** Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481.
- **Nelson, W. (1972).** Theory and applications of hazard plotting for censored failure data. *Technometrics*, 14(4), 945–966.
- **Aalen, O. O. (1978).** Nonparametric inference for a family of counting processes. *The Annals of Statistics*, 6(4), 701–726.
- **Aalen, O. O., & Johansen, S. (1978).** An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5(3), 141–150.
- **Lin, D. Y., & Wei, L. J. (1989).** The robust inference for the Cox proportional hazards model. *Journal of the American Statistical Association*, 84(408), 1074–1078.
- **Irwin, J. O. (1949).** The standard error of an estimate of expectation of life, with special reference to expectation of tumourless life in experiments with mice. *Journal of Hygiene*, 47(2), 188–189.
- **Zhao, L., Claggett, B., Tian, L., Uno, H., Pfeffer, M. A., Solomon, S. D., Trippa, L., & Wei, L. J. (2016).** On the restricted mean survival time curve in survival analysis. *Biometrics*, 72(1), 215–221.
- **Kawaguchi, E. S., Shen, J. I., Li, G., & Suchard, M. A. (2020).** A fast and scalable implementation method for competing risks data with the R package `fastcmprsk`. *BMC Medical Research Methodology*, 20, 90.

---

## Quick Start

### Build from Source (Zero Dependencies)

Requires only `rustc` and `cargo` (Rust edition 2021):

```bash
cargo build --release
```

### CLI Commands

```bash
# Self-contained synthetic clinical cohort (Cox, Fine-Gray, KM, RMST, Schoenfeld)
./target/release/coxph-cli demo

# Estimate Cox PH (with Lin-Wei robust SE), Fine-Gray, and RMST on a CSV
./target/release/coxph-cli estimate \
  --input benchmarks/data/parity.csv \
  --ties efron \
  --robust \
  --model all \
  --output out.json

# Fine-Gray only, or add parallel nonparametric bootstrap
./target/release/coxph-cli estimate --input benchmarks/data/parity.csv --model fine-gray --threads 4
./target/release/coxph-cli estimate --input benchmarks/data/parity.csv --bootstrap 200 --threads 4

# Full parity suite (Cox Efron/Breslow/Stratified, Schoenfeld, KM, NA, RMST, Fine-Gray, AJ CIF)
./target/release/coxph-cli parity --input benchmarks/data/parity.csv --output parity_out.json

# Cold + warm benchmark reporting median ms and key parameter estimates
./target/release/coxph-cli bench --input benchmarks/data/scale.csv --runs 3 --output bench_out.json
```

Additional specialized subcommands: `cox`, `fine-gray`, `km`, `cif`, `rmst`, `zph`, `info`. Run `./target/release/coxph-cli --help` for all flags.

### Rust Library API

```rust
use coxph_core::{
    fit_coxph, fit_fine_gray, kaplan_meier, rmst_from_km, schoenfeld_test,
    CompetingRisksData, CoxConfig, FineGrayConfig, Matrix, NonparametricConfig,
    Result, RmstConfig, SchoenfeldTransform, SurvivalData, TieHandling,
};

fn run_analysis(
    times: Vec<f64>,
    events: Vec<bool>,
    status: Vec<u8>,
    strata: Vec<usize>,
    x: Matrix,
    names: Vec<String>,
    tau: f64,
) -> Result<()> {
    let surv = SurvivalData::with_covariates(times.clone(), events, x.clone(), Some(names.clone()))?
        .with_strata(strata)?;

    let cox_cfg = CoxConfig {
        ties: TieHandling::Efron,
        compute_robust_se: true,
        compute_concordance: true,
        ..CoxConfig::default()
    };
    let cox = fit_coxph(&surv, &cox_cfg)?;
    let zph = schoenfeld_test(&surv, &cox, SchoenfeldTransform::Km)?;

    let km = kaplan_meier(&surv, &NonparametricConfig::default())?;
    let rmst = rmst_from_km(&km, &RmstConfig::new(tau))?;

    let cr = CompetingRisksData::with_covariates(times, status, x, Some(names))?;
    let fg = fit_fine_gray(&cr, &FineGrayConfig::default())?;

    println!("Cox log-lik: {:.6}, C-index: {:?}", cox.log_likelihood, cox.concordance);
    println!("Global PH test: chi2={:.4}, p={:.4}", zph.global_test.statistic, zph.global_test.p_value);
    println!("RMST(tau={tau:.3}): {:.4} (SE {:.4})", rmst.rmst, rmst.std_err);
    println!("Fine-Gray log-lik: {:.6}, iters: {}", fg.log_likelihood, fg.iterations);
    Ok(())
}
```

### Zero-Extra-Crate Wrappers & Worked Examples

Once `coxph-cli` is built (`cargo build --release`), researchers can also invoke the compiled binary from Python, R, or Stata with zero extra Rust crates:

- **Python**: [`wrappers/python/coxph_py.py`](wrappers/python/coxph_py.py) (`fit_cox`, `fit_fine_gray`, `kaplan_meier`, `rmst`, `schoenfeld_test` with doctests and standalone demo).
- **R**: [`wrappers/r/coxph.R`](wrappers/r/coxph.R) (`coxph_fit`, `coxph_fine_gray`, `coxph_km`, `coxph_cif`, `coxph_rmst`, `coxph_zph` returning tidy S3 `data.frame` tables).
- **Stata**: [`wrappers/stata/coxph.ado`](wrappers/stata/coxph.ado) (zero SSC dependencies; posts to `e()` and `r()`).
- **Worked PhD & Real-Data Replications**: [`examples/phd_replication.rs`](examples/phd_replication.rs) (Monte Carlo size/power + LaTeX tables; `cargo run --release --example phd_replication`, detailed in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md)) and [`examples/real_data_analysis.py`](examples/real_data_analysis.py) (871 Medicare-certified hospitals from CMS POS, detailed in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md)).

---

## Numerical Parity & Verification

All tolerances below are `max_abs_diff` computed directly from [`benchmarks/results.json`](benchmarks/results.json) against the `1e-8` parity target.

### `parity.csv` (`N = 2,000`, `p = 12`, 830 primary events, 470 competing, 700 censored — 61 checks per engine)

| Estimator / Metric | vs Python (`b2`) | vs Python (`m4`) | vs StataNow 19.5 SE (`mm4`) | vs R 4.6.2 (`m5`) |
|---|---:|---:|---:|---:|
| Cox Efron `coefficients` | `3.997e-15` | `4.885e-15` | `1.776e-15` | — (`null`) |
| Cox Efron `std_errors` | `8.882e-16` | `6.661e-16` | `5.329e-15` | — (`null`) |
| Cox Efron `robust_std_errors` | `7.772e-16` | `1.332e-15` | `9.104e-15` | — (`null`) |
| Cox Efron `log_likelihood` | `2.728e-12` | `2.728e-12` | `9.095e-12` | — (`null`) |
| Cox Breslow `coefficients` | `2.864e-14` | `2.580e-13` | `1.110e-15` | — (`null`) |
| Cox Stratified (4 strata) `coefficients` | `4.441e-16` | `8.882e-16` | `4.885e-15` | — (`null`) |
| Fine-Gray `coefficients` | `1.288e-14` | `1.199e-14` | `1.998e-14` | — (`null`) |
| Fine-Gray sandwich `std_errors` | `3.109e-15` | `1.776e-15` | `2.442e-15` | — (`null`) |
| Schoenfeld global `chi2` | `2.434e-13` | `2.416e-13` | `7.461e-14` | — (`null`) |
| Kaplan-Meier `survival` | `5.773e-15` | `5.773e-15` | `7.772e-16` | — (`null`) |
| Aalen-Johansen `cif` | `6.661e-16` | `6.661e-16` | `7.216e-16` | — (`null`) |
| RMST (`tau = 4.328767123`, `3.2260370770`) | `4.441e-15` | `4.441e-15` | `1.776e-15` | — (`null`) |
| **Worst across all 61 numeric checks** | **`2.751e-11`** (`score.stat`) | **`2.751e-11`** (`score.stat`) | **`3.001e-11`** (`score.stat`) | — (`null`) |

### `scale.csv` (`N = 100,000`, `p = 12`, 4 strata) & Cross-Architecture Determinism

| Metric | vs Python (`b2`) | vs Python (`m4`) | vs StataNow 19.5 SE (`mm4`) | Rust x86_64 (`b2`) vs ARM64 (`mm4` / `m4` / `ms5`) |
|---|---:|---:|---:|---:|
| Stratified Cox `coefficients` | `1.998e-15` | `1.776e-15` | `5.107e-15` | `<= 4.441e-16` |
| Stratified Cox `std_errors` | `2.220e-16` | `2.776e-16` | `6.106e-16` | `<= 6.939e-18` |
| Stratified Cox `log_likelihood` (`-377,732.48`) | `1.746e-10` | `1.746e-10` | `6.403e-10` | `0.000e+00` |
| Fine-Gray `coefficients` | `3.331e-14` | `3.397e-14` | `3.042e-14` | `<= 6.661e-16` |
| Fine-Gray sandwich `std_errors` | `1.971e-15` | `4.718e-16` | `1.554e-15` | `<= 2.082e-17` |
| Fine-Gray `log_likelihood` (`-451,819.02`) | `3.492e-10` | `3.492e-10` | `3.492e-10` | `0.000e+00` |
| RMST (`tau = 4.328767123`, `3.2167255306`) | `3.597e-14` | `3.775e-14` | `1.776e-15` | `0.000e+00` |

*Note: At `log_likelihood ≈ -377,732.48`, an absolute difference of `6.403e-10` corresponds to a relative difference of `~1.7e-15` (a few IEEE-754 ULPs). For Stata's `cox_stratified.log_likelihood_null` (`-383,429.02`), `max_abs_diff = 2.852e-9` (`~7.4e-15` relative).*

### Local CI & Parity Oracle

CI is 100% local (zero `.github/workflows/` files). Run the full verification suite via:

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` checks:
1. Zero `.github/workflows/` files exist.
2. `cargo fmt --all -- --check` passes.
3. `cargo clippy --workspace --all-targets -- -D warnings` passes.
4. `cargo test --workspace --release` passes (`59` tests: `7` CLI, `16` core verification, `36` integration).

To run the Python parity oracle independently (requires `numpy`, `pandas`, `scipy`, `lifelines`, `statsmodels`, and generated `benchmarks/data/*.csv`):

```bash
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where margins narrow**: largest speedups appear inside iterative $O(N p^2)$ Newton-Raphson loops (**129.0×–129.9×** vs Python `lifelines` and **58.1×** vs StataNow 19.5 SE on warm stratified Cox PH; **17.2×–35.3×** on Fine-Gray IPCW). On single-pass Kaplan-Meier (`N = 100,000`), `lifelines`/NumPy already delegates sorting and cumulative sums to C, so Rust's lead narrows to **1.06×–1.82×** vs Python (while staying **31.4×** faster than StataNow).
- **CSV I/O share of end-to-end latency**: because the zero-dependency CSV reader is single-threaded, cold file parsing accounts for **73.5%–79.2%** of end-to-end Cox latency on `scale.csv` (`61.08 ms` of `83.15 ms` on `b2`, `31.38 ms` of `42.23 ms` on `m4`, `50.53 ms` of `63.83 ms` on `mm4`, `26.62 ms` of `35.39 ms` on `ms5`). This pulls end-to-end speedups to **33.7×–34.4×** vs Python and **16.7×** vs StataNow.
- **Single-core vs. multi-core scaling**: `std::thread::scope` achieves **2.40×–3.36×** speedup on `scale.csv` (`74.25 ms` → `22.07 ms` at 16T on `b2`; `35.20 ms` → `10.84 ms` at 10T on `m4`; `31.97 ms` → `13.30 ms` at 10T on `mm4`; `29.42 ms` → `8.77 ms` at 18T on `ms5`), bounded by memory bandwidth, per-iteration barrier synchronization, and Cholesky solve overhead. For small cohorts (`N <= 2,000`), pass `--threads 1` to avoid thread-pool spawn overhead.
- **Model scope limits**: right-censored data only. Counting-process `(start, stop]` intervals (left truncation / time-varying covariates), frailty/random-effects terms, penalized splines, and exact conditional-logistic tie handling are not implemented. Fine-Gray uses a single unstratified censoring survival curve $\hat{G}(t)$ (matching `cmprsk::crr`), not stratum-specific $\hat{G}_s(t)$.
- **Numerical edge cases**: monotone likelihood (complete separation) and collinear/constant covariates are caught via step-halving and Cholesky/pivoted singular checks and return typed `CoxphError` variants rather than `Inf`/`NaN`.
- **Benchmark completeness caveats**: `r_m5` and `rust_m5` are `null` in [`benchmarks/results.json`](benchmarks/results.json) due to the `m5` staging error noted above; Stata's `timer` rounds RMST to `1 ms` integer resolution. Full adversarial audit notes are in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Repository Layout

```text
coxph-rs/
├── Cargo.toml                  # Workspace config (release: opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── coxph-core/             # Zero-dependency survival & competing-risks library
│   │   ├── Cargo.toml          # [dependencies] empty
│   │   ├── src/                # cox, fine_gray, nonparametric, schoenfeld, rmst, bootstrap, linalg, stats, io, data, rng, error
│   │   └── tests/              # core_verification.rs (16), integration_tests.rs (36)
│   └── coxph-cli/              # Zero-dependency CLI (depends only on coxph-core)
│       ├── src/main.rs
│       └── tests/cli_tests.rs  # 7 end-to-end CLI tests
├── benchmarks/
│   ├── generate_data.py        # Anchors cohorts to CDC USALEEP & CMS FY2024 SNF distributions
│   ├── bench_python.py         # Python oracle (lifelines / statsmodels / NumPy / SciPy)
│   ├── bench_r.R               # R 4.6.2 oracle (survival / data.table)
│   ├── bench_stata.do          # StataNow 19.5 SE oracle (stcox / sts / Mata)
│   ├── compare_parity.py       # Automated 1e-8 cross-language parity check
│   └── results.json            # Live fleet measurements & parity data
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical specification
│   ├── DATA_PROVENANCE.md      # Empirical source documentation (CDC USALEEP + CMS SNF)
│   ├── AUDIT_REPORT.md         # Adversarial Reviewer 2 audit & defect fixes
│   ├── PHD_GUIDE.md            # PhD econometrics & empirical finance practitioner guide
│   └── EMPIRICAL_RESULTS.md    # Real-data Medicare POS hospital survival replication (N = 871)
├── examples/
│   ├── phd_replication.rs      # Monte Carlo power/size & LaTeX table generator
│   └── real_data_analysis.py   # CMS POS hospital survival pipeline via coxph-cli
├── wrappers/
│   ├── python/coxph_py.py      # Stdlib + NumPy wrapper with doctests & demo
│   ├── r/coxph.R               # R wrapper (data.table::fwrite + tidy S3/data.frame output)
│   └── stata/coxph.ado         # Stata .ado command (CSV + shell + Mata JSON -> e()/r())
└── scripts/
    └── verify.sh               # Local CI gate (no .github/workflows/)
```

## License

MIT — see [`LICENSE`](LICENSE).
