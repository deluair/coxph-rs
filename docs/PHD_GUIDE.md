# PhD Econometrics & Empirical Finance Guide — `coxph-rs`

A practitioner's guide to survival analysis, competing risks, identification, diagnostics, and reproducible migration using `coxph-rs` (pure base Rust, zero external dependencies, `#![forbid(unsafe_code)]`).

All estimating equations match [`docs/MATH_SPEC.md`](MATH_SPEC.md). All worked numbers below come verbatim from running `cargo run --release --example phd_replication` (`0.563 s` on a 16-thread release build).

---

## 1. Research Use Cases & Why `coxph-rs`

Duration and competing-risks models appear across empirical economics, finance, and health policy:

| Field | Primary Event ($\varepsilon = 1$) | Competing Risk ($\varepsilon = 2$) | Typical Cohort Scale |
|---|---|---|---|
| Corporate finance | Bankruptcy / Chapter 11 default | M&A acquisition or voluntary delisting | 10k–200k firm-quarters |
| Household finance | Mortgage 90+ DPD default | Voluntary prepayment / refinance | 100k–5M loans |
| Labor economics | Exit to formal employment | Exit out of labor force / recall | 20k–500k unemployment spells |
| Health economics | Hospital readmission | Out-of-hospital mortality | 50k–2M Medicare episodes |
| Sovereign / macro | Debt restructuring / currency crisis | Regime change / program graduation | 1k–10k country-months |

**Why replicate in `coxph-rs`:**
- **Zero dependency drift:** `crates/coxph-core/Cargo.toml` has an empty `[dependencies]` table; no BLAS/LAPACK, `libgfortran`, or Python/R ABI rot across journal replication archives.
- **Verified cross-language parity:** worst `max_abs_diff <= 3.01e-11` across 67 checks on `parity.csv` (`N = 2,000`, `p = 12`) and `<= 1.22e-9` on `scale.csv` (`N = 100,000`, `p = 12`, 4 strata) against Python (`lifelines`/NumPy), R 4.6.2 (`survival`), and StataNow 19.5 SE ([`benchmarks/results.json`](../benchmarks/results.json)).
- **Deterministic multi-core execution:** `std::thread::scope` reductions occur in fixed index order; x86_64 and ARM64 agree to `<= 2.220e-16` on regression coefficients.
- **Speed for Monte Carlo & bootstrap:** **22.9×–48.3×** faster warm stratified Cox PH fits than Python and StataNow at `N = 100,000` (see [`README.md`](../README.md)).

---

## 2. Exact Estimating Equations & Statistical Properties

Let subject $i \in \{1, \dots, N\}$ have observed time $T_i = \min(T_i^*, C_i)$, event indicator $\delta_i \in \{0, 1\}$ (or competing-risks cause $\varepsilon_i \in \{0, 1, \dots, K\}$ with $0$ = right-censored), covariates $x_i \in \mathbb{R}^p$, optional stratum $s_i \in \{0, \dots, S-1\}$, positive weight $w_i > 0$, and optional offset $o_i$.

### 2.1 Stratified Cox Proportional Hazards (Cox, 1972)

$$\lambda_i(t \mid x_i, s_i = s) = \lambda_{0s}(t)\exp(\eta_i), \qquad \eta_i = x_i^\top \beta + o_i.$$

Each stratum $s$ absorbs an arbitrary nonparametric baseline hazard $\lambda_{0s}(t)$—the duration-model analog of a fixed effect—without requiring $\lambda_{0s}(t)$ to be specified. Letting $\mathcal{D}_{s,m}$ be the set of $d_{s,m}$ tied failures at $t_{s,m}$, $W_{s,m} = \sum_{i \in \mathcal{D}_{s,m}} w_i$, and $(S^{(q)}_{s,m}, D^{(q)}_{s,m})$ be the risk-set and tied-event weighted moments ($q \in \{0,1,2\}$):

- **Breslow (1974):**
  $$\ell_s^{\text{Breslow}}(\beta) = \sum_{m=1}^{M_s}\left[\sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - W_{s,m}\ln S^{(0)}_{s,m}(\beta)\right].$$
- **Efron (1977, default in `coxph-rs`):** with $\bar{w}_{s,m} = W_{s,m}/d_{s,m}$, $\phi_\ell = \ell / d_{s,m}$, and $A^{(q)}_{s,m,\ell} = S^{(q)}_{s,m} - \phi_\ell D^{(q)}_{s,m}$,
  $$\ell_s^{\text{Efron}}(\beta) = \sum_{m=1}^{M_s}\left[\sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - \bar{w}_{s,m}\sum_{\ell=0}^{d_{s,m}-1}\ln A^{(0)}_{s,m,\ell}(\beta)\right].$$

**Variance estimators:**
- **Model-based:** $\widehat{V}_{\text{model}} = \mathcal{I}(\hat{\beta})^{-1}$, where $\mathcal{I}(\beta) = -\nabla^2 \ell(\beta)$.
- **Lin & Wei (1989) robust sandwich:**
  $$\widehat{V}_{\text{robust}} = \mathcal{I}(\hat{\beta})^{-1}\left(\sum_{i=1}^N w_i^2 u_i(\hat{\beta}) u_i(\hat{\beta})^\top\right)\mathcal{I}(\hat{\beta})^{-1},$$
  where $u_i(\hat{\beta}) \in \mathbb{R}^p$ is subject $i$'s score residual.

> **Stata scaling note:** Stata's `stcox ..., vce(robust)` multiplies the sandwich matrix by the small-sample factor $N/(N-1)$. `coxph-rs` (matching R `survival::coxph` and `docs/MATH_SPEC.md`) omits $N/(N-1)$.

**Baseline cumulative hazard & global tests:**
- Breslow: $\hat{H}_{0s}(t) = \sum_{t_{s,m} \le t} W_{s,m}/S^{(0)}_{s,m}(\hat{\beta})$ (and Efron analog using $\bar{w}_{s,m}\sum_\ell 1/A^{(0)}_{s,m,\ell}$).
- Global $\chi^2_p$ tests: $\text{LRT} = 2(\ell(\hat{\beta}) - \ell(0))$, $\text{Wald} = \hat{\beta}^\top \widehat{V}^{-1}\hat{\beta}$, and $\text{Score} = U(0)^\top \mathcal{I}(0)^{-1} U(0)$.
- **Harrell's $C$-index:** fraction of comparable pairs with concordant risk ordering (ties weighted $1/2$), computed in $O(N \log N)$ via a Fenwick tree.

### 2.2 Cause-Specific Hazard vs. Fine & Gray (1999) Subdistribution Hazard

In competing risks ($\varepsilon_i \in \{0, 1, \dots, K\}$), researchers choose between two distinct estimands:

1. **Cause-Specific Hazard (CSH)** — fit via `fit_coxph` treating competing events ($\varepsilon_i \notin \{0, k^*\}$) as censored:
   $$\lambda_{k^*}(t \mid x_i) = \lim_{\Delta t \to 0}\frac{P(t \le T^* < t + \Delta t, \varepsilon = k^* \mid T^* \ge t, x_i)}{\Delta t}.$$
   Best for **etiologic / behavioral mechanisms** (how $x_i$ shifts the instantaneous exit rate into cause $k^*$ among those still event-free).
2. **Subdistribution Hazard (SDH)** — fit via `fit_fine_gray` (Fine & Gray, 1999):
   $$\bar{\lambda}_{k^*}(t \mid x_i) = -\frac{d}{dt}\ln\bigl(1 - F_{k^*}(t \mid x_i)\bigr) = \bar{\lambda}_{0, k^*}(t)\exp(x_i^\top \beta).$$
   Best for **cumulative incidence prediction and policy incidence** ($F_{k^*}(t \mid x)$ is monotonically mapped to $\exp(x^\top\beta)$).

Subjects failing from a competing cause remain in the subdistribution risk set weighted by IPCW:
$$w_j(t_m) = \frac{\hat{G}(t_m^-)}{\hat{G}(T_j^-)},$$
where $\hat{G}(t)$ is the reverse Kaplan-Meier estimator for censoring ($\delta_i^C = \mathbb{1}(\varepsilon_i = 0)$). Factorizing $w_j(t_m)e^{\eta_j} = \hat{G}(t_m^-)\cdot e^{\eta_j}/\hat{G}(T_j^-)$ yields an exact $O(N \log N + N p^2)$ dual-sweep evaluation:
$$\widetilde{S}^{(q)}(t_m; \beta) = S^{(q)}_{\text{active}}(t_m; \beta) + \hat{G}(t_m^-) S^{(q)}_{\text{comp}}(t_m; \beta).$$

Because $\hat{G}(t)$ is estimated, naive inverse information $\Omega(\hat{\beta})^{-1}$ omits censoring-estimation uncertainty. `coxph-rs` computes the exact Fine & Gray (1999, eq. 9) asymptotic sandwich covariance in $O(N p)$:
$$\widehat{\operatorname{Var}}_{\text{FG}}(\hat{\beta}) = \Omega(\hat{\beta})^{-1}\left(\sum_{i=1}^N (\hat{\eta}_i + \hat{\psi}_i)(\hat{\eta}_i + \hat{\psi}_i)^\top\right)\Omega(\hat{\beta})^{-1},$$
where $\hat{\psi}_i$ is the censoring-martingale influence term with exact discrete-tie derivative $+\frac{1}{1 - h_r^C} q(u)$.

### 2.3 Nonparametric Curves & RMST

- **Kaplan-Meier (1958):** $\hat{S}(t) = \prod_{t_m \le t}(1 - d_m / Y(t_m))$ with Greenwood SE and `log`, `loglog`, or `plain` CIs.
- **Nelson-Aalen (1972; 1978):** $\hat{H}(t) = \sum_{t_m \le t} d_m / Y(t_m)$ with Aalen variance $\sum_{t_m \le t} d_m / Y(t_m)^2$.
- **Aalen-Johansen (1978) CIF:** $\hat{F}_k(t) = \sum_{t_m \le t}\hat{S}_{\text{all}}(t_m^-) d_{mk}/Y(t_m)$, satisfying $\sum_{k=1}^K \hat{F}_k(t) + \hat{S}_{\text{all}}(t) = 1$ identically, with exact $O(M)$ prefix-sum Aalen variance and Choudhury (2002) log-log CIs.
- **Restricted Mean Survival Time (Irwin, 1949; Zhao et al., 2016):**
  $$\widehat{\operatorname{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt, \qquad \widehat{\operatorname{Var}}\!\left(\widehat{\operatorname{RMST}}(\tau)\right) = \sum_{k=1}^L \frac{d_k}{Y(t_k)\bigl(Y(t_k) - d_k\bigr)} A_k^2,$$
  with $A_k = \int_{t_k}^\tau \hat{S}(t)\,dt$, $\widehat{\operatorname{RMTL}}(\tau) = \tau - \widehat{\operatorname{RMST}}(\tau)$, and two-sample difference ($\hat{\Delta}$) and log-ratio ($\hat{R}$) Wald tests.

### 2.4 Schoenfeld Residuals & Grambsch-Therneau (1994) PH Tests

Let $r_i = x_i - \bar{x}_{s,m}(\hat{\beta})$ be the unscaled residual and $r_i^* = \hat{\beta} + D\mathcal{I}(\hat{\beta})^{-1}r_i$ the scaled residual. For centered transformed event times $\tilde{g}_k = g(t_k) - \bar{g}$ (`km`: $1 - \hat{S}_{\text{KM}}(t^-)$, `identity`: $t$, `log`: $\ln t$, or `rank`):
$$u_g = \sum_{k=1}^D \tilde{g}_k r_k, \qquad I_g = \sum_{k=1}^D \tilde{g}_k^2 V_k - \left(\sum_{k=1}^D \tilde{g}_k V_k\right)\mathcal{I}(\hat{\beta})^{-1}\left(\sum_{k=1}^D \tilde{g}_k V_k\right).$$
The exact score tests (matching `survival::cox.zph` v3+) are $T_{\text{global}} = u_g^\top I_g^{-1} u_g \sim \chi^2_p$ and $T_j = u_{g,j}^2 / (I_g)_{jj} \sim \chi^2_1$.

---

## 3. Formal Identification Assumptions

| ID | Assumption | Applies To | Violation Consequence |
|---|---|---|---|
| **A1a** | **Conditional independent right-censoring:** $T^* \perp C \mid (X, S)$ | Cox PH, KM, RMST | Informative dropout biases risk sets and survival curves. |
| **A1b** | **Marginal censoring independence:** $C \perp (T^*, \varepsilon, X)$ | Fine-Gray (unstratified $\hat{G}(t)$) | IPCW weights $w_j(t_m)$ misweight competing failures if censoring varies with $X$. |
| **A2** | **Proportional hazards (multiplicative separability):** $\lambda_i(t \mid x_i, s_i) = \lambda_{0s}(t)\exp(x_i^\top\beta)$ | Cox PH (or SDH for Fine-Gray) | Time-varying effects attenuate into an event-weighted average HR. |
| **A3** | **No unobserved heterogeneity / dynamic selection** | Causal HR interpretation | Even in an RCT, frail subjects exit early, inducing built-in selection bias in period-specific HRs (Hernán, 2010; Abbring & van den Berg, 2003). |
| **A4** | **Positivity & overlap:** $Y(t) > 0$ across $[0, \tau]$; no monotone likelihood | All estimators | Complete separation yields diverging $\hat{\beta}$ (`SingularMatrix` / `ConvergenceFailed`). |
| **A5** | **Independent observations** | Model SEs & standard bootstrap | Serial or cluster correlation (e.g., loans within bank, patients within hospital) understates SEs; use cluster-robust or cluster bootstrap outside `coxph-rs` when intra-cluster correlation is strong. |

**Causal takeaway:** Because of A3, a single causal hazard ratio is rarely strictly invariant over time in empirical microdata. Always pair Cox PH with a **time-horizon summary** such as **RMST difference $\hat{\Delta}(\tau)$** (when covariate-adjusted or randomized) or **predicted Aalen-Johansen / Fine-Gray CIF contrasts** $\hat{F}_k(t \mid x') - \hat{F}_k(t \mid x)$.

---

## 4. Common Pitfalls & Remedies in `coxph-rs`

1. **Treating competing risks as right-censoring (`1 - KM` upward bias).**
   - *Symptom:* Censoring deaths in a readmission model yields probabilities that exceed actual cumulative incidence (and can even sum above 1 across causes).
   - *Remedy:* Report `aalen_johansen_cif` for every cause alongside `fit_fine_gray` (incidence) and cause-specific `fit_coxph` (mechanism). In Section 6 below, naive `1 - KM(2.0)` overstates readmission incidence by **+6.62 pp** (control) and **+9.21 pp** (treated).
2. **Reading a hazard ratio as a relative risk or causal effect under confounding.**
   - *Symptom:* Unadjusted Cox or arm-split RMST flips sign when treatment targets higher-risk units.
   - *Remedy:* Condition on baseline risk (`M2`), stratify heterogeneous baseline hazards (`with_strata`, `M3`), and verify overlap before interpreting `rmst_compare` causally.
3. **Ignoring discrete calendar ties (monthly/quarterly panels).**
   - *Symptom:* Breslow ties shrink $|\hat{\beta}|$ toward zero when many firms/patients fail on the same calendar date.
   - *Remedy:* Keep `TieHandling::Efron` (the `coxph-rs` default). Only switch to `Breslow` when replicating legacy Stata `stcox` defaults or `cmprsk::crr`.
4. **Covariate-dependent censoring in Fine-Gray.**
   - *Check:* Fit a diagnostic Cox PH model on the **reversed censoring indicator** (`event = (status == 0)`). Large significant covariate effects warn that unstratified $\hat{G}(t)$ may be misspecified.
5. **Monotone likelihood or collinearity.**
   - *Symptom:* A binary covariate predicts 0 events in one cell, or two dummies sum to 1.
   - *Remedy:* `coxph-rs` catches these via Cholesky/pivoted rank checks and step-halving, returning explicit `CoxphError` variants instead of `NaN`/`Inf`. Remove redundant dummies or collapse sparse strata.
6. **Left truncation, delayed entry & time-varying covariates (immortal time bias).**
   - *Current scope:* `coxph-rs` implements **right-censored** data only (no `(start, stop]` counting-process intervals). Do **not** plug time-varying post-treatment covariates measured after $t = 0$ into a static Cox call.
   - *Workaround:* Use a **landmark design** (shift origin to $t_L$, retain survivors with $T_i > t_L$, freeze covariates at $t_L$, analyze $T_i - t_L$).
7. **Wrong variance convention.**
   - *Pitfall:* Reporting naive Fine-Gray $\Omega^{-1}$ SEs instead of full IPCW sandwich SEs, or forgetting Stata's $N/(N-1)$ multiplier on `vce(robust)`.
   - *Remedy:* `FineGrayFit.std_errors` already reports the exact IPCW sandwich SE; `naive_std_errors` is exposed only for comparison.

---

## 5. Diagnostic Interpretation Playbook

| Diagnostic | Healthy Signal | Warning Signal | Next Action |
|---|---|---|---|
| **LRT vs. Wald vs. Score ($\chi^2_p$)** | All three agree closely | Large gap between Wald and LRT | Suspected flat/skewed likelihood or monotone separation; check event counts per covariate. |
| **Harrell's $C$-index** | `0.60–0.85+` (domain-dependent) | Near `0.50` | Weak discrimination / missing baseline risk covariates (see `M1: 0.5126` vs. `M2: 0.6437`). |
| **Schoenfeld `rho` & global $p$** | Small $|\rho| < 0.05$, global $p \ge 0.05$ | Large $|\rho|$ or global $p < 0.05$ | Inspect scaled residuals $r_j^*$ over time; stratify categorical offenders (`with_strata`); report `rmst_compare` / CIF. **Large-$N$ note:** at $N \ge 50{,}000$, tiny $|\rho| \approx 0.01$ can yield $p < 0.01$—judge economic magnitude, not just $p$. |
| **Model vs. Robust vs. Bootstrap SE** | All three within ~5–15% | Robust/Boot SE $\gg$ Model SE | Specification error, heteroskedasticity, or influential outliers; report Robust/Boot SEs and inspect influential records. |
| **Cause-Specific vs. Fine-Gray** | Same sign, similar magnitude when competing risk is rare | Attenuated or reversed sign in Fine-Gray | Covariate strongly shifts competing mortality (check `age_10yr` in Section 6: `+0.178***` CSH vs. `+0.007` SDH). |

---

## 6. Worked Walkthrough: `examples/phd_replication.rs`

Run the self-contained study directly (zero external crates, zero CSV files needed):

```bash
cargo run --release --example phd_replication
```

Observed total wall-clock time: **`0.563 s`** (`0.406 s` for 2,200 Monte Carlo replications across 16 threads + `0.157 s` for the `N = 4,000` policy cohort, diagnostics, 200-replicate parallel bootstrap, and LaTeX output).

### 6.1 Monte Carlo Finite-Sample Performance (Verified Output)

- **Panel A1 — Cox PH Null ($\beta_1 = 0.00$, Weibull shape `1.5`, Efron ties, 400 reps/cell):**

| $N$ | Conv | Bias | RMSE | Emp. SD | Mod. SE | Rob. SE | Cov. (Mod) | Cov. (Rob) | Size (Mod) | Size (Rob) | ZPH Rej |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 400/400 | `-0.0139` | `0.2920` | `0.2921` | `0.2596` | `0.2528` | `0.912` | `0.897` | `0.087` | `0.102` | `0.077` |
| 250 | 400/400 | `+0.0022` | `0.1643` | `0.1645` | `0.1584` | `0.1566` | `0.932` | `0.930` | `0.068` | `0.070` | `0.058` |
| 500 | 400/400 | `+0.0061` | `0.1048` | `0.1047` | `0.1109` | `0.1099` | `0.963` | `0.963` | `0.037` | `0.037` | `0.058` |
| 1000 | 400/400 | `-0.0010` | `0.0766` | `0.0767` | `0.0780` | `0.0778` | `0.960` | `0.958` | `0.040` | `0.043` | `0.050` |

- **Panel A2 — Cox PH Alternative ($\beta_1 = -0.35$, true $\text{HR} = 0.7047$, 400 reps/cell, ~34.6% censored):**

| $N$ | Conv | Bias | RMSE | Emp. SD | Mod. SE | Rob. SE | Cov. (Mod) | Cov. (Rob) | Power (Mod) | Power (Rob) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 400/400 | `+0.0058` | `0.2943` | `0.2947` | `0.2675` | `0.2607` | `0.925` | `0.917` | `0.245` | `0.260` |
| 250 | 400/400 | `-0.0076` | `0.1682` | `0.1683` | `0.1636` | `0.1611` | `0.948` | `0.943` | `0.608` | `0.630` |
| 500 | 400/400 | `+0.0019` | `0.1108` | `0.1109` | `0.1142` | `0.1135` | `0.960` | `0.958` | `0.863` | `0.865` |
| 1000 | 400/400 | `-0.0022` | `0.0787` | `0.0788` | `0.0803` | `0.0800` | `0.950` | `0.950` | `0.995` | `0.995` |

- **Panel B — Fine & Gray (1999, eq. 14) Competing Risks ($\beta_{\text{FG},1} = -0.40$, 200 reps/cell, ~48.5% primary / 35.4% competing / 16.0% censored):**

| $N$ | Conv | Bias | RMSE | Emp. SD | FG SE | Naive SE | Cov. (FG) | Cov. (Naive) | Power (FG) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 200/200 | `-0.0029` | `0.1978` | `0.1983` | `0.1820` | `0.1850` | `0.930` | `0.930` | `0.575` |
| 500 | 200/200 | `-0.0022` | `0.1327` | `0.1331` | `0.1286` | `0.1303` | `0.950` | `0.955` | `0.865` |
| 1000 | 200/200 | `-0.0055` | `0.0905` | `0.0906` | `0.0907` | `0.0918` | `0.950` | `0.960` | `1.000` |

Key lessons: (i) `100%` convergence across all 2,200 Monte Carlo fits; (ii) modest small-sample anti-conservatism at $N = 100$ (model size `0.087`, robust size `0.102`), converging cleanly to nominal `0.05` / `0.95` coverage by $N = 500$–$1{,}000$; (iii) RMSE decays at the theoretical $N^{-1/2}$ rate; (iv) the Schoenfeld global PH test hits exact `0.050` Type I error at $N = 1{,}000$.

### 6.2 Worked Synthetic Policy Cohort (`N = 4,000`, seed `20261229`)

*Disclaimer:* Self-contained synthetic cohort anchored to CDC USALEEP regional life-expectancy quartiles and CMS FY2024 SNF covariate scales—**not** raw patient microdata. Counts: `2,123` primary readmissions (`53.1%`), `1,104` competing deaths (`27.6%`), `773` censored (`19.3%`).

**True DGP parameters:** `care_transition = -0.32` (readmission) / `-0.10` (death); `age_10yr = +0.18` / `+0.36`; `hcc_risk = +0.29` / `+0.34`; `prior_stays = +0.22` / `+0.10`; `dual_eligible = +0.16` / `+0.18`; `log_los = +0.14` / `+0.12`.

- **Confounding reversal across specifications:**
  - `(1) Unadjusted Cox`: `care_transition = +0.131*** (0.044)`, HR `1.140`, `C = 0.5126` — **wrong sign** because higher-risk patients in lower-LE regions enroll at higher rates.
  - `(2) Full Cox`: `care_transition = -0.209*** (0.046)`, HR `0.811`, `C = 0.6437` — sign flips once observables are controlled.
  - `(3) Stratified Cox (4 strata, Lin-Wei robust SE)`: `care_transition = -0.307*** (0.047)`, HR `0.736`, `C = 0.6373` — recovers true `-0.320` cleanly once regional baseline hazards are absorbed.
  - `(4) Fine-Gray (Cause 1, IPCW sandwich SE)`: `care_transition = -0.168*** (0.047)`, sHR `0.846`. Notice how **`age_10yr`** collapses from `+0.178***` (CSH) to `+0.007` (SDH) because older beneficiaries experience much higher competing mortality (`+0.36` in DGP), preventing readmission!
- **Schoenfeld PH test (Model 3, `transform = km`):** global $\chi^2_6 = 6.7011$, $p = 0.3494$ (no violation; `care_transition` $\rho = +0.0336, p = 0.0496$; `log_los` $\rho = +0.0306, p = 0.0766$).
- **Competing-risks bias (`aalen_johansen_cif` vs. naive `1 - KM(t)`):**
  - Control, $t = 1.0$: AJ CIF `0.2920` vs. naive `0.3184` (**+0.0263** upward bias); death CIF `0.1424`.
  - Treated, $t = 1.0$: AJ CIF `0.3071` vs. naive `0.3424` (**+0.0353** upward bias); death CIF `0.1718`.
  - Control, $t = 2.0$: AJ CIF `0.4357` vs. naive `0.5019` (**+0.0662** upward bias); death CIF `0.2002`.
  - Treated, $t = 2.0$: AJ CIF `0.4525` vs. naive `0.5447` (**+0.0921** upward bias); death CIF `0.2548`.
- **Unadjusted two-sample RMST (`tau = 2.00` yrs):** Control `1.4053` yrs (SE `0.0175`) vs. Treated `1.3609` yrs (SE `0.0171`), Diff `-0.0444` yrs (SE `0.0244`, $p = 0.0692$), Ratio `0.9684`. **Warning:** This unadjusted contrast illustrates the exact confounding-by-indication pitfall from Model (1)—never interpret unadjusted `rmst_compare` causally in an observational study.
- **Bootstrap SE parity (`bootstrap_coxph`, `200/200` converged):** for `care_transition`, Model SE `0.0473`, Lin-Wei Robust SE `0.0466`, Bootstrap SE `0.0454` (95% percentile CI `[-0.3951, -0.2257]`).

`phd_replication` prints two compile-ready `\begin{table}...\end{table}` blocks using `booktabs` (`\toprule`, `\midrule`, `\bottomrule`, `\addlinespace`). Add `\usepackage{booktabs}` to your preamble and `\input{}` or paste directly into your manuscript.

---

## 7. Migration Guide: Stata, R, and Python to `coxph-rs`

Build the binary once:

```bash
cargo build --release
```

All three wrappers (`wrappers/stata/coxph.ado`, `wrappers/r/coxph.R`, `wrappers/python/coxph_py.py`) auto-discover `coxph-cli` via `COXPH_CLI`, `CARGO_TARGET_DIR`, repo-relative `target/release/coxph-cli`, or `PATH`.

### 7.1 Side-by-Side API Mapping

| Task | Stata (legacy) | R (legacy) | Python (legacy) | `coxph-rs` Wrapper |
|---|---|---|---|---|
| Stratified Cox PH + robust SE | `stcox x1 x2, strata(s) vce(robust)` | `survival::coxph(Surv(t,e)~x1+x2+strata(s), robust=TRUE)` | `lifelines.CoxPHFitter` | Stata: `coxph` · R: `coxph_fit` · Py: `fit_cox` / `fit_cox_df` |
| Fine & Gray (1999) | `stcrreg x1 x2, compete(status==2)` | `cmprsk::crr(t, status, X, failcode=1)` | *(no native lifelines)* | Stata: `coxph ..., model(fine-gray)` · R: `coxph_fine_gray` · Py: `fit_fine_gray` / `fit_fine_gray_df` |
| Kaplan-Meier | `sts list` | `survival::survfit(Surv(t,e)~1)` | `lifelines.KaplanMeierFitter` | R: `coxph_km` · Py: `kaplan_meier` · CLI: `coxph-cli km` |
| Aalen-Johansen CIF | `stcompet` (SSC) | `cmprsk::cuminc(t, status)` | *(manual)* | R: `coxph_cif` · Py: `aalen_johansen_cif` · CLI: `coxph-cli cif` |
| RMST (1- or 2-sample) | `strmst2` (SSC) | `survRM2::rmst2(t, e, arm, tau=...)` | *(manual)* | R: `coxph_rmst` · Py: `rmst` · CLI: `coxph-cli rmst` |
| Schoenfeld PH test | `estat phtest, detail` | `survival::cox.zph(fit, transform="km")` | `fit.check_assumptions` | R: `coxph_zph` · Py: `schoenfeld_test` · CLI: `coxph-cli zph` |

### 7.2 Stata Migration (`wrappers/stata/coxph.ado`)

**Before:**
```stata
stset time, failure(event==1)
stcox x1 x2, strata(stratum) efron vce(robust) nohr
```

**After (zero SSC dependencies):**
```stata
adopath ++ "wrappers/stata"
stset time, failure(event==1)
coxph x1 x2, strata(stratum) ties(efron) robust hr
display "logLik = " e(ll) " | C-index = " e(concordance) " | Wald chi2 = " e(chi2_wald)

* Explicit columns (without stset) and Fine-Gray competing risks:
coxph x1 x2, time(time) status(status) model(fine-gray) cause(1) hr
```

**Parity caveats:**
1. `stcox` defaults to `breslow`; `coxph.ado` defaults to `efron` for Cox PH and `breslow` for `model(fine-gray)`. Pass `ties(breslow)` explicitly when matching legacy `stcox`.
2. `coxph.ado` omits Stata's $N/(N-1)$ factor on robust SEs; divide Stata's `vce(robust)` variance by $N/(N-1)$ to compare to `1e-11`.
3. `e(V)` is constructed as `diag(SE^2)` because `coxph-cli` emits per-covariate SEs; use `e(chi2_wald)` / `e(chi2)` for joint tests.

### 7.3 R Migration (`wrappers/r/coxph.R`)

**Before:**
```r
library(survival); library(cmprsk); library(survRM2)
fit <- coxph(Surv(time, event) ~ x1 + x2 + strata(stratum), data = df, robust = TRUE)
zph <- cox.zph(fit, transform = "km")
fg  <- crr(df$time, df$status, as.matrix(df[, c("x1", "x2")]), failcode = 1)
rm  <- rmst2(df$time, df$event, df$arm, tau = 2.0)
```

**After (`data.table::fwrite` + base-R JSON fallback):**
```r
source("wrappers/r/coxph.R")
fit <- coxph_fit(df, time = "time", event = "event",
                 covariates = c("x1", "x2"), strata = "stratum",
                 ties = "efron", robust = TRUE)
zph <- coxph_zph(df, time = "time", event = "event",
                 covariates = c("x1", "x2"), strata = "stratum",
                 transform = "km")
fg  <- coxph_fine_gray(df, time = "time", status = "status",
                       covariates = c("x1", "x2"), cause = 1L)
km  <- coxph_km(df, time = "time", event = "event", ci = "log")
cif <- coxph_cif(df, time = "time", status = "status", cause = 1L)
rm  <- coxph_rmst(df, time = "time", event = "event", tau = 2.0, arm = "arm")
```

### 7.4 Python Migration (`wrappers/python/coxph_py.py`)

**Before:**
```python
from lifelines import CoxPHFitter, KaplanMeierFitter
cph = CoxPHFitter()
cph.fit(df, duration_col="time", event_col="event", strata=["stratum"], robust=True)
```

**After (stdlib + NumPy; pandas DataFrames accepted via duck typing):**
```python
import sys
sys.path.insert(0, "wrappers/python")
from coxph_py import (
    aalen_johansen_cif, fit_cox_df, fit_fine_gray_df,
    kaplan_meier, rmst, schoenfeld_test,
)

fit = fit_cox_df(df, time="time", event="event",
                 covariates=["x1", "x2"], strata="stratum",
                 ties="efron", robust=True)
fg = fit_fine_gray_df(df, time="time", status="status",
                      covariates=["x1", "x2"], cause=1)
km = kaplan_meier(df["time"], df["event"], ci="log")
cif = aalen_johansen_cif(df["time"], df["status"], cause=1)
rm = rmst(df["time"], df["event"], tau=2.0, arm=df["arm"])
zph = schoenfeld_test(df["time"], df["event"], df[["x1", "x2"]],
                      covariates=["x1", "x2"], strata=df["stratum"],
                      transform="km")
```

**Python parity note:** As documented in [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md), `lifelines`'s default Newton stopping rule checks `newton_decrement < precision` *before* applying the step, which can stop 1 iteration early (producing `~2.6e-8` coefficient drift on `parity.csv`). `coxph-rs` iterates to `rel_tol = 1e-11`, `beta_tol = 1e-10`, and `grad_tol = 1e-9`, and also provides native Fine-Gray competing risks absent from `lifelines`.

### 7.5 Direct Rust Library (`coxph-core`) for Simulations & Panels

For Monte Carlo power studies or massive bootstrap pipelines where process-spawn overhead matters, depend directly on `coxph-core` and follow [`examples/phd_replication.rs`](../examples/phd_replication.rs): parallelize replications with `std::thread::scope`, seed each replicate via SplitMix64 + `Rng::from_seed`, and set `n_threads: 1` inside inner `CoxConfig` / `FineGrayConfig` calls to avoid thread oversubscription.

---

## 8. Academic References

- **Aalen, O. O., & Johansen, S. (1978).** An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5(3), 141–150.
- **Abbring, J. H., & van den Berg, G. J. (2003).** The nonparametric identification of treatment effects in duration models. *Econometrica*, 71(5), 1491–1517.
- **Breslow, N. (1974).** Covariance analysis of censored survival data. *Biometrics*, 30(1), 89–99.
- **Choudhury, J. B. (2002).** Non-parametric confidence interval estimation for competing risks analysis: application to contraceptive data. *Statistics in Medicine*, 21(8), 1129–1142.
- **Cox, D. R. (1972).** Regression models and life-tables. *JRSS Series B*, 34(2), 187–220.
- **Efron, B. (1977).** The efficiency of Cox's likelihood function for censored data. *JASA*, 72(359), 557–565.
- **Fine, J. P., & Gray, R. J. (1999).** A proportional hazards model for the subdistribution of a competing risk. *JASA*, 94(446), 496–509.
- **Grambsch, P. M., & Therneau, T. M. (1994).** Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526.
- **Hernán, M. A. (2010).** The hazards of hazard ratios. *Epidemiology*, 21(1), 13–15.
- **Irwin, J. O. (1949).** The standard error of an estimate of expectation of life. *Journal of Hygiene*, 47(2), 188–189.
- **Kaplan, E. L., & Meier, P. (1958).** Nonparametric estimation from incomplete observations. *JASA*, 53(282), 457–481.
- **Lin, D. Y., & Wei, L. J. (1989).** The robust inference for the Cox proportional hazards model. *JASA*, 84(408), 1074–1078.
- **Zhao, L., et al. (2016).** On the restricted mean survival time curve in survival analysis. *Biometrics*, 72(1), 215–221.
