# Mathematical Specification — `coxph-rs`

This document specifies the mathematical models, exact estimating equations, numerical linear algebra, degrees-of-freedom conventions, edge-case handling, and algorithmic complexities implemented in `coxph-core`.

All computations use IEEE-754 double precision (`f64`), with parity target $\le 10^{-8}$ relative/absolute tolerance against standard statistical reference implementations (`R`'s `survival::coxph`, `survival::survfit`, `survival::cox.zph`, `cmprsk::crr`, and `survRM2::rmst2`).

---

## 1. Notation and Data Representation

Let a survival dataset consist of $N$ independent subjects indexed by $i \in \{1, \dots, N\}$:

- **Observed time**: $T_i = \min(T_i^*, C_i) \in \mathbb{R}$, where $T_i^*$ is the latent event time and $C_i$ is the right-censoring time.
- **Event indicator**:
  - Single-risk setting: $\delta_i \in \{0, 1\}$, where $0$ denotes right-censoring and $1$ denotes the event of interest.
  - Competing-risks setting: $\varepsilon_i \in \{0, 1, \dots, K\}$, where $0$ denotes right-censoring, $1$ denotes the primary cause of interest (configurable target cause $k^*$), and $k \in \{2, \dots, K\}$ denote competing causes.
- **Covariate matrix**: $X \in \mathbb{R}^{N \times p}$ with row $i$ equal to $x_i^\top \in \mathbb{R}^{1 \times p}$, stored in row-major order.
- **Optional stratum indicator**: $s_i \in \{0, 1, \dots, S - 1\}$ partitioning $\{1, \dots, N\}$ into $S \ge 1$ disjoint strata $\mathcal{I}_s = \{i : s_i = s\}$ of sizes $N_s = |\mathcal{I}_s|$.
- **Optional case weights**: $w_i > 0$ (default $w_i = 1$).
- **Optional offset**: $o_i \in \mathbb{R}$ (default $o_i = 0$).

For numerical stability in regression routines, covariates are internally centered and scaled using Welford's one-pass algorithm:

$$\mu_j = \frac{1}{N} \sum_{i=1}^N x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{N} \sum_{i=1}^N (x_{ij} - \mu_j)^2}, \qquad \tilde{x}_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

(with $\sigma_j = 1$ if the column is constant, which is flagged as rank-deficient prior to estimation). After convergence on $\tilde{\beta}$, coefficients and covariance matrices are mapped back to the original scale:

$$\hat{\beta}_j = \frac{\tilde{\beta}_j}{\sigma_j}, \qquad \widehat{\operatorname{Var}}(\hat{\beta})_{jk} = \frac{\widehat{\operatorname{Var}}(\tilde{\beta})_{jk}}{\sigma_j \sigma_k}.$$

All linear predictors are shifted by a constant $m = \max_i \eta_i$ or evaluated in centered coordinates so that $\exp(\eta_i - m) \in (0, 1]$ avoids overflow and underflow. Since the Cox partial likelihood is invariant to additive shifts in $\eta_i$, shifting by $m$ within each stratum leaves the exact log-likelihood, score, and information matrix invariant.

---

## 2. Nonparametric Estimators

Let $t_1 < t_2 < \dots < t_M$ be the distinct ordered event times in a stratum (or full sample). At each distinct event time $t_m$:

- Risk set: $\mathcal{R}(t_m) = \{i : T_i \ge t_m\}$, with weighted risk-set size $Y(t_m) = \sum_{i \in \mathcal{R}(t_m)} w_i$ (unweighted: $n_m = |\mathcal{R}(t_m)|$).
- Event count at $t_m$: $d_m = \sum_{i : T_i = t_m, \delta_i = 1} w_i$.
- Censoring count at $t_m$: $c_m = \sum_{i : T_i = t_m, \delta_i = 0} w_i$.
- Convention for ties between events and censorings at identical time $t$: events are ordered *before* censorings, so censored observations at $t_m$ remain in $\mathcal{R}(t_m)$.

### 2.1 Kaplan-Meier Product-Limit Estimator

The Kaplan-Meier survival function estimator (Kaplan & Meier, 1958) is the right-continuous step function:

$$\hat{S}(t) = \prod_{t_m \le t} \left(1 - \frac{d_m}{Y(t_m)}\right), \qquad \hat{S}(t) = 1 \text{ for } t < t_1.$$

For numerical precision when $M$ is large, $\hat{S}(t)$ is accumulated via $\sum_{t_m \le t} \ln(1 - d_m / Y(t_m))$ using `f64::ln_1p(-d_m / Y(t_m))` whenever $d_m < Y(t_m)$, and set identically to $0$ once $d_m = Y(t_m)$.

**Greenwood's Variance Estimator:**

$$\widehat{\operatorname{Var}}\!\left(\hat{S}(t)\right) = \hat{S}(t)^2 \sum_{t_m \le t} \frac{d_m}{Y(t_m)\bigl(Y(t_m) - d_m\bigr)}.$$

When $Y(t_m) = d_m$, $\hat{S}(t) = 0$ and the variance term is defined as $0$ (matching `survival::survfit`).

**Confidence Intervals (log-log transform, default; plain and log also supported):**
Let $z = \Phi^{-1}(1 - \alpha/2)$ and $\hat{\sigma}_{\log}^2(t) = \sum_{t_m \le t} \frac{d_m}{Y(t_m)(Y(t_m) - d_m)}$ be the cumulative Greenwood hazard-variance sum (so $\widehat{\operatorname{SE}}(\ln \hat{S}(t)) = \hat{\sigma}_{\log}(t)$).
- **Log-log (Kalbfleisch-Prentice, bounded in $[0, 1]$):**
  $$\hat{S}(t)^{\exp\left(\pm z \, \hat{\sigma}_{\log}(t) / |\ln \hat{S}(t)|\right)}.$$
- **Log (`survival::survfit` default):**
  $$\operatorname{clamp}_{[0,1]}\!\left(\hat{S}(t) \exp\left(\pm z \, \hat{\sigma}_{\log}(t)\right)\right).$$
- **Plain (linear):**
  $$\operatorname{clamp}_{[0,1]}\!\left(\hat{S}(t) \pm z \, \hat{S}(t)\hat{\sigma}_{\log}(t)\right).$$

### 2.2 Nelson-Aalen Cumulative Hazard Estimator

The Nelson-Aalen estimator (Nelson, 1972; Aalen, 1978) is:

$$\hat{H}(t) = \sum_{t_m \le t} \frac{d_m}{Y(t_m)}$$

with Aalen's variance estimator:

$$\widehat{\operatorname{Var}}\!\left(\hat{H}(t)\right) = \sum_{t_m \le t} \frac{d_m}{Y(t_m)^2}$$

and Klein's finite-sample alternative $\sum_{t_m \le t} \frac{d_m (Y(t_m) - d_m)}{Y(t_m)^3}$ (with standard Aalen variance matching `survival::survfit(..., stype = 2)`).

### 2.3 Aalen-Johansen Cumulative Incidence Function (CIF)

In the competing-risks setting with causes $k \in \{1, \dots, K\}$, let $t_1 < \dots < t_M$ be the distinct times of *any* failure ($\varepsilon_i \ge 1$). At time $t_m$:
- $d_{mk} = \sum_{i : T_i = t_m, \varepsilon_i = k} w_i$ is the number of cause-$k$ events,
- $d_{m\bullet} = \sum_{k=1}^K d_{mk}$ is the total number of events of any cause.

Let $\hat{S}_{\text{all}}(t) = \prod_{t_m \le t} \left(1 - \frac{d_{m\bullet}}{Y(t_m)}\right)$ be the overall event-free Kaplan-Meier survival function, with left-limit $\hat{S}_{\text{all}}(t_m^-)$ (with $\hat{S}_{\text{all}}(t_1^-) = 1$). The Aalen-Johansen estimator (Aalen & Johansen, 1978) for the cumulative incidence of cause $k$ is:

$$\hat{F}_k(t) = \sum_{t_m \le t} \hat{S}_{\text{all}}(t_m^-) \frac{d_{mk}}{Y(t_m)}.$$

Notice that $\sum_{k=1}^K \hat{F}_k(t) + \hat{S}_{\text{all}}(t) = 1$ identically at every $t$.

**Variance Estimator (Aalen, 1978 / Marubini-Valsecchi / `cmprsk::cuminc`):**

Let $h_{mk} = d_{mk} / Y(t_m)$ and $h_{m\bullet} = d_{m\bullet} / Y(t_m)$. Following Aalen (1978) and Braun & Yuan (2007), the variance of $\hat{F}_k(t)$ is:

$$\widehat{\operatorname{Var}}\!\left(\hat{F}_k(t)\right) = \sum_{t_m \le t} \left[ \bigl(\hat{F}_k(t) - \hat{F}_k(t_m)\bigr)^2 \frac{d_{m\bullet}}{Y(t_m)\bigl(Y(t_m) - d_{m\bullet}\bigr)} + \hat{S}_{\text{all}}(t_m^-)^2 \frac{d_{mk}\bigl(Y(t_m) - d_{mk}\bigr)}{Y(t_m)^3} - 2 \bigl(\hat{F}_k(t) - \hat{F}_k(t_m)\bigr) \hat{S}_{\text{all}}(t_m^-) \frac{d_{mk}}{Y(t_m)^2} \right].$$

Complexity: $O(N \log N)$ to sort observations by time, followed by an $O(N)$ linear pass for KM, Nelson-Aalen, and Aalen-Johansen point estimates, and $O(M)$ prefix-sum evaluation of the variance terms (since expanding $(\hat{F}_k(t) - \hat{F}_k(t_m))^2$ into three cumulative sums avoids an $O(M^2)$ loop).

Specifically, letting $A_m = \frac{d_{m\bullet}}{Y(t_m)(Y(t_m) - d_{m\bullet})}$, $B_m = \hat{S}_{\text{all}}(t_m^-)^2 \frac{d_{mk}(Y(t_m) - d_{mk})}{Y(t_m)^3}$, and $C_m = \hat{S}_{\text{all}}(t_m^-) \frac{d_{mk}}{Y(t_m)^2}$, we maintain running prefix sums:
- $P_0(t) = \sum_{t_m \le t} A_m$,
- $P_1(t) = \sum_{t_m \le t} \hat{F}_k(t_m) A_m$,
- $P_2(t) = \sum_{t_m \le t} \hat{F}_k(t_m)^2 A_m$,
- $Q_0(t) = \sum_{t_m \le t} B_m$,
- $R_0(t) = \sum_{t_m \le t} C_m$,
- $R_1(t) = \sum_{t_m \le t} \hat{F}_k(t_m) C_m$,

so that in $O(1)$ per distinct time $t_m$:

$$\widehat{\operatorname{Var}}\!\left(\hat{F}_k(t)\right) = \hat{F}_k(t)^2 P_0(t) - 2\hat{F}_k(t) P_1(t) + P_2(t) + Q_0(t) - 2\hat{F}_k(t) R_0(t) + 2 R_1(t).$$

---

## 3. Cox Proportional Hazards Model (Cox, 1972; Efron, 1977)

### 3.1 Hazard Specification

For subject $i$ in stratum $s = s_i$ with covariates $x_i \in \mathbb{R}^p$ and offset $o_i$, the conditional hazard at time $t$ is:

$$\lambda_i(t \mid x_i, s_i = s) = \lambda_{0s}(t) \exp(\eta_i), \qquad \eta_i = x_i^\top \beta + o_i, \qquad \beta \in \mathbb{R}^p.$$

Define the relative risk $r_i(\beta) = w_i \exp(\eta_i)$ (using shifted $\eta_i - m_s$ for numerical stability). Within stratum $s$, let $t_{s,1} < t_{s,2} < \dots < t_{s, M_s}$ be the distinct failure times. At each distinct failure time $t_{s,m}$:
- $\mathcal{D}_{s,m} = \{i \in \mathcal{I}_s : T_i = t_{s,m}, \delta_i = 1\}$ with cardinality $d_{s,m} = |\mathcal{D}_{s,m}|$ and total event weight $W_{s,m} = \sum_{i \in \mathcal{D}_{s,m}} w_i$.
- $\mathcal{R}_{s,m} = \{i \in \mathcal{I}_s : T_i \ge t_{s,m}\}$.

Define the risk-set and tied-event sums of orders $0, 1, 2$ at time $t_{s,m}$:

$$S^{(0)}_{s,m}(\beta) = \sum_{i \in \mathcal{R}_{s,m}} r_i, \qquad S^{(1)}_{s,m}(\beta) = \sum_{i \in \mathcal{R}_{s,m}} r_i x_i \in \mathbb{R}^p, \qquad S^{(2)}_{s,m}(\beta) = \sum_{i \in \mathcal{R}_{s,m}} r_i x_i x_i^\top \in \mathbb{R}^{p \times p},$$

$$D^{(0)}_{s,m}(\beta) = \sum_{i \in \mathcal{D}_{s,m}} r_i, \qquad D^{(1)}_{s,m}(\beta) = \sum_{i \in \mathcal{D}_{s,m}} r_i x_i \in \mathbb{R}^p, \qquad D^{(2)}_{s,m}(\beta) = \sum_{i \in \mathcal{D}_{s,m}} r_i x_i x_i^\top \in \mathbb{R}^{p \times p}.$$

The total log partial likelihood, score vector $U(\beta) \in \mathbb{R}^p$, and observed Fisher information matrix $\mathcal{I}(\beta) = -\nabla^2 \ell(\beta) \in \mathbb{R}^{p \times p}$ sum independently across strata:

$$\ell(\beta) = \sum_{s=0}^{S-1} \ell_s(\beta), \qquad U(\beta) = \sum_{s=0}^{S-1} U_s(\beta), \qquad \mathcal{I}(\beta) = \sum_{s=0}^{S-1} \mathcal{I}_s(\beta).$$

### 3.2 Exact Breslow Partial Likelihood (Breslow, 1974)

$$\ell_s^{\text{Breslow}}(\beta) = \sum_{m=1}^{M_s} \left[ \sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - W_{s,m} \ln S^{(0)}_{s,m}(\beta) \right].$$

Let $\bar{x}_{s,m}(\beta) = S^{(1)}_{s,m}(\beta) / S^{(0)}_{s,m}(\beta) \in \mathbb{R}^p$. Then:

$$U_s^{\text{Breslow}}(\beta) = \sum_{m=1}^{M_s} \left[ \sum_{i \in \mathcal{D}_{s,m}} w_i x_i - W_{s,m} \bar{x}_{s,m}(\beta) \right],$$

$$\mathcal{I}_s^{\text{Breslow}}(\beta) = \sum_{m=1}^{M_s} W_{s,m} \left[ \frac{S^{(2)}_{s,m}(\beta)}{S^{(0)}_{s,m}(\beta)} - \bar{x}_{s,m}(\beta) \bar{x}_{s,m}(\beta)^\top \right].$$

### 3.3 Exact Efron Partial Likelihood (Efron, 1977)

At tied failure time $t_{s,m}$ with $d = d_{s,m}$ tied events, let the average event weight be $\bar{w}_{s,m} = W_{s,m} / d$ and for $\ell \in \{0, 1, \dots, d - 1\}$ define the fractional decrement $\phi_\ell = \ell / d$:

$$A^{(0)}_{s,m,\ell}(\beta) = S^{(0)}_{s,m}(\beta) - \phi_\ell D^{(0)}_{s,m}(\beta),$$

$$A^{(1)}_{s,m,\ell}(\beta) = S^{(1)}_{s,m}(\beta) - \phi_\ell D^{(1)}_{s,m}(\beta),$$

$$A^{(2)}_{s,m,\ell}(\beta) = S^{(2)}_{s,m}(\beta) - \phi_\ell D^{(2)}_{s,m}(\beta),$$

$$\bar{x}_{s,m,\ell}(\beta) = \frac{A^{(1)}_{s,m,\ell}(\beta)}{A^{(0)}_{s,m,\ell}(\beta)}.$$

Then the Efron partial log-likelihood, score, and observed information are:

$$\ell_s^{\text{Efron}}(\beta) = \sum_{m=1}^{M_s} \left[ \sum_{i \in \mathcal{D}_{s,m}} w_i \eta_i - \bar{w}_{s,m} \sum_{\ell=0}^{d-1} \ln A^{(0)}_{s,m,\ell}(\beta) \right],$$

$$U_s^{\text{Efron}}(\beta) = \sum_{m=1}^{M_s} \left[ \sum_{i \in \mathcal{D}_{s,m}} w_i x_i - \bar{w}_{s,m} \sum_{\ell=0}^{d-1} \bar{x}_{s,m,\ell}(\beta) \right],$$

$$\mathcal{I}_s^{\text{Efron}}(\beta) = \sum_{m=1}^{M_s} \bar{w}_{s,m} \sum_{\ell=0}^{d-1} \left[ \frac{A^{(2)}_{s,m,\ell}(\beta)}{A^{(0)}_{s,m,\ell}(\beta)} - \bar{x}_{s,m,\ell}(\beta) \bar{x}_{s,m,\ell}(\beta)^\top \right].$$

When $d = 1$, Efron reduces identically to Breslow. Note also that $\mathcal{I}(\beta)$ is guaranteed symmetric positive semi-definite because each summand is a weighted covariance matrix over strictly positive weights (since $\phi_\ell < 1$ and $D^{(0)} \le S^{(0)}$ implies $A^{(0)}_{s,m,\ell} > 0$).

### 3.4 $O(N \log N)$ Risk-Set Prefix-Sum Algorithm

1. **One-time preprocessing ($O(N \log N)$)**: Sort subject indices within each stratum by descending time $T_i$, breaking ties by placing censored observations ($\delta_i = 0$) *before* events ($\delta_i = 1$) in descending order (so in the reverse sweep from largest to smallest time, censored subjects at $t_m$ are already accumulated in $\mathcal{R}(t_m)$ when events at $t_m$ are processed).
2. **Per Newton-Raphson iteration ($O(N p^2)$)**:
   - Maintain running prefix accumulators $(S^{(0)}, S^{(1)}, S^{(2)})$ initialized to zero at the start of each stratum.
   - Sweep through sorted subjects in descending time order:
     - For each distinct time block $t_m$: first add all censored subjects with $T_i = t_m$ into $(S^{(0)}, S^{(1)}, S^{(2)})$.
     - Next, accumulate tied events $\mathcal{D}_{s,m}$ into $(D^{(0)}, D^{(1)}, D^{(2)})$ and add them into $(S^{(0)}, S^{(1)}, S^{(2)})$.
     - Evaluate the Breslow or Efron contribution to $\ell$, $U$, and $\mathcal{I}$ using only the current running prefix sums (symmetric upper-triangular accumulation into $p(p+1)/2$ entries).
   - Multi-stratum parallelism: when $S \ge 2$ and $N$ exceeds a parallel threshold, strata are evaluated concurrently via `std::thread::scope` and reduced deterministically in stratum index order.

### 3.5 Newton-Raphson Optimization and Convergence

Starting from $\beta^{(0)} = 0 \in \mathbb{R}^p$ (or user-specified initial vector):
1. Compute $(\ell^{(k)}, U^{(k)}, \mathcal{I}^{(k)})$.
2. Solve the symmetric linear system $\mathcal{I}^{(k)} \Delta^{(k)} = U^{(k)}$ via Cholesky factorization $L L^\top = \mathcal{I}^{(k)}$ with fallback to LDL$^T$ / Gaussian elimination with complete pivoting or minimal Levenberg-Marquardt damping $\mathcal{I}^{(k)} + \lambda I$ if nearly singular (monotone likelihood / collinearity guard).
3. **Step-halving line search (matching `survival::coxph`)**: Let $\alpha = 1$. If $\ell(\beta^{(k)} + \alpha \Delta^{(k)}) < \ell^{(k)}$ or non-finite, halve $\alpha \leftarrow \alpha / 2$ (up to a configured maximum number of halvings) until strict improvement or step tolerance is met.
4. **Convergence criterion**: Stop when
   $$\left|\ell^{(k+1)} - \ell^{(k)}\right| \le \epsilon_{\text{rel}} \left(1 + \left|\ell^{(k+1)}\right|\right) \quad \text{and} \quad \max_j \left|\Delta^{(k)}_j\right| \le \epsilon_{\beta} \quad \text{and} \quad \left\|U^{(k+1)}\right\|_\infty \le \epsilon_{\text{grad}},$$
   with defaults $\epsilon_{\text{rel}} = 10^{-11}$, $\epsilon_\beta = 10^{-10}$, $\epsilon_{\text{grad}} = 10^{-9}$, guaranteeing $\le 10^{-8}$ parity on $\hat{\beta}$, SEs, and $\ell(\hat{\beta})$.

### 3.6 Variance Estimators and Global Hypothesis Tests

- **Model-based covariance**: $\widehat{V}_{\text{model}} = \mathcal{I}(\hat{\beta})^{-1}$, $\widehat{\operatorname{SE}}(\hat{\beta}_j) = \sqrt{(\widehat{V}_{\text{model}})_{jj}}$.
- **Lin & Wei (1989) Robust Sandwich Covariance**: Let $u_i(\hat{\beta}) \in \mathbb{R}^p$ be subject $i$'s score residual vector (matching `residuals.coxph(type = "score")`), and $D = \mathcal{I}(\hat{\beta})^{-1} U_{\text{mat}}^\top$ be the $N \times p$ dfbeta matrix. Then:
  $$\widehat{V}_{\text{robust}} = \mathcal{I}(\hat{\beta})^{-1} \left(\sum_{i=1}^N w_i^2 u_i(\hat{\beta}) u_i(\hat{\beta})^\top\right) \mathcal{I}(\hat{\beta})^{-1}.$$
- **Global tests ($\text{df} = \operatorname{rank}(\mathcal{I}) = p$)**:
  - **Likelihood Ratio Test**: $\text{LRT} = 2\bigl(\ell(\hat{\beta}) - \ell(0)\bigr) \sim \chi^2_p$.
  - **Wald Test**: $W = \hat{\beta}^\top \widehat{V}^{-1} \hat{\beta} \sim \chi^2_p$.
  - **Score (Log-rank) Test**: $SC = U(0)^\top \mathcal{I}(0)^{-1} U(0) \sim \chi^2_p$.
- **Per-covariate Wald $z$-test**: $z_j = \hat{\beta}_j / \widehat{\operatorname{SE}}(\hat{\beta}_j)$, two-sided $p_j = 2\bigl(1 - \Phi(|z_j|)\bigr)$.
- **Baseline Cumulative Hazard (Breslow / Efron)**:
  - Breslow: $\hat{H}_{0s}(t) = \sum_{t_{s,m} \le t} \frac{W_{s,m}}{S^{(0)}_{s,m}(\hat{\beta})}$.
  - Efron: $\hat{H}_{0s}(t) = \sum_{t_{s,m} \le t} \bar{w}_{s,m} \sum_{\ell=0}^{d_{s,m}-1} \frac{1}{A^{(0)}_{s,m,\ell}(\hat{\beta})}$.
- **Harrell's Concordance Index ($C$-index)**: Within each stratum, for all comparable pairs $(i, j)$ with $T_i < T_j$ and $\delta_i = 1$ (or tied event times when one is censored):
  $$C = \frac{\sum_{\text{comparable}} \mathbb{1}(\hat{\eta}_i > \hat{\eta}_j) + \frac{1}{2}\mathbb{1}(\hat{\eta}_i = \hat{\eta}_j)}{\text{number of comparable pairs}},$$
  computed in $O(N \log N)$ via a Fenwick tree (Binary Indexed Tree) over rank-compressed linear predictors $\hat{\eta}_i$.

---

## 4. Fine & Gray (1999) Subdistribution Hazards Model

### 4.1 Model and Subdistribution Risk Set

Consider competing risks with event indicator $\varepsilon_i \in \{0, 1, \dots, K\}$ and target cause of interest $k^*$ (default $k^* = 1$). The subdistribution hazard for cause $k^*$ is defined as:

$$\bar{\lambda}_{k^*}(t \mid x_i) = -\frac{d}{dt} \ln\bigl(1 - F_{k^*}(t \mid x_i)\bigr) = \bar{\lambda}_{0, k^*}(t) \exp(x_i^\top \beta).$$

Unlike the cause-specific Cox model where subjects experiencing a competing event ($\varepsilon_i \notin \{0, k^*\}$) leave the risk set at $T_i$, in the Fine-Gray model subjects who experience a competing event *remain* in the subdistribution risk set forever, weighted by the inverse probability of censoring (IPCW).

### 4.2 Censoring Distribution $\hat{G}(t)$

Estimate the censoring survival function $G(t) = P(C > t)$ by the Kaplan-Meier estimator on the reversed censoring indicator $\delta_i^C = \mathbb{1}(\varepsilon_i = 0)$:

$$\hat{G}(t) = \prod_{u \le t} \left(1 - \frac{\sum_i \mathbb{1}(T_i = u, \varepsilon_i = 0)}{\sum_i \mathbb{1}(T_i \ge u)}\right).$$

**Tie convention for $\hat{G}(t)$ (matching `cmprsk::crr` and Fine & Gray, 1999)**: When a censoring and an event occur at the same time $u$, failures occur *before* censorings, so failures at $u$ have left-limit $\hat{G}(u^-)$ evaluated prior to the censoring jump at $u$, and subjects who fail at $u$ are excluded from the censoring risk set at $u$ unless standard KM ordering is used. Specifically, following `cmprsk::crr` (Gray's Fortran `crrf.f`), $\hat{G}(t)$ treats events as censored observations for the censoring distribution, so at time $u$ all subjects with $T_i \ge u$ are at risk of censoring, and the left-limit $\hat{G}(T_i^-)$ is used in the IPCW weight denominator.

### 4.3 IPCW Weight and Modified Partial Likelihood

For a primary-cause event at time $t_m$ ($\varepsilon_i = k^*$):
- Subject $j$ is in the subdistribution risk set $\widetilde{\mathcal{R}}(t_m)$ if either:
  1. $T_j \ge t_m$ (still event-free and uncensored at $t_m$), with weight $w_j(t_m) = 1$, OR
  2. $T_j < t_m$ and $\varepsilon_j \notin \{0, k^*\}$ (experienced a competing event prior to $t_m$), with IPCW weight:
     $$w_j(t_m) = \frac{\hat{G}(t_m^-)}{\hat{G}(T_j^-)}.$$

Notice the exact algebraic factorization:

$$w_j(t_m) \exp(\eta_j) = \hat{G}(t_m^-) \cdot \frac{\exp(\eta_j)}{\hat{G}(T_j^-)}.$$

This factorization yields an exact **$O(N \log N + N p^2)$** per-iteration algorithm (Kawaguchi et al., 2020; Fine & Gray, 1999)! Specifically:
- Let $\mathcal{R}_1(t_m) = \{j : T_j \ge t_m\}$ (standard risk set, accumulated by a **backward** sweep in descending time).
- Let $\mathcal{R}_2(t_m) = \{j : T_j < t_m,\ \varepsilon_j \notin \{0, k^*\}\}$ (prior competing-event set, accumulated by a **forward** sweep in ascending time with static adjusted weight $\tilde{r}_j = \exp(\eta_j) / \hat{G}(T_j^-)$ whenever $\hat{G}(T_j^-) > 0$).

Then at every primary event time $t_m$:

$$\widetilde{S}^{(q)}(t_m; \beta) = S^{(q)}_{\text{active}}(t_m; \beta) + \hat{G}(t_m^-) \, S^{(q)}_{\text{comp}}(t_m; \beta), \qquad q \in \{0, 1, 2\},$$

where $S^{(q)}_{\text{active}}$ sums $r_j x_j^{\otimes q}$ over $T_j \ge t_m$ and $S^{(q)}_{\text{comp}}$ sums $\tilde{r}_j x_j^{\otimes q}$ over $T_j < t_m, \varepsilon_j \notin \{0, k^*\}$.

The Fine-Gray pseudo-partial log-likelihood, score, and negative Hessian (observed information) are (with Breslow tie handling, matching `cmprsk::crr`; Efron option also supported on $\mathcal{D}_{k^*, m}$):

$$\ell_{\text{FG}}(\beta) = \sum_{m=1}^{M_{k^*}} \left[ \sum_{i \in \mathcal{D}_{k^*, m}} \eta_i - d_{k^*, m} \ln \widetilde{S}^{(0)}(t_m; \beta) \right],$$

$$U_{\text{FG}}(\beta) = \sum_{m=1}^{M_{k^*}} \left[ \sum_{i \in \mathcal{D}_{k^*, m}} x_i - d_{k^*, m} \frac{\widetilde{S}^{(1)}(t_m; \beta)}{\widetilde{S}^{(0)}(t_m; \beta)} \right],$$

$$\Omega(\beta) = -\nabla^2 \ell_{\text{FG}}(\beta) = \sum_{m=1}^{M_{k^*}} d_{k^*, m} \left[ \frac{\widetilde{S}^{(2)}(t_m; \beta)}{\widetilde{S}^{(0)}(t_m; \beta)} - \widetilde{\bar{x}}(t_m; \beta)\widetilde{\bar{x}}(t_m; \beta)^\top \right],$$

where $\widetilde{\bar{x}}(t_m; \beta) = \widetilde{S}^{(1)}(t_m; \beta) / \widetilde{S}^{(0)}(t_m; \beta)$.

### 4.4 Fine & Gray (1999) Asymptotic Variance Estimator

Because $\hat{G}(t)$ is estimated from the data, $\Omega(\hat{\beta})^{-1}$ alone ignores censoring-weight estimation uncertainty. Fine & Gray (1999, Section 4) prove that $\sqrt{N}(\hat{\beta} - \beta_0) \xrightarrow{d} \mathcal{N}(0, \Omega^{-1} \Sigma \Omega^{-1})$, estimated by:

$$\widehat{\operatorname{Var}}_{\text{FG}}(\hat{\beta}) = \Omega(\hat{\beta})^{-1} \left( \sum_{i=1}^N \bigl(\hat{\eta}_i + \hat{\psi}_i\bigr)\bigl(\hat{\eta}_i + \hat{\psi}_i\bigr)^\top \right) \Omega(\hat{\beta})^{-1},$$

where:
1. **Event-score influence vector $\hat{\eta}_i \in \mathbb{R}^p$**:
   $$\hat{\eta}_i = \mathbb{1}(\varepsilon_i = k^*)\bigl(x_i - \widetilde{\bar{x}}(T_i)\bigr) - \sum_{m : t_m \le T_i} \frac{d_{k^*, m} e^{x_i^\top \hat{\beta}}}{\widetilde{S}^{(0)}(t_m)}\bigl(x_i - \widetilde{\bar{x}}(t_m)\bigr) - \mathbb{1}(\varepsilon_i \notin \{0, k^*\}) \sum_{m : t_m > T_i} \frac{d_{k^*, m} w_i(t_m) e^{x_i^\top \hat{\beta}}}{\widetilde{S}^{(0)}(t_m)}\bigl(x_i - \widetilde{\bar{x}}(t_m)\bigr).$$
2. **Censoring-martingale influence vector $\hat{\psi}_i \in \mathbb{R}^p$**:
   Let $M_i^C(u) = \mathbb{1}(T_i \le u, \varepsilon_i = 0) - \int_0^u \mathbb{1}(T_i \ge s) \, d\hat{\Lambda}^C(s)$ be subject $i$'s censoring martingale, $\pi(u) = \sum_{j=1}^N \mathbb{1}(T_j \ge u)$, and define the $p$-vector (from Fine & Gray, 1999, eq. 9, noting that $d\hat{M}_{j1}(t) = -e^{x_j^\top \hat{\beta}} d\hat{\Lambda}_{10}(t)$ for competing-risk subjects at $t > T_j$ cancels the leading minus sign in $-\int (x_j - \widetilde{\bar{x}}) w_j d\hat{M}_{j1}$):
   $$q(u) = +\sum_{j : T_j \le u,\, \varepsilon_j \notin \{0, k^*\}} \sum_{m : t_m > u} \frac{d_{k^*, m} w_j(t_m) e^{x_j^\top \hat{\beta}}}{\widetilde{S}^{(0)}(t_m)}\bigl(x_j - \widetilde{\bar{x}}(t_m)\bigr),$$
   reflecting the exact discrete-tie dependence of $w_j(t_m) = \hat{G}(t_m^-)/\hat{G}(T_j^-) = \prod_{T_j \le c_r < t_m}(1 - d_r^C/\pi(c_r))$ on censoring jumps $c_r$.
   Then:
   $$\hat{\psi}_i = \int_0^\infty \frac{q(u)}{\pi(u)} \, dM_i^C(u) = \mathbb{1}(\varepsilon_i = 0)\frac{q(T_i)}{\pi(T_i)} - \sum_{c_r \le T_i} \frac{q(c_r)}{\pi(c_r)} \frac{d_r^C}{\pi(c_r)},$$
   where $c_r$ are the distinct censoring times with $d_r^C$ censorings.

Using the exact same prefix-sum factorization $w_j(t_m) = \hat{G}(t_m^-) / \hat{G}(T_j^-)$, all sums in $\hat{\eta}_i$, $q(u)$, and $\hat{\psi}_i$ are evaluated in **$O(N p)$** total time (no $O(N^2)$ double loop!).

### 4.5 Subdistribution Baseline Cumulative Hazard & Predicted CIF

$$\hat{\bar{\Lambda}}_{0, k^*}(t) = \sum_{t_m \le t} \frac{d_{k^*, m}}{\widetilde{S}^{(0)}(t_m; \hat{\beta})}, \qquad \hat{F}_{k^*}(t \mid x) = 1 - \exp\!\left(-\hat{\bar{\Lambda}}_{0, k^*}(t) \exp(x^\top \hat{\beta})\right).$$

---

## 5. Schoenfeld Residuals & Proportionality Tests (Grambsch & Therneau, 1994)

### 5.1 Unscaled and Scaled Schoenfeld Residuals

At each primary event $i \in \mathcal{D}_{s,m}$ (with $d = d_{s,m}$ tied events in stratum $s$), let $\bar{x}_{s,m}(\hat{\beta})$ be the expected covariate vector in the risk set:
- Under Breslow: $\bar{x}_{s,m}(\hat{\beta}) = S^{(1)}_{s,m}(\hat{\beta}) / S^{(0)}_{s,m}(\hat{\beta})$, and risk-set covariance $V_{s,m}(\hat{\beta}) = S^{(2)}_{s,m}(\hat{\beta})/S^{(0)}_{s,m}(\hat{\beta}) - \bar{x}_{s,m}\bar{x}_{s,m}^\top$.
- Under Efron: $\bar{x}_{s,m}(\hat{\beta}) = \frac{1}{d}\sum_{\ell=0}^{d-1} \bar{x}_{s,m,\ell}(\hat{\beta})$, and $V_{s,m}(\hat{\beta}) = \frac{1}{d}\sum_{\ell=0}^{d-1} \left[\frac{A^{(2)}_{s,m,\ell}}{A^{(0)}_{s,m,\ell}} - \bar{x}_{s,m,\ell}\bar{x}_{s,m,\ell}^\top\right]$.

The **unscaled Schoenfeld residual** for event $i$ (total $D = \sum_{s,m} d_{s,m}$ events) is:

$$r_i = x_i - \bar{x}_{s,m}(\hat{\beta}) \in \mathbb{R}^p.$$

Following Grambsch & Therneau (1994), let $\widehat{V}_{\text{avg}} = \frac{1}{D}\mathcal{I}(\hat{\beta})$ be the average per-event information matrix, so $\widehat{V}_{\text{avg}}^{-1} = D \, \mathcal{I}(\hat{\beta})^{-1}$. The **scaled Schoenfeld residual** is:

$$r_i^* = \hat{\beta} + D \, \mathcal{I}(\hat{\beta})^{-1} r_i \in \mathbb{R}^p.$$

### 5.2 Time Transformations $g(t)$

Supported transformations matching `survival::cox.zph(transform = ...)`:
- `km` (default): $g(t) = 1 - \hat{S}_{\text{KM}}(t^-)$ (left-continuous overall Kaplan-Meier survival function, matching `survival::cox.zph`'s `findInterval(times, temp$time, left.open = TRUE)`).
- `identity`: $g(t) = t$.
- `log`: $g(t) = \ln(t)$ (requires $t > 0$).
- `rank`: $g(t_k) = \operatorname{rank}(t_k)$ among event times (mid-ranks for ties).

Center the transformed event times: $\tilde{g}_k = g(t_k) - \bar{g}$, where $\bar{g} = \frac{1}{D} \sum_{k=1}^D g(t_k)$.

### 5.3 Exact Grambsch-Therneau Test Statistics

Modern `survival::cox.zph` (v3.0+, exact score test of $H_0: \theta = 0$ in $\beta(t) = \beta + \theta \tilde{g}(t)$) computes:

1. **Global Test** ($\text{df} = p$):
   Let $u_g = \sum_{k=1}^D \tilde{g}_k r_k \in \mathbb{R}^p$, and let the exact score-test information matrix be:
   $$I_g = \sum_{k=1}^D \tilde{g}_k^2 V_k - \left(\sum_{k=1}^D \tilde{g}_k V_k\right) \mathcal{I}(\hat{\beta})^{-1} \left(\sum_{k=1}^D \tilde{g}_k V_k\right),$$
   where $V_k = V_{s(k), m(k)}(\hat{\beta})$ is the per-event covariance matrix at event $k$ (weighted by $w_k$). Then:
   $$T_{\text{global}} = u_g^\top I_g^{-1} u_g \sim \chi^2_p.$$
2. **Per-Covariate Test** ($\text{df} = 1$ for covariate $j \in \{1, \dots, p\}$):
   $$T_j = \frac{(u_{g, j})^2}{(I_g)_{jj}} \sim \chi^2_1$$
   (exact score test matching `survival::cox.zph` v3+; we also expose the classic Grambsch-Therneau (1994) approximation using $I_g^{\text{approx}} = \left(\sum_k \tilde{g}_k^2\right) \frac{1}{D}\mathcal{I}(\hat{\beta})$ and correlation $\rho_j = \operatorname{corr}(\tilde{g}, r_{\cdot, j}^*)$).

---

## 6. Restricted Mean Survival Time (RMST)

### 6.1 Point Estimator

For a specified truncation horizon $\tau > 0$ (satisfying $\tau \le \max_i T_i$, or user-chosen horizon), the Restricted Mean Survival Time is the area under the survival curve up to $\tau$:

$$\mu(\tau) = \mathbb{E}\bigl[\min(T^*, \tau)\bigr] = \int_0^\tau S(t) \, dt.$$

Let $0 = t_0 < t_1 < t_2 < \dots < t_L < t_{L+1} = \tau$ where $t_1, \dots, t_L$ are the distinct event times strictly less than $\tau$ (with $\hat{S}(t_0) = 1$). Because $\hat{S}(t)$ is a right-continuous step function:

$$\widehat{\operatorname{RMST}}(\tau) = \sum_{\ell=0}^{L} \hat{S}(t_\ell) \bigl(t_{\ell+1} - t_\ell\bigr).$$

### 6.2 Greenwood Variance of RMST

For each event time $t_k \le \tau$ ($k = 1, \dots, L$), define the tail area from $t_k$ to $\tau$:

$$A_k = \int_{t_k}^\tau \hat{S}(t) \, dt = \sum_{\ell=k}^{L} \hat{S}(t_\ell) \bigl(t_{\ell+1} - t_\ell\bigr).$$

Applying the functional delta method / Greenwood covariance structure $\widehat{\operatorname{Cov}}(\hat{S}(u), \hat{S}(v)) = \hat{S}(u)\hat{S}(v) \sum_{t_k \le \min(u, v)} \frac{d_k}{Y(t_k)(Y(t_k) - d_k)}$ gives the exact closed-form variance (Irwin, 1949; Zhao et al., 2016; `survRM2`):

$$\widehat{\operatorname{Var}}\!\left(\widehat{\operatorname{RMST}}(\tau)\right) = \sum_{k=1}^{L} \frac{d_k}{Y(t_k)\bigl(Y(t_k) - d_k\bigr)} A_k^2.$$

If $Y(t_k) = d_k$ at some $t_k < \tau$, then $\hat{S}(t) = 0$ for all $t \ge t_k$, hence $A_k = 0$ and the $k$-th term contributes $0$.

**Restricted Mean Time Lost (RMTL):**
$$\widehat{\operatorname{RMTL}}(\tau) = \tau - \widehat{\operatorname{RMST}}(\tau), \qquad \widehat{\operatorname{Var}}\!\left(\widehat{\operatorname{RMTL}}(\tau)\right) = \widehat{\operatorname{Var}}\!\left(\widehat{\operatorname{RMST}}(\tau)\right).$$

**Two-Sample RMST Comparison (Arm 1 vs. Arm 0 at common horizon $\tau$):**
- **Difference**: $\hat{\Delta}(\tau) = \widehat{\operatorname{RMST}}_1(\tau) - \widehat{\operatorname{RMST}}_0(\tau)$, with $\widehat{\operatorname{SE}}(\hat{\Delta}) = \sqrt{\widehat{V}_1 + \widehat{V}_0}$, Wald $z = \hat{\Delta} / \widehat{\operatorname{SE}}(\hat{\Delta})$, and $1-\alpha$ CI $\hat{\Delta} \pm z_{1-\alpha/2}\widehat{\operatorname{SE}}(\hat{\Delta})$.
- **Ratio (RMST Ratio)**: $\hat{R}(\tau) = \widehat{\operatorname{RMST}}_1(\tau) / \widehat{\operatorname{RMST}}_0(\tau)$, with log-scale delta-method SE
  $$\widehat{\operatorname{SE}}\bigl(\ln \hat{R}(\tau)\bigr) = \sqrt{\frac{\widehat{V}_1}{\widehat{\operatorname{RMST}}_1(\tau)^2} + \frac{\widehat{V}_0}{\widehat{\operatorname{RMST}}_0(\tau)^2}},$$
  and back-transformed $1-\alpha$ CI $\hat{R}(\tau) \exp\bigl(\pm z_{1-\alpha/2}\widehat{\operatorname{SE}}(\ln \hat{R})\bigr)$.

---

## 7. Special Functions and Numerical Linear Algebra

All statistical primitives are implemented in pure Rust (`std` only) to full IEEE-754 `f64` accuracy ($\approx 10^{-15}$):

- **Error function & Standard Normal CDF**: Rational minimax approximation (Cody, 1969) for $\operatorname{erfc}(x)$ achieving $|\text{rel err}| < 10^{-15}$ across $\mathbb{R}$, with $\Phi(z) = \frac{1}{2}\operatorname{erfc}(-z / \sqrt{2})$.
- **Normal Quantile $\Phi^{-1}(p)$**: Acklam's (2003) rational approximation refined by one Halley iteration to full 53-bit precision.
- **Chi-Square Survival Function $P(\chi^2_\nu \ge x) = Q(\nu/2, x/2)$**: Regularized upper incomplete gamma function via series expansion for $x/2 < \nu/2 + 1$ and Lentz's modified continued fraction for $x/2 \ge \nu/2 + 1$, using Lanczos $\ln\Gamma(a)$ with $g = 7, n = 9$.
- **Symmetric Positive Definite Linear Solver**: Cholesky decomposition $L L^\top = A$ ($O(p^3/3)$) with explicit diagonal-pivot check; falls back to Bunch-Kaufman / Gaussian elimination with complete pivoting or minimal ridge regularization when $\mathcal{I}$ is rank-deficient.
- **Matrix Inversion**: Triangular solve $L^{-1}$ followed by $(L^{-1})^\top L^{-1}$ (or complete-pivoted LU inverse when non-SPD).
- **Compensated Summation**: Neumaier (1974) compensated summation for long risk-set / variance accumulations when $N \ge 10^5$.

---

## 8. Edge Cases & Input Validation

All validation errors return typed `Result<T, CoxphError>` without panicking:
- Empty datasets ($N = 0$), dimension mismatch ($X$ row count $\neq N$, column count $p = 0$ when required).
- Non-finite values (`NaN`, `±inf`) in times, covariates, offsets, or weights.
- Non-positive weights ($w_i \le 0$).
- Zero events ($\sum \delta_i = 0$ or zero primary-cause events in Fine-Gray).
- Collinear / constant covariates detected via Cholesky/pivoted rank check.
- Monotone likelihood (complete separation) handled by step-halving and explicit `ConvergenceFailed` / `SingularInformationMatrix` error reporting.
- Invalid RMST horizon ($\tau \le 0$ or $\tau > \max_i T_i$ when extrapolation is disallowed).
- Invalid significance level ($\alpha \notin (0, 1)$).

---

## 9. Complexity Summary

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

---

## 10. Academic References

1. **Cox, D. R. (1972).** Regression models and life-tables (with discussion). *Journal of the Royal Statistical Society: Series B (Methodological)*, 34(2), 187–220.
2. **Breslow, N. (1974).** Covariance analysis of censored survival data. *Biometrics*, 30(1), 89–99.
3. **Efron, B. (1977).** The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association*, 72(359), 557–565.
4. **Fine, J. P., & Gray, R. J. (1999).** A proportional hazards model for the subdistribution of a competing risk. *Journal of the American Statistical Association*, 94(446), 496–509.
5. **Grambsch, P. M., & Therneau, T. M. (1994).** Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526.
6. **Kaplan, E. L., & Meier, P. (1958).** Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481.
7. **Nelson, W. (1972).** Theory and applications of hazard plotting for censored failure data. *Technometrics*, 14(4), 945–966.
8. **Aalen, O. O. (1978).** Nonparametric inference for a family of counting processes. *The Annals of Statistics*, 6(4), 701–726.
9. **Aalen, O. O., & Johansen, S. (1978).** An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5(3), 141–150.
10. **Lin, D. Y., & Wei, L. J. (1989).** The robust inference for the Cox proportional hazards model. *Journal of the American Statistical Association*, 84(408), 1074–1078.
11. **Irwin, J. O. (1949).** The standard error of an estimate of expectation of life, with special reference to expectation of tumourless life in experiments with mice. *Journal of Hygiene*, 47(2), 188–189.
12. **Zhao, L., Claggett, B., Tian, L., Uno, H., Pfeffer, M. A., Solomon, S. D., Trippa, L., & Wei, L. J. (2016).** On the restricted mean survival time curve in survival analysis. *Biometrics*, 72(1), 215–221.
13. **Kawaguchi, E. S., Shen, J. I., Li, G., & Suchard, M. A. (2020).** A fast and scalable implementation method for competing risks data with the R package `fastcmprsk`. *BMC Medical Research Methodology*, 20, 90.
