"""Zero-dependency Python wrapper for the pure-Rust ``coxph-cli`` survival engine.

Provides automatic CSV/JSON marshaling and NumPy ``ndarray`` return types for:
  - Cox Proportional Hazards (Efron / Breslow ties, stratification, weights,
    offsets, Lin-Wei robust SEs, and parallel nonparametric bootstrap)
  - Fine & Gray (1999) competing-risks subdistribution hazards
  - Kaplan-Meier survival & Nelson-Aalen cumulative hazard curves
  - Aalen-Johansen Cumulative Incidence Function (CIF)
  - Restricted Mean Survival Time (one-sample and two-sample comparison)
  - Grambsch-Therneau Schoenfeld proportional-hazards tests

Requires only the Python standard library, NumPy, and a compiled ``coxph-cli``
binary (``cargo build --release``). Pandas DataFrames are accepted via duck
typing without importing pandas.

Runnable doctest (requires compiled ``coxph-cli`` binary):

>>> import numpy as np
>>> from coxph_py import fit_cox, kaplan_meier, rmst, schoenfeld_test
>>> rng = np.random.default_rng(2026)
>>> n = 200
>>> x1 = rng.normal(size=n)
>>> x2 = rng.integers(0, 2, size=n).astype(float)
>>> rate = 0.25 * np.exp(0.6 * x1 - 0.5 * x2)
>>> t_ev = rng.exponential(1.0 / rate)
>>> t_c = rng.exponential(1.0 / 0.15, size=n)
>>> time = np.minimum(t_ev, t_c)
>>> event = (t_ev <= t_c).astype(int)
>>> res = fit_cox(time, event, np.column_stack([x1, x2]), covariates=["x1", "x2"], robust=True)
>>> bool(res.converged) and res.coefficients.shape == (2,)
True
>>> isinstance(res.coefficients, np.ndarray) and isinstance(res.robust_std_errors, np.ndarray)
True
>>> bool(res.coefficients[0] > 0.0 and res.coefficients[1] < 0.0)
True
>>> km = kaplan_meier(time, event)
>>> bool(isinstance(km.survival, np.ndarray) and np.all((km.survival >= 0.0) & (km.survival <= 1.0)))
True
>>> r_est = rmst(time, event, tau=float(np.quantile(time, 0.75)))
>>> bool(0.0 < r_est.rmst <= r_est.tau and r_est.std_err > 0.0)
True
>>> zph = schoenfeld_test(time, event, np.column_stack([x1, x2]), covariates=["x1", "x2"])
>>> bool(zph.rho.shape == (2,) and 0.0 <= zph.global_p <= 1.0)
True
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "ChiSquareTest",
    "CifResult",
    "CoxResult",
    "CoxphCliError",
    "FineGrayResult",
    "KaplanMeierResult",
    "RmstCompareResult",
    "RmstResult",
    "SchoenfeldResult",
    "aalen_johansen_cif",
    "find_coxph_cli",
    "fit_cox",
    "fit_cox_df",
    "fit_fine_gray",
    "fit_fine_gray_df",
    "kaplan_meier",
    "rmst",
    "schoenfeld_test",
]

_COL_TIME = "coxph_time"
_COL_EVENT = "coxph_event"
_COL_STATUS = "coxph_status"
_COL_STRATA = "coxph_strata"
_COL_WEIGHT = "coxph_weight"
_COL_OFFSET = "coxph_offset"
_COL_ARM = "coxph_arm"


class CoxphCliError(RuntimeError):
    """Raised when ``coxph-cli`` exits with a non-zero status or invalid output."""

    def __init__(self, message: str, returncode: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


@dataclass(frozen=True)
class ChiSquareTest:
    """Global chi-square hypothesis test summary (LRT, Wald, or Score)."""

    statistic: float
    df: int
    p_value: float


@dataclass(frozen=True)
class CoxResult:
    """Fitted Cox Proportional Hazards model with NumPy array fields."""

    covariates: list[str]
    coefficients: FloatArray
    std_errors: FloatArray
    hazard_ratios: FloatArray
    hr_lower_ci: FloatArray
    hr_upper_ci: FloatArray
    z_scores: FloatArray
    p_values: FloatArray
    n_obs: int
    n_events: int
    n_strata: int
    iterations: int
    converged: bool
    ties: str
    log_likelihood_null: float
    log_likelihood: float
    lrt: ChiSquareTest
    wald: ChiSquareTest
    score: ChiSquareTest
    robust_std_errors: FloatArray | None = None
    concordance: float | None = None
    baseline_cum_hazard_last: float | None = None
    bootstrap_std_errors: FloatArray | None = None
    bootstrap_ci_lower: FloatArray | None = None
    bootstrap_ci_upper: FloatArray | None = None
    bootstrap_replicates: int | None = None
    bootstrap_converged: int | None = None
    raw: dict[str, Any] | None = None

    def summary(self) -> str:
        """Return a publication-style plain-text coefficient table."""
        lines = [
            (
                f"Cox Proportional Hazards ({self.ties} ties, N={self.n_obs}, "
                f"events={self.n_events}, strata={self.n_strata}, iters={self.iterations})"
            ),
            (
                f"logLik = {self.log_likelihood:.4f} (null = {self.log_likelihood_null:.4f}) | "
                f"LRT = {self.lrt.statistic:.2f} (df={self.lrt.df}, p={self.lrt.p_value:.3e})"
            ),
        ]
        if self.concordance is not None:
            lines[-1] += f" | C-index = {self.concordance:.4f}"
        has_rob = self.robust_std_errors is not None
        has_boot = self.bootstrap_std_errors is not None
        hdr = f"{'Covariate':<20} {'Beta':>10} {'SE':>10}"
        if has_rob:
            hdr += f" {'RobustSE':>10}"
        if has_boot:
            hdr += f" {'BootSE':>10}"
        hdr += f" {'HR':>10} {'95% CI':>21} {'z':>8} {'p-value':>10}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for j, name in enumerate(self.covariates):
            row = f"{name:<20} {self.coefficients[j]:>10.5f} {self.std_errors[j]:>10.5f}"
            if has_rob and self.robust_std_errors is not None:
                row += f" {self.robust_std_errors[j]:>10.5f}"
            if has_boot and self.bootstrap_std_errors is not None:
                row += f" {self.bootstrap_std_errors[j]:>10.5f}"
            ci = f"[{self.hr_lower_ci[j]:.4f}, {self.hr_upper_ci[j]:.4f}]"
            row += f" {self.hazard_ratios[j]:>10.4f} {ci:>21} {self.z_scores[j]:>8.3f} {self.p_values[j]:>10.3e}"
            lines.append(row)
        return "\n".join(lines)


@dataclass(frozen=True)
class FineGrayResult:
    """Fitted Fine & Gray (1999) competing-risks subdistribution hazards model."""

    covariates: list[str]
    coefficients: FloatArray
    std_errors: FloatArray
    naive_std_errors: FloatArray
    sub_hazard_ratios: FloatArray
    shr_lower_ci: FloatArray
    shr_upper_ci: FloatArray
    z_scores: FloatArray
    p_values: FloatArray
    target_cause: int
    n_obs: int
    n_events_primary: int
    n_events_competing: int
    n_censored: int
    iterations: int
    converged: bool
    log_likelihood_null: float
    log_likelihood: float
    wald: ChiSquareTest
    raw: dict[str, Any] | None = None

    def summary(self) -> str:
        """Return a publication-style plain-text subdistribution hazard table."""
        lines = [
            (
                f"Fine & Gray Competing Risks (cause={self.target_cause}, N={self.n_obs}, "
                f"primary={self.n_events_primary}, competing={self.n_events_competing}, "
                f"censored={self.n_censored})"
            ),
            (
                f"pseudo-logLik = {self.log_likelihood:.4f} (null = {self.log_likelihood_null:.4f}) | "
                f"Wald = {self.wald.statistic:.2f} (df={self.wald.df}, p={self.wald.p_value:.3e})"
            ),
        ]
        hdr = (
            f"{'Covariate':<20} {'SubBeta':>10} {'FG_SE':>10} {'NaiveSE':>10} "
            f"{'SHR':>10} {'95% CI':>21} {'z':>8} {'p-value':>10}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for j, name in enumerate(self.covariates):
            ci = f"[{self.shr_lower_ci[j]:.4f}, {self.shr_upper_ci[j]:.4f}]"
            lines.append(
                f"{name:<20} {self.coefficients[j]:>10.5f} {self.std_errors[j]:>10.5f} "
                f"{self.naive_std_errors[j]:>10.5f} {self.sub_hazard_ratios[j]:>10.4f} "
                f"{ci:>21} {self.z_scores[j]:>8.3f} {self.p_values[j]:>10.3e}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class KaplanMeierResult:
    """Kaplan-Meier survival and Nelson-Aalen cumulative hazard curves."""

    n_obs: int
    n_events_total: int
    max_time: float
    times: FloatArray
    n_risk: FloatArray
    n_event: FloatArray
    survival: FloatArray
    std_err: FloatArray
    lower_ci: FloatArray
    upper_ci: FloatArray
    nelson_aalen_cum_hazard: FloatArray
    nelson_aalen_std_err: FloatArray
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class CifResult:
    """Aalen-Johansen Cumulative Incidence Function curve for a target cause."""

    target_cause: int
    times: FloatArray
    cif: FloatArray
    std_err: FloatArray
    lower_ci: FloatArray
    upper_ci: FloatArray
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class RmstResult:
    """One-sample Restricted Mean Survival Time (RMST) and RMTL."""

    tau: float
    rmst: float
    std_err: float
    lower_ci: float
    upper_ci: float
    rmtl: float
    rmtl_lower_ci: float
    rmtl_upper_ci: float
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class RmstCompareResult:
    """Two-sample Restricted Mean Survival Time difference and ratio tests."""

    tau: float
    arm0_rmst: float
    arm0_se: float
    arm1_rmst: float
    arm1_se: float
    diff: float
    diff_se: float
    diff_lower_ci: float
    diff_upper_ci: float
    diff_p_value: float
    ratio: float
    ratio_lower_ci: float
    ratio_upper_ci: float
    ratio_p_value: float
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class SchoenfeldResult:
    """Grambsch-Therneau Schoenfeld residual proportional-hazards test."""

    n_events: int
    covariates: list[str]
    rho: FloatArray
    chi2: FloatArray
    p_values: FloatArray
    global_stat: float
    global_df: int
    global_p: float
    raw: dict[str, Any] | None = None

    def summary(self) -> str:
        """Return a formatted Schoenfeld PH diagnostic table."""
        hdr = f"{'Covariate':<20} {'rho':>10} {'chi2':>10} {'p-value':>10}"
        lines = [
            f"Grambsch-Therneau Schoenfeld PH Test (events={self.n_events})",
            hdr,
            "-" * len(hdr),
        ]
        for j, name in enumerate(self.covariates):
            lines.append(
                f"{name:<20} {self.rho[j]:>10.5f} {self.chi2[j]:>10.4f} {self.p_values[j]:>10.3e}"
            )
        lines.append("-" * len(hdr))
        lines.append(
            f"{'GLOBAL':<20} {'':>10} {self.global_stat:>10.4f} {self.global_p:>10.3e} "
            f"(df={self.global_df})"
        )
        return "\n".join(lines)


def find_coxph_cli(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``coxph-cli`` executable.

    Search order:
      1. Explicit ``binary`` argument.
      2. ``COXPH_CLI`` environment variable.
      3. ``$CARGO_TARGET_DIR/{release,debug}/coxph-cli`` (if set).
      4. Repository-relative ``../../target/{release,debug}/coxph-cli``.
      5. Working-directory ``target/{release,debug}/coxph-cli``.
      6. ``coxph-cli`` on ``PATH``.
    """
    exe_name = "coxph-cli.exe" if os.name == "nt" else "coxph-cli"

    def _is_exec(p: Path) -> bool:
        return p.is_file() and os.access(p, os.X_OK)

    if binary is not None:
        p = Path(binary).expanduser()
        if _is_exec(p):
            return p.resolve()
        raise FileNotFoundError(f"coxph-cli binary not found or not executable: {p}")

    env_bin = os.environ.get("COXPH_CLI")
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_exec(p):
            return p.resolve()
        raise FileNotFoundError(f"COXPH_CLI points to missing/non-executable path: {p}")

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        candidates.extend([tdir / "release" / exe_name, tdir / "debug" / exe_name])

    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend([repo_root / "target" / "release" / exe_name, repo_root / "target" / "debug" / exe_name])
    cwd = Path.cwd()
    candidates.extend([cwd / "target" / "release" / exe_name, cwd / "target" / "debug" / exe_name])

    for cand in candidates:
        if _is_exec(cand):
            return cand.resolve()

    which_hit = shutil.which(exe_name) or shutil.which("coxph-cli")
    if which_hit:
        return Path(which_hit).resolve()

    raise FileNotFoundError(
        "Could not locate 'coxph-cli'. Build it with `cargo build --release` from the "
        "coxph-rs repository root, add it to PATH, or set COXPH_CLI=/path/to/coxph-cli."
    )


def _as_1d_float(values: ArrayLike, name: str, expected_len: int | None = None) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"'{name}' must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"'{name}' must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains NaN or infinite values")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"'{name}' has length {arr.shape[0]}, expected {expected_len}")
    return arr


def _as_1d_int(values: ArrayLike, name: str, expected_len: int | None = None) -> NDArray[np.int64]:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"'{name}' must be 1-dimensional, got shape {raw.shape}")
    if raw.size == 0:
        raise ValueError(f"'{name}' must be non-empty")
    if raw.dtype == np.bool_:
        arr = raw.astype(np.int64)
    else:
        flt = raw.astype(np.float64)
        if not np.all(np.isfinite(flt)):
            raise ValueError(f"'{name}' contains NaN or infinite values")
        if not np.all(np.floor(flt) == flt):
            raise ValueError(f"'{name}' must contain integer event/status codes")
        arr = flt.astype(np.int64)
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"'{name}' has length {arr.shape[0]}, expected {expected_len}")
    return arr


def _as_2d_covariates(
    X: ArrayLike,
    n_obs: int,
    covariates: Sequence[str] | None = None,
) -> tuple[FloatArray, list[str]]:
    inferred_names: list[str] | None = None
    if covariates is None and hasattr(X, "columns"):
        inferred_names = [str(c) for c in X.columns]  # type: ignore[union-attr]

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"'X' must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] != n_obs:
        raise ValueError(f"'X' has {arr.shape[0]} rows, expected {n_obs}")
    if arr.shape[1] == 0:
        raise ValueError("'X' must have at least one covariate column")
    if not np.all(np.isfinite(arr)):
        raise ValueError("'X' contains NaN or infinite values")

    p = arr.shape[1]
    if covariates is not None:
        names = [str(c) for c in covariates]
        if len(names) != p:
            raise ValueError(f"len(covariates)={len(names)} does not match X.shape[1]={p}")
    elif inferred_names is not None and len(inferred_names) == p:
        names = inferred_names
    else:
        names = [f"x{j + 1}" for j in range(p)]
    return arr, names


def _write_csv(path: Path, columns: list[tuple[str, Sequence[Any] | NDArray[Any]]]) -> None:
    """Write columns to RFC-4180 CSV with full IEEE-754 float precision."""
    n = len(columns[0][1])
    headers = [name for name, _ in columns]
    formatted_cols: list[list[str]] = []
    for _, col in columns:
        if isinstance(col, np.ndarray) and np.issubdtype(col.dtype, np.floating):
            formatted_cols.append([f"{v:.17g}" for v in col.tolist()])
        elif isinstance(col, np.ndarray) and np.issubdtype(col.dtype, np.integer):
            formatted_cols.append([str(v) for v in col.tolist()])
        else:
            formatted_cols.append([str(v) for v in col])

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(n):
            writer.writerow([col[i] for col in formatted_cols])


def _run_cli_json(
    subcommand: str,
    cli_args: list[str],
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    exe = find_coxph_cli(binary)
    cmd = [str(exe), subcommand, *cli_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or proc.stdout.strip() or f"exit status {proc.returncode}"
        raise CoxphCliError(
            f"coxph-cli {subcommand} failed (code {proc.returncode}): {err_msg}",
            returncode=proc.returncode,
            stderr=proc.stderr,
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CoxphCliError(
            f"coxph-cli {subcommand} returned invalid JSON: {exc}",
            returncode=proc.returncode,
            stderr=proc.stderr,
        ) from exc


def _to_f64_array(values: Sequence[float | None]) -> FloatArray:
    return np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float64)


def _parse_chi2(obj: Mapping[str, Any]) -> ChiSquareTest:
    return ChiSquareTest(
        statistic=float(obj["statistic"]),
        df=int(obj["df"]),
        p_value=float(obj["p_value"]),
    )


def _extract_df_column(data: Any, col: str) -> Any:
    if isinstance(data, Mapping):
        if col not in data:
            raise KeyError(f"Column '{col}' not found in data")
        return data[col]
    return data[col]


def _extract_df_columns(data: Any) -> list[str]:
    if isinstance(data, Mapping):
        return [str(k) for k in data]
    if hasattr(data, "columns"):
        return [str(c) for c in data.columns]
    raise TypeError("Expected a DataFrame or column mapping (dict of arrays)")


def fit_cox(
    time: ArrayLike,
    event: ArrayLike,
    X: ArrayLike,
    *,
    covariates: Sequence[str] | None = None,
    strata: ArrayLike | Sequence[Any] | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    ties: str = "efron",
    alpha: float = 0.05,
    robust: bool = False,
    bootstrap: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> CoxResult:
    """Fit a Cox Proportional Hazards model via ``coxph-cli``.

    Parameters
    ----------
    time:
        1D array of positive follow-up / event times.
    event:
        1D binary event indicator (``1``/``True`` = event, ``0``/``False`` = right-censored).
    X:
        2D covariate matrix of shape ``(n, p)`` (or 1D array for ``p = 1``).
    covariates:
        Optional length-``p`` sequence of covariate names.
    strata:
        Optional 1D stratum labels (numeric or string) for stratified baseline hazards.
    weights:
        Optional 1D positive observation weights.
    offset:
        Optional 1D linear-predictor offsets.
    ties:
        Tie-handling approximation: ``"efron"`` (default) or ``"breslow"``.
    alpha:
        Two-sided significance level for hazard-ratio confidence intervals (default ``0.05``).
    robust:
        If ``True``, compute Lin & Wei (1989) robust sandwich standard errors.
    bootstrap:
        Optional positive integer ``B`` to run ``B`` parallel nonparametric bootstrap replicates.
    threads:
        Worker thread count (``0`` = auto-detect available CPU parallelism).
    binary:
        Optional explicit path to the compiled ``coxph-cli`` executable.
    """
    if ties not in ("efron", "breslow"):
        raise ValueError(f"ties must be 'efron' or 'breslow', got {ties!r}")
    if bootstrap is not None and bootstrap < 1:
        raise ValueError(f"bootstrap must be a positive integer, got {bootstrap}")

    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    e_arr = _as_1d_int(event, "event", expected_len=n)
    if np.any((e_arr != 0) & (e_arr != 1)):
        raise ValueError("'event' must contain only binary 0/1 indicators")
    x_mat, cov_names = _as_2d_covariates(X, n, covariates)

    internal_covs = [f"x{j}" for j in range(x_mat.shape[1])]
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_EVENT, e_arr)]
    for j, cname in enumerate(internal_covs):
        columns.append((cname, x_mat[:, j]))

    extra_args: list[str] = []
    if strata is not None:
        s_list = np.asarray(strata).tolist()
        if len(s_list) != n:
            raise ValueError(f"'strata' has length {len(s_list)}, expected {n}")
        columns.append((_COL_STRATA, s_list))
        extra_args.extend(["--strata", _COL_STRATA])
    if weights is not None:
        w_arr = _as_1d_float(weights, "weights", expected_len=n)
        columns.append((_COL_WEIGHT, w_arr))
        extra_args.extend(["--weight", _COL_WEIGHT])
    if offset is not None:
        o_arr = _as_1d_float(offset, "offset", expected_len=n)
        columns.append((_COL_OFFSET, o_arr))
        extra_args.extend(["--offset", _COL_OFFSET])

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)

        cli_args = [
            "--input",
            str(csv_path),
            "--time",
            _COL_TIME,
            "--event",
            _COL_EVENT,
            "--covariates",
            ",".join(internal_covs),
            "--ties",
            ties,
            "--alpha",
            f"{alpha:.17g}",
            "--threads",
            str(int(threads)),
            *extra_args,
        ]
        if robust:
            cli_args.append("--robust")

        subcmd = "cox"
        if bootstrap is not None:
            subcmd = "estimate"
            cli_args.extend(["--model", "cox", "--bootstrap", str(int(bootstrap))])

        payload = _run_cli_json(subcmd, cli_args, binary=binary)

    boot_obj = payload.get("bootstrap")
    return CoxResult(
        covariates=list(cov_names),
        coefficients=_to_f64_array(payload["coefficients"]),
        std_errors=_to_f64_array(payload["std_errors"]),
        hazard_ratios=_to_f64_array(payload["hazard_ratios"]),
        hr_lower_ci=_to_f64_array(payload["hr_lower_ci"]),
        hr_upper_ci=_to_f64_array(payload["hr_upper_ci"]),
        z_scores=_to_f64_array(payload["z_scores"]),
        p_values=_to_f64_array(payload["p_values"]),
        n_obs=int(payload["n_obs"]),
        n_events=int(payload["n_events"]),
        n_strata=int(payload["n_strata"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        ties=str(payload["ties"]),
        log_likelihood_null=float(payload["log_likelihood_null"]),
        log_likelihood=float(payload["log_likelihood"]),
        lrt=_parse_chi2(payload["lrt"]),
        wald=_parse_chi2(payload["wald"]),
        score=_parse_chi2(payload["score"]),
        robust_std_errors=(
            _to_f64_array(payload["robust_std_errors"])
            if "robust_std_errors" in payload
            else None
        ),
        concordance=float(payload["concordance"]) if "concordance" in payload else None,
        baseline_cum_hazard_last=(
            float(payload["baseline_cum_hazard_last"])
            if "baseline_cum_hazard_last" in payload
            else None
        ),
        bootstrap_std_errors=(
            _to_f64_array(boot_obj["bootstrap_std_errors"]) if boot_obj else None
        ),
        bootstrap_ci_lower=_to_f64_array(boot_obj["ci_lower"]) if boot_obj else None,
        bootstrap_ci_upper=_to_f64_array(boot_obj["ci_upper"]) if boot_obj else None,
        bootstrap_replicates=int(boot_obj["n_replicates"]) if boot_obj else None,
        bootstrap_converged=int(boot_obj["n_converged"]) if boot_obj else None,
        raw=payload,
    )


def fit_cox_df(
    data: Any,
    *,
    time: str = "time",
    event: str = "event",
    covariates: Sequence[str] | None = None,
    strata: str | None = None,
    weights: str | None = None,
    offset: str | None = None,
    ties: str = "efron",
    alpha: float = 0.05,
    robust: bool = False,
    bootstrap: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> CoxResult:
    """Convenience wrapper accepting a pandas DataFrame or dict of arrays."""
    excluded = {time, event}
    for opt in (strata, weights, offset):
        if opt is not None:
            excluded.add(opt)
    if covariates is None:
        cov_cols = [c for c in _extract_df_columns(data) if c not in excluded]
    else:
        cov_cols = list(covariates)
    if not cov_cols:
        raise ValueError("No covariate columns specified or remaining after excluding survival columns")

    x_mat = np.column_stack([np.asarray(_extract_df_column(data, c), dtype=np.float64) for c in cov_cols])
    return fit_cox(
        _extract_df_column(data, time),
        _extract_df_column(data, event),
        x_mat,
        covariates=cov_cols,
        strata=_extract_df_column(data, strata) if strata is not None else None,
        weights=_extract_df_column(data, weights) if weights is not None else None,
        offset=_extract_df_column(data, offset) if offset is not None else None,
        ties=ties,
        alpha=alpha,
        robust=robust,
        bootstrap=bootstrap,
        threads=threads,
        binary=binary,
    )


def fit_fine_gray(
    time: ArrayLike,
    status: ArrayLike,
    X: ArrayLike,
    *,
    covariates: Sequence[str] | None = None,
    cause: int = 1,
    ties: str = "breslow",
    weights: ArrayLike | None = None,
    alpha: float = 0.05,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> FineGrayResult:
    """Fit a Fine & Gray (1999) competing-risks subdistribution hazards model."""
    if ties not in ("breslow", "efron"):
        raise ValueError(f"ties must be 'breslow' or 'efron', got {ties!r}")
    if not (1 <= int(cause) <= 255):
        raise ValueError(f"cause must be in [1, 255], got {cause}")

    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    s_arr = _as_1d_int(status, "status", expected_len=n)
    if np.any((s_arr < 0) | (s_arr > 255)):
        raise ValueError("'status' codes must be integers in [0, 255]")
    x_mat, cov_names = _as_2d_covariates(X, n, covariates)

    internal_covs = [f"x{j}" for j in range(x_mat.shape[1])]
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_STATUS, s_arr)]
    for j, cname in enumerate(internal_covs):
        columns.append((cname, x_mat[:, j]))

    extra_args: list[str] = []
    if weights is not None:
        w_arr = _as_1d_float(weights, "weights", expected_len=n)
        columns.append((_COL_WEIGHT, w_arr))
        extra_args.extend(["--weight", _COL_WEIGHT])

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)
        cli_args = [
            "--input",
            str(csv_path),
            "--time",
            _COL_TIME,
            "--status",
            _COL_STATUS,
            "--covariates",
            ",".join(internal_covs),
            "--cause",
            str(int(cause)),
            "--ties",
            ties,
            "--alpha",
            f"{alpha:.17g}",
            "--threads",
            str(int(threads)),
            *extra_args,
        ]
        payload = _run_cli_json("fine-gray", cli_args, binary=binary)

    return FineGrayResult(
        covariates=list(cov_names),
        coefficients=_to_f64_array(payload["coefficients"]),
        std_errors=_to_f64_array(payload["std_errors"]),
        naive_std_errors=_to_f64_array(payload["naive_std_errors"]),
        sub_hazard_ratios=_to_f64_array(payload["sub_hazard_ratios"]),
        shr_lower_ci=_to_f64_array(payload["shr_lower_ci"]),
        shr_upper_ci=_to_f64_array(payload["shr_upper_ci"]),
        z_scores=_to_f64_array(payload["z_scores"]),
        p_values=_to_f64_array(payload["p_values"]),
        target_cause=int(payload["target_cause"]),
        n_obs=int(payload["n_obs"]),
        n_events_primary=int(payload["n_events_primary"]),
        n_events_competing=int(payload["n_events_competing"]),
        n_censored=int(payload["n_censored"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        log_likelihood_null=float(payload["log_likelihood_null"]),
        log_likelihood=float(payload["log_likelihood"]),
        wald=_parse_chi2(payload["wald"]),
        raw=payload,
    )


def fit_fine_gray_df(
    data: Any,
    *,
    time: str = "time",
    status: str = "status",
    covariates: Sequence[str] | None = None,
    cause: int = 1,
    ties: str = "breslow",
    weights: str | None = None,
    alpha: float = 0.05,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> FineGrayResult:
    """Convenience Fine-Gray wrapper accepting a DataFrame or dict of arrays."""
    excluded = {time, status}
    if weights is not None:
        excluded.add(weights)
    cov_cols = (
        [c for c in _extract_df_columns(data) if c not in excluded]
        if covariates is None
        else list(covariates)
    )
    if not cov_cols:
        raise ValueError("No covariate columns specified or remaining")
    x_mat = np.column_stack([np.asarray(_extract_df_column(data, c), dtype=np.float64) for c in cov_cols])
    return fit_fine_gray(
        _extract_df_column(data, time),
        _extract_df_column(data, status),
        x_mat,
        covariates=cov_cols,
        cause=cause,
        ties=ties,
        weights=_extract_df_column(data, weights) if weights is not None else None,
        alpha=alpha,
        threads=threads,
        binary=binary,
    )


def kaplan_meier(
    time: ArrayLike,
    event: ArrayLike,
    *,
    ci: str = "log",
    weights: ArrayLike | None = None,
    alpha: float = 0.05,
    binary: str | os.PathLike[str] | None = None,
) -> KaplanMeierResult:
    """Compute Kaplan-Meier survival and Nelson-Aalen cumulative hazard curves."""
    if ci not in ("log", "loglog", "plain"):
        raise ValueError(f"ci must be 'log', 'loglog', or 'plain', got {ci!r}")

    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    e_arr = _as_1d_int(event, "event", expected_len=n)
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_EVENT, e_arr)]
    extra_args: list[str] = []
    if weights is not None:
        columns.append((_COL_WEIGHT, _as_1d_float(weights, "weights", expected_len=n)))
        extra_args.extend(["--weight", _COL_WEIGHT])

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)
        payload = _run_cli_json(
            "km",
            [
                "--input",
                str(csv_path),
                "--time",
                _COL_TIME,
                "--event",
                _COL_EVENT,
                "--ci",
                ci,
                "--alpha",
                f"{alpha:.17g}",
                *extra_args,
            ],
            binary=binary,
        )

    return KaplanMeierResult(
        n_obs=int(payload["n_obs"]),
        n_events_total=int(payload["n_events_total"]),
        max_time=float(payload["max_time"]),
        times=_to_f64_array(payload["times"]),
        n_risk=_to_f64_array(payload["n_risk"]),
        n_event=_to_f64_array(payload["n_event"]),
        survival=_to_f64_array(payload["survival"]),
        std_err=_to_f64_array(payload["std_err"]),
        lower_ci=_to_f64_array(payload["lower_ci"]),
        upper_ci=_to_f64_array(payload["upper_ci"]),
        nelson_aalen_cum_hazard=_to_f64_array(payload["nelson_aalen_cum_hazard"]),
        nelson_aalen_std_err=_to_f64_array(payload["nelson_aalen_std_err"]),
        raw=payload,
    )


def aalen_johansen_cif(
    time: ArrayLike,
    status: ArrayLike,
    *,
    cause: int = 1,
    weights: ArrayLike | None = None,
    alpha: float = 0.05,
    binary: str | os.PathLike[str] | None = None,
) -> CifResult:
    """Compute Aalen-Johansen Cumulative Incidence Function (CIF) and Aalen SE."""
    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    s_arr = _as_1d_int(status, "status", expected_len=n)
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_STATUS, s_arr)]
    extra_args: list[str] = []
    if weights is not None:
        columns.append((_COL_WEIGHT, _as_1d_float(weights, "weights", expected_len=n)))
        extra_args.extend(["--weight", _COL_WEIGHT])

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)
        payload = _run_cli_json(
            "cif",
            [
                "--input",
                str(csv_path),
                "--time",
                _COL_TIME,
                "--status",
                _COL_STATUS,
                "--cause",
                str(int(cause)),
                "--alpha",
                f"{alpha:.17g}",
                *extra_args,
            ],
            binary=binary,
        )

    return CifResult(
        target_cause=int(payload["target_cause"]),
        times=_to_f64_array(payload["times"]),
        cif=_to_f64_array(payload["cif"]),
        std_err=_to_f64_array(payload["std_err"]),
        lower_ci=_to_f64_array(payload["lower_ci"]),
        upper_ci=_to_f64_array(payload["upper_ci"]),
        raw=payload,
    )


def rmst(
    time: ArrayLike,
    event: ArrayLike,
    *,
    tau: float,
    arm: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    alpha: float = 0.05,
    allow_extrapolation: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> RmstResult | RmstCompareResult:
    """Compute one-sample RMST or two-sample RMST difference/ratio comparison."""
    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    e_arr = _as_1d_int(event, "event", expected_len=n)
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_EVENT, e_arr)]
    extra_args: list[str] = []
    if arm is not None:
        if weights is not None:
            raise ValueError("weights are only supported for one-sample RMST (arm=None)")
        a_arr = _as_1d_int(arm, "arm", expected_len=n)
        columns.append((_COL_ARM, a_arr))
        extra_args.extend(["--arm", _COL_ARM])
    elif weights is not None:
        columns.append((_COL_WEIGHT, _as_1d_float(weights, "weights", expected_len=n)))
        extra_args.extend(["--weight", _COL_WEIGHT])
    if allow_extrapolation:
        extra_args.append("--allow-extrapolation")

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)
        payload = _run_cli_json(
            "rmst",
            [
                "--input",
                str(csv_path),
                "--time",
                _COL_TIME,
                "--event",
                _COL_EVENT,
                "--tau",
                f"{float(tau):.17g}",
                "--alpha",
                f"{alpha:.17g}",
                *extra_args,
            ],
            binary=binary,
        )

    if arm is not None:
        return RmstCompareResult(
            tau=float(payload["tau"]),
            arm0_rmst=float(payload["arm0_rmst"]),
            arm0_se=float(payload["arm0_se"]),
            arm1_rmst=float(payload["arm1_rmst"]),
            arm1_se=float(payload["arm1_se"]),
            diff=float(payload["diff"]),
            diff_se=float(payload["diff_se"]),
            diff_lower_ci=float(payload["diff_lower_ci"]),
            diff_upper_ci=float(payload["diff_upper_ci"]),
            diff_p_value=float(payload["diff_p_value"]),
            ratio=float(payload["ratio"]),
            ratio_lower_ci=float(payload["ratio_lower_ci"]),
            ratio_upper_ci=float(payload["ratio_upper_ci"]),
            ratio_p_value=float(payload["ratio_p_value"]),
            raw=payload,
        )

    return RmstResult(
        tau=float(payload["tau"]),
        rmst=float(payload["rmst"]),
        std_err=float(payload["std_err"]),
        lower_ci=float(payload["lower_ci"]),
        upper_ci=float(payload["upper_ci"]),
        rmtl=float(payload["rmtl"]),
        rmtl_lower_ci=float(payload["rmtl_lower_ci"]),
        rmtl_upper_ci=float(payload["rmtl_upper_ci"]),
        raw=payload,
    )


def schoenfeld_test(
    time: ArrayLike,
    event: ArrayLike,
    X: ArrayLike,
    *,
    covariates: Sequence[str] | None = None,
    strata: ArrayLike | Sequence[Any] | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    ties: str = "efron",
    transform: str = "km",
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> SchoenfeldResult:
    """Run Grambsch-Therneau Schoenfeld proportional-hazards diagnostic tests."""
    if transform not in ("km", "identity", "log", "rank"):
        raise ValueError(f"transform must be 'km', 'identity', 'log', or 'rank', got {transform!r}")

    t_arr = _as_1d_float(time, "time")
    n = t_arr.shape[0]
    e_arr = _as_1d_int(event, "event", expected_len=n)
    x_mat, cov_names = _as_2d_covariates(X, n, covariates)

    internal_covs = [f"x{j}" for j in range(x_mat.shape[1])]
    columns: list[tuple[str, Any]] = [(_COL_TIME, t_arr), (_COL_EVENT, e_arr)]
    for j, cname in enumerate(internal_covs):
        columns.append((cname, x_mat[:, j]))

    extra_args: list[str] = []
    if strata is not None:
        s_list = np.asarray(strata).tolist()
        if len(s_list) != n:
            raise ValueError(f"'strata' has length {len(s_list)}, expected {n}")
        columns.append((_COL_STRATA, s_list))
        extra_args.extend(["--strata", _COL_STRATA])
    if weights is not None:
        columns.append((_COL_WEIGHT, _as_1d_float(weights, "weights", expected_len=n)))
        extra_args.extend(["--weight", _COL_WEIGHT])
    if offset is not None:
        columns.append((_COL_OFFSET, _as_1d_float(offset, "offset", expected_len=n)))
        extra_args.extend(["--offset", _COL_OFFSET])

    with tempfile.TemporaryDirectory(prefix="coxph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        _write_csv(csv_path, columns)
        payload = _run_cli_json(
            "zph",
            [
                "--input",
                str(csv_path),
                "--time",
                _COL_TIME,
                "--event",
                _COL_EVENT,
                "--covariates",
                ",".join(internal_covs),
                "--ties",
                ties,
                "--transform",
                transform,
                "--threads",
                str(int(threads)),
                *extra_args,
            ],
            binary=binary,
        )

    cov_tests = payload["covariate_tests"]
    global_obj = payload["global_test"]
    return SchoenfeldResult(
        n_events=int(payload["n_events"]),
        covariates=list(cov_names),
        rho=_to_f64_array([row["rho"] for row in cov_tests]),
        chi2=_to_f64_array([row["chi2"] for row in cov_tests]),
        p_values=_to_f64_array([row["p_value"] for row in cov_tests]),
        global_stat=float(global_obj["statistic"]),
        global_df=int(global_obj["df"]),
        global_p=float(global_obj["p_value"]),
        raw=payload,
    )


def _run_example() -> None:
    """Self-contained demonstration of Cox PH, Fine-Gray, RMST, and Schoenfeld tests."""
    rng = np.random.default_rng(20261229)
    n = 1000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    treatment = rng.integers(0, 2, size=n).astype(float)
    strata = rng.integers(0, 2, size=n)

    lp1 = 0.45 * x1 - 0.25 * x2 - 0.50 * treatment
    lp2 = 0.30 * x1 + 0.35 * x2 - 0.10 * treatment
    t1 = rng.exponential(1.0 / (0.18 * np.exp(lp1)))
    t2 = rng.exponential(1.0 / (0.08 * np.exp(lp2)))
    tc = rng.exponential(1.0 / 0.12, size=n)

    time = np.ceil(np.minimum(np.minimum(t1, t2), tc) * 365.0) / 365.0
    status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))
    event = (status == 1).astype(int)
    X = np.column_stack([x1, x2, treatment])
    names = ["risk_score", "biomarker", "treatment"]

    cox = fit_cox(time, event, X, covariates=names, strata=strata, robust=True)
    print(cox.summary())
    print()

    fg = fit_fine_gray(time, status, X, covariates=names, cause=1)
    print(fg.summary())
    print()

    zph = schoenfeld_test(time, event, X, covariates=names, strata=strata)
    print(zph.summary())
    print()

    tau = float(np.quantile(time, 0.75))
    cmp = rmst(time, event, tau=tau, arm=treatment.astype(int))
    assert isinstance(cmp, RmstCompareResult)
    print(
        f"RMST(tau={cmp.tau:.2f}): Arm 0 = {cmp.arm0_rmst:.4f} (SE {cmp.arm0_se:.4f}) | "
        f"Arm 1 = {cmp.arm1_rmst:.4f} (SE {cmp.arm1_se:.4f}) | "
        f"Diff = {cmp.diff:+.4f} (p = {cmp.diff_p_value:.3e})"
    )


if __name__ == "__main__":
    _run_example()
