#!/usr/bin/env Rscript
# Independent R 4.6.2 benchmark and numerical parity oracle for coxph-rs.
#
# Uses ONLY preinstalled packages: base, stats, utils, data.table, survival.
# No install.packages() calls. Writes clean RFC 8259 JSON to
# benchmarks/r_results.json using base R formatting (no jsonlite required).

suppressPackageStartupMessages({
  library(stats)
  library(utils)
  library(data.table)
  library(survival)
})

ALPHA <- 0.05
TARGET_CAUSE <- 1L
META_COLS <- c(
  "id", "patient_id", "subject_id", "row_id", "index", "obs_id",
  "time", "event", "status", "stratum", "strata"
)
TOTAL_TIME_BUDGET_S <- 55.0
SINGLE_RUN_CAP_MS <- 15000.0
SCALE_LOOP_CAP_S <- 45.0

# ---------------------------------------------------------------------------
# Minimal RFC 8259 JSON serializer (base R only, no jsonlite)
# ---------------------------------------------------------------------------

as_json_array <- function(x) {
  structure(x, class = unique(c("json_array", class(x))))
}

json_escape_str <- function(s) {
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_fmt_num_vec <- function(x) {
  x <- as.numeric(x)
  out <- rep("null", length(x))
  fin <- is.finite(x)
  if (any(fin)) {
    xf <- x[fin]
    xf[xf == 0.0] <- 0.0
    out[fin] <- sprintf("%.17g", xf)
  }
  out
}

json_fmt_int_vec <- function(x) {
  out <- rep("null", length(x))
  ok <- !is.na(x) & is.finite(as.numeric(x))
  if (any(ok)) {
    out[ok] <- sprintf("%.0f", as.numeric(x[ok]))
  }
  out
}

json_fmt_bool_vec <- function(x) {
  out <- rep("null", length(x))
  ok <- !is.na(x)
  if (any(ok)) {
    out[ok] <- ifelse(as.logical(x[ok]), "true", "false")
  }
  out
}

to_json <- function(x) {
  if (is.null(x)) return("null")

  is_arr <- inherits(x, "json_array")
  if (is_arr) {
    x <- unclass(x)
  }

  if (is.list(x)) {
    nm <- names(x)
    if (!is.null(nm) && !is_arr) {
      parts <- vapply(seq_along(x), function(i) {
        paste0(json_escape_str(nm[i]), ":", to_json(x[[i]]))
      }, character(1L))
      return(paste0("{", paste(parts, collapse = ","), "}"))
    }
    if (length(x) == 0L) return("[]")
    parts <- vapply(x, to_json, character(1L))
    return(paste0("[", paste(parts, collapse = ","), "]"))
  }

  if (is.logical(x)) {
    vals <- json_fmt_bool_vec(x)
    if (is_arr || length(vals) != 1L) {
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    return(vals[1L])
  }

  if (is.integer(x)) {
    vals <- json_fmt_int_vec(x)
    if (is_arr || length(vals) != 1L) {
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    return(vals[1L])
  }

  if (is.numeric(x)) {
    vals <- json_fmt_num_vec(x)
    if (is_arr || length(vals) != 1L) {
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    return(vals[1L])
  }

  if (is.character(x)) {
    vals <- vapply(x, function(s) {
      if (is.na(s)) "null" else json_escape_str(s)
    }, character(1L))
    if (is_arr || length(vals) != 1L) {
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    return(vals[1L])
  }

  stop(paste("Unsupported type in to_json:", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# Path and data helpers
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- "--file="
  hit <- grep(paste0("^", file_flag), cmd_args, value = TRUE)
  if (length(hit) > 0L) {
    script_path <- normalizePath(sub(file_flag, "", hit[1L]), mustWork = TRUE)
    cand <- dirname(dirname(script_path))
    if (dir.exists(file.path(cand, "benchmarks", "data"))) {
      return(cand)
    }
  }
  cwd <- normalizePath(".", mustWork = TRUE)
  if (dir.exists(file.path(cwd, "benchmarks", "data"))) return(cwd)
  parent <- dirname(cwd)
  if (dir.exists(file.path(parent, "benchmarks", "data"))) return(parent)
  stop("Could not locate benchmarks/data/ relative to repo root.")
}

detect_columns <- function(df) {
  cols <- names(df)
  covs <- cols[!(cols %in% META_COLS) & vapply(df, is.numeric, logical(1L))]
  has_strata <- "stratum" %in% cols
  has_cr <- ("status" %in% cols) && (max(df[["status"]], na.rm = TRUE) >= 2L)
  list(covs = covs, has_strata = has_strata, has_cr = has_cr)
}

default_rmst_tau <- function(times) {
  sorted_t <- sort(as.numeric(times))
  n_t <- length(sorted_t)
  idx <- as.integer(floor(((n_t - 1.0) * 3.0) / 4.0)) + 1L
  cand <- sorted_t[idx]
  if (cand > 0.0) cand else max(sorted_t[n_t], 1e-6)
}

eval_quantile_times <- function(times) {
  sorted_t <- sort(as.numeric(times))
  n_t <- length(sorted_t)
  qs <- c(0.10, 0.25, 0.50, 0.75, 0.90)
  # R round() and Python round() both use round-half-to-even.
  idxs <- pmin(as.integer(round(qs * (n_t - 1L))), n_t - 1L) + 1L
  sorted_t[idxs]
}

step_lookup <- function(curve_times, curve_vals, query_times, default_val) {
  out <- rep(as.numeric(default_val), length(query_times))
  if (length(curve_times) == 0L || length(query_times) == 0L) return(out)
  idxs <- findInterval(query_times, curve_times, rightmost.closed = FALSE, left.open = FALSE)
  valid <- idxs > 0L
  if (any(valid)) out[valid] <- curve_vals[idxs[valid]]
  out
}

step_left_lookup <- function(curve_times, curve_vals, query_times, default_val) {
  out <- rep(as.numeric(default_val), length(query_times))
  if (length(curve_times) == 0L || length(query_times) == 0L) return(out)
  idxs <- findInterval(query_times, curve_times, rightmost.closed = FALSE, left.open = TRUE)
  valid <- idxs > 0L
  if (any(valid)) out[valid] <- curve_vals[idxs[valid]]
  out
}

col_cumsum <- function(mat) {
  nr <- nrow(mat)
  nc <- ncol(mat)
  if (nr <= 1L || nc == 0L) return(mat)
  out <- matrix(0.0, nrow = nr, ncol = nc)
  for (j in seq_len(nc)) {
    out[, j] <- cumsum(mat[, j])
  }
  out
}

col_rev_cumsum <- function(mat) {
  nr <- nrow(mat)
  nc <- ncol(mat)
  if (nr <= 1L || nc == 0L) return(mat)
  rev_idx <- seq.int(nr, 1L, by = -1L)
  out <- matrix(0.0, nrow = nr, ncol = nc)
  for (j in seq_len(nc)) {
    out[, j] <- cumsum(mat[rev_idx, j])[rev_idx]
  }
  out
}

agg_vec_by_block <- function(vals, grp, m) {
  out <- numeric(m)
  if (length(grp) == 0L) return(out)
  rs <- rowsum(vals, grp, reorder = TRUE)
  out[as.integer(rownames(rs))] <- as.numeric(rs[, 1L])
  out
}

agg_mat_by_block <- function(mat, grp, m) {
  out <- matrix(0.0, nrow = m, ncol = ncol(mat))
  if (length(grp) == 0L) return(out)
  rs <- rowsum(mat, grp, reorder = TRUE)
  out[as.integer(rownames(rs)), ] <- rs
  out
}

# ---------------------------------------------------------------------------
# Statistical reference estimators
# ---------------------------------------------------------------------------

pack_cox_efron <- function(fit, p, compute_c = TRUE) {
  beta <- as.numeric(stats::coef(fit))
  cov_model <- as.matrix(fit$var)
  se_model <- sqrt(pmax(diag(cov_model), 0.0))
  ll_null <- as.numeric(fit$loglik[1L])
  ll <- as.numeric(fit$loglik[2L])
  lrt_stat <- 2.0 * (ll - ll_null)

  # Exact Therneau & Grambsch (2000) Lin-Wei sandwich variance for Efron ties.
  sc_res <- stats::residuals(fit, type = "score")
  if (!is.matrix(sc_res)) {
    sc_res <- matrix(as.numeric(sc_res), ncol = p)
  }
  dfbeta_mat <- sc_res %*% cov_model
  rcov <- crossprod(dfbeta_mat)
  rcov <- 0.5 * (rcov + t(rcov))
  rse <- sqrt(pmax(diag(rcov), 0.0))
  wald_stat <- as.numeric(crossprod(beta, solve(rcov, beta)))

  out <- list(
    coefficients = as_json_array(beta),
    std_errors = as_json_array(se_model),
    hazard_ratios = as_json_array(exp(beta)),
    log_likelihood_null = ll_null,
    log_likelihood = ll,
    lrt = list(
      statistic = lrt_stat,
      df = as.integer(p),
      p_value = as.numeric(stats::pchisq(lrt_stat, df = p, lower.tail = FALSE))
    ),
    wald = list(
      statistic = wald_stat,
      df = as.integer(p),
      p_value = as.numeric(stats::pchisq(wald_stat, df = p, lower.tail = FALSE))
    ),
    robust_std_errors = as_json_array(rse)
  )

  if (compute_c) {
    conc_val <- if (!is.null(fit$concordance)) {
      as.numeric(fit$concordance[["concordance"]])
    } else {
      as.numeric(survival::concordance(fit)$concordance)
    }
    score_stat <- as.numeric(fit$score)
    out$concordance <- conc_val
    out$score <- list(
      statistic = score_stat,
      df = as.integer(p),
      p_value = as.numeric(stats::pchisq(score_stat, df = p, lower.tail = FALSE))
    )
  }
  out
}

km_and_na_oracle <- function(times, events, alpha = ALPHA) {
  z <- stats::qnorm(1.0 - 0.5 * alpha)
  t_km0 <- proc.time()[["elapsed"]]
  df_km <- data.frame(time = as.numeric(times), event = as.integer(events))
  sf <- survival::survfit(
    Surv(time, event) ~ 1,
    data = df_km,
    conf.type = "log",
    conf.int = 1.0 - alpha,
    ctype = 1
  )
  ev_mask <- sf$n.event > 0
  km_times <- as.numeric(sf$time[ev_mask])
  n_risk <- as.numeric(sf$n.risk[ev_mask])
  n_event <- as.numeric(sf$n.event[ev_mask])
  surv <- as.numeric(sf$surv[ev_mask])
  na_h <- as.numeric(sf$cumhaz[ev_mask])

  # Exact Greenwood variance and log-transformed CI (zeroed once S(t) hits 0).
  alive <- n_risk > n_event
  gw_inc <- numeric(length(n_risk))
  if (any(alive)) {
    gw_inc[alive] <- n_event[alive] / (n_risk[alive] * (n_risk[alive] - n_event[alive]))
  }
  hit_zero <- cummax(as.integer(!alive)) > 0L
  gw_cum <- cumsum(gw_inc)
  gw_cum[hit_zero] <- 0.0
  sigma_log <- sqrt(pmax(gw_cum, 0.0))
  se <- ifelse(hit_zero, 0.0, surv * sigma_log)
  lower_ci <- ifelse(hit_zero | surv <= 0.0, 0.0, pmin(pmax(surv * exp(-z * sigma_log), 0.0), 1.0))
  upper_ci <- ifelse(hit_zero | surv <= 0.0, 0.0, pmin(pmax(surv * exp(z * sigma_log), 0.0), 1.0))
  km_ms <- (proc.time()[["elapsed"]] - t_km0) * 1e3

  # Exact Aalen variance for Nelson-Aalen cumulative hazard.
  na_var <- cumsum(n_event / (n_risk * n_risk))
  na_se <- sqrt(pmax(na_var, 0.0))

  eval_t <- eval_quantile_times(times)
  eval_s <- step_lookup(km_times, surv, eval_t, 1.0)

  list(
    km_ms = km_ms,
    times = km_times,
    n_risk = n_risk,
    n_event = n_event,
    survival = surv,
    std_err = se,
    lower_ci = lower_ci,
    upper_ci = upper_ci,
    eval_times = eval_t,
    eval_survival = eval_s,
    nelson_aalen_cum_hazard = na_h,
    nelson_aalen_std_err = na_se
  )
}

schoenfeld_oracle <- function(fit_e, covs, km) {
  zph <- survival::cox.zph(fit_e, transform = "km", terms = FALSE, global = TRUE)
  p <- length(covs)
  tbl <- zph$table

  # In survival v3+, zph$y collapses tied event times into unique-time rows; use per-event
  # residuals(fit_e, type = "scaledsch") with the same left-continuous KM time transform
  # so rho and n_events match Grambsch & Therneau (1994) per-event correlation exactly.
  scaled_mat <- stats::residuals(fit_e, type = "scaledsch")
  if (!is.matrix(scaled_mat)) {
    scaled_mat <- matrix(as.numeric(scaled_mat), ncol = p)
  }
  ev_times <- as.numeric(rownames(scaled_mat))
  g_ev <- 1.0 - step_left_lookup(km$times, km$survival, ev_times, 1.0)
  g_c <- g_ev - mean(g_ev)

  cov_tests <- lapply(seq_len(p), function(j) {
    chi2_j <- max(as.numeric(tbl[j, "chisq"]), 0.0)
    rho_j <- as.numeric(stats::cor(g_c, scaled_mat[, j]))
    list(
      name = covs[j],
      rho = rho_j,
      chi2 = chi2_j,
      p_value = as.numeric(tbl[j, "p"])
    )
  })

  global_row <- nrow(tbl)
  list(
    n_events = as.integer(nrow(scaled_mat)),
    global_test = list(
      statistic = max(as.numeric(tbl[global_row, "chisq"]), 0.0),
      df = as.integer(tbl[global_row, "df"]),
      p_value = as.numeric(tbl[global_row, "p"])
    ),
    covariate_tests = cov_tests
  )
}

rmst_oracle <- function(km_times, n_risk, n_event, surv, tau, alpha = ALPHA) {
  z <- stats::qnorm(1.0 - 0.5 * alpha)
  start_idx <- findInterval(0.0, km_times, rightmost.closed = FALSE, left.open = FALSE) + 1L
  end_idx <- findInterval(tau, km_times, rightmost.closed = FALSE, left.open = TRUE)

  if (start_idx <= end_idx && length(km_times) > 0L) {
    idx_sub <- seq.int(start_idx, end_idx)
    t_sub <- km_times[idx_sub]
    s_sub <- surv[idx_sub]
    y_sub <- n_risk[idx_sub]
    d_sub <- n_event[idx_sub]
  } else {
    t_sub <- numeric(0)
    s_sub <- numeric(0)
    y_sub <- numeric(0)
    d_sub <- numeric(0)
  }

  s0 <- step_lookup(km_times, surv, 0.0, 1.0)
  edges <- c(0.0, t_sub, tau)
  levels <- c(s0, s_sub)
  step_areas <- levels * diff(edges)
  tail_areas <- rev(cumsum(rev(step_areas)))
  rmst_val <- tail_areas[1L]

  alive <- y_sub > d_sub
  a_k <- if (length(tail_areas) > 1L) tail_areas[-1L] else numeric(0)
  var_terms <- numeric(length(y_sub))
  if (any(alive)) {
    var_terms[alive] <- (d_sub[alive] / (y_sub[alive] * (y_sub[alive] - d_sub[alive]))) * (a_k[alive]^2)
  }
  variance <- sum(var_terms)
  if (start_idx > 1L) {
    idx0 <- seq_len(start_idx - 1L)
    y0 <- n_risk[idx0]
    d0 <- n_event[idx0]
    a0 <- y0 > d0
    if (any(a0)) {
      variance <- variance + sum((d0[a0] / (y0[a0] * (y0[a0] - d0[a0]))) * (rmst_val^2))
    }
  }
  se <- sqrt(max(variance, 0.0))
  rmtl <- tau - rmst_val
  list(
    tau = as.numeric(tau),
    rmst = as.numeric(rmst_val),
    variance = as.numeric(variance),
    std_err = as.numeric(se),
    lower_ci = as.numeric(rmst_val - z * se),
    upper_ci = as.numeric(rmst_val + z * se),
    rmtl = as.numeric(rmtl),
    rmtl_lower_ci = as.numeric(rmtl - z * se),
    rmtl_upper_ci = as.numeric(rmtl + z * se)
  )
}

rmst_compare_oracle <- function(times, events, arm, tau, alpha = ALPHA) {
  z <- stats::qnorm(1.0 - 0.5 * alpha)
  m0 <- arm == 0L
  m1 <- arm == 1L
  tau_cmp <- min(as.numeric(tau), max(times[m0]), max(times[m1]))
  km0 <- km_and_na_oracle(times[m0], events[m0], alpha)
  km1 <- km_and_na_oracle(times[m1], events[m1], alpha)
  r0 <- rmst_oracle(km0$times, km0$n_risk, km0$n_event, km0$survival, tau_cmp, alpha)
  r1 <- rmst_oracle(km1$times, km1$n_risk, km1$n_event, km1$survival, tau_cmp, alpha)

  diff_val <- r1$rmst - r0$rmst
  diff_se <- sqrt(r1$variance + r0$variance)
  diff_p <- if (diff_se > 0.0) {
    2.0 * stats::pnorm(abs(diff_val / diff_se), lower.tail = FALSE)
  } else if (diff_val == 0.0) {
    1.0
  } else {
    0.0
  }

  ratio_val <- r1$rmst / r0$rmst
  log_ratio_se <- sqrt(r1$variance / (r1$rmst^2) + r0$variance / (r0$rmst^2))
  ratio_p <- if (log_ratio_se > 0.0) {
    2.0 * stats::pnorm(abs(log(ratio_val) / log_ratio_se), lower.tail = FALSE)
  } else if (ratio_val == 1.0) {
    1.0
  } else {
    0.0
  }

  list(
    tau = as.numeric(tau_cmp),
    arm0_rmst = r0$rmst,
    arm0_se = r0$std_err,
    arm1_rmst = r1$rmst,
    arm1_se = r1$std_err,
    diff = as.numeric(diff_val),
    diff_se = as.numeric(diff_se),
    diff_lower_ci = as.numeric(diff_val - z * diff_se),
    diff_upper_ci = as.numeric(diff_val + z * diff_se),
    diff_p_value = as.numeric(diff_p),
    ratio = as.numeric(ratio_val),
    ratio_lower_ci = as.numeric(ratio_val * exp(-z * log_ratio_se)),
    ratio_upper_ci = as.numeric(ratio_val * exp(z * log_ratio_se)),
    ratio_p_value = as.numeric(ratio_p)
  )
}

aalen_johansen_oracle <- function(times, status, target_cause = TARGET_CAUSE, alpha = ALPHA) {
  z <- stats::qnorm(1.0 - 0.5 * alpha)
  causes_present <- sort(unique(status[status != 0L]))
  status_fac <- factor(status, levels = c(0L, causes_present))
  df_aj <- data.frame(time = as.numeric(times), status_fac = status_fac)
  sf_aj <- survival::survfit(Surv(time, status_fac) ~ 1, data = df_aj)
  state_idx <- match(as.character(target_cause), sf_aj$states)
  ev_cols <- which(sf_aj$states != "(s0)")
  ev_mask <- rowSums(sf_aj$n.event[, ev_cols, drop = FALSE]) > 0
  sf_aj_t <- as.numeric(sf_aj$time[ev_mask])
  sf_aj_cif <- as.numeric(sf_aj$pstate[ev_mask, state_idx])
  sf_aj_se <- as.numeric(sf_aj$std.err[ev_mask, state_idx])

  # Exact Aalen (1978) variance via O(M) prefix sums (MATH_SPEC.md Section 2.3).
  u_times <- sort(unique(as.numeric(times)))
  m <- length(u_times)
  inv <- match(as.numeric(times), u_times)
  counts_all <- as.numeric(tabulate(inv, nbins = m))
  d_cause <- agg_vec_by_block(as.numeric(status == target_cause), inv, m)
  d_any <- agg_vec_by_block(as.numeric(status >= 1L), inv, m)
  n_risk <- rev(cumsum(rev(counts_all)))

  ev_m <- d_any > 0.0
  t_ev <- u_times[ev_m]
  y <- n_risk[ev_m]
  dc <- d_cause[ev_m]
  da <- d_any[ev_m]

  hit_zero <- cummax(as.integer(da >= y)) > 0L
  alive_s <- !hit_zero
  log_s <- numeric(length(y))
  if (any(alive_s)) {
    log_s[alive_s] <- log1p(-da[alive_s] / y[alive_s])
  }
  s_all <- ifelse(hit_zero, 0.0, exp(cumsum(log_s)))
  s_left <- if (length(s_all) > 0L) c(1.0, s_all[-length(s_all)]) else numeric(0)
  cif <- cumsum(s_left * (dc / y))

  a_m <- ifelse(y > da, da / (y * (y - da)), 0.0)
  b_m <- (s_left^2) * dc * (y - dc) / (y^3)
  c_m <- s_left * dc / (y^2)

  p0 <- cumsum(a_m)
  p1 <- cumsum(cif * a_m)
  p2 <- cumsum((cif^2) * a_m)
  q0 <- cumsum(b_m)
  r0 <- cumsum(c_m)
  r1 <- cumsum(cif * c_m)

  var_cif <- pmax((cif^2) * p0 - 2.0 * cif * p1 + p2 + q0 - 2.0 * cif * r0 + 2.0 * r1, 0.0)
  se <- sqrt(var_cif)

  # Cross-check survfit AJ point estimates match exact prefix sums.
  if (length(sf_aj_t) == length(t_ev) && length(t_ev) > 0L) {
    pt_diff <- max(abs(sf_aj_cif - cif))
    if (pt_diff > 1e-10) {
      warning(sprintf("AJ CIF point-estimate diff between survfit and prefix sum: %.3e", pt_diff))
    }
    ij_se_diff <- max(abs(sf_aj_se - se))
  } else {
    ij_se_diff <- NA_real_
  }

  eval_t <- eval_quantile_times(times)
  eval_cif <- step_lookup(t_ev, cif, eval_t, 0.0)

  # Choudhury (2002) log-log confidence intervals on F_k(t) bounded in [0, 1] (matches coxph-core).
  lower_ci <- numeric(length(cif))
  upper_ci <- numeric(length(cif))
  for (idx_m in seq_along(cif)) {
    f_val <- cif[idx_m]
    se_val <- se[idx_m]
    if (f_val <= 0.0) {
      lower_ci[idx_m] <- 0.0
      upper_ci[idx_m] <- 0.0
    } else if (f_val >= 1.0 || se_val <= 0.0) {
      lower_ci[idx_m] <- min(max(f_val, 0.0), 1.0)
      upper_ci[idx_m] <- min(max(f_val, 0.0), 1.0)
    } else {
      denom <- f_val * (-log(f_val))
      if (denom > 0.0) {
        arg <- z * se_val / denom
        if (arg > 700.0) {
          lower_ci[idx_m] <- 0.0
          upper_ci[idx_m] <- 1.0
        } else {
          w <- exp(arg)
          lower_ci[idx_m] <- min(max(f_val^w, 0.0), 1.0)
          upper_ci[idx_m] <- min(max(f_val^(1.0 / w), 0.0), 1.0)
        }
      } else {
        lower_ci[idx_m] <- min(max(f_val - z * se_val, 0.0), 1.0)
        upper_ci[idx_m] <- min(max(f_val + z * se_val, 0.0), 1.0)
      }
    }
  }

  list(
    target_cause = as.integer(target_cause),
    times = as_json_array(t_ev),
    cif = as_json_array(cif),
    std_err = as_json_array(se),
    lower_ci = as_json_array(lower_ci),
    upper_ci = as_json_array(upper_ci),
    eval_times = as_json_array(eval_t),
    eval_cif = as_json_array(eval_cif),
    survfit_ij_se_max_abs_diff = ij_se_diff
  )
}

fine_gray_oracle <- function(
  times,
  status,
  x_raw,
  target_cause = TARGET_CAUSE,
  max_iter = 50L,
  rel_tol = 1e-11,
  beta_tol = 1e-10,
  grad_tol = 1e-9
) {
  n <- nrow(x_raw)
  p <- ncol(x_raw)
  mu <- colMeans(x_raw)
  xc <- sweep(x_raw, 2L, mu, "-")
  sd_pop <- sqrt(colMeans(xc * xc))
  sd_pop[sd_pop == 0.0] <- 1.0
  x <- sweep(xc, 2L, sd_pop, "/")

  # Censoring survival distribution G(t) via survival::survfit on (T, status == 0).
  censor_ev <- as.integer(status == 0L)
  df_c <- data.frame(time = as.numeric(times), censor_ev = censor_ev)
  sf_c <- survival::survfit(Surv(time, censor_ev) ~ 1, data = df_c)
  c_mask <- sf_c$n.event > 0
  g_times <- as.numeric(sf_c$time[c_mask])
  g_surv <- as.numeric(sf_c$surv[c_mask])

  u_times <- sort(unique(as.numeric(times)))
  m <- length(u_times)
  inv <- match(as.numeric(times), u_times)
  g_left <- step_left_lookup(g_times, g_surv, u_times, 1.0)
  inv_g_left <- ifelse(g_left > 0.0, 1.0 / g_left, 0.0)

  is_prim <- status == target_cause
  is_comp <- (status != 0L) & (status != target_cause)
  is_cens <- status == 0L

  d_prim <- agg_vec_by_block(as.numeric(is_prim), inv, m)
  pm_blocks <- which(d_prim > 0.0)
  d_pm <- d_prim[pm_blocks]
  g_pm <- g_left[pm_blocks]

  prim_idx_map <- integer(m)
  prim_idx_map[pm_blocks] <- seq_along(pm_blocks)
  prim_obs <- which(is_prim)
  d_prim_sum_x <- agg_mat_by_block(x[prim_obs, , drop = FALSE], prim_idx_map[inv[prim_obs]], length(pm_blocks))
  total_prim_x <- colSums(d_prim_sum_x)

  obs_inv_g <- inv_g_left[inv]
  comp_obs <- which(is_comp & (obs_inv_g > 0.0))

  ut <- which(upper.tri(matrix(0L, p, p), diag = TRUE), arr.ind = TRUE)
  iu <- ut[, 1L]
  ju <- ut[, 2L]
  tri_len <- length(iu)
  x_outer_flat <- x[, iu, drop = FALSE] * x[, ju, drop = FALSE]
  rev_m <- seq.int(m, 1L, by = -1L)

  eval_ll_score_info <- function(beta_s) {
    lp <- drop(x %*% beta_s)
    max_eta <- max(lp)
    r <- exp(lp - max_eta)
    rx <- x * r
    rxx <- x_outer_flat * r

    # Active risk set: T_j >= t_b (descending suffix sum).
    act_b0 <- agg_vec_by_block(r, inv, m)
    act_b1 <- agg_mat_by_block(rx, inv, m)
    act_b2 <- agg_mat_by_block(rxx, inv, m)
    act_s0 <- cumsum(act_b0[rev_m])[rev_m]
    act_s1 <- col_rev_cumsum(act_b1)
    act_s2 <- col_rev_cumsum(act_b2)

    # Prior competing-event set: T_j < t_b (strict ascending prefix sum).
    if (length(comp_obs) > 0L) {
      r_comp <- r[comp_obs] * obs_inv_g[comp_obs]
      inv_c <- inv[comp_obs]
      comp_b0 <- agg_vec_by_block(r_comp, inv_c, m)
      comp_b1 <- agg_mat_by_block(x[comp_obs, , drop = FALSE] * r_comp, inv_c, m)
      comp_b2 <- agg_mat_by_block(x_outer_flat[comp_obs, , drop = FALSE] * r_comp, inv_c, m)
    } else {
      comp_b0 <- numeric(m)
      comp_b1 <- matrix(0.0, nrow = m, ncol = p)
      comp_b2 <- matrix(0.0, nrow = m, ncol = tri_len)
    }

    if (m == 1L) {
      comp_s0 <- 0.0
      comp_s1 <- matrix(0.0, nrow = 1L, ncol = p)
      comp_s2 <- matrix(0.0, nrow = 1L, ncol = tri_len)
    } else {
      comp_s0 <- c(0.0, cumsum(comp_b0[-m]))
      comp_s1 <- rbind(rep(0.0, p), col_cumsum(comp_b1[-m, , drop = FALSE]))
      comp_s2 <- rbind(rep(0.0, tri_len), col_cumsum(comp_b2[-m, , drop = FALSE]))
    }

    s0_t <- act_s0[pm_blocks] + g_pm * comp_s0[pm_blocks]
    s1_t <- act_s1[pm_blocks, , drop = FALSE] + comp_s1[pm_blocks, , drop = FALSE] * g_pm
    s2_t <- act_s2[pm_blocks, , drop = FALSE] + comp_s2[pm_blocks, , drop = FALSE] * g_pm

    ll <- sum(lp[prim_obs] - max_eta) - sum(d_pm * log(s0_t))
    xbar <- s1_t / s0_t
    score <- total_prim_x - colSums(xbar * d_pm)

    xbar_outer <- xbar[, iu, drop = FALSE] * xbar[, ju, drop = FALSE]
    omega_tri <- colSums((s2_t / s0_t - xbar_outer) * d_pm)
    omega <- matrix(0.0, nrow = p, ncol = p)
    omega[cbind(iu, ju)] <- omega_tri
    omega[cbind(ju, iu)] <- omega_tri

    list(ll = ll, score = score, omega = omega, s0_t = s0_t, xbar = xbar)
  }

  beta <- numeric(p)
  st <- eval_ll_score_info(beta)
  ll_null <- st$ll
  ll <- st$ll
  score <- st$score
  omega <- st$omega
  s0_t <- st$s0_t
  xbar <- st$xbar
  converged <- FALSE
  iters <- 0L

  for (it in seq_len(max_iter)) {
    iters <- it
    step <- solve(omega, score)
    max_step <- max(abs(step))
    alpha_step <- 1.0
    accepted <- FALSE
    for (halve in seq_len(20L)) {
      cand <- beta + alpha_step * step
      st_c <- eval_ll_score_info(cand)
      if (is.finite(st_c$ll) && st_c$ll >= ll - 1e-12 * (1.0 + abs(ll))) {
        d_ll <- abs(st_c$ll - ll)
        beta <- cand
        ll <- st_c$ll
        score <- st_c$score
        omega <- st_c$omega
        s0_t <- st_c$s0_t
        xbar <- st_c$xbar
        accepted <- TRUE
        if (
          d_ll <= rel_tol * (1.0 + abs(ll)) &&
          max_step * alpha_step <= beta_tol &&
          max(abs(score)) <= grad_tol
        ) {
          converged <- TRUE
        }
        break
      }
      alpha_step <- alpha_step * 0.5
    }
    if (converged || !accepted) break
  }

  omega_inv_s <- solve(omega)
  omega_inv_s <- 0.5 * (omega_inv_s + t(omega_inv_s))
  inv_sd <- 1.0 / sd_pop
  beta_orig <- beta * inv_sd
  cov_naive <- omega_inv_s * tcrossprod(inv_sd)
  naive_se <- sqrt(pmax(diag(cov_naive), 0.0))

  # Fine & Gray (1999) O(N p) asymptotic sandwich variance: eta_i + psi_i.
  lp <- drop(x %*% beta)
  max_eta <- max(lp)
  r <- exp(lp - max_eta)
  h_pm <- d_pm / s0_t
  h_pm_xb <- xbar * h_pm

  pref_h <- numeric(m)
  pref_h_xb <- matrix(0.0, nrow = m, ncol = p)
  pref_h[pm_blocks] <- h_pm
  pref_h_xb[pm_blocks, ] <- h_pm_xb
  cum_h <- cumsum(pref_h)
  cum_h_xb <- col_cumsum(pref_h_xb)

  gh_pm <- g_pm * h_pm
  gh_pm_xb <- h_pm_xb * g_pm
  suff_gh_inc <- numeric(m)
  suff_gh_xb_inc <- matrix(0.0, nrow = m, ncol = p)
  suff_gh_inc[pm_blocks] <- gh_pm
  suff_gh_xb_inc[pm_blocks, ] <- gh_pm_xb
  if (m == 1L) {
    suff_gh <- 0.0
    suff_gh_xb <- matrix(0.0, nrow = 1L, ncol = p)
  } else {
    suff_gh_all <- cumsum(suff_gh_inc[rev_m])[rev_m]
    suff_gh <- c(suff_gh_all[-1L], 0.0)
    suff_gh_xb_all <- col_rev_cumsum(suff_gh_xb_inc)
    suff_gh_xb <- rbind(suff_gh_xb_all[-1L, , drop = FALSE], rep(0.0, p))
  }

  eta <- -(x * (r * cum_h[inv])) + cum_h_xb[inv, , drop = FALSE] * r
  eta[prim_obs, ] <- eta[prim_obs, , drop = FALSE] +
    (x[prim_obs, , drop = FALSE] - xbar[prim_idx_map[inv[prim_obs]], , drop = FALSE])

  if (length(comp_obs) > 0L) {
    r_c <- r[comp_obs] * obs_inv_g[comp_obs]
    inv_c <- inv[comp_obs]
    eta[comp_obs, ] <- eta[comp_obs, , drop = FALSE] -
      (x[comp_obs, , drop = FALSE] * (r_c * suff_gh[inv_c]) -
        suff_gh_xb[inv_c, , drop = FALSE] * r_c)
    comp_all_b0 <- agg_vec_by_block(r_c, inv_c, m)
    comp_all_b1 <- agg_mat_by_block(x[comp_obs, , drop = FALSE] * r_c, inv_c, m)
  } else {
    comp_all_b0 <- numeric(m)
    comp_all_b1 <- matrix(0.0, nrow = m, ncol = p)
  }

  comp_pref_0 <- cumsum(comp_all_b0)
  comp_pref_1 <- col_cumsum(comp_all_b1)

  d_cens <- agg_vec_by_block(as.numeric(is_cens), inv, m)
  pi_u <- rev(cumsum(rev(as.numeric(tabulate(inv, nbins = m)))))
  c_blocks <- which(d_cens > 0.0)

  q_over_pi_full <- matrix(0.0, nrow = m, ncol = p)
  c_haz_term <- matrix(0.0, nrow = m, ncol = p)
  if (length(c_blocks) > 0L) {
    # Exact Fine & Gray (1999, eq. 9) sign: +(comp_pref_1 * suff_gh - suff_gh_xb * comp_pref_0).
    q_c <- (
      comp_pref_1[c_blocks, , drop = FALSE] * suff_gh[c_blocks] -
        suff_gh_xb[c_blocks, , drop = FALSE] * comp_pref_0[c_blocks]
    )
    q_over_pi <- q_c / pi_u[c_blocks]
    q_over_pi_full[c_blocks, ] <- q_over_pi
    c_haz_term[c_blocks, ] <- q_over_pi * (d_cens[c_blocks] / pi_u[c_blocks])
  }
  cum_c_haz <- col_cumsum(c_haz_term)

  psi <- -cum_c_haz[inv, , drop = FALSE]
  cens_obs <- which(is_cens)
  if (length(cens_obs) > 0L) {
    psi[cens_obs, ] <- psi[cens_obs, , drop = FALSE] + q_over_pi_full[inv[cens_obs], , drop = FALSE]
  }

  infl <- eta + psi
  meat <- crossprod(infl)
  cov_fg_s <- omega_inv_s %*% meat %*% omega_inv_s
  cov_fg <- cov_fg_s * tcrossprod(inv_sd)
  fg_se <- sqrt(pmax(diag(cov_fg), 0.0))

  list(
    target_cause = as.integer(target_cause),
    n_obs = as.integer(n),
    n_events_primary = as.integer(sum(is_prim)),
    n_events_competing = as.integer(sum(is_comp)),
    n_censored = as.integer(sum(is_cens)),
    iterations = as.integer(iters),
    converged = isTRUE(converged),
    log_likelihood_null = as.numeric(ll_null),
    log_likelihood = as.numeric(ll),
    coefficients = as_json_array(beta_orig),
    std_errors = as_json_array(fg_se),
    naive_std_errors = as_json_array(naive_se),
    sub_hazard_ratios = as_json_array(exp(beta_orig))
  )
}

# ---------------------------------------------------------------------------
# Dataset runner
# ---------------------------------------------------------------------------

run_dataset <- function(csv_path, warm_runs = 1L, include_full_parity = TRUE, deadline_s = Inf, script_start = 0.0) {
  t_io0 <- proc.time()[["elapsed"]]
  df <- data.table::fread(csv_path, data.table = FALSE)
  io_ms <- (proc.time()[["elapsed"]] - t_io0) * 1e3

  det <- detect_columns(df)
  covs <- det$covs
  has_strata <- det$has_strata
  has_cr <- det$has_cr
  p <- length(covs)
  times <- as.numeric(df[["time"]])
  events <- as.integer(df[["event"]])
  tau <- default_rmst_tau(times)

  ctrl <- survival::coxph.control(
    eps = 1e-13,
    toler.chol = .Machine$double.eps^0.75,
    iter.max = 200L,
    toler.inf = sqrt(1e-9),
    outer.max = 10L,
    timefix = FALSE
  )

  rhs <- paste(covs, collapse = " + ")
  fmla_unstrat <- stats::as.formula(paste0("Surv(time, event) ~ ", rhs))
  fmla_bench <- if (has_strata) {
    stats::as.formula(paste0("Surv(time, event) ~ ", rhs, " + strata(stratum)"))
  } else {
    fmla_unstrat
  }

  # 1. Unstratified Cox PH (Efron).
  t0 <- proc.time()[["elapsed"]]
  fit_efron <- survival::coxph(
    fmla_unstrat,
    data = df,
    ties = "efron",
    robust = FALSE,
    control = ctrl,
    model = FALSE,
    x = TRUE,
    y = TRUE
  )
  cox_efron_ms <- (proc.time()[["elapsed"]] - t0) * 1e3

  # 2. Timed benchmark runs for primary Cox model (stratified if stratum present).
  # Omit model = TRUE to avoid unnecessary 100k-row model.frame copies during timing.
  bench_runs_ms <- numeric(0)
  fit_bench <- NULL
  t_loop0 <- proc.time()[["elapsed"]]
  for (r_idx in seq_len(warm_runs)) {
    tb <- proc.time()[["elapsed"]]
    fb <- survival::coxph(
      fmla_bench,
      data = df,
      ties = "efron",
      robust = FALSE,
      control = ctrl,
      model = FALSE,
      x = TRUE,
      y = TRUE
    )
    elapsed_ms <- (proc.time()[["elapsed"]] - tb) * 1e3
    bench_runs_ms <- c(bench_runs_ms, elapsed_ms)
    fit_bench <- fb
    if (elapsed_ms > SINGLE_RUN_CAP_MS || (proc.time()[["elapsed"]] - t_loop0) > SCALE_LOOP_CAP_S) {
      break
    }
  }
  median_cox_ms <- as.numeric(stats::median(bench_runs_ms))

  res <- list(
    input = as.character(normalizePath(csv_path, mustWork = TRUE)),
    n_obs = as.integer(nrow(df)),
    n_events = as.integer(sum(events)),
    n_covariates = as.integer(p),
    covariates = as_json_array(covs),
    has_strata = isTRUE(has_strata),
    has_competing_risks = isTRUE(has_cr),
    io_ms = io_ms,
    cox_unstrat_efron_ms = cox_efron_ms,
    bench_runs_ms = as_json_array(bench_runs_ms),
    median_ms = median_cox_ms,
    median_e2e_ms = io_ms + median_cox_ms
  )

  has_budget <- function() (proc.time()[["elapsed"]] - script_start) < deadline_s

  if (include_full_parity && has_budget()) {
    res$cox_efron <- pack_cox_efron(fit_efron, p, compute_c = TRUE)

    # Cox PH Breslow (unstratified).
    if (has_budget()) {
      t_br <- proc.time()[["elapsed"]]
      fit_breslow <- survival::coxph(
        fmla_unstrat,
        data = df,
        ties = "breslow",
        robust = FALSE,
        control = ctrl
      )
      res$cox_breslow_ms <- (proc.time()[["elapsed"]] - t_br) * 1e3
      beta_b <- as.numeric(stats::coef(fit_breslow))
      se_b <- sqrt(pmax(diag(as.matrix(fit_breslow$var)), 0.0))
      res$cox_breslow <- list(
        coefficients = as_json_array(beta_b),
        std_errors = as_json_array(se_b),
        hazard_ratios = as_json_array(exp(beta_b)),
        log_likelihood_null = as.numeric(fit_breslow$loglik[1L]),
        log_likelihood = as.numeric(fit_breslow$loglik[2L])
      )
    }

    # Stratified Cox PH Efron.
    if (has_strata && !is.null(fit_bench) && has_budget()) {
      res$cox_stratified <- pack_cox_efron(fit_bench, p, compute_c = FALSE)
    }

    # Kaplan-Meier & Nelson-Aalen (time KM + Greenwood SE/CI fairly against Rust & Python).
    if (has_budget()) {
      km <- km_and_na_oracle(times, events, ALPHA)
      res$km_ms <- km$km_ms
      res$kaplan_meier <- list(
        times = as_json_array(km$times),
        n_risk = as_json_array(km$n_risk),
        n_event = as_json_array(km$n_event),
        survival = as_json_array(km$survival),
        std_err = as_json_array(km$std_err),
        lower_ci = as_json_array(km$lower_ci),
        upper_ci = as_json_array(km$upper_ci),
        eval_times = as_json_array(km$eval_times),
        eval_survival = as_json_array(km$eval_survival),
        nelson_aalen_cum_hazard = as_json_array(km$nelson_aalen_cum_hazard),
        nelson_aalen_std_err = as_json_array(km$nelson_aalen_std_err)
      )

      # Schoenfeld residual PH tests (cox.zph, KM transform).
      if (has_budget()) {
        t_zph <- proc.time()[["elapsed"]]
        res$schoenfeld <- schoenfeld_oracle(fit_efron, covs, km)
        res$schoenfeld_ms <- (proc.time()[["elapsed"]] - t_zph) * 1e3
      }

      # RMST (one-sample & two-sample comparison if binary treatment exists).
      if (has_budget()) {
        t_rmst <- proc.time()[["elapsed"]]
        res$rmst <- rmst_oracle(km$times, km$n_risk, km$n_event, km$survival, tau, ALPHA)
        res$rmst_ms <- (proc.time()[["elapsed"]] - t_rmst) * 1e3
      }

      if ("treatment" %in% names(df) && has_budget()) {
        arm <- as.integer(df[["treatment"]])
        if (identical(sort(unique(arm)), c(0L, 1L))) {
          res$rmst_compare <- rmst_compare_oracle(times, events, arm, tau, ALPHA)
        }
      }
    }

    # Competing risks: Aalen-Johansen CIF + Fine-Gray.
    if (has_cr && has_budget()) {
      status <- as.integer(df[["status"]])
      t_aj <- proc.time()[["elapsed"]]
      res$aalen_johansen_cif <- aalen_johansen_oracle(times, status, TARGET_CAUSE, ALPHA)
      res$aj_cif_ms <- (proc.time()[["elapsed"]] - t_aj) * 1e3

      if (has_budget()) {
        x_mat <- as.matrix(df[, covs, drop = FALSE])
        storage.mode(x_mat) <- "double"
        t_fg <- proc.time()[["elapsed"]]
        res$fine_gray <- fine_gray_oracle(times, status, x_mat, TARGET_CAUSE)
        res$fine_gray_ms <- (proc.time()[["elapsed"]] - t_fg) * 1e3
      }
    }
  }

  res
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

main <- function() {
  script_start <- proc.time()[["elapsed"]]
  repo_root <- resolve_repo_root()
  data_dir <- file.path(repo_root, "benchmarks", "data")
  parity_csv <- file.path(data_dir, "parity.csv")
  scale_csv <- file.path(data_dir, "scale.csv")

  if (!file.exists(parity_csv) || !file.exists(scale_csv)) {
    stop(sprintf("Missing CSVs in %s; run benchmarks/generate_data.py first.", data_dir))
  }

  parity_res <- run_dataset(
    parity_csv,
    warm_runs = 1L,
    include_full_parity = TRUE,
    deadline_s = TOTAL_TIME_BUDGET_S,
    script_start = script_start
  )

  scale_res <- run_dataset(
    scale_csv,
    warm_runs = 3L,
    include_full_parity = TRUE,
    deadline_s = TOTAL_TIME_BUDGET_S,
    script_start = script_start
  )

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    survival_version = as.character(utils::packageVersion("survival")),
    data_table_version = as.character(utils::packageVersion("data.table")),
    parity_metrics = parity_res,
    parity_ms = parity_res$median_ms,
    scale_ms_median = scale_res$median_ms,
    scale_runs_ms = scale_res$bench_runs_ms,
    scale_n = scale_res$n_obs,
    scale_io_ms = scale_res$io_ms,
    scale_e2e_ms_median = scale_res$median_e2e_ms,
    scale_km_ms = scale_res$km_ms,
    scale_schoenfeld_ms = scale_res$schoenfeld_ms,
    scale_rmst_ms = scale_res$rmst_ms,
    scale_aj_cif_ms = scale_res$aj_cif_ms,
    scale_fine_gray_ms = scale_res$fine_gray_ms,
    scale_metrics = scale_res
  )

  out_path <- file.path(repo_root, "benchmarks", "r_results.json")
  json_text <- paste0(to_json(payload), "\n")
  writeLines(json_text, con = out_path, sep = "")

  total_s <- proc.time()[["elapsed"]] - script_start
  cat(sprintf(
    "Wrote %s | R=%s | survival=%s | parity_ms=%.2f | scale_n=%d | scale_ms_median=%.2f | scale_runs_ms=[%s] | total_s=%.2f\n",
    out_path,
    R.version.string,
    as.character(utils::packageVersion("survival")),
    parity_res$median_ms,
    scale_res$n_obs,
    scale_res$median_ms,
    paste(sprintf("%.2f", as.numeric(unclass(scale_res$bench_runs_ms))), collapse = ", "),
    total_s
  ))
}

main()
