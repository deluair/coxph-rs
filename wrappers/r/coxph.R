# Zero-extra-crate R wrapper for the pure-Rust `coxph-cli` survival engine.
#
# Marshals data frames via `data.table::fwrite` and returns tidy R lists and
# `data.frame` tables for Cox Proportional Hazards, Fine & Gray competing risks,
# Kaplan-Meier / Nelson-Aalen, Aalen-Johansen CIF, RMST, and Schoenfeld PH tests.
#
# Dependencies:
#   - Compiled `coxph-cli` binary (`cargo build --release`)
#   - `data.table` (fast CSV marshaling via `data.table::fwrite`)
#   - `jsonlite` (optional; falls back to a built-in base-R RFC 8259 JSON parser)
#
# Usage:
#   source("wrappers/r/coxph.R")
#   fit <- coxph_fit(df, time = "time", event = "event",
#                    covariates = c("x1", "x2"), strata = "stratum", robust = TRUE)
#   print(fit)
#   fit$table

# ---------------------------------------------------------------------------
# Internal binary discovery & minimal base-R JSON fallback parser
# ---------------------------------------------------------------------------

.coxph_script_dir <- local({
  # Capture script location at source() or Rscript time if available.
  detected <- NULL
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_hit <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_hit) > 0L) {
    detected <- dirname(normalizePath(sub("^--file=", "", file_hit[1L]), mustWork = FALSE))
  } else {
    for (i in rev(seq_len(sys.nframe()))) {
      ofile <- sys.frame(i)$ofile
      if (!is.null(ofile) && is.character(ofile) && nzchar(ofile[1L])) {
        detected <- dirname(normalizePath(ofile[1L], mustWork = FALSE))
        break
      }
    }
  }
  detected
})

#' Locate the compiled `coxph-cli` binary.
#'
#' Search order:
#'   1. Explicit `binary` argument
#'   2. `COXPH_CLI` environment variable
#'   3. `$CARGO_TARGET_DIR/{release,debug}/coxph-cli`
#'   4. Repository-relative `../../target/{release,debug}/coxph-cli`
#'   5. Working-directory `target/{release,debug}/coxph-cli`
#'   6. `coxph-cli` on `PATH`
#'
#' @param binary Optional explicit path to `coxph-cli`.
#' @return Normalized path to the `coxph-cli` executable.
find_coxph_cli <- function(binary = NULL) {
  exe <- if (.Platform$OS.type == "windows") "coxph-cli.exe" else "coxph-cli"

  is_exec <- function(p) {
    is.character(p) && length(p) == 1L && nzchar(p) && file.exists(p) && !dir.exists(p)
  }

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[1L])
    if (is_exec(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("coxph-cli binary not found: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("COXPH_CLI", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (is_exec(p)) return(normalizePath(p, mustWork = TRUE))
    stop(sprintf("COXPH_CLI points to missing binary: %s", p), call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    tdir <- path.expand(cargo_target)
    candidates <- c(candidates, file.path(tdir, "release", exe), file.path(tdir, "debug", exe))
  }
  if (!is.null(.coxph_script_dir)) {
    repo_root <- dirname(dirname(.coxph_script_dir))
    candidates <- c(
      candidates,
      file.path(repo_root, "target", "release", exe),
      file.path(repo_root, "target", "debug", exe)
    )
  }
  candidates <- c(
    candidates,
    file.path(getwd(), "target", "release", exe),
    file.path(getwd(), "target", "debug", exe)
  )

  for (cand in candidates) {
    if (is_exec(cand)) return(normalizePath(cand, mustWork = TRUE))
  }

  on_path <- Sys.which(exe)
  if (!nzchar(on_path)) on_path <- Sys.which("coxph-cli")
  if (nzchar(on_path) && is_exec(unname(on_path))) {
    return(normalizePath(unname(on_path), mustWork = TRUE))
  }

  stop(
    paste(
      "Could not locate 'coxph-cli'. Build it with `cargo build --release`",
      "from the coxph-rs repository root, add it to PATH, or set COXPH_CLI."
    ),
    call. = FALSE
  )
}

.coxph_unescape_json_str <- function(tok) {
  s <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", s, fixed = TRUE)) return(s)
  # Decode RFC 8259 string escapes in one sequential scan.
  chars <- strsplit(s, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && (i + 5L) <= n) {
        hex <- paste(chars[(i + 2L):(i + 5L)], collapse = "")
        out[k] <- intToUtf8(strtoi(hex, base = 16L))
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste(out[seq_len(k)], collapse = "")
}

.coxph_parse_json_base <- function(text) {
  pattern <- paste0(
    '"(?:\\\\.|[^"\\\\])*"|',
    "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|",
    "true|false|null|[{}\\[\\]:,]"
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) stop("Empty JSON response from coxph-cli.", call. = FALSE)
  pos <- 1L

  parse_value <- function() {
    if (pos > n_tok) stop("Unexpected end of JSON response.", call. = FALSE)
    tok <- tokens[pos]
    if (tok == "{") {
      pos <<- pos + 1L
      obj <- list()
      if (pos <= n_tok && tokens[pos] == "}") {
        pos <<- pos + 1L
        return(obj)
      }
      repeat {
        if (pos > n_tok || substr(tokens[pos], 1L, 1L) != "\"") {
          stop("Expected string key in JSON object.", call. = FALSE)
        }
        key <- .coxph_unescape_json_str(tokens[pos])
        pos <<- pos + 1L
        if (pos > n_tok || tokens[pos] != ":") {
          stop("Expected ':' after JSON object key.", call. = FALSE)
        }
        pos <<- pos + 1L
        obj[[key]] <- parse_value()
        if (pos <= n_tok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= n_tok && tokens[pos] == "}") {
          pos <<- pos + 1L
          break
        } else {
          stop("Expected ',' or '}' in JSON object.", call. = FALSE)
        }
      }
      return(obj)
    }

    if (tok == "[") {
      pos <<- pos + 1L
      items <- list()
      idx <- 0L
      if (pos <= n_tok && tokens[pos] == "]") {
        pos <<- pos + 1L
        return(numeric(0L))
      }
      repeat {
        idx <- idx + 1L
        items[[idx]] <- parse_value()
        if (pos <= n_tok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= n_tok && tokens[pos] == "]") {
          pos <<- pos + 1L
          break
        } else {
          stop("Expected ',' or ']' in JSON array.", call. = FALSE)
        }
      }
      is_num_or_null <- vapply(
        items,
        function(v) is.null(v) || (is.numeric(v) && length(v) == 1L),
        logical(1L)
      )
      if (all(is_num_or_null) && any(vapply(items, is.numeric, logical(1L)))) {
        return(vapply(items, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L)))
      }
      is_chr <- vapply(items, function(v) is.character(v) && length(v) == 1L, logical(1L))
      if (all(is_chr)) return(unlist(items, use.names = FALSE))
      is_lgl <- vapply(items, function(v) is.logical(v) && length(v) == 1L, logical(1L))
      if (all(is_lgl)) return(unlist(items, use.names = FALSE))
      return(items)
    }

    pos <<- pos + 1L
    if (substr(tok, 1L, 1L) == "\"") return(.coxph_unescape_json_str(tok))
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    as.numeric(tok)
  }

  parse_value()
}

.coxph_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = TRUE, simplifyDataFrame = FALSE))
  }
  text <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .coxph_parse_json_base(text)
}

.coxph_check_dt <- function() {
  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop("Package 'data.table' is required for fast CSV marshaling (`data.table::fwrite`).", call. = FALSE)
  }
}

.coxph_check_finite <- function(x, label) {
  v <- as.numeric(x)
  if (length(v) == 0L) stop(sprintf("Column '%s' is empty.", label), call. = FALSE)
  if (any(!is.finite(v))) {
    stop(sprintf("Column '%s' contains NA, NaN, or non-finite values.", label), call. = FALSE)
  }
  v
}

.coxph_check_col <- function(df, col, label) {
  if (!(col %in% names(df))) {
    stop(sprintf("%s column '%s' not found in data.", label, col), call. = FALSE)
  }
  df[[col]]
}

.coxph_check_binary <- function(x, label) {
  v <- if (is.logical(x)) {
    if (any(is.na(x))) stop(sprintf("Column '%s' contains NA.", label), call. = FALSE)
    as.integer(x)
  } else {
    num <- .coxph_check_finite(x, label)
    if (any(floor(num) != num)) {
      stop(sprintf("Column '%s' must contain integer 0/1 indicators.", label), call. = FALSE)
    }
    as.integer(num)
  }
  if (any(!(v %in% c(0L, 1L)))) {
    stop(sprintf("Column '%s' must contain binary 0/1 values.", label), call. = FALSE)
  }
  v
}

.coxph_check_int <- function(x, label) {
  num <- .coxph_check_finite(x, label)
  if (any(floor(num) != num)) {
    stop(sprintf("Column '%s' must contain integer values.", label), call. = FALSE)
  }
  as.integer(num)
}

.coxph_extract_covariates <- function(df, covariates, excluded) {
  if (inherits(covariates, "formula")) {
    mm <- stats::model.matrix(covariates, data = df)
    intercept_col <- which(colnames(mm) == "(Intercept)")
    if (length(intercept_col) > 0L) {
      mm <- mm[, -intercept_col, drop = FALSE]
    }
    if (ncol(mm) == 0L) {
      stop("Formula produced zero covariate columns.", call. = FALSE)
    }
    if (nrow(mm) != nrow(df)) {
      stop("Formula dropped rows due to missing values; remove NAs before fitting.", call. = FALSE)
    }
    cov_names <- colnames(mm)
    cov_list <- lapply(seq_len(ncol(mm)), function(j) .coxph_check_finite(mm[, j], cov_names[j]))
    return(list(names = cov_names, cols = cov_list))
  }

  if (is.null(covariates)) {
    cand <- setdiff(names(df), excluded)
    cov_names <- cand[vapply(df[cand], is.numeric, logical(1L))]
  } else {
    cov_names <- as.character(covariates)
    missing_cols <- setdiff(cov_names, names(df))
    if (length(missing_cols) > 0L) {
      stop(sprintf("Missing covariate column(s): %s", paste(missing_cols, collapse = ", ")), call. = FALSE)
    }
  }
  if (length(cov_names) == 0L) {
    stop("No numeric covariate columns found or specified.", call. = FALSE)
  }
  cov_list <- lapply(cov_names, function(nm) .coxph_check_finite(df[[nm]], nm))
  list(names = cov_names, cols = cov_list)
}

.coxph_invoke_cli <- function(subcmd, dt_payload, cli_args, binary = NULL) {
  .coxph_check_dt()
  bin_path <- find_coxph_cli(binary)

  tmp_dir <- tempfile(pattern = "coxph_r_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "input.csv")
  json_path <- file.path(tmp_dir, "output.json")
  err_path <- file.path(tmp_dir, "stderr.log")

  data.table::fwrite(dt_payload, file = csv_path, na = "", quote = "auto")

  full_args <- c(
    subcmd,
    "--input", shQuote(csv_path),
    "--output", shQuote(json_path),
    cli_args
  )
  status <- suppressWarnings(
    system2(bin_path, args = full_args, stdout = FALSE, stderr = err_path)
  )

  if (!identical(status, 0L) || !file.exists(json_path)) {
    err_txt <- if (file.exists(err_path)) {
      paste(readLines(err_path, warn = FALSE), collapse = "\n")
    } else {
      ""
    }
    stop(
      sprintf(
        "coxph-cli %s failed (exit status %s)%s",
        subcmd,
        as.character(status),
        if (nzchar(err_txt)) paste0(": ", err_txt) else ""
      ),
      call. = FALSE
    )
  }

  .coxph_read_json(json_path)
}

.coxph_named_num <- function(x, nms) {
  v <- as.numeric(x)
  names(v) <- nms
  v
}

# ---------------------------------------------------------------------------
# Public R Wrapper API
# ---------------------------------------------------------------------------

#' Fit a Cox Proportional Hazards model via pure-Rust `coxph-cli`.
#'
#' @param data A `data.frame` or `data.table`.
#' @param time Name of the positive follow-up time column (default `"time"`).
#' @param event Name of the binary 0/1 event indicator column (default `"event"`).
#' @param covariates Character vector of covariate column names, a one-sided R
#'   formula (e.g. `~ x1 + x2 + factor(g)`), or `NULL` to auto-select numeric columns.
#' @param strata Optional stratification column name.
#' @param weights Optional positive observation-weight column name.
#' @param offset Optional linear-predictor offset column name.
#' @param ties Tie-handling method: `"efron"` (default) or `"breslow"`.
#' @param alpha Two-sided significance level for hazard-ratio CIs (default `0.05`).
#' @param robust Logical; compute Lin & Wei (1989) robust sandwich SEs.
#' @param bootstrap Optional positive integer `B` for parallel nonparametric bootstrap.
#' @param threads Worker thread count (`0L` = auto-detect available CPU cores).
#' @param binary Optional explicit path to `coxph-cli`.
#' @return A tidy S3 object of class `"coxph_rs"` (a named list containing `$table`
#'   as a `data.frame`, named numeric vectors, test statistics, and `$raw`).
coxph_fit <- function(
  data,
  time = "time",
  event = "event",
  covariates = NULL,
  strata = NULL,
  weights = NULL,
  offset = NULL,
  ties = c("efron", "breslow"),
  alpha = 0.05,
  robust = FALSE,
  bootstrap = NULL,
  threads = 0L,
  binary = NULL
) {
  ties <- match.arg(ties)
  df <- as.data.frame(data)
  t_vec <- .coxph_check_finite(.coxph_check_col(df, time, "Time"), time)
  e_vec <- .coxph_check_binary(.coxph_check_col(df, event, "Event"), event)

  excluded <- c(time, event, strata, weights, offset)
  cov_info <- .coxph_extract_covariates(df, covariates, excluded)
  cov_names <- cov_info$names
  internal_covs <- paste0("x", seq_along(cov_names))

  payload <- list(coxph_time = t_vec, coxph_event = e_vec)
  for (j in seq_along(cov_names)) {
    payload[[internal_covs[j]]] <- cov_info$cols[[j]]
  }

  cli_args <- c(
    "--time", "coxph_time",
    "--event", "coxph_event",
    "--covariates", paste(internal_covs, collapse = ","),
    "--ties", ties,
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--threads", as.character(as.integer(threads))
  )

  if (!is.null(strata)) {
    if (!(strata %in% names(df))) stop(sprintf("Strata column '%s' not found.", strata), call. = FALSE)
    s_col <- df[[strata]]
    if (any(is.na(s_col))) stop(sprintf("Strata column '%s' contains NA.", strata), call. = FALSE)
    payload$coxph_strata <- s_col
    cli_args <- c(cli_args, "--strata", "coxph_strata")
  }
  if (!is.null(weights)) {
    if (!(weights %in% names(df))) stop(sprintf("Weight column '%s' not found.", weights), call. = FALSE)
    payload$coxph_weight <- .coxph_check_finite(df[[weights]], weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }
  if (!is.null(offset)) {
    if (!(offset %in% names(df))) stop(sprintf("Offset column '%s' not found.", offset), call. = FALSE)
    payload$coxph_offset <- .coxph_check_finite(df[[offset]], offset)
    cli_args <- c(cli_args, "--offset", "coxph_offset")
  }
  if (isTRUE(robust)) {
    cli_args <- c(cli_args, "--robust")
  }

  subcmd <- "cox"
  if (!is.null(bootstrap)) {
    b_reps <- as.integer(bootstrap)
    if (is.na(b_reps) || b_reps < 1L) {
      stop("bootstrap must be a positive integer.", call. = FALSE)
    }
    subcmd <- "estimate"
    cli_args <- c(cli_args, "--model", "cox", "--bootstrap", as.character(b_reps))
  }

  raw <- .coxph_invoke_cli(subcmd, data.table::as.data.table(payload), cli_args, binary = binary)

  tbl <- data.frame(
    term = cov_names,
    estimate = as.numeric(raw$coefficients),
    std.error = as.numeric(raw$std_errors),
    stringsAsFactors = FALSE
  )
  rse <- NULL
  if (!is.null(raw$robust_std_errors)) {
    rse <- .coxph_named_num(raw$robust_std_errors, cov_names)
    tbl$robust.se <- as.numeric(raw$robust_std_errors)
  }
  tbl$hazard.ratio <- as.numeric(raw$hazard_ratios)
  tbl$conf.low <- as.numeric(raw$hr_lower_ci)
  tbl$conf.high <- as.numeric(raw$hr_upper_ci)
  tbl$statistic <- as.numeric(raw$z_scores)
  tbl$p.value <- as.numeric(raw$p_values)

  boot_out <- NULL
  if (!is.null(raw$bootstrap)) {
    boot_out <- list(
      n_replicates = as.integer(raw$bootstrap$n_replicates),
      n_converged = as.integer(raw$bootstrap$n_converged),
      std_errors = .coxph_named_num(raw$bootstrap$bootstrap_std_errors, cov_names),
      ci_lower = .coxph_named_num(raw$bootstrap$ci_lower, cov_names),
      ci_upper = .coxph_named_num(raw$bootstrap$ci_upper, cov_names)
    )
    tbl$boot.se <- as.numeric(raw$bootstrap$bootstrap_std_errors)
    tbl$boot.low <- as.numeric(raw$bootstrap$ci_lower)
    tbl$boot.high <- as.numeric(raw$bootstrap$ci_upper)
  }

  structure(
    list(
      table = tbl,
      covariates = cov_names,
      coefficients = .coxph_named_num(raw$coefficients, cov_names),
      std_errors = .coxph_named_num(raw$std_errors, cov_names),
      robust_std_errors = rse,
      hazard_ratios = .coxph_named_num(raw$hazard_ratios, cov_names),
      hr_lower_ci = .coxph_named_num(raw$hr_lower_ci, cov_names),
      hr_upper_ci = .coxph_named_num(raw$hr_upper_ci, cov_names),
      z_scores = .coxph_named_num(raw$z_scores, cov_names),
      p_values = .coxph_named_num(raw$p_values, cov_names),
      n_obs = as.integer(raw$n_obs),
      n_events = as.integer(raw$n_events),
      n_strata = as.integer(raw$n_strata),
      iterations = as.integer(raw$iterations),
      converged = isTRUE(raw$converged),
      ties = as.character(raw$ties),
      log_likelihood_null = as.numeric(raw$log_likelihood_null),
      log_likelihood = as.numeric(raw$log_likelihood),
      concordance = if (!is.null(raw$concordance)) as.numeric(raw$concordance) else NA_real_,
      lrt = raw$lrt,
      wald = raw$wald,
      score = raw$score,
      bootstrap = boot_out,
      raw = raw
    ),
    class = "coxph_rs"
  )
}

#' Fit a Fine & Gray (1999) competing-risks subdistribution hazards model.
coxph_fine_gray <- function(
  data,
  time = "time",
  status = "status",
  covariates = NULL,
  cause = 1L,
  ties = c("breslow", "efron"),
  weights = NULL,
  alpha = 0.05,
  threads = 0L,
  binary = NULL
) {
  ties <- match.arg(ties)
  df <- as.data.frame(data)
  t_vec <- .coxph_check_finite(.coxph_check_col(df, time, "Time"), time)
  s_vec <- .coxph_check_int(.coxph_check_col(df, status, "Status"), status)
  cov_info <- .coxph_extract_covariates(df, covariates, c(time, status, weights))
  cov_names <- cov_info$names
  internal_covs <- paste0("x", seq_along(cov_names))

  payload <- list(coxph_time = t_vec, coxph_status = s_vec)
  for (j in seq_along(cov_names)) {
    payload[[internal_covs[j]]] <- cov_info$cols[[j]]
  }

  cli_args <- c(
    "--time", "coxph_time",
    "--status", "coxph_status",
    "--covariates", paste(internal_covs, collapse = ","),
    "--cause", as.character(as.integer(cause)),
    "--ties", ties,
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(weights)) {
    if (!(weights %in% names(df))) stop(sprintf("Weight column '%s' not found.", weights), call. = FALSE)
    payload$coxph_weight <- .coxph_check_finite(df[[weights]], weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }

  raw <- .coxph_invoke_cli("fine-gray", data.table::as.data.table(payload), cli_args, binary = binary)

  tbl <- data.frame(
    term = cov_names,
    estimate = as.numeric(raw$coefficients),
    std.error = as.numeric(raw$std_errors),
    naive.se = as.numeric(raw$naive_std_errors),
    sub.hazard.ratio = as.numeric(raw$sub_hazard_ratios),
    conf.low = as.numeric(raw$shr_lower_ci),
    conf.high = as.numeric(raw$shr_upper_ci),
    statistic = as.numeric(raw$z_scores),
    p.value = as.numeric(raw$p_values),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      table = tbl,
      covariates = cov_names,
      coefficients = .coxph_named_num(raw$coefficients, cov_names),
      std_errors = .coxph_named_num(raw$std_errors, cov_names),
      naive_std_errors = .coxph_named_num(raw$naive_std_errors, cov_names),
      sub_hazard_ratios = .coxph_named_num(raw$sub_hazard_ratios, cov_names),
      shr_lower_ci = .coxph_named_num(raw$shr_lower_ci, cov_names),
      shr_upper_ci = .coxph_named_num(raw$shr_upper_ci, cov_names),
      z_scores = .coxph_named_num(raw$z_scores, cov_names),
      p_values = .coxph_named_num(raw$p_values, cov_names),
      target_cause = as.integer(raw$target_cause),
      n_obs = as.integer(raw$n_obs),
      n_events_primary = as.integer(raw$n_events_primary),
      n_events_competing = as.integer(raw$n_events_competing),
      n_censored = as.integer(raw$n_censored),
      iterations = as.integer(raw$iterations),
      converged = isTRUE(raw$converged),
      log_likelihood_null = as.numeric(raw$log_likelihood_null),
      log_likelihood = as.numeric(raw$log_likelihood),
      wald = raw$wald,
      raw = raw
    ),
    class = "coxph_fg_rs"
  )
}

#' Compute Kaplan-Meier survival and Nelson-Aalen cumulative hazard curves.
coxph_km <- function(
  data,
  time = "time",
  event = "event",
  ci = c("log", "loglog", "plain"),
  weights = NULL,
  alpha = 0.05,
  binary = NULL
) {
  ci <- match.arg(ci)
  df <- as.data.frame(data)
  payload <- list(
    coxph_time = .coxph_check_finite(.coxph_check_col(df, time, "Time"), time),
    coxph_event = .coxph_check_binary(.coxph_check_col(df, event, "Event"), event)
  )
  cli_args <- c(
    "--time", "coxph_time",
    "--event", "coxph_event",
    "--ci", ci,
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (!is.null(weights)) {
    payload$coxph_weight <- .coxph_check_finite(.coxph_check_col(df, weights, "Weight"), weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }
  raw <- .coxph_invoke_cli("km", data.table::as.data.table(payload), cli_args, binary = binary)

  curve <- data.frame(
    time = as.numeric(raw$times),
    n_risk = as.numeric(raw$n_risk),
    n_event = as.numeric(raw$n_event),
    survival = as.numeric(raw$survival),
    std_err = as.numeric(raw$std_err),
    lower_ci = as.numeric(raw$lower_ci),
    upper_ci = as.numeric(raw$upper_ci),
    cum_hazard = as.numeric(raw$nelson_aalen_cum_hazard),
    cum_hazard_se = as.numeric(raw$nelson_aalen_std_err),
    stringsAsFactors = FALSE
  )

  list(
    n_obs = as.integer(raw$n_obs),
    n_events_total = as.integer(raw$n_events_total),
    max_time = as.numeric(raw$max_time),
    curve = curve,
    raw = raw
  )
}

#' Compute Aalen-Johansen Cumulative Incidence Function (CIF).
coxph_cif <- function(
  data,
  time = "time",
  status = "status",
  cause = 1L,
  weights = NULL,
  alpha = 0.05,
  binary = NULL
) {
  df <- as.data.frame(data)
  payload <- list(
    coxph_time = .coxph_check_finite(.coxph_check_col(df, time, "Time"), time),
    coxph_status = .coxph_check_int(.coxph_check_col(df, status, "Status"), status)
  )
  cli_args <- c(
    "--time", "coxph_time",
    "--status", "coxph_status",
    "--cause", as.character(as.integer(cause)),
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (!is.null(weights)) {
    payload$coxph_weight <- .coxph_check_finite(.coxph_check_col(df, weights, "Weight"), weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }
  raw <- .coxph_invoke_cli("cif", data.table::as.data.table(payload), cli_args, binary = binary)

  curve <- data.frame(
    time = as.numeric(raw$times),
    cif = as.numeric(raw$cif),
    std_err = as.numeric(raw$std_err),
    lower_ci = as.numeric(raw$lower_ci),
    upper_ci = as.numeric(raw$upper_ci),
    stringsAsFactors = FALSE
  )

  list(target_cause = as.integer(raw$target_cause), curve = curve, raw = raw)
}

#' Compute one-sample or two-sample Restricted Mean Survival Time (RMST).
coxph_rmst <- function(
  data,
  time = "time",
  event = "event",
  tau,
  arm = NULL,
  weights = NULL,
  alpha = 0.05,
  allow_extrapolation = FALSE,
  binary = NULL
) {
  df <- as.data.frame(data)
  payload <- list(
    coxph_time = .coxph_check_finite(.coxph_check_col(df, time, "Time"), time),
    coxph_event = .coxph_check_binary(.coxph_check_col(df, event, "Event"), event)
  )
  cli_args <- c(
    "--time", "coxph_time",
    "--event", "coxph_event",
    "--tau", sprintf("%.17g", as.numeric(tau)),
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (!is.null(arm)) {
    if (!is.null(weights)) {
      stop("weights are only supported for one-sample RMST (arm = NULL).", call. = FALSE)
    }
    payload$coxph_arm <- .coxph_check_binary(.coxph_check_col(df, arm, "Arm"), arm)
    cli_args <- c(cli_args, "--arm", "coxph_arm")
  } else if (!is.null(weights)) {
    payload$coxph_weight <- .coxph_check_finite(.coxph_check_col(df, weights, "Weight"), weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }
  if (isTRUE(allow_extrapolation)) {
    cli_args <- c(cli_args, "--allow-extrapolation")
  }

  raw <- .coxph_invoke_cli("rmst", data.table::as.data.table(payload), cli_args, binary = binary)
  if (!is.null(arm)) {
    tbl <- data.frame(
      tau = as.numeric(raw$tau),
      arm0_rmst = as.numeric(raw$arm0_rmst),
      arm0_se = as.numeric(raw$arm0_se),
      arm1_rmst = as.numeric(raw$arm1_rmst),
      arm1_se = as.numeric(raw$arm1_se),
      diff = as.numeric(raw$diff),
      diff_se = as.numeric(raw$diff_se),
      diff_lower_ci = as.numeric(raw$diff_lower_ci),
      diff_upper_ci = as.numeric(raw$diff_upper_ci),
      diff_p_value = as.numeric(raw$diff_p_value),
      ratio = as.numeric(raw$ratio),
      ratio_lower_ci = as.numeric(raw$ratio_lower_ci),
      ratio_upper_ci = as.numeric(raw$ratio_upper_ci),
      ratio_p_value = as.numeric(raw$ratio_p_value),
      stringsAsFactors = FALSE
    )
    return(list(table = tbl, raw = raw))
  }

  tbl <- data.frame(
    tau = as.numeric(raw$tau),
    rmst = as.numeric(raw$rmst),
    std_err = as.numeric(raw$std_err),
    lower_ci = as.numeric(raw$lower_ci),
    upper_ci = as.numeric(raw$upper_ci),
    rmtl = as.numeric(raw$rmtl),
    rmtl_lower_ci = as.numeric(raw$rmtl_lower_ci),
    rmtl_upper_ci = as.numeric(raw$rmtl_upper_ci),
    stringsAsFactors = FALSE
  )
  list(table = tbl, raw = raw)
}

#' Run Grambsch-Therneau Schoenfeld proportional-hazards tests.
coxph_zph <- function(
  data,
  time = "time",
  event = "event",
  covariates = NULL,
  strata = NULL,
  weights = NULL,
  offset = NULL,
  ties = c("efron", "breslow"),
  transform = c("km", "identity", "log", "rank"),
  threads = 0L,
  binary = NULL
) {
  ties <- match.arg(ties)
  transform <- match.arg(transform)
  df <- as.data.frame(data)
  excluded <- c(time, event, strata, weights, offset)
  cov_info <- .coxph_extract_covariates(df, covariates, excluded)
  cov_names <- cov_info$names
  internal_covs <- paste0("x", seq_along(cov_names))

  payload <- list(
    coxph_time = .coxph_check_finite(.coxph_check_col(df, time, "Time"), time),
    coxph_event = .coxph_check_binary(.coxph_check_col(df, event, "Event"), event)
  )
  for (j in seq_along(cov_names)) {
    payload[[internal_covs[j]]] <- cov_info$cols[[j]]
  }
  cli_args <- c(
    "--time", "coxph_time",
    "--event", "coxph_event",
    "--covariates", paste(internal_covs, collapse = ","),
    "--ties", ties,
    "--transform", transform,
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(strata)) {
    s_col <- .coxph_check_col(df, strata, "Strata")
    if (any(is.na(s_col))) stop(sprintf("Strata column '%s' contains NA.", strata), call. = FALSE)
    payload$coxph_strata <- s_col
    cli_args <- c(cli_args, "--strata", "coxph_strata")
  }
  if (!is.null(weights)) {
    payload$coxph_weight <- .coxph_check_finite(.coxph_check_col(df, weights, "Weight"), weights)
    cli_args <- c(cli_args, "--weight", "coxph_weight")
  }
  if (!is.null(offset)) {
    payload$coxph_offset <- .coxph_check_finite(.coxph_check_col(df, offset, "Offset"), offset)
    cli_args <- c(cli_args, "--offset", "coxph_offset")
  }

  raw <- .coxph_invoke_cli("zph", data.table::as.data.table(payload), cli_args, binary = binary)
  rows <- raw$covariate_tests
  tbl <- data.frame(
    term = cov_names,
    rho = vapply(rows, function(r) as.numeric(r$rho), numeric(1L)),
    chi2 = vapply(rows, function(r) as.numeric(r$chi2), numeric(1L)),
    p.value = vapply(rows, function(r) as.numeric(r$p_value), numeric(1L)),
    stringsAsFactors = FALSE
  )

  list(
    n_events = as.integer(raw$n_events),
    table = tbl,
    global = data.frame(
      statistic = as.numeric(raw$global_test$statistic),
      df = as.integer(raw$global_test$df),
      p.value = as.numeric(raw$global_test$p_value),
      stringsAsFactors = FALSE
    ),
    raw = raw
  )
}

# ---------------------------------------------------------------------------
# S3 print / coef / summary methods
# ---------------------------------------------------------------------------

coef.coxph_rs <- function(object, ...) object$coefficients

summary.coxph_rs <- function(object, ...) object$table

print.coxph_rs <- function(x, digits = 4L, ...) {
  cat(sprintf(
    "Cox Proportional Hazards (%s ties, N = %d, events = %d, strata = %d, iters = %d)\n",
    x$ties, x$n_obs, x$n_events, x$n_strata, x$iterations
  ))
  cat(sprintf(
    "logLik = %.4f (null = %.4f) | LRT = %.2f (df = %d, p = %.3e) | C-index = %.4f\n\n",
    x$log_likelihood, x$log_likelihood_null,
    as.numeric(x$lrt$statistic), as.integer(x$lrt$df), as.numeric(x$lrt$p_value),
    x$concordance
  ))
  print(x$table, digits = digits, row.names = FALSE)
  invisible(x)
}

coef.coxph_fg_rs <- function(object, ...) object$coefficients

summary.coxph_fg_rs <- function(object, ...) object$table

print.coxph_fg_rs <- function(x, digits = 4L, ...) {
  cat(sprintf(
    "Fine & Gray Competing Risks (cause = %d, N = %d, primary = %d, competing = %d, censored = %d)\n",
    x$target_cause, x$n_obs, x$n_events_primary, x$n_events_competing, x$n_censored
  ))
  cat(sprintf(
    "pseudo-logLik = %.4f (null = %.4f) | Wald = %.2f (df = %d, p = %.3e)\n\n",
    x$log_likelihood, x$log_likelihood_null,
    as.numeric(x$wald$statistic), as.integer(x$wald$df), as.numeric(x$wald$p_value)
  ))
  print(x$table, digits = digits, row.names = FALSE)
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable self-test when executed directly via `Rscript wrappers/r/coxph.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(20261229L)
  n <- 800L
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  treatment <- rbinom(n, 1L, 0.5)
  stratum <- rep(c(0L, 1L), length.out = n)

  t1 <- rexp(n, rate = 0.18 * exp(0.45 * x1 - 0.25 * x2 - 0.50 * treatment))
  t2 <- rexp(n, rate = 0.08 * exp(0.30 * x1 + 0.35 * x2))
  tc <- rexp(n, rate = 0.12)
  tt <- ceiling(pmin(t1, t2, tc) * 365.0) / 365.0
  status <- ifelse(t1 <= t2 & t1 <= tc, 1L, ifelse(t2 < t1 & t2 <= tc, 2L, 0L))
  event <- as.integer(status == 1L)

  df_demo <- data.frame(
    time = tt,
    event = event,
    status = status,
    stratum = stratum,
    x1 = x1,
    x2 = x2,
    treatment = treatment
  )

  fit <- coxph_fit(
    df_demo,
    time = "time",
    event = "event",
    covariates = c("x1", "x2", "treatment"),
    strata = "stratum",
    robust = TRUE
  )
  print(fit)
  cat("\n")

  fg <- coxph_fine_gray(
    df_demo,
    time = "time",
    status = "status",
    covariates = c("x1", "x2", "treatment"),
    cause = 1L
  )
  print(fg)
  cat("\n")

  zph <- coxph_zph(
    df_demo,
    time = "time",
    event = "event",
    covariates = c("x1", "x2", "treatment"),
    strata = "stratum"
  )
  cat("Schoenfeld PH Test (Global):\n")
  print(zph$global, row.names = FALSE)
}
