//! Zero-dependency production CLI for `coxph-rs`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use coxph_core::io::{
    read_competing_risks_csv, read_survival_csv, CsvStreamReader, JsonValue, StrataEncoder,
};
use coxph_core::linalg::resolve_thread_count;
use coxph_core::{
    aalen_johansen_cif, bootstrap_coxph, fit_coxph, fit_fine_gray, kaplan_meier, nelson_aalen,
    rmst, rmst_compare, schoenfeld_test, BootstrapConfig, CompetingRisksData, ConfidenceTransform,
    CoxConfig, CoxFit, CoxphError, FineGrayConfig, FineGrayFit, Matrix, NonparametricConfig,
    Result, RmstConfig, Rng, SchoenfeldTransform, SurvivalData, TieHandling,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "coxph-cli {VERSION} — Pure Base Rust Survival & Competing-Risks Engine\n\
         \n\
         USAGE:\n\
           coxph-cli <SUBCOMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION SUBCOMMANDS:\n\
           estimate    --input <csv> [--output <json>] [--threads N] [--ties efron|breslow]\n\
                       [--time col] [--event col] [--status col] [--covariates c1,c2,...]\n\
                       [--strata col] [--model cox|fine-gray|all] [--robust] [--bootstrap B]\n\
           parity      --input <csv> [--output <json>] [--threads N] [--tau T] [--cause K]\n\
                       Run full parity suite (Cox Efron/Breslow/Stratified, Schoenfeld,\n\
                       Kaplan-Meier, Nelson-Aalen, RMST, Fine-Gray, Aalen-Johansen CIF)\n\
           bench       --input <csv> [--runs 3] [--threads N] [--output <json>] [--ties efron|breslow]\n\
                       Cold + warm timing benchmark reporting median ms and key estimates\n\
           demo        [--threads N]\n\
                       Run self-contained synthetic clinical cohort and print formatted summary\n\
         \n\
         SPECIALIZED SUBCOMMANDS:\n\
           cox         Fit Cox Proportional Hazards model (Breslow / Efron, stratified)\n\
           fine-gray   Fit Fine & Gray (1999) subdistribution hazards model\n\
           km          Compute Kaplan-Meier & Nelson-Aalen curves\n\
           cif         Compute Aalen-Johansen Cumulative Incidence Function\n\
           rmst        Compute Restricted Mean Survival Time with Greenwood variance\n\
           zph         Compute Schoenfeld residuals and Grambsch-Therneau PH tests\n\
           info        Print build and default configuration metadata as JSON\n\
           --help      Display this message\n\
           --version   Display version"
    );
}

struct ParsedArgs {
    values: HashMap<String, String>,
    flags: Vec<String>,
}

impl ParsedArgs {
    fn parse(args: &[String]) -> Result<Self> {
        let mut values = HashMap::new();
        let mut flags = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let arg = &args[i];
            if let Some(stripped) = arg.strip_prefix("--") {
                if let Some((k, v)) = stripped.split_once('=') {
                    values.insert(k.to_string(), v.to_string());
                    i += 1;
                } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    values.insert(stripped.to_string(), args[i + 1].clone());
                    i += 2;
                } else {
                    flags.push(stripped.to_string());
                    i += 1;
                }
            } else {
                return Err(CoxphError::InvalidParameter {
                    name: "cli_arg".to_string(),
                    reason: format!("unexpected positional argument '{arg}'"),
                });
            }
        }
        Ok(Self { values, flags })
    }

    fn require(&self, key: &str) -> Result<&str> {
        self.values
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| CoxphError::InvalidParameter {
                name: format!("--{key}"),
                reason: format!("missing required option --{key}"),
            })
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    fn has_flag(&self, key: &str) -> bool {
        self.flags.iter().any(|f| f == key)
    }
}

fn parse_ties(s: Option<&str>, default: TieHandling) -> Result<TieHandling> {
    match s {
        None => Ok(default),
        Some("efron") => Ok(TieHandling::Efron),
        Some("breslow") => Ok(TieHandling::Breslow),
        Some(other) => Err(CoxphError::InvalidParameter {
            name: "ties".to_string(),
            reason: format!("expected 'efron' or 'breslow', got '{other}'"),
        }),
    }
}

fn parse_f64_opt(s: Option<&str>, name: &str, default: f64) -> Result<f64> {
    match s {
        None => Ok(default),
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| CoxphError::InvalidParameter {
                name: name.to_string(),
                reason: format!("invalid float '{raw}'"),
            }),
    }
}

fn parse_usize_opt(s: Option<&str>, name: &str, default: usize) -> Result<usize> {
    match s {
        None => Ok(default),
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| CoxphError::InvalidParameter {
                name: name.to_string(),
                reason: format!("invalid unsigned integer '{raw}'"),
            }),
    }
}

fn parse_u8_opt(s: Option<&str>, name: &str, default: u8) -> Result<u8> {
    match s {
        None => Ok(default),
        Some(raw) => raw.parse::<u8>().map_err(|_| CoxphError::InvalidParameter {
            name: name.to_string(),
            reason: format!("invalid u8 '{raw}'"),
        }),
    }
}

fn write_json_output(val: &JsonValue, output_path: Option<&str>) -> Result<()> {
    let serialized = val.to_pretty_string();
    if let Some(path_str) = output_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{serialized}\n"))?;
    }
    println!("{serialized}");
    Ok(())
}

/// Auto-detected clinical survival + optional competing-risks dataset loaded in a single CSV pass.
struct LoadedClinicalDataset {
    survival: SurvivalData,
    survival_unstratified: SurvivalData,
    competing: Option<CompetingRisksData>,
    arm_values: Option<Vec<i64>>,
    has_strata: bool,
    has_competing_risks: bool,
}

fn is_id_column(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "id" | "patient_id" | "subject_id" | "row_id" | "index" | "obs_id"
    )
}

fn find_first_header(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for &cand in candidates {
        if let Some(idx) = headers.iter().position(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(idx);
        }
    }
    None
}

fn load_clinical_csv(
    path: &str,
    args: &ParsedArgs,
    target_cause: u8,
) -> Result<LoadedClinicalDataset> {
    // First inspect header + first data row to infer numeric covariates cleanly.
    let mut probe = CsvStreamReader::from_path(path)?;
    let headers: Vec<String> = probe.headers().to_vec();
    let sample_row = probe.next_row()?.ok_or(CoxphError::EmptyData)?;

    let time_idx = match args.get("time") {
        Some(name) => probe.require_column(name)?,
        None => find_first_header(
            &headers,
            &[
                "time",
                "t",
                "followup_time",
                "surv_time",
                "duration",
                "days",
                "futime",
            ],
        )
        .ok_or_else(|| CoxphError::IoParse {
            message: "could not auto-detect time column; pass --time <col>".to_string(),
        })?,
    };

    let event_col_opt = match args.get("event") {
        Some(name) => Some(probe.require_column(name)?),
        None => find_first_header(&headers, &["event", "delta", "readmitted", "censor"]),
    };
    let status_col_opt = match args.get("status") {
        Some(name) => Some(probe.require_column(name)?),
        None => find_first_header(
            &headers,
            &[
                "status",
                "event_type",
                "cause",
                "cr_status",
                "competing_status",
            ],
        ),
    };

    if event_col_opt.is_none() && status_col_opt.is_none() {
        return Err(CoxphError::IoParse {
            message:
                "could not auto-detect event/status column; pass --event <col> or --status <col>"
                    .to_string(),
        });
    }

    let strata_idx = match args.get("strata") {
        Some(name) => Some(probe.require_column(name)?),
        None => find_first_header(&headers, &["stratum", "strata"]),
    };
    let weight_idx = match args.get("weight") {
        Some(name) => Some(probe.require_column(name)?),
        None => None,
    };
    let offset_idx = match args.get("offset") {
        Some(name) => Some(probe.require_column(name)?),
        None => None,
    };
    let arm_idx = match args.get("arm") {
        Some(name) => Some(probe.require_column(name)?),
        None => find_first_header(&headers, &["arm", "treatment", "trt", "group"]),
    };

    let (cov_indices, cov_names): (Vec<usize>, Vec<String>) = match args.get("covariates") {
        Some(raw) => {
            let mut idxs = Vec::new();
            let mut names = Vec::new();
            for col in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let idx = probe.require_column(col)?;
                idxs.push(idx);
                names.push(col.to_string());
            }
            (idxs, names)
        }
        None => {
            let mut idxs = Vec::new();
            let mut names = Vec::new();
            for (idx, h) in headers.iter().enumerate() {
                if idx == time_idx
                    || Some(idx) == event_col_opt
                    || Some(idx) == status_col_opt
                    || Some(idx) == strata_idx
                    || Some(idx) == weight_idx
                    || Some(idx) == offset_idx
                {
                    continue;
                }
                let lower = h.to_ascii_lowercase();
                if is_id_column(&lower) {
                    continue;
                }
                // Include only numeric columns (checked against first row).
                if sample_row.get_f64(idx).is_ok() {
                    idxs.push(idx);
                    names.push(h.clone());
                }
            }
            (idxs, names)
        }
    };

    if cov_indices.is_empty() {
        return Err(CoxphError::InvalidParameter {
            name: "covariates".to_string(),
            reason: "no numeric covariate columns found in CSV; pass --covariates c1,c2,..."
                .to_string(),
        });
    }

    // Stream full CSV in one zero-allocation pass.
    let mut reader = CsvStreamReader::from_path(path)?;
    let p = cov_indices.len();
    let mut times = Vec::new();
    let mut events = Vec::new();
    let mut status_codes = Vec::new();
    let mut x_flat = Vec::new();
    let mut strata_raw = Vec::new();
    let mut strata_enc = StrataEncoder::new();
    let mut weights_raw = Vec::new();
    let mut offsets_raw = Vec::new();
    let mut arm_raw = Vec::new();
    let mut arm_valid = arm_idx.is_some();
    let mut max_status_code: u8 = 0;

    reader.for_each_row_slices(|row| {
        times.push(row.get_f64(time_idx)?);

        let st_code: u8 = if let Some(si) = status_col_opt {
            let code = row.get_i64(si)?;
            if !(0..=255).contains(&code) {
                return Err(CoxphError::IoParse {
                    message: format!(
                        "status code out of u8 range at line {}: {code}",
                        row.line_number
                    ),
                });
            }
            code as u8
        } else if let Some(ei) = event_col_opt {
            // Event column may be 0/1 or multi-cause integer.
            if let Ok(code) = row.get_i64(ei) {
                if !(0..=255).contains(&code) {
                    return Err(CoxphError::IoParse {
                        message: format!(
                            "event code out of u8 range at line {}: {code}",
                            row.line_number
                        ),
                    });
                }
                code as u8
            } else if row.get_event_bool(ei)? {
                1
            } else {
                0
            }
        } else {
            0
        };
        if st_code > max_status_code {
            max_status_code = st_code;
        }
        status_codes.push(st_code);

        let ev_bool = if let Some(ei) = event_col_opt {
            if let Ok(b) = row.get_event_bool(ei) {
                b
            } else {
                row.get_i64(ei)? == i64::from(target_cause)
            }
        } else {
            st_code == target_cause
        };
        events.push(ev_bool);

        for &ci in &cov_indices {
            x_flat.push(row.get_f64(ci)?);
        }

        if let Some(si) = strata_idx {
            strata_raw.push(strata_enc.encode(row.get_str(si)?));
        }
        if let Some(wi) = weight_idx {
            weights_raw.push(row.get_f64(wi)?);
        }
        if let Some(oi) = offset_idx {
            offsets_raw.push(row.get_f64(oi)?);
        }
        if arm_valid {
            if let Some(ai) = arm_idx {
                match row.get_i64(ai) {
                    Ok(v) if v == 0 || v == 1 => arm_raw.push(v),
                    _ => arm_valid = false,
                }
            }
        }
        Ok(())
    })?;

    let n = times.len();
    let mat = Matrix::from_row_major(n, p, x_flat)?;

    let mut surv_unstrat = SurvivalData::with_covariates(
        times.clone(),
        events.clone(),
        mat.clone(),
        Some(cov_names.clone()),
    )?;
    if weight_idx.is_some() {
        surv_unstrat = surv_unstrat.with_weights(weights_raw.clone())?;
    }
    if offset_idx.is_some() {
        surv_unstrat = surv_unstrat.with_offsets(offsets_raw.clone())?;
    }

    let has_strata = strata_idx.is_some();
    let surv = if has_strata {
        surv_unstrat.clone().with_strata(strata_raw)?
    } else {
        surv_unstrat.clone()
    };

    let has_competing_risks = max_status_code >= 2;
    let competing = if has_competing_risks {
        let mut cr =
            CompetingRisksData::with_covariates(times, status_codes, mat, Some(cov_names))?;
        if weight_idx.is_some() {
            cr.weights = Some(weights_raw);
            cr.validate()?;
        }
        Some(cr)
    } else {
        None
    };

    let arm_values = if arm_valid && arm_raw.len() == n {
        let has0 = arm_raw.contains(&0);
        let has1 = arm_raw.contains(&1);
        if has0 && has1 {
            Some(arm_raw)
        } else {
            None
        }
    } else {
        None
    };

    Ok(LoadedClinicalDataset {
        survival: surv,
        survival_unstratified: surv_unstrat,
        competing,
        arm_values,
        has_strata,
        has_competing_risks,
    })
}

fn cox_fit_to_json(fit: &CoxFit) -> JsonValue {
    let mut obj = vec![
        ("model".to_string(), JsonValue::Str("coxph".to_string())),
        (
            "ties".to_string(),
            JsonValue::Str(match fit.ties {
                TieHandling::Efron => "efron".to_string(),
                TieHandling::Breslow => "breslow".to_string(),
            }),
        ),
        ("n_obs".to_string(), JsonValue::UInt(fit.n_obs)),
        ("n_events".to_string(), JsonValue::UInt(fit.n_events)),
        ("n_strata".to_string(), JsonValue::UInt(fit.n_strata)),
        ("iterations".to_string(), JsonValue::UInt(fit.iterations)),
        ("converged".to_string(), JsonValue::Bool(fit.converged)),
        (
            "log_likelihood_null".to_string(),
            JsonValue::Float(fit.log_likelihood_null),
        ),
        (
            "log_likelihood".to_string(),
            JsonValue::Float(fit.log_likelihood),
        ),
        (
            "covariates".to_string(),
            JsonValue::string_array(&fit.covariate_names),
        ),
        (
            "coefficients".to_string(),
            JsonValue::float_array(&fit.coefficients),
        ),
        (
            "std_errors".to_string(),
            JsonValue::float_array(&fit.std_errors),
        ),
        (
            "hazard_ratios".to_string(),
            JsonValue::float_array(&fit.hazard_ratios),
        ),
        (
            "hr_lower_ci".to_string(),
            JsonValue::float_array(&fit.hr_lower_ci),
        ),
        (
            "hr_upper_ci".to_string(),
            JsonValue::float_array(&fit.hr_upper_ci),
        ),
        (
            "z_scores".to_string(),
            JsonValue::float_array(&fit.z_scores),
        ),
        (
            "p_values".to_string(),
            JsonValue::float_array(&fit.p_values),
        ),
        (
            "lrt".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.lrt_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.lrt_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.lrt_test.p_value),
                ),
            ]),
        ),
        (
            "wald".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.wald_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.wald_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.wald_test.p_value),
                ),
            ]),
        ),
        (
            "score".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.score_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.score_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.score_test.p_value),
                ),
            ]),
        ),
    ];
    if let Some(ref rse) = fit.robust_std_errors {
        obj.push(("robust_std_errors".to_string(), JsonValue::float_array(rse)));
    }
    if let Some(c) = fit.concordance {
        obj.push(("concordance".to_string(), JsonValue::Float(c)));
    }
    if let Some(last_bh) = fit.baseline_hazards.first() {
        if let Some(&h_last) = last_bh.cum_hazard.last() {
            obj.push((
                "baseline_cum_hazard_last".to_string(),
                JsonValue::Float(h_last),
            ));
        }
    }
    JsonValue::Object(obj)
}

fn fine_gray_fit_to_json(fit: &FineGrayFit) -> JsonValue {
    JsonValue::Object(vec![
        ("model".to_string(), JsonValue::Str("fine_gray".to_string())),
        (
            "target_cause".to_string(),
            JsonValue::UInt(usize::from(fit.target_cause)),
        ),
        ("n_obs".to_string(), JsonValue::UInt(fit.n_obs)),
        (
            "n_events_primary".to_string(),
            JsonValue::UInt(fit.n_events_primary),
        ),
        (
            "n_events_competing".to_string(),
            JsonValue::UInt(fit.n_events_competing),
        ),
        ("n_censored".to_string(), JsonValue::UInt(fit.n_censored)),
        ("iterations".to_string(), JsonValue::UInt(fit.iterations)),
        ("converged".to_string(), JsonValue::Bool(fit.converged)),
        (
            "log_likelihood_null".to_string(),
            JsonValue::Float(fit.log_likelihood_null),
        ),
        (
            "log_likelihood".to_string(),
            JsonValue::Float(fit.log_likelihood),
        ),
        (
            "covariates".to_string(),
            JsonValue::string_array(&fit.covariate_names),
        ),
        (
            "coefficients".to_string(),
            JsonValue::float_array(&fit.coefficients),
        ),
        (
            "std_errors".to_string(),
            JsonValue::float_array(&fit.std_errors),
        ),
        (
            "naive_std_errors".to_string(),
            JsonValue::float_array(&fit.naive_std_errors),
        ),
        (
            "sub_hazard_ratios".to_string(),
            JsonValue::float_array(&fit.sub_hazard_ratios),
        ),
        (
            "shr_lower_ci".to_string(),
            JsonValue::float_array(&fit.shr_lower_ci),
        ),
        (
            "shr_upper_ci".to_string(),
            JsonValue::float_array(&fit.shr_upper_ci),
        ),
        (
            "z_scores".to_string(),
            JsonValue::float_array(&fit.z_scores),
        ),
        (
            "p_values".to_string(),
            JsonValue::float_array(&fit.p_values),
        ),
        (
            "wald".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.wald_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.wald_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.wald_test.p_value),
                ),
            ]),
        ),
    ])
}

fn default_rmst_tau(times: &[f64]) -> f64 {
    let mut sorted = times.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let idx = ((sorted.len().saturating_sub(1)) * 3) / 4;
    let candidate = sorted[idx];
    if candidate > 0.0 {
        candidate
    } else {
        sorted.last().copied().unwrap_or(1.0).max(1e-6)
    }
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let m = sorted.len();
    if m % 2 == 1 {
        sorted[m / 2]
    } else {
        0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
    }
}

fn run_estimate(args: &ParsedArgs) -> Result<JsonValue> {
    let t_total = Instant::now();
    let path = args.require("input")?;
    let threads_req = parse_usize_opt(args.get("threads"), "threads", 0)?;
    let threads = resolve_thread_count(threads_req);
    let target_cause = parse_u8_opt(args.get("cause"), "cause", 1)?;
    let ties = parse_ties(args.get("ties"), TieHandling::Efron)?;
    let alpha = parse_f64_opt(args.get("alpha"), "alpha", 0.05)?;
    let model_mode = args.get("model").unwrap_or("cox");

    let t_io = Instant::now();
    let ds = load_clinical_csv(path, args, target_cause)?;
    let io_ms = t_io.elapsed().as_secs_f64() * 1e3;

    if model_mode == "fine-gray" {
        let cr = ds
            .competing
            .as_ref()
            .ok_or_else(|| CoxphError::InvalidParameter {
                name: "model".to_string(),
                reason: "fine-gray requested but CSV has no competing events (status >= 2)"
                    .to_string(),
            })?;
        let t_fit = Instant::now();
        let fg = fit_fine_gray(
            cr,
            &FineGrayConfig {
                target_cause,
                ties: parse_ties(args.get("ties"), TieHandling::Breslow)?,
                alpha,
                n_threads: threads,
                ..FineGrayConfig::default()
            },
        )?;
        let fit_ms = t_fit.elapsed().as_secs_f64() * 1e3;
        let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;

        return Ok(JsonValue::Object(vec![
            (
                "command".to_string(),
                JsonValue::Str("estimate".to_string()),
            ),
            ("model".to_string(), JsonValue::Str("fine_gray".to_string())),
            ("input".to_string(), JsonValue::Str(path.to_string())),
            ("threads".to_string(), JsonValue::UInt(threads)),
            ("n_obs".to_string(), JsonValue::UInt(fg.n_obs)),
            (
                "n_events_primary".to_string(),
                JsonValue::UInt(fg.n_events_primary),
            ),
            (
                "n_events_competing".to_string(),
                JsonValue::UInt(fg.n_events_competing),
            ),
            ("n_censored".to_string(), JsonValue::UInt(fg.n_censored)),
            (
                "covariates".to_string(),
                JsonValue::string_array(&fg.covariate_names),
            ),
            (
                "coefficients".to_string(),
                JsonValue::float_array(&fg.coefficients),
            ),
            (
                "std_errors".to_string(),
                JsonValue::float_array(&fg.std_errors),
            ),
            (
                "naive_std_errors".to_string(),
                JsonValue::float_array(&fg.naive_std_errors),
            ),
            (
                "sub_hazard_ratios".to_string(),
                JsonValue::float_array(&fg.sub_hazard_ratios),
            ),
            (
                "log_likelihood_null".to_string(),
                JsonValue::Float(fg.log_likelihood_null),
            ),
            (
                "log_likelihood".to_string(),
                JsonValue::Float(fg.log_likelihood),
            ),
            ("iterations".to_string(), JsonValue::UInt(fg.iterations)),
            ("converged".to_string(), JsonValue::Bool(fg.converged)),
            ("io_ms".to_string(), JsonValue::Float(io_ms)),
            ("fit_ms".to_string(), JsonValue::Float(fit_ms)),
            ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ]));
    }

    let t_fit = Instant::now();
    let cox_cfg = CoxConfig {
        ties,
        alpha,
        compute_robust_se: args.has_flag("robust"),
        compute_concordance: true,
        compute_baseline_hazard: true,
        n_threads: threads,
        ..CoxConfig::default()
    };
    let fit = fit_coxph(&ds.survival, &cox_cfg)?;
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1e3;

    let mut entries = vec![
        (
            "command".to_string(),
            JsonValue::Str("estimate".to_string()),
        ),
        ("model".to_string(), JsonValue::Str("coxph".to_string())),
        ("input".to_string(), JsonValue::Str(path.to_string())),
        ("threads".to_string(), JsonValue::UInt(threads)),
        (
            "ties".to_string(),
            JsonValue::Str(match fit.ties {
                TieHandling::Efron => "efron".to_string(),
                TieHandling::Breslow => "breslow".to_string(),
            }),
        ),
        ("n_obs".to_string(), JsonValue::UInt(fit.n_obs)),
        ("n_events".to_string(), JsonValue::UInt(fit.n_events)),
        (
            "n_covariates".to_string(),
            JsonValue::UInt(fit.coefficients.len()),
        ),
        ("n_strata".to_string(), JsonValue::UInt(fit.n_strata)),
        ("iterations".to_string(), JsonValue::UInt(fit.iterations)),
        ("converged".to_string(), JsonValue::Bool(fit.converged)),
        (
            "covariates".to_string(),
            JsonValue::string_array(&fit.covariate_names),
        ),
        (
            "coefficients".to_string(),
            JsonValue::float_array(&fit.coefficients),
        ),
        (
            "std_errors".to_string(),
            JsonValue::float_array(&fit.std_errors),
        ),
        (
            "hazard_ratios".to_string(),
            JsonValue::float_array(&fit.hazard_ratios),
        ),
        (
            "hr_lower_ci".to_string(),
            JsonValue::float_array(&fit.hr_lower_ci),
        ),
        (
            "hr_upper_ci".to_string(),
            JsonValue::float_array(&fit.hr_upper_ci),
        ),
        (
            "z_scores".to_string(),
            JsonValue::float_array(&fit.z_scores),
        ),
        (
            "p_values".to_string(),
            JsonValue::float_array(&fit.p_values),
        ),
        (
            "log_likelihood_null".to_string(),
            JsonValue::Float(fit.log_likelihood_null),
        ),
        (
            "log_likelihood".to_string(),
            JsonValue::Float(fit.log_likelihood),
        ),
        (
            "lrt".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.lrt_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.lrt_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.lrt_test.p_value),
                ),
            ]),
        ),
        (
            "wald".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.wald_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.wald_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.wald_test.p_value),
                ),
            ]),
        ),
        (
            "score".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(fit.score_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(fit.score_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(fit.score_test.p_value),
                ),
            ]),
        ),
    ];

    if let Some(ref rse) = fit.robust_std_errors {
        entries.push(("robust_std_errors".to_string(), JsonValue::float_array(rse)));
    }
    if let Some(c) = fit.concordance {
        entries.push(("concordance".to_string(), JsonValue::Float(c)));
    }

    if model_mode == "all" {
        let km = kaplan_meier(
            &ds.survival_unstratified,
            &NonparametricConfig {
                alpha,
                ci_transform: ConfidenceTransform::Log,
            },
        )?;
        let tau = match args.get("tau") {
            Some(raw) => parse_f64_opt(Some(raw), "tau", 1.0)?,
            None => default_rmst_tau(&ds.survival_unstratified.times),
        };
        let rmst_res = coxph_core::rmst_from_km(
            &km,
            &RmstConfig {
                tau,
                alpha,
                allow_extrapolation: false,
            },
        )?;
        entries.push((
            "rmst".to_string(),
            JsonValue::Object(vec![
                ("tau".to_string(), JsonValue::Float(rmst_res.tau)),
                ("rmst".to_string(), JsonValue::Float(rmst_res.rmst)),
                ("std_err".to_string(), JsonValue::Float(rmst_res.std_err)),
                ("lower_ci".to_string(), JsonValue::Float(rmst_res.lower_ci)),
                ("upper_ci".to_string(), JsonValue::Float(rmst_res.upper_ci)),
            ]),
        ));
        if let Some(ref cr) = ds.competing {
            let fg = fit_fine_gray(
                cr,
                &FineGrayConfig {
                    target_cause,
                    ties: TieHandling::Breslow,
                    alpha,
                    n_threads: threads,
                    ..FineGrayConfig::default()
                },
            )?;
            entries.push(("fine_gray".to_string(), fine_gray_fit_to_json(&fg)));
        }
    }

    if let Some(b_raw) = args.get("bootstrap") {
        let n_reps = parse_usize_opt(Some(b_raw), "bootstrap", 100)?;
        let boot = bootstrap_coxph(
            &ds.survival,
            &cox_cfg,
            &BootstrapConfig {
                n_replicates: n_reps,
                alpha,
                n_threads: threads,
                ..BootstrapConfig::default()
            },
        )?;
        entries.push((
            "bootstrap".to_string(),
            JsonValue::Object(vec![
                (
                    "n_replicates".to_string(),
                    JsonValue::UInt(boot.n_replicates),
                ),
                ("n_converged".to_string(), JsonValue::UInt(boot.n_converged)),
                (
                    "bootstrap_std_errors".to_string(),
                    JsonValue::float_array(&boot.bootstrap_std_errors),
                ),
                (
                    "ci_lower".to_string(),
                    JsonValue::float_array(&boot.ci_lower),
                ),
                (
                    "ci_upper".to_string(),
                    JsonValue::float_array(&boot.ci_upper),
                ),
            ]),
        ));
    }

    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
    entries.push(("io_ms".to_string(), JsonValue::Float(io_ms)));
    entries.push(("fit_ms".to_string(), JsonValue::Float(fit_ms)));
    entries.push(("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)));

    Ok(JsonValue::Object(entries))
}

fn run_parity(args: &ParsedArgs) -> Result<JsonValue> {
    let t_total = Instant::now();
    let path = args.require("input")?;
    let threads = resolve_thread_count(parse_usize_opt(args.get("threads"), "threads", 0)?);
    let target_cause = parse_u8_opt(args.get("cause"), "cause", 1)?;
    let alpha = parse_f64_opt(args.get("alpha"), "alpha", 0.05)?;

    let ds = load_clinical_csv(path, args, target_cause)?;

    // 1. Cox PH (Efron, unstratified) with Lin-Wei robust SE + baseline hazard + concordance.
    let cox_efron = fit_coxph(
        &ds.survival_unstratified,
        &CoxConfig {
            ties: TieHandling::Efron,
            alpha,
            compute_robust_se: true,
            compute_concordance: true,
            compute_baseline_hazard: true,
            n_threads: threads,
            ..CoxConfig::default()
        },
    )?;

    // 2. Cox PH (Breslow, unstratified) with Lin-Wei robust SE.
    let cox_breslow = fit_coxph(
        &ds.survival_unstratified,
        &CoxConfig {
            ties: TieHandling::Breslow,
            alpha,
            compute_robust_se: true,
            compute_concordance: true,
            compute_baseline_hazard: true,
            n_threads: threads,
            ..CoxConfig::default()
        },
    )?;

    // 3. Schoenfeld residuals & Grambsch-Therneau PH tests (KM transform).
    let zph = schoenfeld_test(
        &ds.survival_unstratified,
        &cox_efron,
        SchoenfeldTransform::Km,
    )?;
    let zph_covs: Vec<JsonValue> = zph
        .covariate_tests
        .iter()
        .map(|t| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::Str(t.name.clone())),
                ("rho".to_string(), JsonValue::Float(t.rho)),
                ("chi2".to_string(), JsonValue::Float(t.chi2)),
                ("p_value".to_string(), JsonValue::Float(t.p_value)),
            ])
        })
        .collect();

    // 4. Kaplan-Meier & Nelson-Aalen.
    let km = kaplan_meier(
        &ds.survival_unstratified,
        &NonparametricConfig {
            alpha,
            ci_transform: ConfidenceTransform::Log,
        },
    )?;
    let na = nelson_aalen(&ds.survival_unstratified)?;

    let mut sorted_times = ds.survival_unstratified.times.clone();
    sorted_times.sort_unstable_by(f64::total_cmp);
    let n_t = sorted_times.len();
    let eval_times: Vec<f64> = [0.10, 0.25, 0.50, 0.75, 0.90]
        .iter()
        .map(|&q| {
            let idx = ((q * ((n_t - 1) as f64)).round_ties_even() as usize).min(n_t - 1);
            sorted_times[idx]
        })
        .collect();
    let eval_survival: Vec<f64> = eval_times.iter().map(|&t| km.survival_at(t)).collect();

    // 5. RMST (one-sample, plus optional two-sample comparison if binary arm column present).
    let tau = match args.get("tau") {
        Some(raw) => parse_f64_opt(Some(raw), "tau", 1.0)?,
        None => default_rmst_tau(&ds.survival_unstratified.times),
    };
    let rmst_res = coxph_core::rmst_from_km(
        &km,
        &RmstConfig {
            tau,
            alpha,
            allow_extrapolation: false,
        },
    )?;

    let mut entries = vec![
        ("command".to_string(), JsonValue::Str("parity".to_string())),
        ("input".to_string(), JsonValue::Str(path.to_string())),
        ("n_obs".to_string(), JsonValue::UInt(cox_efron.n_obs)),
        ("n_events".to_string(), JsonValue::UInt(cox_efron.n_events)),
        (
            "n_covariates".to_string(),
            JsonValue::UInt(cox_efron.coefficients.len()),
        ),
        (
            "covariates".to_string(),
            JsonValue::string_array(&cox_efron.covariate_names),
        ),
        ("has_strata".to_string(), JsonValue::Bool(ds.has_strata)),
        (
            "has_competing_risks".to_string(),
            JsonValue::Bool(ds.has_competing_risks),
        ),
        // Top-level convenience fields mirroring primary Cox Efron fit.
        (
            "coefficients".to_string(),
            JsonValue::float_array(&cox_efron.coefficients),
        ),
        (
            "std_errors".to_string(),
            JsonValue::float_array(&cox_efron.std_errors),
        ),
        (
            "log_likelihood_null".to_string(),
            JsonValue::Float(cox_efron.log_likelihood_null),
        ),
        (
            "log_likelihood".to_string(),
            JsonValue::Float(cox_efron.log_likelihood),
        ),
        ("cox_efron".to_string(), cox_fit_to_json(&cox_efron)),
        ("cox_breslow".to_string(), cox_fit_to_json(&cox_breslow)),
    ];

    // 6. Optional stratified Cox PH (Efron).
    if ds.has_strata {
        let cox_strat = fit_coxph(
            &ds.survival,
            &CoxConfig {
                ties: TieHandling::Efron,
                alpha,
                compute_robust_se: true,
                compute_concordance: true,
                compute_baseline_hazard: true,
                n_threads: threads,
                ..CoxConfig::default()
            },
        )?;
        entries.push(("cox_stratified".to_string(), cox_fit_to_json(&cox_strat)));
    }

    entries.push((
        "schoenfeld".to_string(),
        JsonValue::Object(vec![
            ("transform".to_string(), JsonValue::Str("km".to_string())),
            (
                "n_events".to_string(),
                JsonValue::UInt(zph.event_times.len()),
            ),
            ("covariate_tests".to_string(), JsonValue::Array(zph_covs)),
            (
                "global_test".to_string(),
                JsonValue::Object(vec![
                    (
                        "statistic".to_string(),
                        JsonValue::Float(zph.global_test.statistic),
                    ),
                    ("df".to_string(), JsonValue::UInt(zph.global_test.df)),
                    (
                        "p_value".to_string(),
                        JsonValue::Float(zph.global_test.p_value),
                    ),
                ]),
            ),
        ]),
    ));

    entries.push((
        "kaplan_meier".to_string(),
        JsonValue::Object(vec![
            ("n_obs".to_string(), JsonValue::UInt(km.n_obs)),
            (
                "n_events_total".to_string(),
                JsonValue::UInt(km.n_events_total),
            ),
            ("max_time".to_string(), JsonValue::Float(km.max_time)),
            ("n_steps".to_string(), JsonValue::UInt(km.times.len())),
            (
                "eval_times".to_string(),
                JsonValue::float_array(&eval_times),
            ),
            (
                "eval_survival".to_string(),
                JsonValue::float_array(&eval_survival),
            ),
            ("times".to_string(), JsonValue::float_array(&km.times)),
            ("n_risk".to_string(), JsonValue::float_array(&km.n_risk)),
            ("n_event".to_string(), JsonValue::float_array(&km.n_event)),
            ("survival".to_string(), JsonValue::float_array(&km.survival)),
            ("std_err".to_string(), JsonValue::float_array(&km.std_err)),
            ("lower_ci".to_string(), JsonValue::float_array(&km.lower_ci)),
            ("upper_ci".to_string(), JsonValue::float_array(&km.upper_ci)),
            (
                "nelson_aalen_cum_hazard".to_string(),
                JsonValue::float_array(&na.cum_hazard),
            ),
            (
                "nelson_aalen_std_err".to_string(),
                JsonValue::float_array(&na.std_err),
            ),
        ]),
    ));

    entries.push((
        "rmst".to_string(),
        JsonValue::Object(vec![
            ("tau".to_string(), JsonValue::Float(rmst_res.tau)),
            ("rmst".to_string(), JsonValue::Float(rmst_res.rmst)),
            ("variance".to_string(), JsonValue::Float(rmst_res.variance)),
            ("std_err".to_string(), JsonValue::Float(rmst_res.std_err)),
            ("lower_ci".to_string(), JsonValue::Float(rmst_res.lower_ci)),
            ("upper_ci".to_string(), JsonValue::Float(rmst_res.upper_ci)),
            ("rmtl".to_string(), JsonValue::Float(rmst_res.rmtl)),
            (
                "rmtl_lower_ci".to_string(),
                JsonValue::Float(rmst_res.rmtl_lower_ci),
            ),
            (
                "rmtl_upper_ci".to_string(),
                JsonValue::Float(rmst_res.rmtl_upper_ci),
            ),
        ]),
    ));

    if let Some(ref arms) = ds.arm_values {
        let mut t0 = Vec::new();
        let mut e0 = Vec::new();
        let mut t1 = Vec::new();
        let mut e1 = Vec::new();
        for i in 0..ds.survival_unstratified.n_obs() {
            if arms[i] == 0 {
                t0.push(ds.survival_unstratified.times[i]);
                e0.push(ds.survival_unstratified.events[i]);
            } else {
                t1.push(ds.survival_unstratified.times[i]);
                e1.push(ds.survival_unstratified.events[i]);
            }
        }
        let max0 = t0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let max1 = t1.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tau_cmp = tau.min(max0).min(max1);
        if tau_cmp > 0.0 {
            let d0 = SurvivalData::new(t0, e0)?;
            let d1 = SurvivalData::new(t1, e1)?;
            if let Ok(cmp) = rmst_compare(
                &d0,
                &d1,
                &RmstConfig {
                    tau: tau_cmp,
                    alpha,
                    allow_extrapolation: false,
                },
            ) {
                entries.push((
                    "rmst_compare".to_string(),
                    JsonValue::Object(vec![
                        ("tau".to_string(), JsonValue::Float(cmp.tau)),
                        ("arm0_rmst".to_string(), JsonValue::Float(cmp.arm0.rmst)),
                        ("arm0_se".to_string(), JsonValue::Float(cmp.arm0.std_err)),
                        ("arm1_rmst".to_string(), JsonValue::Float(cmp.arm1.rmst)),
                        ("arm1_se".to_string(), JsonValue::Float(cmp.arm1.std_err)),
                        ("diff".to_string(), JsonValue::Float(cmp.diff)),
                        ("diff_se".to_string(), JsonValue::Float(cmp.diff_se)),
                        (
                            "diff_lower_ci".to_string(),
                            JsonValue::Float(cmp.diff_lower_ci),
                        ),
                        (
                            "diff_upper_ci".to_string(),
                            JsonValue::Float(cmp.diff_upper_ci),
                        ),
                        (
                            "diff_p_value".to_string(),
                            JsonValue::Float(cmp.diff_p_value),
                        ),
                        ("ratio".to_string(), JsonValue::Float(cmp.ratio)),
                        (
                            "ratio_lower_ci".to_string(),
                            JsonValue::Float(cmp.ratio_lower_ci),
                        ),
                        (
                            "ratio_upper_ci".to_string(),
                            JsonValue::Float(cmp.ratio_upper_ci),
                        ),
                        (
                            "ratio_p_value".to_string(),
                            JsonValue::Float(cmp.ratio_p_value),
                        ),
                    ]),
                ));
            }
        }
    }

    // 7. Competing risks: Fine-Gray (Breslow) + Aalen-Johansen CIF.
    if let Some(ref cr) = ds.competing {
        let fg = fit_fine_gray(
            cr,
            &FineGrayConfig {
                target_cause,
                ties: TieHandling::Breslow,
                alpha,
                n_threads: threads,
                ..FineGrayConfig::default()
            },
        )?;
        let cif = aalen_johansen_cif(cr, target_cause, alpha)?;
        let eval_cif: Vec<f64> = eval_times.iter().map(|&t| cif.cif_at(t)).collect();

        entries.push(("fine_gray".to_string(), fine_gray_fit_to_json(&fg)));
        entries.push((
            "aalen_johansen_cif".to_string(),
            JsonValue::Object(vec![
                (
                    "target_cause".to_string(),
                    JsonValue::UInt(usize::from(cif.target_cause)),
                ),
                ("n_steps".to_string(), JsonValue::UInt(cif.times.len())),
                (
                    "eval_times".to_string(),
                    JsonValue::float_array(&eval_times),
                ),
                ("eval_cif".to_string(), JsonValue::float_array(&eval_cif)),
                ("times".to_string(), JsonValue::float_array(&cif.times)),
                ("cif".to_string(), JsonValue::float_array(&cif.cif)),
                ("std_err".to_string(), JsonValue::float_array(&cif.std_err)),
                (
                    "lower_ci".to_string(),
                    JsonValue::float_array(&cif.lower_ci),
                ),
                (
                    "upper_ci".to_string(),
                    JsonValue::float_array(&cif.upper_ci),
                ),
            ]),
        ));
    }

    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1e3;
    entries.push(("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)));
    Ok(JsonValue::Object(entries))
}

fn run_bench(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let runs = parse_usize_opt(args.get("runs"), "runs", 3)?;
    if runs == 0 {
        return Err(CoxphError::InvalidParameter {
            name: "runs".to_string(),
            reason: "runs must be >= 1".to_string(),
        });
    }
    let threads = resolve_thread_count(parse_usize_opt(args.get("threads"), "threads", 0)?);
    let target_cause = parse_u8_opt(args.get("cause"), "cause", 1)?;
    let ties = parse_ties(args.get("ties"), TieHandling::Efron)?;

    let cox_cfg = CoxConfig {
        ties,
        compute_robust_se: args.has_flag("robust"),
        compute_concordance: true,
        compute_baseline_hazard: true,
        n_threads: threads,
        ..CoxConfig::default()
    };

    // Cold end-to-end run (CSV parse + primary Cox PH fit).
    let t_cold_total = Instant::now();
    let t_io = Instant::now();
    let ds = load_clinical_csv(path, args, target_cause)?;
    let cold_io_ms = t_io.elapsed().as_secs_f64() * 1e3;

    let t_cold_fit = Instant::now();
    let mut last_fit = fit_coxph(&ds.survival, &cox_cfg)?;
    let cold_fit_ms = t_cold_fit.elapsed().as_secs_f64() * 1e3;
    let cold_total_ms = t_cold_total.elapsed().as_secs_f64() * 1e3;

    // Warm fit runs (in-memory timing).
    let mut warm_fit_runs_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        last_fit = fit_coxph(&ds.survival, &cox_cfg)?;
        warm_fit_runs_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let median_fit_ms = median_f64(&warm_fit_runs_ms);
    let min_fit_ms = warm_fit_runs_ms
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_fit_ms = warm_fit_runs_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_fit_ms = warm_fit_runs_ms.iter().sum::<f64>() / (runs as f64);

    // Measure 1-thread baseline for threads_scaling (1 vs N threads) on the warm dataset.
    let (threads_1_ms, threads_1_runs_ms) = if threads > 1 {
        let cox_cfg_1t = CoxConfig {
            n_threads: 1,
            ..cox_cfg.clone()
        };
        let mut runs_1t = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let _ = fit_coxph(&ds.survival, &cox_cfg_1t)?;
            runs_1t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (median_f64(&runs_1t), runs_1t)
    } else {
        (median_fit_ms, warm_fit_runs_ms.clone())
    };
    let scaling_speedup = if median_fit_ms > 0.0 {
        threads_1_ms / median_fit_ms
    } else {
        1.0
    };
    let mut scaling_entries = vec![("1".to_string(), JsonValue::Float(threads_1_ms))];
    if threads > 1 {
        scaling_entries.push((threads.to_string(), JsonValue::Float(median_fit_ms)));
    }
    scaling_entries.push(("threads_1_ms".to_string(), JsonValue::Float(threads_1_ms)));
    scaling_entries.push(("threads_n_ms".to_string(), JsonValue::Float(median_fit_ms)));
    scaling_entries.push(("n_threads".to_string(), JsonValue::UInt(threads)));
    scaling_entries.push(("speedup_x".to_string(), JsonValue::Float(scaling_speedup)));
    scaling_entries.push((
        "runs_1_ms".to_string(),
        JsonValue::float_array(&threads_1_runs_ms),
    ));

    // Auxiliary real timings for KM + RMST (+ Fine-Gray if competing risks present).
    let t_km = Instant::now();
    let km = kaplan_meier(&ds.survival_unstratified, &NonparametricConfig::default())?;
    let km_ms = t_km.elapsed().as_secs_f64() * 1e3;

    let tau = match args.get("tau") {
        Some(raw) => parse_f64_opt(Some(raw), "tau", 1.0)?,
        None => default_rmst_tau(&ds.survival_unstratified.times),
    };
    let t_rmst = Instant::now();
    let rmst_res = coxph_core::rmst_from_km(&km, &RmstConfig::new(tau))?;
    let rmst_ms = t_rmst.elapsed().as_secs_f64() * 1e3;

    let mut entries = vec![
        ("command".to_string(), JsonValue::Str("bench".to_string())),
        ("input".to_string(), JsonValue::Str(path.to_string())),
        ("runs".to_string(), JsonValue::UInt(runs)),
        ("threads".to_string(), JsonValue::UInt(threads)),
        ("n_obs".to_string(), JsonValue::UInt(last_fit.n_obs)),
        ("n_events".to_string(), JsonValue::UInt(last_fit.n_events)),
        (
            "n_covariates".to_string(),
            JsonValue::UInt(last_fit.coefficients.len()),
        ),
        ("n_strata".to_string(), JsonValue::UInt(last_fit.n_strata)),
        ("cold_io_ms".to_string(), JsonValue::Float(cold_io_ms)),
        ("cold_fit_ms".to_string(), JsonValue::Float(cold_fit_ms)),
        ("cold_total_ms".to_string(), JsonValue::Float(cold_total_ms)),
        (
            "warm_runs_ms".to_string(),
            JsonValue::float_array(&warm_fit_runs_ms),
        ),
        ("median_ms".to_string(), JsonValue::Float(median_fit_ms)),
        (
            "scale_ms_median".to_string(),
            JsonValue::Float(median_fit_ms),
        ),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(scaling_entries),
        ),
        (
            "median_e2e_ms".to_string(),
            JsonValue::Float(cold_io_ms + median_fit_ms),
        ),
        ("min_ms".to_string(), JsonValue::Float(min_fit_ms)),
        ("max_ms".to_string(), JsonValue::Float(max_fit_ms)),
        ("mean_ms".to_string(), JsonValue::Float(mean_fit_ms)),
        ("km_ms".to_string(), JsonValue::Float(km_ms)),
        ("rmst_ms".to_string(), JsonValue::Float(rmst_ms)),
        ("rmst_tau".to_string(), JsonValue::Float(rmst_res.tau)),
        ("rmst_value".to_string(), JsonValue::Float(rmst_res.rmst)),
        (
            "iterations".to_string(),
            JsonValue::UInt(last_fit.iterations),
        ),
        ("converged".to_string(), JsonValue::Bool(last_fit.converged)),
        (
            "covariates".to_string(),
            JsonValue::string_array(&last_fit.covariate_names),
        ),
        (
            "coefficients".to_string(),
            JsonValue::float_array(&last_fit.coefficients),
        ),
        (
            "std_errors".to_string(),
            JsonValue::float_array(&last_fit.std_errors),
        ),
        (
            "log_likelihood_null".to_string(),
            JsonValue::Float(last_fit.log_likelihood_null),
        ),
        (
            "log_likelihood".to_string(),
            JsonValue::Float(last_fit.log_likelihood),
        ),
    ];

    if let Some(c) = last_fit.concordance {
        entries.push(("concordance".to_string(), JsonValue::Float(c)));
    }

    if let Some(ref cr) = ds.competing {
        let fg_cfg = FineGrayConfig {
            target_cause,
            ties: TieHandling::Breslow,
            n_threads: threads,
            ..FineGrayConfig::default()
        };
        let t_fg = Instant::now();
        let fg = fit_fine_gray(cr, &fg_cfg)?;
        let fg_ms = t_fg.elapsed().as_secs_f64() * 1e3;
        entries.push(("fine_gray_ms".to_string(), JsonValue::Float(fg_ms)));
        entries.push((
            "fine_gray_iterations".to_string(),
            JsonValue::UInt(fg.iterations),
        ));
        entries.push((
            "fine_gray_log_likelihood".to_string(),
            JsonValue::Float(fg.log_likelihood),
        ));
        entries.push((
            "fine_gray_coefficients".to_string(),
            JsonValue::float_array(&fg.coefficients),
        ));
        entries.push((
            "fine_gray_std_errors".to_string(),
            JsonValue::float_array(&fg.std_errors),
        ));
    }

    Ok(JsonValue::Object(entries))
}

fn run_demo(args: &ParsedArgs) -> Result<()> {
    let threads = resolve_thread_count(parse_usize_opt(args.get("threads"), "threads", 0)?);
    let mut rng = Rng::from_seed(2026_1229);
    let n = 2_000usize;
    let p = 6usize;
    let cov_names = vec![
        "age_std".to_string(),
        "charlson_idx".to_string(),
        "creatinine".to_string(),
        "albumin".to_string(),
        "hemoglobin".to_string(),
        "treatment".to_string(),
    ];
    let beta_readmit = [0.42, 0.35, 0.28, -0.30, -0.18, -0.45];
    let beta_death = [0.55, 0.40, 0.25, -0.25, -0.20, -0.10];

    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);
    let mut x_flat = Vec::with_capacity(n * p);
    let mut t_arm0 = Vec::new();
    let mut e_arm0 = Vec::new();
    let mut t_arm1 = Vec::new();
    let mut e_arm1 = Vec::new();

    for i in 0..n {
        let s = i % 2;
        strata.push(s);
        let trt = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let row = [
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            trt,
        ];
        x_flat.extend_from_slice(&row);

        let mut lp1 = 0.0;
        let mut lp2 = 0.0;
        for j in 0..p {
            lp1 += row[j] * beta_readmit[j];
            lp2 += row[j] * beta_death[j];
        }
        let base_rate = if s == 0 { 0.14 } else { 0.18 };
        let t1 = rng.next_exp(base_rate * lp1.exp());
        let t2 = rng.next_exp(0.06 * lp2.exp());
        let tc = rng.next_exp(0.11);
        let t_min = t1.min(t2).min(tc);
        let t_obs = (t_min * 365.0).ceil() / 365.0; // daily clinical ties

        times.push(t_obs);
        let (ev, st) = if t1 <= t2 && t1 <= tc {
            (true, 1u8)
        } else if t2 < t1 && t2 <= tc {
            (false, 2u8)
        } else {
            (false, 0u8)
        };
        events.push(ev);
        status.push(st);
        if trt < 0.5 {
            t_arm0.push(t_obs);
            e_arm0.push(ev);
        } else {
            t_arm1.push(t_obs);
            e_arm1.push(ev);
        }
    }

    let x_mat = Matrix::from_row_major(n, p, x_flat)?;
    let surv = SurvivalData::with_covariates(
        times.clone(),
        events.clone(),
        x_mat.clone(),
        Some(cov_names.clone()),
    )?;
    let cr = CompetingRisksData::with_covariates(times, status, x_mat, Some(cov_names))?;

    let t_cox = Instant::now();
    let cox_cfg = CoxConfig {
        ties: TieHandling::Efron,
        compute_robust_se: true,
        compute_concordance: true,
        compute_baseline_hazard: true,
        n_threads: threads,
        ..CoxConfig::default()
    };
    let cox = fit_coxph(&surv, &cox_cfg)?;
    let cox_ms = t_cox.elapsed().as_secs_f64() * 1e3;

    let t_zph = Instant::now();
    let zph = schoenfeld_test(&surv, &cox, SchoenfeldTransform::Km)?;
    let zph_ms = t_zph.elapsed().as_secs_f64() * 1e3;

    let t_km = Instant::now();
    let km = kaplan_meier(&surv, &NonparametricConfig::default())?;
    let km_ms = t_km.elapsed().as_secs_f64() * 1e3;

    let tau = 5.0_f64.min(km.max_time * 0.75);
    let t_rmst = Instant::now();
    let d0 = SurvivalData::new(t_arm0, e_arm0)?;
    let d1 = SurvivalData::new(t_arm1, e_arm1)?;
    let tau_cmp = tau
        .min(d0.times.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .min(d1.times.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let rmst_cmp = rmst_compare(&d0, &d1, &RmstConfig::new(tau_cmp))?;
    let rmst_ms = t_rmst.elapsed().as_secs_f64() * 1e3;

    let t_fg = Instant::now();
    let fg = fit_fine_gray(
        &cr,
        &FineGrayConfig {
            target_cause: 1,
            ties: TieHandling::Breslow,
            n_threads: threads,
            ..FineGrayConfig::default()
        },
    )?;
    let fg_ms = t_fg.elapsed().as_secs_f64() * 1e3;

    let cif1 = aalen_johansen_cif(&cr, 1, 0.05)?;

    let t_boot = Instant::now();
    let boot = bootstrap_coxph(
        &surv,
        &cox_cfg,
        &BootstrapConfig {
            n_replicates: 40,
            seed: 2026_1229,
            alpha: 0.05,
            n_threads: threads,
        },
    )?;
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1e3;

    println!("==============================================================================");
    println!("  coxph-rs {VERSION} — Pure Base Rust Survival & Competing-Risks Demo");
    println!("  Cohort: N={n} patients, p={p} covariates, threads={threads}");
    println!(
        "  Events: primary={} | competing={} | censored={} ({:.1}%)",
        fg.n_events_primary,
        fg.n_events_competing,
        fg.n_censored,
        100.0 * (fg.n_censored as f64) / (n as f64)
    );
    println!("==============================================================================\n");

    println!(
        "[1] Cox Proportional Hazards (Efron, {} iters, {:.2} ms)",
        cox.iterations, cox_ms
    );
    println!(
        "    logLik = {:.4} (null = {:.4}) | LRT = {:.2} (p = {:.3e}) | C-index = {:.4}",
        cox.log_likelihood,
        cox.log_likelihood_null,
        cox.lrt_test.statistic,
        cox.lrt_test.p_value,
        cox.concordance.unwrap_or(f64::NAN)
    );
    println!(
        "    {:<14} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "Covariate", "Beta", "SE", "RobustSE", "BootSE", "HR", "p-value"
    );
    for j in 0..p {
        let rse = cox.robust_std_errors.as_ref().map_or(f64::NAN, |v| v[j]);
        println!(
            "    {:<14} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>10.4} {:>10.2e}",
            cox.covariate_names[j],
            cox.coefficients[j],
            cox.std_errors[j],
            rse,
            boot.bootstrap_std_errors[j],
            cox.hazard_ratios[j],
            cox.p_values[j]
        );
    }
    println!(
        "    (40-replicate parallel bootstrap completed in {:.2} ms across {} threads)\n",
        boot_ms, threads
    );

    println!(
        "[2] Grambsch-Therneau Schoenfeld PH Test (KM transform, {:.2} ms)",
        zph_ms
    );
    println!(
        "    Global chi2({}) = {:.4}, p = {:.4}\n",
        zph.global_test.df, zph.global_test.statistic, zph.global_test.p_value
    );

    println!(
        "[3] Kaplan-Meier & Two-Sample RMST Comparison at tau = {:.2} ({:.2} + {:.2} ms)",
        rmst_cmp.tau, km_ms, rmst_ms
    );
    println!(
        "    KM overall S(tau) = {:.4} | Arm 0 RMST = {:.4} (SE {:.4}) | Arm 1 RMST = {:.4} (SE {:.4})",
        km.survival_at(rmst_cmp.tau),
        rmst_cmp.arm0.rmst,
        rmst_cmp.arm0.std_err,
        rmst_cmp.arm1.rmst,
        rmst_cmp.arm1.std_err
    );
    println!(
        "    RMST Diff (Arm1 - Arm0) = {:+.4} (95% CI [{:.4}, {:.4}], p = {:.3e})\n",
        rmst_cmp.diff, rmst_cmp.diff_lower_ci, rmst_cmp.diff_upper_ci, rmst_cmp.diff_p_value
    );

    println!(
        "[4] Fine & Gray Competing Risks (Cause 1, Breslow, {} iters, {:.2} ms)",
        fg.iterations, fg_ms
    );
    println!(
        "    Pseudo-logLik = {:.4} | Global Wald = {:.2} (p = {:.3e}) | AJ CIF(tau) = {:.4}",
        fg.log_likelihood,
        fg.wald_test.statistic,
        fg.wald_test.p_value,
        cif1.cif_at(rmst_cmp.tau)
    );
    println!(
        "    {:<14} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "Covariate", "SubBeta", "FG_SE", "NaiveSE", "SHR", "p-value"
    );
    for j in 0..p {
        println!(
            "    {:<14} {:>9.4} {:>9.4} {:>9.4} {:>10.4} {:>10.2e}",
            fg.covariate_names[j],
            fg.coefficients[j],
            fg.std_errors[j],
            fg.naive_std_errors[j],
            fg.sub_hazard_ratios[j],
            fg.p_values[j]
        );
    }

    Ok(())
}

fn run_info() -> JsonValue {
    let cox_cfg = CoxConfig::default();
    let fg_cfg = FineGrayConfig::default();
    let np_cfg = NonparametricConfig::default();
    let rmst_cfg = RmstConfig::new(1.0);
    JsonValue::Object(vec![
        ("crate".to_string(), JsonValue::Str("coxph-cli".to_string())),
        ("version".to_string(), JsonValue::Str(VERSION.to_string())),
        ("external_dependencies".to_string(), JsonValue::UInt(0)),
        (
            "available_threads".to_string(),
            JsonValue::UInt(resolve_thread_count(0)),
        ),
        (
            "defaults".to_string(),
            JsonValue::Object(vec![
                (
                    "cox_max_iter".to_string(),
                    JsonValue::UInt(cox_cfg.max_iter),
                ),
                ("cox_rel_tol".to_string(), JsonValue::Float(cox_cfg.rel_tol)),
                (
                    "fine_gray_target_cause".to_string(),
                    JsonValue::UInt(usize::from(fg_cfg.target_cause)),
                ),
                ("alpha".to_string(), JsonValue::Float(np_cfg.alpha)),
                (
                    "rmst_allow_extrapolation".to_string(),
                    JsonValue::Bool(rmst_cfg.allow_extrapolation),
                ),
            ]),
        ),
    ])
}

fn run_cox(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let event_col = args.get("event").unwrap_or("event");
    let cov_str = args.require("covariates")?;
    let cov_cols: Vec<&str> = cov_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let strata_col = args.get("strata");
    let weight_col = args.get("weight");
    let offset_col = args.get("offset");
    let threads = parse_usize_opt(args.get("threads"), "threads", 0)?;

    let file = File::open(path)?;
    let data = read_survival_csv(
        BufReader::with_capacity(256 * 1024, file),
        time_col,
        event_col,
        &cov_cols,
        strata_col,
        weight_col,
        offset_col,
    )?;

    let cfg = CoxConfig {
        ties: parse_ties(args.get("ties"), TieHandling::Efron)?,
        alpha: parse_f64_opt(args.get("alpha"), "alpha", 0.05)?,
        compute_robust_se: args.has_flag("robust"),
        n_threads: threads,
        ..CoxConfig::default()
    };

    let fit = fit_coxph(&data, &cfg)?;
    Ok(cox_fit_to_json(&fit))
}

fn run_fine_gray(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let status_col = args.get("status").unwrap_or("status");
    let cov_str = args.require("covariates")?;
    let cov_cols: Vec<&str> = cov_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let cause = parse_u8_opt(args.get("cause"), "cause", 1)?;
    let threads = parse_usize_opt(args.get("threads"), "threads", 0)?;

    let file = File::open(path)?;
    let data = read_competing_risks_csv(
        BufReader::with_capacity(256 * 1024, file),
        time_col,
        status_col,
        &cov_cols,
        args.get("weight"),
    )?;

    let cfg = FineGrayConfig {
        target_cause: cause,
        ties: parse_ties(args.get("ties"), TieHandling::Breslow)?,
        alpha: parse_f64_opt(args.get("alpha"), "alpha", 0.05)?,
        n_threads: threads,
        ..FineGrayConfig::default()
    };

    let fit = fit_fine_gray(&data, &cfg)?;
    Ok(fine_gray_fit_to_json(&fit))
}

fn run_km(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let event_col = args.get("event").unwrap_or("event");
    let ci_transform = match args.get("ci") {
        None | Some("log") => ConfidenceTransform::Log,
        Some("loglog") => ConfidenceTransform::LogLog,
        Some("plain") => ConfidenceTransform::Plain,
        Some(other) => {
            return Err(CoxphError::InvalidParameter {
                name: "ci".to_string(),
                reason: format!("expected 'log', 'loglog', or 'plain', got '{other}'"),
            })
        }
    };
    let alpha = parse_f64_opt(args.get("alpha"), "alpha", 0.05)?;

    let file = File::open(path)?;
    let data = read_survival_csv(
        BufReader::with_capacity(256 * 1024, file),
        time_col,
        event_col,
        &[],
        None,
        args.get("weight"),
        None,
    )?;

    let km = kaplan_meier(
        &data,
        &NonparametricConfig {
            alpha,
            ci_transform,
        },
    )?;
    let na = nelson_aalen(&data)?;

    Ok(JsonValue::Object(vec![
        (
            "estimator".to_string(),
            JsonValue::Str("kaplan_meier".to_string()),
        ),
        ("n_obs".to_string(), JsonValue::UInt(km.n_obs)),
        (
            "n_events_total".to_string(),
            JsonValue::UInt(km.n_events_total),
        ),
        ("max_time".to_string(), JsonValue::Float(km.max_time)),
        ("times".to_string(), JsonValue::float_array(&km.times)),
        ("n_risk".to_string(), JsonValue::float_array(&km.n_risk)),
        ("n_event".to_string(), JsonValue::float_array(&km.n_event)),
        ("survival".to_string(), JsonValue::float_array(&km.survival)),
        ("std_err".to_string(), JsonValue::float_array(&km.std_err)),
        ("lower_ci".to_string(), JsonValue::float_array(&km.lower_ci)),
        ("upper_ci".to_string(), JsonValue::float_array(&km.upper_ci)),
        (
            "nelson_aalen_cum_hazard".to_string(),
            JsonValue::float_array(&na.cum_hazard),
        ),
        (
            "nelson_aalen_std_err".to_string(),
            JsonValue::float_array(&na.std_err),
        ),
    ]))
}

fn run_cif(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let status_col = args.get("status").unwrap_or("status");
    let cause = parse_u8_opt(args.get("cause"), "cause", 1)?;
    let alpha = parse_f64_opt(args.get("alpha"), "alpha", 0.05)?;

    let file = File::open(path)?;
    let data = read_competing_risks_csv(
        BufReader::with_capacity(256 * 1024, file),
        time_col,
        status_col,
        &[],
        args.get("weight"),
    )?;
    let res = aalen_johansen_cif(&data, cause, alpha)?;

    Ok(JsonValue::Object(vec![
        (
            "estimator".to_string(),
            JsonValue::Str("aalen_johansen_cif".to_string()),
        ),
        (
            "target_cause".to_string(),
            JsonValue::UInt(usize::from(res.target_cause)),
        ),
        ("times".to_string(), JsonValue::float_array(&res.times)),
        ("cif".to_string(), JsonValue::float_array(&res.cif)),
        ("std_err".to_string(), JsonValue::float_array(&res.std_err)),
        (
            "lower_ci".to_string(),
            JsonValue::float_array(&res.lower_ci),
        ),
        (
            "upper_ci".to_string(),
            JsonValue::float_array(&res.upper_ci),
        ),
    ]))
}

fn run_rmst(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let event_col = args.get("event").unwrap_or("event");
    let tau: f64 = args
        .require("tau")?
        .parse()
        .map_err(|_| CoxphError::InvalidParameter {
            name: "tau".to_string(),
            reason: "tau must be a valid float".to_string(),
        })?;
    let alpha = parse_f64_opt(args.get("alpha"), "alpha", 0.05)?;
    let cfg = RmstConfig {
        tau,
        alpha,
        allow_extrapolation: args.has_flag("allow-extrapolation"),
    };

    if let Some(arm_col) = args.get("arm") {
        let mut csv = CsvStreamReader::from_path(path)?;
        let t_idx = csv.require_column(time_col)?;
        let e_idx = csv.require_column(event_col)?;
        let a_idx = csv.require_column(arm_col)?;
        let mut t0 = Vec::new();
        let mut e0 = Vec::new();
        let mut t1 = Vec::new();
        let mut e1 = Vec::new();
        csv.for_each_row_slices(|row| {
            let t = row.get_f64(t_idx)?;
            let ev = row.get_event_bool(e_idx)?;
            let arm = row.get_i64(a_idx)?;
            if arm == 0 {
                t0.push(t);
                e0.push(ev);
            } else if arm == 1 {
                t1.push(t);
                e1.push(ev);
            }
            Ok(())
        })?;
        let d0 = SurvivalData::new(t0, e0)?;
        let d1 = SurvivalData::new(t1, e1)?;
        let cmp = rmst_compare(&d0, &d1, &cfg)?;
        Ok(JsonValue::Object(vec![
            (
                "estimator".to_string(),
                JsonValue::Str("rmst_compare".to_string()),
            ),
            ("tau".to_string(), JsonValue::Float(cmp.tau)),
            ("arm0_rmst".to_string(), JsonValue::Float(cmp.arm0.rmst)),
            ("arm0_se".to_string(), JsonValue::Float(cmp.arm0.std_err)),
            ("arm1_rmst".to_string(), JsonValue::Float(cmp.arm1.rmst)),
            ("arm1_se".to_string(), JsonValue::Float(cmp.arm1.std_err)),
            ("diff".to_string(), JsonValue::Float(cmp.diff)),
            ("diff_se".to_string(), JsonValue::Float(cmp.diff_se)),
            (
                "diff_lower_ci".to_string(),
                JsonValue::Float(cmp.diff_lower_ci),
            ),
            (
                "diff_upper_ci".to_string(),
                JsonValue::Float(cmp.diff_upper_ci),
            ),
            (
                "diff_p_value".to_string(),
                JsonValue::Float(cmp.diff_p_value),
            ),
            ("ratio".to_string(), JsonValue::Float(cmp.ratio)),
            (
                "ratio_lower_ci".to_string(),
                JsonValue::Float(cmp.ratio_lower_ci),
            ),
            (
                "ratio_upper_ci".to_string(),
                JsonValue::Float(cmp.ratio_upper_ci),
            ),
            (
                "ratio_p_value".to_string(),
                JsonValue::Float(cmp.ratio_p_value),
            ),
        ]))
    } else {
        let file = File::open(path)?;
        let data = read_survival_csv(
            BufReader::with_capacity(256 * 1024, file),
            time_col,
            event_col,
            &[],
            None,
            args.get("weight"),
            None,
        )?;
        let res = rmst(&data, &cfg)?;
        Ok(JsonValue::Object(vec![
            ("estimator".to_string(), JsonValue::Str("rmst".to_string())),
            ("tau".to_string(), JsonValue::Float(res.tau)),
            ("rmst".to_string(), JsonValue::Float(res.rmst)),
            ("std_err".to_string(), JsonValue::Float(res.std_err)),
            ("lower_ci".to_string(), JsonValue::Float(res.lower_ci)),
            ("upper_ci".to_string(), JsonValue::Float(res.upper_ci)),
            ("rmtl".to_string(), JsonValue::Float(res.rmtl)),
            (
                "rmtl_lower_ci".to_string(),
                JsonValue::Float(res.rmtl_lower_ci),
            ),
            (
                "rmtl_upper_ci".to_string(),
                JsonValue::Float(res.rmtl_upper_ci),
            ),
        ]))
    }
}

fn run_zph(args: &ParsedArgs) -> Result<JsonValue> {
    let path = args.require("input")?;
    let time_col = args.get("time").unwrap_or("time");
    let event_col = args.get("event").unwrap_or("event");
    let cov_str = args.require("covariates")?;
    let cov_cols: Vec<&str> = cov_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let threads = parse_usize_opt(args.get("threads"), "threads", 0)?;
    let transform = match args.get("transform") {
        None | Some("km") => SchoenfeldTransform::Km,
        Some("identity") => SchoenfeldTransform::Identity,
        Some("log") => SchoenfeldTransform::Log,
        Some("rank") => SchoenfeldTransform::Rank,
        Some(other) => {
            return Err(CoxphError::InvalidParameter {
                name: "transform".to_string(),
                reason: format!("expected 'km', 'identity', 'log', or 'rank', got '{other}'"),
            })
        }
    };

    let file = File::open(path)?;
    let data = read_survival_csv(
        BufReader::with_capacity(256 * 1024, file),
        time_col,
        event_col,
        &cov_cols,
        args.get("strata"),
        args.get("weight"),
        args.get("offset"),
    )?;
    let cfg = CoxConfig {
        ties: parse_ties(args.get("ties"), TieHandling::Efron)?,
        n_threads: threads,
        ..CoxConfig::default()
    };
    let fit = fit_coxph(&data, &cfg)?;
    let zph = schoenfeld_test(&data, &fit, transform)?;

    let cov_tests: Vec<JsonValue> = zph
        .covariate_tests
        .iter()
        .map(|t| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::Str(t.name.clone())),
                ("rho".to_string(), JsonValue::Float(t.rho)),
                ("chi2".to_string(), JsonValue::Float(t.chi2)),
                ("p_value".to_string(), JsonValue::Float(t.p_value)),
            ])
        })
        .collect();

    Ok(JsonValue::Object(vec![
        (
            "diagnostic".to_string(),
            JsonValue::Str("schoenfeld_zph".to_string()),
        ),
        (
            "n_events".to_string(),
            JsonValue::UInt(zph.event_times.len()),
        ),
        ("covariate_tests".to_string(), JsonValue::Array(cov_tests)),
        (
            "global_test".to_string(),
            JsonValue::Object(vec![
                (
                    "statistic".to_string(),
                    JsonValue::Float(zph.global_test.statistic),
                ),
                ("df".to_string(), JsonValue::UInt(zph.global_test.df)),
                (
                    "p_value".to_string(),
                    JsonValue::Float(zph.global_test.p_value),
                ),
            ]),
        ),
    ]))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "-V" | "--version" | "version" => {
            println!("coxph-cli {VERSION}");
            ExitCode::SUCCESS
        }
        "info" => {
            println!("{}", run_info().to_pretty_string());
            ExitCode::SUCCESS
        }
        "demo" => {
            let parsed = match ParsedArgs::parse(&args[1..]) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("coxph-cli error: {err}");
                    return ExitCode::from(2);
                }
            };
            match run_demo(&parsed) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("coxph-cli error: {err}");
                    ExitCode::from(1)
                }
            }
        }
        "estimate" | "parity" | "bench" | "cox" | "fine-gray" | "km" | "cif" | "rmst" | "zph" => {
            let parsed = match ParsedArgs::parse(&args[1..]) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("coxph-cli error: {err}");
                    return ExitCode::from(2);
                }
            };
            let result = match cmd {
                "estimate" => run_estimate(&parsed),
                "parity" => run_parity(&parsed),
                "bench" => run_bench(&parsed),
                "cox" => run_cox(&parsed),
                "fine-gray" => run_fine_gray(&parsed),
                "km" => run_km(&parsed),
                "cif" => run_cif(&parsed),
                "rmst" => run_rmst(&parsed),
                "zph" => run_zph(&parsed),
                _ => unreachable!(),
            };
            match result {
                Ok(val) => match write_json_output(&val, parsed.get("output")) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("coxph-cli I/O error: {err}");
                        ExitCode::from(1)
                    }
                },
                Err(err) => {
                    eprintln!("coxph-cli error: {err}");
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("coxph-cli: unknown subcommand '{other}'. Run with --help for usage.");
            ExitCode::from(2)
        }
    }
}
