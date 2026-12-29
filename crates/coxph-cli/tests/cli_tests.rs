//! Integration tests for `coxph-cli` binary subcommands and error exit codes.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_coxph-cli")
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "coxph_cli_test_{}_{}_{}",
            std::process::id(),
            id,
            label
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_sample_clinical_csv(path: &PathBuf) {
    let mut csv = String::from("id,time,event,status,stratum,arm,x1,x2,x3\n");
    // 36 deterministic rows with primary events (1), competing events (2), censoring (0),
    // two strata (0/1), two treatment arms (0/1), and 3 covariates.
    for i in 0..36usize {
        let id = i + 1;
        let stratum = i % 2;
        let arm = (i / 2) % 2;
        let x1 = ((i as f64) * 0.37).sin();
        let x2 = ((i as f64) * 0.73).cos();
        let x3 = ((i as f64) * 1.13).sin() + 0.25 * (arm as f64);
        let status = match i % 5 {
            0 | 1 | 3 => 1u8,
            2 => 2u8,
            _ => 0u8,
        };
        let event = if status == 1 { 1u8 } else { 0u8 };
        let time = 0.5 + ((i % 12) as f64) * 0.4 + if arm == 1 { 0.15 } else { 0.0 };
        csv.push_str(&format!(
            "{id},{time:.4},{event},{status},{stratum},{arm},{x1:.6},{x2:.6},{x3:.1}\n"
        ));
    }
    fs::write(path, csv).expect("write sample csv");
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn coxph-cli")
}

#[test]
fn cli_help_version_and_info() {
    for flag in ["--help", "-h", "help"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "flag {flag} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    let ver = run_cli(&["--version"]);
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("coxph-cli"));

    let info = run_cli(&["info"]);
    assert!(info.status.success());
    let stdout = String::from_utf8_lossy(&info.stdout);
    assert!(stdout.contains("\"crate\": \"coxph-cli\""));
    assert!(stdout.contains("\"external_dependencies\": 0"));
}

#[test]
fn cli_demo_runs_cleanly() {
    let out = run_cli(&["demo", "--threads", "2"]);
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Cox Proportional Hazards"));
    assert!(stdout.contains("Grambsch-Therneau Schoenfeld PH Test"));
    assert!(stdout.contains("Kaplan-Meier & Two-Sample RMST Comparison"));
    assert!(stdout.contains("Fine & Gray Competing Risks"));
}

#[test]
fn cli_estimate_cox_fine_gray_and_all() {
    let tmp = TempDirGuard::new("estimate");
    let csv_path = tmp.file("clinical.csv");
    let json_cox = tmp.file("out_cox.json");
    let json_fg = tmp.file("out_fg.json");
    let json_all = tmp.file("out_all.json");
    write_sample_clinical_csv(&csv_path);

    // 1. Cox PH with robust SE and bootstrap
    let out_cox = run_cli(&[
        "estimate",
        "--input",
        csv_path.to_str().unwrap(),
        "--output",
        json_cox.to_str().unwrap(),
        "--threads",
        "2",
        "--ties",
        "efron",
        "--robust",
        "--bootstrap",
        "10",
    ]);
    assert!(
        out_cox.status.success(),
        "estimate cox failed: {}",
        String::from_utf8_lossy(&out_cox.stderr)
    );
    let cox_str = fs::read_to_string(&json_cox).expect("read out_cox.json");
    assert!(cox_str.contains("\"command\": \"estimate\""));
    assert!(cox_str.contains("\"model\": \"coxph\""));
    assert!(cox_str.contains("\"converged\": true"));
    assert!(cox_str.contains("\"robust_std_errors\":"));
    assert!(cox_str.contains("\"bootstrap\":"));

    // 2. Fine-Gray competing risks
    let out_fg = run_cli(&[
        "estimate",
        "--input",
        csv_path.to_str().unwrap(),
        "--output",
        json_fg.to_str().unwrap(),
        "--model",
        "fine-gray",
        "--cause",
        "1",
        "--threads",
        "2",
    ]);
    assert!(
        out_fg.status.success(),
        "estimate fine-gray failed: {}",
        String::from_utf8_lossy(&out_fg.stderr)
    );
    let fg_str = fs::read_to_string(&json_fg).expect("read out_fg.json");
    assert!(fg_str.contains("\"model\": \"fine_gray\""));
    assert!(fg_str.contains("\"converged\": true"));
    assert!(fg_str.contains("\"sub_hazard_ratios\":"));

    // 3. Combined all-models output
    let out_all = run_cli(&[
        "estimate",
        "--input",
        csv_path.to_str().unwrap(),
        "--output",
        json_all.to_str().unwrap(),
        "--model",
        "all",
        "--tau",
        "2.5",
        "--ties",
        "breslow",
    ]);
    assert!(
        out_all.status.success(),
        "estimate all failed: {}",
        String::from_utf8_lossy(&out_all.stderr)
    );
    let all_str = fs::read_to_string(&json_all).expect("read out_all.json");
    assert!(all_str.contains("\"rmst\":"));
    assert!(all_str.contains("\"fine_gray\":"));
}

#[test]
fn cli_parity_runs_full_suite() {
    let tmp = TempDirGuard::new("parity");
    let csv_path = tmp.file("clinical.csv");
    let json_path = tmp.file("parity.json");
    write_sample_clinical_csv(&csv_path);

    let out = run_cli(&[
        "parity",
        "--input",
        csv_path.to_str().unwrap(),
        "--output",
        json_path.to_str().unwrap(),
        "--threads",
        "2",
        "--tau",
        "2.5",
        "--cause",
        "1",
    ]);
    assert!(
        out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = fs::read_to_string(&json_path).expect("read parity.json");
    for expected_key in [
        "\"command\": \"parity\"",
        "\"cox_efron\":",
        "\"cox_breslow\":",
        "\"cox_stratified\":",
        "\"schoenfeld\":",
        "\"kaplan_meier\":",
        "\"rmst\":",
        "\"rmst_compare\":",
        "\"fine_gray\":",
        "\"aalen_johansen_cif\":",
    ] {
        assert!(
            body.contains(expected_key),
            "parity JSON missing key {expected_key}"
        );
    }
}

#[test]
fn cli_bench_reports_timings_and_estimates() {
    let tmp = TempDirGuard::new("bench");
    let csv_path = tmp.file("clinical.csv");
    let json_path = tmp.file("bench.json");
    write_sample_clinical_csv(&csv_path);

    let out = run_cli(&[
        "bench",
        "--input",
        csv_path.to_str().unwrap(),
        "--runs",
        "3",
        "--threads",
        "2",
        "--ties",
        "efron",
        "--output",
        json_path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = fs::read_to_string(&json_path).expect("read bench.json");
    for expected_key in [
        "\"command\": \"bench\"",
        "\"runs\": 3",
        "\"cold_io_ms\":",
        "\"cold_fit_ms\":",
        "\"warm_runs_ms\":",
        "\"median_ms\":",
        "\"scale_ms_median\":",
        "\"threads_scaling\":",
        "\"km_ms\":",
        "\"rmst_ms\":",
        "\"fine_gray_ms\":",
        "\"converged\": true",
    ] {
        assert!(
            body.contains(expected_key),
            "bench JSON missing key {expected_key}"
        );
    }
}

#[test]
fn cli_specialized_subcommands_work() {
    let tmp = TempDirGuard::new("specialized");
    let csv_path = tmp.file("clinical.csv");
    write_sample_clinical_csv(&csv_path);
    let p_str = csv_path.to_str().unwrap();

    for args in [
        vec![
            "cox",
            "--input",
            p_str,
            "--covariates",
            "x1,x2,x3",
            "--robust",
        ],
        vec![
            "fine-gray",
            "--input",
            p_str,
            "--covariates",
            "x1,x2,x3",
            "--cause",
            "1",
        ],
        vec!["km", "--input", p_str, "--ci", "loglog"],
        vec!["cif", "--input", p_str, "--cause", "1"],
        vec!["rmst", "--input", p_str, "--tau", "2.5", "--arm", "arm"],
        vec![
            "zph",
            "--input",
            p_str,
            "--covariates",
            "x1,x2,x3",
            "--transform",
            "km",
        ],
    ] {
        let out = run_cli(&args);
        assert!(
            out.status.success(),
            "subcommand {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let tmp = TempDirGuard::new("errors");
    let csv_path = tmp.file("clinical.csv");
    write_sample_clinical_csv(&csv_path);
    let p_str = csv_path.to_str().unwrap();

    // Unknown subcommand -> exit code 2
    let unknown = run_cli(&["nonexistent-subcommand"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&unknown.stderr).is_empty());

    // Unexpected positional argument -> exit code 2
    let positional = run_cli(&["estimate", "stray_positional_arg"]);
    assert_eq!(positional.status.code(), Some(2));

    let positional_demo = run_cli(&["demo", "stray_arg"]);
    assert_eq!(positional_demo.status.code(), Some(2));

    // Missing required --input -> exit code 1
    let missing_input = run_cli(&["estimate"]);
    assert_eq!(missing_input.status.code(), Some(1));

    // Non-existent input CSV -> exit code 1
    let bad_file = run_cli(&["parity", "--input", "/nonexistent/does_not_exist.csv"]);
    assert_eq!(bad_file.status.code(), Some(1));

    // Invalid option values -> exit code 1
    for bad_args in [
        vec!["estimate", "--input", p_str, "--ties", "invalid_ties"],
        vec!["estimate", "--input", p_str, "--threads", "not_a_number"],
        vec!["estimate", "--input", p_str, "--alpha", "1.5"],
        vec!["bench", "--input", p_str, "--runs", "0"],
        vec!["rmst", "--input", p_str, "--tau", "-1.0"],
        vec!["km", "--input", p_str, "--ci", "bad_ci"],
        vec![
            "zph",
            "--input",
            p_str,
            "--covariates",
            "x1",
            "--transform",
            "bad_tr",
        ],
    ] {
        let out = run_cli(&bad_args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit code 1 for {:?}, got {:?}, stderr={}",
            bad_args,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!String::from_utf8_lossy(&out.stderr).is_empty());
    }
}
