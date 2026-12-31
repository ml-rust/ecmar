//! Standalone Test262 conformance runner CLI for `ecmar`.

mod config;
mod executor;
mod expectations;
mod frontmatter;
mod harness;
mod report;
mod worker;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand};

use config::RunnerConfig;
use executor::{ExecOptions, check_parse_modes_case, run_case};
use expectations::{CaseKey, CaseResult, CaseStatus, Expectations};
use frontmatter::parse_frontmatter;
use harness::HarnessCache;
use report::{build_summary, print_summary, write_json_report};

#[derive(Parser)]
#[command(name = "ecmar-test262", about = "Test262 conformance runner for ecmar")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run Test262 conformance tests.
    Run {
        /// Path to the Test262 checkout (defaults to TEST262_DIR env or .cache/test262).
        #[arg(long)]
        test262_dir: Option<PathBuf>,

        /// Path to runner TOML configuration file.
        #[arg(long, default_value = "tools/test262/test262.toml")]
        config: PathBuf,

        /// Substring filter applied to relative test paths.
        #[arg(long)]
        filter: Option<String>,

        /// Run only shard `K/N` (1-indexed, e.g. `1/4`) of the discovered cases.
        #[arg(long)]
        shard: Option<String>,

        /// Number of parallel worker processes (defaults to available parallelism).
        #[arg(long)]
        workers: Option<usize>,

        /// Run tests in-process without spawning worker subprocesses.
        #[arg(long)]
        in_process: bool,

        /// Enable JIT compilation.
        #[arg(long)]
        jit: bool,

        /// Run a full GC at every collecting allocation.
        #[arg(long)]
        gc_stress: bool,

        /// Override baseline/hot JIT threshold.
        #[arg(long)]
        jit_threshold: Option<u32>,

        /// Run interpreter first, then re-run passing cases with --jit and report divergences.
        #[arg(long)]
        compare_jit: bool,
        /// Compare Parser::parse_source_no_preparse and Parser::parse_source_syntax_only on each script case.
        #[arg(long)]
        check_parse_modes: bool,

        /// Path to expectations file for regression diffing.
        #[arg(long)]
        expectations: Option<PathBuf>,

        /// Overwrite the expectations file with the results of this run.
        #[arg(long)]
        update_expectations: bool,

        /// Write full JSON report to this path.
        #[arg(long)]
        json_out: Option<PathBuf>,

        /// Override per-test timeout in milliseconds.
        #[arg(long)]
        timeout_ms: Option<u64>,

        /// Override per-test fuel budget.
        #[arg(long)]
        fuel: Option<u64>,

        /// Maximum number of failing cases to print in summary output.
        #[arg(long, default_value_t = 20)]
        max_failures: usize,
    },

    /// Shallow-clone or fetch the pinned Test262 repository commit.
    Fetch {
        /// Path to runner TOML configuration file.
        #[arg(long, default_value = "tools/test262/test262.toml")]
        config: PathBuf,

        /// Destination checkout directory.
        #[arg(long, default_value = ".cache/test262")]
        dest: PathBuf,
    },

    /// Internal subprocess worker loop (stdin/stdout JSON lines).
    #[command(hide = true)]
    Worker {
        #[arg(long)]
        test262_dir: PathBuf,

        #[arg(long)]
        timeout_ms: u64,

        #[arg(long)]
        fuel: u64,

        #[arg(long)]
        max_heap_bytes: usize,

        #[arg(long)]
        jit: bool,

        #[arg(long)]
        gc_stress: bool,

        #[arg(long)]
        jit_threshold: Option<u32>,

        #[arg(long = "unsupported-feature")]
        unsupported_features: Vec<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Commands::Run {
            test262_dir,
            config,
            filter,
            shard,
            workers,
            in_process,
            jit,
            gc_stress,
            jit_threshold,
            compare_jit,
            check_parse_modes,
            expectations,
            update_expectations,
            json_out,
            timeout_ms,
            fuel,
            max_failures,
        } => {
            if filter.is_some() && update_expectations {
                return Err(
                    "--update-expectations cannot be used together with --filter (would overwrite unfiltered expectations)"
                        .to_string(),
                );
            }
            let cfg = if config.exists() {
                RunnerConfig::load(&config)?
            } else {
                RunnerConfig::default_config()
            };
            let dir = test262_dir
                .or_else(|| std::env::var_os("TEST262_DIR").map(PathBuf::from))
                .unwrap_or_else(|| PathBuf::from(".cache/test262"));
            let test_root = dir.join("test");
            if !test_root.is_dir() {
                return Err(format!(
                    "Test262 test directory not found: {} (run `fetch` or pass --test262-dir)",
                    test_root.display()
                ));
            }

            let opts = ExecOptions {
                timeout_ms: timeout_ms.unwrap_or(cfg.timeout_ms),
                fuel: fuel.unwrap_or(cfg.fuel),
                max_heap_bytes: cfg.max_heap_bytes,
                jit,
                gc_stress,
                jit_threshold,
                unsupported_features: cfg
                    .unsupported_features
                    .iter()
                    .cloned()
                    .collect::<HashSet<String>>(),
            };

            let worker_count = workers.unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(std::num::NonZero::get)
                    .unwrap_or(1)
            });

            let mut cases = discover_cases(&test_root, filter.as_deref(), &cfg.skip_paths)?;
            if let Some(ref shard_spec) = shard {
                let (k_str, n_str) = shard_spec
                    .split_once('/')
                    .ok_or_else(|| format!("invalid --shard '{shard_spec}': expected K/N"))?;
                let k: usize = k_str
                    .parse()
                    .map_err(|_| format!("invalid --shard index '{k_str}'"))?;
                let n: usize = n_str
                    .parse()
                    .map_err(|_| format!("invalid --shard total '{n_str}'"))?;
                if n == 0 || k == 0 || k > n {
                    return Err(format!(
                        "invalid --shard '{shard_spec}': require 1 <= K <= N"
                    ));
                }
                cases = cases
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| i % n == k - 1)
                    .map(|(_, c)| c)
                    .collect();
            }
            let run_results = |dir: &Path,
                               cases: Vec<CaseKey>,
                               opts: &ExecOptions|
             -> Result<Vec<CaseResult>, String> {
                if in_process {
                    let mut harness = HarnessCache::new(dir.join("harness"));
                    Ok(cases
                        .into_iter()
                        .map(|key| {
                            run_case(&dir.join("test"), &key.path, key.mode, &mut harness, opts)
                        })
                        .collect())
                } else {
                    worker::run_pool(dir, cases, worker_count, opts)
                }
            };
            let retry_timeouts = |dir: &Path,
                                  results: &mut [CaseResult],
                                  opts: &ExecOptions|
             -> Result<(), String> {
                if opts.timeout_ms == 0 {
                    return Ok(());
                }
                let timeout_indices: Vec<usize> = results
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, r)| (r.status == CaseStatus::Timeout).then_some(idx))
                    .collect();
                if timeout_indices.is_empty() {
                    return Ok(());
                }
                let mut retry_opts = opts.clone();
                retry_opts.timeout_ms = opts.timeout_ms.saturating_mul(3).max(15_000);
                eprintln!(
                    "Retrying {} timed-out test(s) alone with {}ms timeout...",
                    timeout_indices.len(),
                    retry_opts.timeout_ms
                );
                for idx in timeout_indices {
                    let key = results[idx].key.clone();
                    let retry_result = if in_process {
                        let mut harness = HarnessCache::new(dir.join("harness"));
                        run_case(
                            &dir.join("test"),
                            &key.path,
                            key.mode,
                            &mut harness,
                            &retry_opts,
                        )
                    } else {
                        let mut solo = worker::run_pool(dir, vec![key.clone()], 1, &retry_opts)?;
                        solo.pop().ok_or_else(|| {
                            format!("worker pool returned no result for retry of {}", key.path)
                        })?
                    };
                    eprintln!(
                        "  retry {} [{}]: {}",
                        key.path,
                        key.mode.as_str(),
                        retry_result.status.as_str()
                    );
                    results[idx] = retry_result;
                }
                Ok(())
            };

            if check_parse_modes {
                let results: Vec<CaseResult> = cases
                    .into_iter()
                    .map(|key| check_parse_modes_case(&test_root, &key.path, key.mode, &opts))
                    .collect();
                let summary =
                    build_summary(&results, Some(cfg.test262_commit.clone()), false);
                if let Some(json_path) = &json_out {
                    write_json_report(json_path, &summary, &results)?;
                }
                print_summary(&summary, None, max_failures);
                let has_mismatch = results
                    .iter()
                    .any(|r| matches!(r.status, CaseStatus::Fail | CaseStatus::Crash));
                return Ok(if has_mismatch {
                    ExitCode::FAILURE
                } else {
                    ExitCode::SUCCESS
                });
            }
            if compare_jit {
                let mut interp_opts = opts.clone();
                interp_opts.jit = false;
                let mut interp_results = run_results(&dir, cases, &interp_opts)?;
                retry_timeouts(&dir, &mut interp_results, &interp_opts)?;
                let interp_summary =
                    build_summary(&interp_results, Some(cfg.test262_commit.clone()), false);
                print_summary(&interp_summary, None, max_failures);

                let to_run_jit: Vec<CaseKey> = interp_results
                    .iter()
                    .filter(|r| matches!(r.status, CaseStatus::Pass | CaseStatus::Timeout))
                    .map(|r| r.key.clone())
                    .collect();
                let mut jit_opts = opts;
                jit_opts.jit = true;
                let mut jit_results = run_results(&dir, to_run_jit, &jit_opts)?;
                retry_timeouts(&dir, &mut jit_results, &jit_opts)?;
                let jit_summary =
                    build_summary(&jit_results, Some(cfg.test262_commit.clone()), true);
                print_summary(&jit_summary, None, max_failures);

                let interp_by_key: std::collections::HashMap<&CaseKey, CaseStatus> = interp_results
                    .iter()
                    .map(|r| (&r.key, r.status))
                    .collect();
                let mut divergences: Vec<&CaseResult> = Vec::new();
                let mut both_timeouts: Vec<&CaseResult> = Vec::new();
                for r in &jit_results {
                    let interp_status = interp_by_key.get(&r.key).copied();
                    match (interp_status, r.status) {
                        (Some(CaseStatus::Pass), status) if status != CaseStatus::Pass => {
                            divergences.push(r);
                        }
                        (Some(CaseStatus::Timeout), CaseStatus::Timeout) => {
                            both_timeouts.push(r);
                        }
                        (Some(CaseStatus::Timeout), status) if status != CaseStatus::Pass => {
                            divergences.push(r);
                        }
                        _ => {}
                    }
                }
                if !both_timeouts.is_empty() {
                    eprintln!(
                        "Timed out in both interp and JIT ({}):",
                        both_timeouts.len()
                    );
                    for t in both_timeouts.iter().take(max_failures) {
                        eprintln!(
                            "  {} [{}]: {} ({})",
                            t.key.path,
                            t.key.mode.as_str(),
                            t.status.as_str(),
                            t.detail.as_deref().unwrap_or("")
                        );
                    }
                }
                if !divergences.is_empty() {
                    eprintln!("JIT divergences ({}):", divergences.len());
                    for d in divergences.iter().take(max_failures) {
                        eprintln!(
                            "  {} [{}]: {} ({})",
                            d.key.path,
                            d.key.mode.as_str(),
                            d.status.as_str(),
                            d.detail.as_deref().unwrap_or("")
                        );
                    }
                    return Ok(ExitCode::FAILURE);
                }
                return Ok(ExitCode::SUCCESS);
            }

            let mut results = run_results(&dir, cases, &opts)?;
            retry_timeouts(&dir, &mut results, &opts)?;
            let summary = build_summary(&results, Some(cfg.test262_commit.clone()), opts.jit);

            if let Some(json_path) = &json_out {
                write_json_report(json_path, &summary, &results)?;
            }

            if let Some(exp_path) = &expectations {
                if update_expectations {
                    let updated = Expectations::from_results(&results);
                    updated.save(exp_path)?;
                    print_summary(&summary, None, max_failures);
                    return Ok(ExitCode::SUCCESS);
                }
                let expected = Expectations::load(exp_path)?;
                let diff = expected.diff(&results);
                print_summary(&summary, Some(&diff), max_failures);
                if !diff.regressions.is_empty() {
                    return Ok(ExitCode::FAILURE);
                }
                return Ok(ExitCode::SUCCESS);
            }

            print_summary(&summary, None, max_failures);
            Ok(ExitCode::SUCCESS)
        }

        Commands::Fetch { config, dest } => {
            let cfg = if config.exists() {
                RunnerConfig::load(&config)?
            } else {
                RunnerConfig::default_config()
            };
            fetch_test262(&cfg, &dest)?;
            Ok(ExitCode::SUCCESS)
        }

        Commands::Worker {
            test262_dir,
            timeout_ms,
            fuel,
            max_heap_bytes,
            jit,
            gc_stress,
            jit_threshold,
            unsupported_features,
        } => {
            let opts = ExecOptions {
                timeout_ms,
                fuel,
                max_heap_bytes,
                jit,
                gc_stress,
                jit_threshold,
                unsupported_features: unsupported_features.into_iter().collect(),
            };
            worker::run_worker_loop(&test262_dir, &opts)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn discover_cases(
    test_root: &Path,
    filter: Option<&str>,
    skip_paths: &[String],
) -> Result<Vec<CaseKey>, String> {
    let mut files = Vec::new();
    collect_js_files(test_root, test_root, &mut files)?;
    files.sort();

    let mut cases = Vec::new();
    for rel in files {
        if rel.ends_with("_FIXTURE.js") {
            continue;
        }
        if let Some(f) = filter
            && !rel.contains(f)
        {
            continue;
        }
        if skip_paths
            .iter()
            .any(|p| rel == *p || rel.starts_with(&format!("{p}/")))
        {
            continue;
        }
        let full = test_root.join(&rel);
        let source = fs::read_to_string(&full)
            .map_err(|err| format!("failed to read {}: {err}", full.display()))?;
        let (fm, _) = parse_frontmatter(&source)
            .map_err(|err| format!("frontmatter error in {rel}: {err}"))?;
        for mode in fm.execution_modes() {
            cases.push(CaseKey {
                path: rel.clone(),
                mode,
            });
        }
    }
    Ok(cases)
}

fn collect_js_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|err| format!("failed to read directory {}: {err}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("directory entry error: {err}"))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("file_type error for {}: {err}", path.display()))?;
        if file_type.is_dir() {
            collect_js_files(root, &path, out)?;
        } else if file_type.is_file()
            && path.extension().and_then(|s| s.to_str()) == Some("js")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

fn fetch_test262(cfg: &RunnerConfig, dest: &Path) -> Result<(), String> {
    if !dest.join(".git").exists() {
        fs::create_dir_all(dest)
            .map_err(|err| format!("failed to create {}: {err}", dest.display()))?;
        run_git(&["init"], dest)?;
        run_git(&["remote", "add", "origin", &cfg.test262_repo], dest)?;
    } else {
        run_git(&["remote", "set-url", "origin", &cfg.test262_repo], dest)?;
    }
    run_git(
        &["fetch", "--depth", "1", "origin", &cfg.test262_commit],
        dest,
    )?;
    run_git(&["checkout", "--detach", "FETCH_HEAD"], dest)?;
    Ok(())
}

fn run_git(args: &[&str], cwd: &Path) -> Result<(), String> {
    let status = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .status()
        .map_err(|err| format!("failed to run git {}: {err}", args.join(" ")))?;
    if !status.success() {
        return Err(format!(
            "git {} failed with status {status}",
            args.join(" ")
        ));
    }
    Ok(())
}
