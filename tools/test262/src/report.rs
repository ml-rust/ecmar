use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::expectations::{CaseResult, CaseStatus, DiffSummary};

/// Per-directory conformance breakdown.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DirSummary {
    /// Total executed cases (including skipped).
    pub total: usize,
    /// Passing cases.
    pub pass: usize,
    /// Failing cases.
    pub fail: usize,
    /// Skipped cases.
    pub skip: usize,
    /// Timed-out cases.
    pub timeout: usize,
    /// Out-of-memory cases.
    pub oom: usize,
    /// Crashed cases.
    pub crash: usize,
}

impl DirSummary {
    fn record(&mut self, status: CaseStatus) {
        self.total += 1;
        match status {
            CaseStatus::Pass => self.pass += 1,
            CaseStatus::Fail => self.fail += 1,
            CaseStatus::Skip => self.skip += 1,
            CaseStatus::Timeout => self.timeout += 1,
            CaseStatus::Oom => self.oom += 1,
            CaseStatus::Crash => self.crash += 1,
        }
    }

    fn pass_rate(&self) -> f64 {
        let non_skipped = self.total.saturating_sub(self.skip);
        if non_skipped == 0 {
            0.0
        } else {
            (self.pass as f64) * 100.0 / (non_skipped as f64)
        }
    }
}

/// Per-directory file-level conformance breakdown (test262.fyi style).
#[derive(Debug, Clone, Default, Serialize)]
pub struct FileCounts {
    /// Total distinct test files (including skipped).
    pub total: usize,
    /// Files where every execution case passed.
    pub pass: usize,
}

impl FileCounts {
    fn pass_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.pass as f64) * 100.0 / (self.total as f64)
        }
    }
}

/// Aggregated summary of a Test262 run.
#[derive(Debug, Clone, Serialize)]
pub struct RunSummary {
    /// Optional Test262 commit SHA or ref.
    pub commit: Option<String>,
    /// Whether the JIT backend was enabled.
    pub jit: bool,
    /// Total cases recorded.
    pub total: usize,
    /// Passing cases.
    pub pass: usize,
    /// Failing cases.
    pub fail: usize,
    /// Skipped cases.
    pub skip: usize,
    /// Timed-out cases.
    pub timeout: usize,
    /// Out-of-memory cases.
    pub oom: usize,
    /// Crashed cases.
    pub crash: usize,
    /// Pass rate percentage over non-skipped tests.
    pub pass_rate: f64,
    /// Breakdown keyed by top-level directory name.
    pub by_dir: BTreeMap<String, DirSummary>,
    /// Total distinct test files (including skipped).
    pub per_file_total: usize,
    /// Distinct test files where every execution case passed.
    pub per_file_pass: usize,
    /// File-level pass rate percentage over all files (including skipped).
    pub per_file_pass_rate: f64,
    /// File-level breakdown keyed by top-level directory name.
    pub per_file_by_dir: BTreeMap<String, FileCounts>,
}

fn top_level_dir(path: &str) -> String {
    let trimmed = path.strip_prefix("test/").unwrap_or(path);
    match trimmed.split('/').next() {
        Some(dir) if !dir.is_empty() => dir.to_string(),
        _ => ".".to_string(),
    }
}

/// Builds a [`RunSummary`] from collected [`CaseResult`]s.
pub fn build_summary(results: &[CaseResult], commit: Option<String>, jit: bool) -> RunSummary {
    let mut total_counts = DirSummary::default();
    let mut by_dir: BTreeMap<String, DirSummary> = BTreeMap::new();
    let mut file_all_pass: BTreeMap<&str, bool> = BTreeMap::new();

    for result in results {
        total_counts.record(result.status);
        by_dir
            .entry(top_level_dir(&result.key.path))
            .or_default()
            .record(result.status);
        let all_pass = file_all_pass
            .entry(result.key.path.as_str())
            .or_insert(true);
        if result.status != CaseStatus::Pass {
            *all_pass = false;
        }
    }

    let mut per_file_counts = FileCounts::default();
    let mut per_file_by_dir: BTreeMap<String, FileCounts> = BTreeMap::new();
    for (path, all_pass) in file_all_pass {
        per_file_counts.total += 1;
        let dir_counts = per_file_by_dir.entry(top_level_dir(path)).or_default();
        dir_counts.total += 1;
        if all_pass {
            per_file_counts.pass += 1;
            dir_counts.pass += 1;
        }
    }

    RunSummary {
        commit,
        jit,
        total: total_counts.total,
        pass: total_counts.pass,
        fail: total_counts.fail,
        skip: total_counts.skip,
        timeout: total_counts.timeout,
        oom: total_counts.oom,
        crash: total_counts.crash,
        pass_rate: total_counts.pass_rate(),
        by_dir,
        per_file_total: per_file_counts.total,
        per_file_pass: per_file_counts.pass,
        per_file_pass_rate: per_file_counts.pass_rate(),
        per_file_by_dir,
    }
}

/// Prints a human-readable summary and optional expectations diff to stdout.
pub fn print_summary(summary: &RunSummary, diff: Option<&DiffSummary>, max_failures: usize) {
    let commit = summary.commit.as_deref().unwrap_or("unknown");
    let non_skipped = summary.total.saturating_sub(summary.skip);
    println!(
        "Test262 Summary (commit={commit}, jit={}): {}/{non_skipped} passed ({:.2}%)",
        summary.jit, summary.pass, summary.pass_rate
    );
    println!(
        "  PASS: {}  FAIL: {}  SKIP: {}  TIMEOUT: {}  OOM: {}  CRASH: {}  TOTAL: {}",
        summary.pass,
        summary.fail,
        summary.skip,
        summary.timeout,
        summary.oom,
        summary.crash,
        summary.total
    );

    if !summary.by_dir.is_empty() {
        println!("  By directory:");
        for (dir, counts) in &summary.by_dir {
            let dir_non_skipped = counts.total.saturating_sub(counts.skip);
            println!(
                "    {dir:<20} {}/{dir_non_skipped} ({:.2}%) [fail={} timeout={} oom={} crash={} skip={}]",
                counts.pass,
                counts.pass_rate(),
                counts.fail,
                counts.timeout,
                counts.oom,
                counts.crash,
                counts.skip
            );
        }
    }

    if summary.per_file_total > 0 {
        println!(
            "  Per-file (test262.fyi style, incl. skipped): {}/{} ({:.2}%)",
            summary.per_file_pass, summary.per_file_total, summary.per_file_pass_rate
        );
        for (dir, counts) in &summary.per_file_by_dir {
            println!(
                "    {dir:<20} {}/{} ({:.2}%)",
                counts.pass,
                counts.total,
                counts.pass_rate()
            );
        }
    }

    if let Some(diff) = diff {
        println!(
            "  Diff: {} regressions, {} unexpected passes, {} status changes",
            diff.regressions.len(),
            diff.unexpected_passes.len(),
            diff.status_changes.len()
        );
        for (result, expected) in diff.regressions.iter().take(max_failures) {
            let detail = result.detail.as_deref().unwrap_or("");
            println!(
                "    REGRESSION [{} -> {}] {} ({}): {}",
                expected.as_str(),
                result.status.as_str(),
                result.key.path,
                result.key.mode.as_str(),
                detail
            );
        }
        for (result, expected) in diff.unexpected_passes.iter().take(max_failures) {
            println!(
                "    UNEXPECTED PASS [{} -> PASS] {} ({})",
                expected.as_str(),
                result.key.path,
                result.key.mode.as_str()
            );
        }
    }
}

#[derive(Serialize)]
struct JsonReport<'a> {
    summary: &'a RunSummary,
    results: &'a [CaseResult],
}

/// Writes the run summary and full results as JSON to `path`.
pub fn write_json_report(
    path: &Path,
    summary: &RunSummary,
    results: &[CaseResult],
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create parent directory '{}': {err}",
                parent.display()
            )
        })?;
    }
    let payload = JsonReport { summary, results };
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|err| format!("failed to serialize JSON report: {err}"))?;
    fs::write(path, json)
        .map_err(|err| format!("failed to write JSON report '{}': {err}", path.display()))
}
