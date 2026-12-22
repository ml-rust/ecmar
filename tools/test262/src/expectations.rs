use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::frontmatter::StrictMode;

/// Outcome status of a single Test262 test execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CaseStatus {
    /// Test passed.
    Pass,
    /// Test failed an assertion or produced the wrong error/phase.
    Fail,
    /// Test was skipped (unsupported feature or configured skip path).
    Skip,
    /// Test exceeded the wall-clock timeout or fuel budget.
    Timeout,
    /// Test exceeded the heap limit.
    Oom,
    /// Test execution panicked or crashed.
    Crash,
}

impl CaseStatus {
    /// Returns the uppercase string representation of this status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skip => "SKIP",
            Self::Timeout => "TIMEOUT",
            Self::Oom => "OOM",
            Self::Crash => "CRASH",
        }
    }

    /// Parses an uppercase status string into a [`CaseStatus`].
    pub fn from_str_status(s: &str) -> Option<Self> {
        match s {
            "PASS" => Some(Self::Pass),
            "FAIL" => Some(Self::Fail),
            "SKIP" => Some(Self::Skip),
            "TIMEOUT" => Some(Self::Timeout),
            "OOM" => Some(Self::Oom),
            "CRASH" => Some(Self::Crash),
            _ => None,
        }
    }
}

/// Unique key identifying a Test262 test case and execution mode.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CaseKey {
    /// Relative path to the test file.
    pub path: String,
    /// Strictness mode under which the test ran.
    pub mode: StrictMode,
}

/// Result of running a single [`CaseKey`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseResult {
    /// Test case identifier.
    pub key: CaseKey,
    /// Outcome status.
    pub status: CaseStatus,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
    /// Optional diagnostic detail for non-passing outcomes.
    pub detail: Option<String>,
}

/// Baseline expectations storing non-passing test statuses.
#[derive(Debug, Default)]
pub struct Expectations {
    /// Map of test keys to their expected non-`Pass` status.
    pub entries: BTreeMap<CaseKey, CaseStatus>,
}

/// Comparison between actual [`CaseResult`]s and baseline [`Expectations`].
#[derive(Debug, Default)]
pub struct DiffSummary {
    /// Regressions: expected `Pass` → non-`Pass`/`Skip`, or non-`Crash` → `Crash`.
    pub regressions: Vec<(CaseResult, CaseStatus)>,
    /// Unexpected passes: expected non-`Pass`/non-`Skip` → `Pass`.
    pub unexpected_passes: Vec<(CaseResult, CaseStatus)>,
    /// Other non-`Pass` status transitions.
    pub status_changes: Vec<(CaseResult, CaseStatus)>,
}

fn parse_mode(s: &str) -> Option<StrictMode> {
    match s {
        "sloppy" => Some(StrictMode::Sloppy),
        "strict" => Some(StrictMode::Strict),
        "module" => Some(StrictMode::Module),
        _ => None,
    }
}

impl Expectations {
    /// Loads expectations from a tab-separated file (`<path>\t<mode>\t<STATUS>`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|err| format!("failed to read expectations '{}': {err}", path.display()))?;
        let mut entries = BTreeMap::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split('\t');
            let (Some(test_path), Some(mode_str), Some(status_str), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Err(format!(
                    "invalid expectations line {}: expected '<path>\\t<mode>\\t<STATUS>'",
                    line_no + 1
                ));
            };
            let mode = parse_mode(mode_str).ok_or_else(|| {
                format!(
                    "invalid mode '{mode_str}' at expectations line {}",
                    line_no + 1
                )
            })?;
            let status = CaseStatus::from_str_status(status_str).ok_or_else(|| {
                format!(
                    "invalid status '{status_str}' at expectations line {}",
                    line_no + 1
                )
            })?;
            if status != CaseStatus::Pass {
                entries.insert(
                    CaseKey {
                        path: test_path.to_string(),
                        mode,
                    },
                    status,
                );
            }
        }
        Ok(Self { entries })
    }

    /// Saves non-`Pass` entries sorted by [`CaseKey`] to `path`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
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
        let mut out = String::new();
        for (key, status) in &self.entries {
            if *status == CaseStatus::Pass {
                continue;
            }
            out.push_str(&key.path);
            out.push('\t');
            out.push_str(key.mode.as_str());
            out.push('\t');
            out.push_str(status.as_str());
            out.push('\n');
        }
        fs::write(path, out)
            .map_err(|err| format!("failed to write expectations '{}': {err}", path.display()))
    }

    /// Builds [`Expectations`] from run results, storing only non-`Pass` entries.
    pub fn from_results(results: &[CaseResult]) -> Self {
        let mut entries = BTreeMap::new();
        for result in results {
            if result.status != CaseStatus::Pass {
                entries.insert(result.key.clone(), result.status);
            }
        }
        Self { entries }
    }

    /// Compares actual `results` against these expectations.
    pub fn diff(&self, results: &[CaseResult]) -> DiffSummary {
        let mut summary = DiffSummary::default();
        for result in results {
            let expected = self
                .entries
                .get(&result.key)
                .copied()
                .unwrap_or(CaseStatus::Pass);
            let actual = result.status;
            if expected == actual {
                continue;
            }
            if (expected == CaseStatus::Pass && actual != CaseStatus::Skip)
                || (matches!(
                    expected,
                    CaseStatus::Fail | CaseStatus::Timeout | CaseStatus::Oom
                ) && actual == CaseStatus::Crash)
            {
                summary.regressions.push((result.clone(), expected));
            } else if expected != CaseStatus::Pass
                && expected != CaseStatus::Skip
                && actual == CaseStatus::Pass
            {
                summary.unexpected_passes.push((result.clone(), expected));
            } else {
                summary.status_changes.push((result.clone(), expected));
            }
        }
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_result(path: &str, mode: StrictMode, status: CaseStatus) -> CaseResult {
        CaseResult {
            key: CaseKey {
                path: path.to_string(),
                mode,
            },
            status,
            duration_ms: 1,
            detail: None,
        }
    }

    #[test]
    fn round_trip_save_and_load() {
        let results = vec![
            make_result("a.js", StrictMode::Sloppy, CaseStatus::Pass),
            make_result("b.js", StrictMode::Strict, CaseStatus::Fail),
            make_result("c.js", StrictMode::Module, CaseStatus::Timeout),
            make_result("d.js", StrictMode::Sloppy, CaseStatus::Skip),
        ];
        let exp = Expectations::from_results(&results);
        assert_eq!(exp.entries.len(), 3);

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("ecmar_test262_exp_{nanos}.txt"));
        exp.save(&tmp).expect("save");
        let loaded = Expectations::load(&tmp).expect("load");
        let _ = fs::remove_file(&tmp);

        assert_eq!(loaded.entries, exp.entries);
    }

    #[test]
    fn diff_classifies_regressions_unexpected_passes_and_changes() {
        let baseline = Expectations::from_results(&[
            make_result("fail_to_pass.js", StrictMode::Sloppy, CaseStatus::Fail),
            make_result("fail_to_crash.js", StrictMode::Sloppy, CaseStatus::Fail),
            make_result("timeout_to_oom.js", StrictMode::Strict, CaseStatus::Timeout),
            make_result("skip_to_pass.js", StrictMode::Sloppy, CaseStatus::Skip),
        ]);

        let current = vec![
            make_result("pass_to_fail.js", StrictMode::Sloppy, CaseStatus::Fail),
            make_result("pass_to_skip.js", StrictMode::Sloppy, CaseStatus::Skip),
            make_result("fail_to_pass.js", StrictMode::Sloppy, CaseStatus::Pass),
            make_result("fail_to_crash.js", StrictMode::Sloppy, CaseStatus::Crash),
            make_result("timeout_to_oom.js", StrictMode::Strict, CaseStatus::Oom),
            make_result("skip_to_pass.js", StrictMode::Sloppy, CaseStatus::Pass),
        ];

        let diff = baseline.diff(&current);
        assert_eq!(diff.regressions.len(), 2);
        assert_eq!(diff.unexpected_passes.len(), 1);
        assert_eq!(diff.status_changes.len(), 3);
    }
}
