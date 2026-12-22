use std::fs;
use std::path::Path;

use serde::Deserialize;

/// Configuration for the Test262 conformance runner.
#[derive(Debug, Clone, Deserialize)]
pub struct RunnerConfig {
    /// Git repository URL for Test262.
    pub test262_repo: String,
    /// Git commit SHA, tag, or branch to check out.
    pub test262_commit: String,
    /// Per-test wall-clock timeout in milliseconds.
    pub timeout_ms: u64,
    /// Per-test VM fuel limit.
    pub fuel: u64,
    /// Maximum VM heap size in bytes.
    pub max_heap_bytes: usize,
    /// Test262 feature flags considered unsupported and skipped.
    #[serde(default)]
    pub unsupported_features: Vec<String>,
    /// Path prefixes (relative to Test262 root or `test/`) to skip.
    #[serde(default)]
    pub skip_paths: Vec<String>,
}

impl RunnerConfig {
    /// Loads a [`RunnerConfig`] from a TOML file at `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|err| format!("failed to read config '{}': {err}", path.display()))?;
        toml::from_str(&text)
            .map_err(|err| format!("failed to parse config '{}': {err}", path.display()))
    }

    /// Returns the built-in default runner configuration.
    pub fn default_config() -> Self {
        Self {
            test262_repo: "https://github.com/tc39/test262.git".to_string(),
            test262_commit: "main".to_string(),
            timeout_ms: 5_000,
            fuel: 10_000_000,
            max_heap_bytes: 67_108_864,
            unsupported_features: vec![
                "Intl",
                "Intl.Collator",
                "Intl.DateTimeFormat",
                "Intl.DisplayNames",
                "Intl.DurationFormat",
                "Intl.ListFormat",
                "Intl.Locale",
                "Intl.NumberFormat",
                "Intl.PluralRules",
                "Intl.RelativeTimeFormat",
                "Intl.Segmenter",
                "Temporal",
                "ShadowRealm",
                "decorators",
                "Atomics.waitAsync",
                "explicit-resource-management",
                "source-phase-imports",
                "import-defer",
                "Float16Array",
                "IsHTMLDDA",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            skip_paths: Vec::new(),
        }
    }
}
