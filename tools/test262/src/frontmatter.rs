use serde::{Deserialize, Serialize};

/// Execution strictness mode for a Test262 test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StrictMode {
    /// Non-strict script mode.
    Sloppy,
    /// Strict script mode (`"use strict";`).
    Strict,
    /// ES module mode.
    Module,
}

impl StrictMode {
    /// Returns the lowercase string representation of this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sloppy => "sloppy",
            Self::Strict => "strict",
            Self::Module => "module",
        }
    }
}

/// Expected negative outcome specification from Test262 frontmatter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegativeSpec {
    /// Phase where the error is expected (`parse`, `resolution`, or `runtime`).
    pub phase: String,
    /// Expected JavaScript error constructor name (e.g. `SyntaxError`).
    pub error_type: String,
}

/// Parsed YAML metadata from a Test262 `/*--- ... ---*/` header.
#[derive(Debug, Clone, Default)]
pub struct Frontmatter {
    /// Optional expected negative result.
    pub negative: Option<NegativeSpec>,
    /// Test flags (e.g. `onlyStrict`, `noStrict`, `module`, `raw`, `async`).
    pub flags: Vec<String>,
    /// Harness helper files to prepend.
    pub includes: Vec<String>,
    /// Required ECMAScript feature flags.
    pub features: Vec<String>,
}

impl Frontmatter {
    /// Returns the execution modes required for this test based on its flags.
    pub fn execution_modes(&self) -> Vec<StrictMode> {
        if self.is_module() {
            vec![StrictMode::Module]
        } else if self.is_raw() || self.has_flag("noStrict") {
            vec![StrictMode::Sloppy]
        } else if self.has_flag("onlyStrict") {
            vec![StrictMode::Strict]
        } else {
            vec![StrictMode::Sloppy, StrictMode::Strict]
        }
    }

    /// Returns `true` if the `async` flag is present.
    pub fn is_async(&self) -> bool {
        self.has_flag("async")
    }

    /// Returns `true` if the `raw` flag is present.
    pub fn is_raw(&self) -> bool {
        self.has_flag("raw")
    }

    /// Returns `true` if the `module` flag is present.
    pub fn is_module(&self) -> bool {
        self.has_flag("module")
    }

    /// Returns `true` if `flag` is present in [`Self::flags`].
    pub fn has_flag(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }
}

#[derive(Debug, Deserialize)]
struct RawNegative {
    phase: String,
    #[serde(rename = "type")]
    error_type: String,
}

#[derive(Debug, Default, Deserialize)]
struct RawFrontmatter {
    negative: Option<RawNegative>,
    #[serde(default)]
    flags: Vec<String>,
    #[serde(default)]
    includes: Vec<String>,
    #[serde(default)]
    features: Vec<String>,
}

/// Parses Test262 `/*--- ... ---*/` YAML frontmatter from `source`.
///
/// Returns the parsed [`Frontmatter`] and the test body slice. If no
/// frontmatter block is present, returns [`Frontmatter::default`] and `source`.
pub fn parse_frontmatter(source: &str) -> Result<(Frontmatter, &str), String> {
    let Some(start_idx) = source.find("/*---") else {
        return Ok((Frontmatter::default(), source));
    };
    let yaml_start = start_idx + "/*---".len();
    let Some(end_rel) = source[yaml_start..].find("---*/") else {
        return Err("unterminated Test262 frontmatter block (missing '---*/')".to_string());
    };
    let yaml_str = &source[yaml_start..yaml_start + end_rel];
    let body_start = yaml_start + end_rel + "---*/".len();
    let body = &source[body_start..];

    if yaml_str.trim().is_empty() {
        return Ok((Frontmatter::default(), body));
    }

    let raw: RawFrontmatter = serde_yaml_ng::from_str(yaml_str)
        .map_err(|err| format!("failed to parse frontmatter YAML: {err}"))?;

    let frontmatter = Frontmatter {
        negative: raw.negative.map(|n| NegativeSpec {
            phase: n.phase,
            error_type: n.error_type,
        }),
        flags: raw.flags,
        includes: raw.includes,
        features: raw.features,
    };

    Ok((frontmatter, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_frontmatter_returns_default() {
        let src = "var x = 1;\n";
        let (fm, body) = parse_frontmatter(src).expect("should parse");
        assert!(fm.negative.is_none());
        assert!(fm.flags.is_empty());
        assert!(fm.includes.is_empty());
        assert!(fm.features.is_empty());
        assert_eq!(body, src);
        assert_eq!(
            fm.execution_modes(),
            vec![StrictMode::Sloppy, StrictMode::Strict]
        );
    }

    #[test]
    fn parses_inline_lists_and_flags() {
        let src = r#"/*---
description: inline lists
flags: [onlyStrict, async]
includes: [asyncHelpers.js, compareArray.js]
features: [BigInt, Promise]
---*/
var ok = true;
"#;
        let (fm, body) = parse_frontmatter(src).expect("should parse");
        assert!(fm.is_async());
        assert!(!fm.is_raw());
        assert!(!fm.is_module());
        assert!(fm.has_flag("onlyStrict"));
        assert_eq!(fm.execution_modes(), vec![StrictMode::Strict]);
        assert_eq!(fm.includes, vec!["asyncHelpers.js", "compareArray.js"]);
        assert_eq!(fm.features, vec!["BigInt", "Promise"]);
        assert!(body.contains("var ok = true;"));
    }

    #[test]
    fn parses_block_lists() {
        let src = r#"/*---
description: block lists
flags:
  - noStrict
includes:
  - assert.js
  - propertyHelper.js
features:
  - WeakRef
  - FinalizationRegistry
---*/
"#;
        let (fm, _) = parse_frontmatter(src).expect("should parse");
        assert_eq!(fm.execution_modes(), vec![StrictMode::Sloppy]);
        assert_eq!(fm.includes, vec!["assert.js", "propertyHelper.js"]);
        assert_eq!(fm.features, vec!["WeakRef", "FinalizationRegistry"]);
    }

    #[test]
    fn parses_negative_parse_resolution_runtime() {
        for (phase, err_type) in [
            ("parse", "SyntaxError"),
            ("resolution", "SyntaxError"),
            ("runtime", "TypeError"),
        ] {
            let src = format!(
                "/*---\nnegative:\n  phase: {phase}\n  type: {err_type}\nflags: [module]\n---*/\nexport {{}};"
            );
            let (fm, _) = parse_frontmatter(&src).expect("should parse");
            assert_eq!(
                fm.negative,
                Some(NegativeSpec {
                    phase: phase.to_string(),
                    error_type: err_type.to_string(),
                })
            );
            assert!(fm.is_module());
            assert_eq!(fm.execution_modes(), vec![StrictMode::Module]);
        }
    }

    #[test]
    fn raw_flag_runs_sloppy_only() {
        let src = "/*---\nflags: [raw]\n---*/\n'use strict';";
        let (fm, _) = parse_frontmatter(src).expect("should parse");
        assert!(fm.is_raw());
        assert_eq!(fm.execution_modes(), vec![StrictMode::Sloppy]);
    }
}
