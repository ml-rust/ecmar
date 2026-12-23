//! Linux `perf` JIT map writer, enabled by `ECMAR_PERF_MAP=1`.
//!
//! Each installed native code region appends one `{start:x} {size:x} {name}` line to
//! `/tmp/perf-{pid}.map`. Write errors are ignored: this is a profiling aid only.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

static ENABLED: OnceLock<bool> = OnceLock::new();
static WRITER: Mutex<Option<File>> = Mutex::new(None);

/// Returns whether `ECMAR_PERF_MAP=1` is set. The env var is read once.
#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("ECMAR_PERF_MAP").is_ok_and(|v| v == "1"))
}

/// Formats one perf map line: `{start:x} {size:x} {name}\n`.
pub fn format_line(start: usize, size: usize, name: &str) -> String {
    format!("{start:x} {size:x} {name}\n")
}

/// Formats the symbol name `js:{name or "anon"}:{proto_id}:{tier}`.
pub fn symbol_name(name: Option<&str>, proto_id: u32, tier: &str) -> String {
    format!("js:{}:{proto_id}:{tier}", name.unwrap_or("anon"))
}

/// Appends a perf map line for one code region. Does nothing unless enabled.
pub fn record(start: usize, size: usize, name: Option<&str>, proto_id: u32, tier: &str) {
    if !enabled() {
        return;
    }
    let line = format_line(start, size, &symbol_name(name, proto_id, tier));
    let Ok(mut guard) = WRITER.lock() else {
        return;
    };
    if guard.is_none() {
        let path = format!("/tmp/perf-{}.map", std::process::id());
        *guard = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok();
    }
    if let Some(file) = guard.as_mut() {
        let _ = file.write_all(line.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_line_uses_bare_hex() {
        assert_eq!(
            format_line(0x7f00_1000, 0x2a0, "js:f:3:baseline"),
            "7f001000 2a0 js:f:3:baseline\n"
        );
    }

    #[test]
    fn symbol_name_defaults_to_anon() {
        assert_eq!(symbol_name(None, 7, "osr-fast"), "js:anon:7:osr-fast");
        assert_eq!(symbol_name(Some("g"), 1, "cl-speed"), "js:g:1:cl-speed");
    }
}
