//! Plan 50 Part E: V8-compatible error messages with no `format_stack_suffix`
//! across interpreter and JIT execution modes.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

#[derive(Clone, Copy, Debug)]
enum Mode {
    Interpreter,
    #[cfg(feature = "jit")]
    DefaultJit,
    #[cfg(feature = "jit")]
    SyncBaseline,
    #[cfg(feature = "jit")]
    SyncTier2,
}

impl Mode {
    const ALL: &[Self] = &[
        Self::Interpreter,
        #[cfg(feature = "jit")]
        Self::DefaultJit,
        #[cfg(feature = "jit")]
        Self::SyncBaseline,
        #[cfg(feature = "jit")]
        Self::SyncTier2,
    ];
}

fn config_for(mode: Mode) -> VmConfig {
    match mode {
        Mode::Interpreter => VmConfig::default(),
        #[cfg(feature = "jit")]
        Mode::DefaultJit => VmConfig::default(),
        #[cfg(feature = "jit")]
        Mode::SyncBaseline => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 1_000_000,
            sync_jit: true,
            ..VmConfig::default()
        },
        #[cfg(feature = "jit")]
        Mode::SyncTier2 => VmConfig {
            baseline_threshold: 2,
            hot_threshold: 8,
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..VmConfig::default()
        },
    }
}

fn run_cases(mode: Mode) -> String {
    let mut realm = Realm::with_config(config_for(mode)).expect("failed to create realm");
    if matches!(mode, Mode::Interpreter) {
        realm.set_jit_enabled(false);
    }
    let source = r#"
const out = [];
function t(n, f) {
  let r;
  try {
    r = f();
  } catch (e) {
    r = '!' + e.name + ' ' + e.message;
  }
  out.push(n + ' ' + r);
}
// Warm up t so JIT compiles the wrapper too.
for (let i = 0; i < 12; i++) {
  t('w' + i, () => undefined.x);
}
out.length = 0;

t('msg', () => { undefined.x });
t('msg2', () => { null.x = 1 });
t('msg3', () => { ({}).zz() });
t('msg4', () => { let u; u() });
t('msg5', () => { new (void 0) });
t('msg6', () => { let u; const {a} = u });
t('msg7', () => { for (const a of 5); });
t('msg8', () => { const a = 1; a = 2 });
t('msg9', () => { q; let q });
t('msg10', () => { zork });
t('null-get', () => { null.x });
t('undef-idx', () => { undefined[0] });
t('undef-set', () => { undefined.x = 1 });
out.join('\n');
"#;
    let val = realm
        .eval_with_origin(source, ecmar::ScriptOrigin::new("messages.js"))
        .expect("eval_with_origin failed");
    realm.vm().format_value(val)
}

#[test]
fn plan50_v8_error_messages() {
    let expected = [
        "msg !TypeError Cannot read properties of undefined (reading 'x')",
        "msg2 !TypeError Cannot set properties of null (setting 'x')",
        "msg3 !TypeError {}.zz is not a function",
        "msg4 !TypeError u is not a function",
        "msg5 !TypeError (void 0) is not a constructor",
        "msg6 !TypeError Cannot destructure property 'a' of 'u' as it is undefined.",
        "msg7 !TypeError 5 is not iterable",
        "msg8 !TypeError Assignment to constant variable.",
        "msg9 !ReferenceError Cannot access 'q' before initialization",
        "msg10 !ReferenceError zork is not defined",
        "null-get !TypeError Cannot read properties of null (reading 'x')",
        "undef-idx !TypeError Cannot read properties of undefined (reading '0')",
        "undef-set !TypeError Cannot set properties of undefined (setting 'x')",
    ]
    .join("\n");

    for &mode in Mode::ALL {
        let actual = run_cases(mode);
        assert!(
            !actual.contains(" <- "),
            "{mode:?}: error message must not contain stack suffix:\n{actual}"
        );
        assert_eq!(actual, expected, "{mode:?}: mismatch in V8 error messages");
    }
}
