//! Harness file caching, filesystem ES module loader, and Test262 `$262` / async host installation.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use ecmar::{EcmaError, EcmaResult, HeapKind, JsValue, ModuleLoader, Realm, RealmId, Vm};

const PRELOADED_HARNESS: &[&str] = &["sta.js", "assert.js", "doneprintHandle.js"];

/// In-memory cache of Test262 `harness/*.js` helper scripts.
pub struct HarnessCache {
    harness_dir: PathBuf,
    files: HashMap<String, String>,
}

impl HarnessCache {
    /// Creates a new cache rooted at `harness_dir`, preloading standard Test262 helpers if present.
    pub fn new(harness_dir: PathBuf) -> Self {
        let mut cache = Self {
            harness_dir,
            files: HashMap::new(),
        };
        for name in PRELOADED_HARNESS {
            let path = cache.harness_dir.join(name);
            if let Ok(content) = fs::read_to_string(path) {
                cache.files.insert((*name).to_string(), content);
            }
        }
        cache
    }

    /// Returns the contents of a harness file by name (loading from disk on first access).
    pub fn get(&mut self, name: &str) -> Result<&str, String> {
        if !self.files.contains_key(name) {
            let path = self.harness_dir.join(name);
            let content = fs::read_to_string(&path)
                .map_err(|err| format!("failed to read harness file {}: {err}", path.display()))?;
            self.files.insert(name.to_string(), content);
        }
        self.files
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| format!("harness file missing from cache: {name}"))
    }
}

/// Filesystem-backed [`ModuleLoader`] resolving specifiers relative to the referrer or `base_dir`.
pub struct FsModuleLoader {
    base_dir: PathBuf,
}

impl FsModuleLoader {
    /// Creates a new loader rooted at `base_dir`.
    pub fn new(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }
}

impl ModuleLoader for FsModuleLoader {
    fn resolve(&self, specifier: &str, referrer: &str) -> EcmaResult<String> {
        let spec_path = Path::new(specifier);
        let raw = if spec_path.is_absolute()
            || spec_path.starts_with(&self.base_dir)
            || (!specifier.starts_with("./") && !specifier.starts_with("../") && spec_path.exists())
        {
            spec_path.to_path_buf()
        } else {
            let anchor = if referrer.is_empty() {
                self.base_dir.clone()
            } else {
                let ref_path = Path::new(referrer);
                let ref_parent = ref_path.parent().filter(|p| !p.as_os_str().is_empty());
                if ref_path.is_absolute()
                    || ref_path.starts_with(&self.base_dir)
                    || ref_parent.is_some_and(Path::exists)
                {
                    ref_parent
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| self.base_dir.clone())
                } else {
                    self.base_dir
                        .join(ref_path)
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| self.base_dir.clone())
                }
            };
            anchor.join(spec_path)
        };
        Ok(normalize_path(&raw).to_string_lossy().into_owned())
    }

    fn load(&self, resolved: &str, _import_type: Option<&str>) -> EcmaResult<String> {
        fs::read_to_string(resolved)
            .map_err(|err| EcmaError::TypeError(format!("cannot load module '{resolved}': {err}")))
    }
}

/// Lexically normalizes `.` and `..` components without requiring the path to exist on disk.
fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(component.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Converts a JS value to a Rust `String`, rejecting `Symbol` values with a `TypeError`.
fn value_to_string(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    if let Some(h) = val.as_handle() {
        if h.kind() == HeapKind::Symbol {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".to_string(),
            ));
        }
        if h.kind() == HeapKind::String {
            return Ok(vm
                .heap
                .get_string(h)
                .map(Cow::into_owned)
                .unwrap_or_default());
        }
    }
    Ok(vm.format_value(val))
}

/// Maximum duration a single `$262.agent.sleep` call may block in milliseconds.
const MAX_AGENT_SLEEP_MS: f64 = 200.0;

/// Installs the Test262 host bindings (`$262`, `$262.agent`, `print`, and async `$DONE` tracking) into `realm`.
pub fn install_test262_host(realm: &mut Realm) -> EcmaResult<()> {
    let start_instant = Instant::now();
    let report_queue: Rc<RefCell<VecDeque<String>>> = Rc::new(RefCell::new(VecDeque::new()));

    realm.register_host_fn(
        "__ecmar_eval_script",
        Box::new(|vm, args| {
            let src_val = args.first().copied().unwrap_or(JsValue::undefined());
            let src = value_to_string(vm, src_val)?;
            vm.eval_source(&src)
        }),
    )?;

    realm.register_host_fn(
        "__ecmar_gc",
        Box::new(|vm, _args| {
            let _ = vm.collect_garbage();
            Ok(JsValue::undefined())
        }),
    )?;
    realm.register_host_fn(
        "__ecmar_is_html_dda",
        Box::new(|vm, _args| vm.alloc_is_html_dda()),
    )?;

    realm.register_host_fn(
        "__ecmar_detach_array_buffer",
        Box::new(|vm, args| {
            let ab = args.first().copied().unwrap_or(JsValue::undefined());
            vm.detach_array_buffer(ab)?;
            Ok(JsValue::undefined())
        }),
    )?;

    realm.register_host_fn(
        "__ecmar_agent_monotonic_now",
        Box::new(move |_vm, _args| {
            let ms = start_instant.elapsed().as_secs_f64() * 1000.0;
            Ok(JsValue::from_f64(ms))
        }),
    )?;

    realm.register_host_fn(
        "__ecmar_agent_sleep",
        Box::new(|_vm, args| {
            let raw = args
                .first()
                .copied()
                .and_then(JsValue::as_number)
                .unwrap_or(0.0);
            let ms = if raw.is_finite() && raw > 0.0 {
                raw.min(MAX_AGENT_SLEEP_MS) as u64
            } else {
                0
            };
            if ms > 0 {
                std::thread::sleep(Duration::from_millis(ms));
            }
            Ok(JsValue::undefined())
        }),
    )?;

    let report_push = Rc::clone(&report_queue);
    realm.register_host_fn(
        "__ecmar_agent_report",
        Box::new(move |vm, args| {
            let val = args.first().copied().unwrap_or(JsValue::undefined());
            let msg = value_to_string(vm, val)?;
            report_push.borrow_mut().push_back(msg);
            Ok(JsValue::undefined())
        }),
    )?;

    let report_pop = Rc::clone(&report_queue);
    realm.register_host_fn(
        "__ecmar_agent_get_report",
        Box::new(move |vm, _args| {
            let next = report_pop.borrow_mut().pop_front();
            match next {
                Some(msg) => vm.heap.alloc_string(msg),
                None => Ok(JsValue::null()),
            }
        }),
    )?;

    let child_realms: Rc<RefCell<Vec<RealmId>>> = Rc::new(RefCell::new(Vec::new()));
    let realms_for_create = Rc::clone(&child_realms);
    realm.register_host_fn(
        "__ecmar_create_realm",
        Box::new(move |vm, _args| {
            let id = vm.create_realm()?;
            let global = vm.realm_global(id).unwrap_or_else(JsValue::undefined);
            let tok = {
                let mut list = realms_for_create.borrow_mut();
                let idx = list.len();
                list.push(id);
                idx as f64
            };
            let factory = vm
                .get_global("__ecmar_make_realm_262")
                .unwrap_or_else(JsValue::undefined);
            vm.call_value(factory, JsValue::undefined(), &[JsValue::from_f64(tok), global])
        }),
    )?;

    let realms_for_eval = Rc::clone(&child_realms);
    realm.register_host_fn(
        "__ecmar_realm_eval",
        Box::new(move |vm, args| {
            let tok = args
                .first()
                .copied()
                .and_then(JsValue::as_number)
                .unwrap_or(-1.0);
            let id = if tok >= 0.0 && tok.is_finite() {
                realms_for_eval.borrow().get(tok as usize).copied()
            } else {
                None
            };
            let Some(id) = id else {
                return Err(EcmaError::TypeError("Invalid realm handle".into()));
            };
            let src_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
            let src = value_to_string(vm, src_val)?;
            vm.eval_in_realm(id, &src)
        }),
    )?;

    let bootstrap = r#"
var __ecmar_done_called = false;
var __ecmar_done_error = undefined;
var __ecmar_agent_scripts = [];
var __ecmar_agent_receive_cb = null;

function __ecmar_schedule_timeout(callback, delay) {
  if (typeof callback !== "function") {
    return 0;
  }
  var ms = Number(delay);
  if (ms > 0) {
    __ecmar_agent_sleep(ms);
  }
  Promise.resolve().then(function() {
    callback();
  });
  return 0;
}

if (typeof globalThis.setTimeout === "undefined") {
  globalThis.setTimeout = __ecmar_schedule_timeout;
}

function __ecmar_make_realm_262(tok, glob) {
  return {
    global: glob,
    IsHTMLDDA: __ecmar_is_html_dda(),
    evalScript: function(src) {
      return __ecmar_realm_eval(tok, src);
    },
    gc: function() {
      return __ecmar_gc();
    },
    detachArrayBuffer: function(ab) {
      return __ecmar_detach_array_buffer(ab);
    },
    createRealm: function() {
      return __ecmar_create_realm();
    },
    agent: $262.agent
  };
}

function print(msg) {
  var s = String(msg);
  if (s === "Test262:AsyncTestComplete") {
    __ecmar_done_called = true;
    __ecmar_done_error = undefined;
  } else if (s.indexOf("Test262:AsyncTestFailure:") === 0) {
    __ecmar_done_called = true;
    __ecmar_done_error = s.slice("Test262:AsyncTestFailure:".length);
  }
}

var $262 = {
  global: globalThis,
  IsHTMLDDA: __ecmar_is_html_dda(),
  evalScript: function(src) {
    return __ecmar_eval_script(src);
  },
  gc: function() {
    return __ecmar_gc();
  },
  detachArrayBuffer: function(ab) {
    return __ecmar_detach_array_buffer(ab);
  },
  createRealm: function() {
    return __ecmar_create_realm();
  },
  agent: {
    start: function(script) {
      __ecmar_agent_scripts.push(String(script));
    },
    broadcast: function(sab, id) {
      var scripts = __ecmar_agent_scripts.splice(0, __ecmar_agent_scripts.length);
      for (var i = 0; i < scripts.length; i++) {
        var prevCb = __ecmar_agent_receive_cb;
        __ecmar_agent_receive_cb = null;
        __ecmar_eval_script(scripts[i]);
        var cb = __ecmar_agent_receive_cb;
        __ecmar_agent_receive_cb = prevCb;
        if (typeof cb === "function") {
          cb(sab, id);
        }
      }
    },
    receiveBroadcast: function(cb) {
      __ecmar_agent_receive_cb = cb;
    },
    report: function(msg) {
      return __ecmar_agent_report(msg);
    },
    getReport: function() {
      return __ecmar_agent_get_report();
    },
    sleep: function(ms) {
      return __ecmar_agent_sleep(ms);
    },
    monotonicNow: function() {
      return __ecmar_agent_monotonic_now();
    },
    leaving: function() {},
    setTimeout: typeof globalThis.setTimeout === "function"
      ? globalThis.setTimeout
      : __ecmar_schedule_timeout
  }
};
"#;
    realm.eval(bootstrap)?;
    Ok(())
}
