//! Regression tests for optimizing JIT loop control flow, OSR entry,
//! and cooperative interrupt/watchdog stops across all execution tiers.

use std::time::{Duration, Instant};

use ecmar::{EcmaError, EcmaResult, Realm, VmConfig};

#[cfg(feature = "jit")]
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "jit")]
struct NoOptGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Option<std::ffi::OsString>,
}

#[cfg(feature = "jit")]
impl NoOptGuard {
    fn enter(enable_noopt: bool) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("NOOPT");
        // SAFETY: serialized by ENV_LOCK within this integration test binary.
        unsafe {
            if enable_noopt {
                std::env::set_var("NOOPT", "1");
            } else {
                std::env::remove_var("NOOPT");
            }
        }
        Self { _lock: lock, prev }
    }
}

#[cfg(feature = "jit")]
impl Drop for NoOptGuard {
    fn drop(&mut self) {
        // SAFETY: serialized by ENV_LOCK held until `_lock` drops after this method.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var("NOOPT", v),
                None => std::env::remove_var("NOOPT"),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    make_cfg: fn() -> VmConfig,
    #[cfg(feature = "jit")]
    noopt_env: bool,
}

fn nojit_cfg() -> VmConfig {
    VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    }
}

fn eval_captured(mode: Mode, script: &str) -> EcmaResult<String> {
    #[cfg(feature = "jit")]
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let wrapped = format!(
        "var __cf_out = [];\n\
         var console = {{ log: function () {{\n\
             var parts = [];\n\
             for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));\n\
             __cf_out.push(parts.join(' '));\n\
         }} }};\n\
         {script}\n\
         __cf_out.join('\\n');"
    );
    let mut realm = Realm::with_config((mode.make_cfg)())?;
    let val = realm.eval(&wrapped)?;
    Ok(realm.format_value(val))
}

/// Exact port of `.agents/prep/39-repro/cf.mjs`.
struct CfGen {
    s: u32,
    l: usize,
}

impl CfGen {
    const VARS: [&'static str; 4] = ["a", "b", "c", "d"];
    const MASKS: [u8; 3] = [1, 3, 7];
    const OBJ_UPDATES: [&'static str; 3] = ["o.n||o", "o.n||O", "O"];

    fn new(seed: u32) -> Self {
        Self {
            s: seed.wrapping_mul(2_654_435_761).wrapping_add(12_345),
            l: 0,
        }
    }

    fn r(&mut self, n: usize) -> usize {
        self.s ^= self.s << 13;
        self.s ^= self.s >> 17;
        self.s ^= self.s << 5;
        (self.s as usize) % n
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        let idx = self.r(items.len());
        items[idx]
    }

    fn expr(&mut self) -> String {
        match self.r(9) {
            0 => self.pick(&Self::VARS).to_string(),
            1 => self.r(9).to_string(),
            2 => {
                let lhs = self.pick(&Self::VARS);
                let rhs = self.pick(&Self::VARS);
                format!("({lhs}+{rhs}|0)")
            }
            3 => {
                let lhs = self.pick(&Self::VARS);
                let rhs = self.r(5);
                format!("({lhs}-{rhs}|0)")
            }
            4 => {
                let lhs = self.pick(&Self::VARS);
                let mask = self.pick(&Self::MASKS);
                format!("({lhs}&{mask})")
            }
            5 => "o.x".to_string(),
            6 => "o.y".to_string(),
            7 => {
                let idx = self.pick(&Self::VARS);
                format!("u[{idx}&7]")
            }
            _ => {
                let lhs = self.pick(&Self::VARS);
                format!("({lhs}*3|0)")
            }
        }
    }

    fn cond(&mut self) -> String {
        match self.r(7) {
            0 => {
                let a = self.expr();
                let b = self.expr();
                format!("{a}<{b}")
            }
            1 => {
                let a = self.expr();
                let b = self.expr();
                format!("{a}!=={b}")
            }
            2 => self.expr(),
            3 => {
                let a = self.expr();
                let b = self.expr();
                let c = self.expr();
                format!("({a}<{b}&&{c})")
            }
            4 => {
                let a = self.expr();
                let b = self.expr();
                let n = self.r(5);
                format!("({a}||{b}>{n})")
            }
            5 => {
                let a = self.expr();
                format!("!({a}&1)")
            }
            _ => {
                let n = self.r(6);
                format!("o&&o.x!=={n}")
            }
        }
    }

    fn stm(&mut self, d: usize, inl: bool) -> String {
        let k = self.r(if d > 2 { 6 } else { 12 });
        if k < 4 {
            let v = self.pick(&Self::VARS);
            let e = self.expr();
            return format!("{v}={e};");
        }
        match k {
            4 => {
                let u = self.pick(&Self::OBJ_UPDATES);
                format!("o={u};")
            }
            5 => {
                if inl {
                    let c0 = self.cond();
                    let c1 = self.cond();
                    let c2 = self.cond();
                    let opts = [
                        format!("if({c0})break;"),
                        format!("if({c1})continue;"),
                        format!("if({c2})return a+b|0;"),
                    ];
                    let idx = self.r(opts.len());
                    opts[idx].clone()
                } else {
                    let v = self.pick(&Self::VARS);
                    let e = self.expr();
                    format!("u[{v}&7]={e};")
                }
            }
            6 => {
                let c = self.cond();
                let t = self.block(d + 1, inl);
                let f = self.block(d + 1, inl);
                format!("if({c}){{{t}}}else{{{f}}}")
            }
            7 => {
                let c = self.cond();
                let b = self.block(d + 1, true);
                format!("while(--g>0&&{c}){{{b}}}")
            }
            8 => {
                let b = self.block(d + 1, true);
                let c = self.cond();
                format!("do{{{b}}}while(--g>0&&{c});")
            }
            9 => {
                let v = format!("i{}", self.l);
                self.l += 1;
                let limit = 2 + self.r(9);
                let b = self.block(d + 1, true);
                let lhs = self.pick(&Self::VARS);
                let rhs = self.pick(&Self::VARS);
                format!("for(let {v}=0;{v}<{limit}&&--g>0;{v}++){{{b}{lhs}={rhs}+{v}|0;}}")
            }
            10 => {
                let b = self.block(d + 1, inl);
                format!("try{{{b}}}catch(e){{c=1}}")
            }
            _ => {
                let v = self.pick(&Self::VARS);
                let b0 = self.block(d + 1, false);
                let b1 = self.block(d + 1, false);
                let bd = self.block(d + 1, false);
                format!("switch({v}&3){{case 0:{b0}case 1:{b1}break;default:{bd}}}")
            }
        }
    }

    fn block(&mut self, d: usize, inl: bool) -> String {
        let count = 1 + self.r(3);
        let mut out = String::new();
        for _ in 0..count {
            out.push_str(&self.stm(d, inl));
        }
        out
    }

    fn top_loop(&mut self) -> String {
        match self.r(3) {
            0 => {
                let c = self.cond();
                let b = self.block(1, true);
                format!("while(--g>0&&{c}){{{b}}}")
            }
            1 => {
                let b = self.block(1, true);
                let c = self.cond();
                format!("do{{{b}}}while(--g>0&&{c});")
            }
            _ => {
                let c = self.cond();
                let b = self.block(1, true);
                format!("for(;--g>0&&{c};){{{b}}}")
            }
        }
    }

    fn generate(seed: u32, pre: bool) -> String {
        let mut g = Self::new(seed);
        let mut out = String::from("var O={x:1,y:2,n:{x:5,y:0,z:1,n:{y:3,x:4,n:null}}},H=0;\n");
        let prefix = if pre { "let q=0;" } else { "" };
        for i in 0..4 {
            let lp = g.top_loop();
            let tail = g.block(1, false);
            out.push_str(&format!(
                "function f{i}(a,b,c,d,o,u,g){{{prefix}{lp}{tail}return (a^b*3^c*5^d*7^g*11^o.x)|0}}\n"
            ));
        }
        out.push_str(
            "var u=[3,1,4,1,5,9,2,6];\
             for(var i=0;i<900;i++){\
             var r=[f0,f1,f2,f3][i&3](i%7,i%11,i%5,i%3,O,u,40);\
             H=(H*31+r)|0;\
             for(var j=0;j<8;j++)u[j]=(u[j]+j)&15}\n\
             console.log(H,u.join());",
        );
        out
    }
}

fn run_cf_seeds(pre: bool) {
    let interp = Mode {
        name: "interp",
        make_cfg: nojit_cfg,
        #[cfg(feature = "jit")]
        noopt_env: false,
    };

    #[allow(unused_mut)]
    let mut jit_modes: Vec<Mode> = Vec::new();
    #[cfg(feature = "jit")]
    {
        jit_modes.push(Mode {
            name: "sync_default",
            make_cfg: || VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        jit_modes.push(Mode {
            name: "nobase_hot8_sync",
            make_cfg: || VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
    }

    // Fixed seeds covering loops starting at pc 0, nested loops, try/catch, switch,
    // and preheader edge-splitting regressions (300, 345, 370, 426).
    for seed in [1, 2, 3, 4, 300, 345, 370, 426] {
        let src = CfGen::generate(seed, pre);
        let expected = eval_captured(interp, &src);
        assert!(
            expected.is_ok(),
            "interpreter failed for seed={seed} pre={pre}: {expected:?}"
        );
        for &mode in &jit_modes {
            let got = eval_captured(mode, &src);
            assert_eq!(
                got, expected,
                "mismatch in mode {} for seed={seed} pre={pre}",
                mode.name
            );
        }
    }
}

#[test]
fn cf_seeds_no_pre_match_interpreter() {
    run_cf_seeds(false);
}

#[test]
fn cf_seeds_with_pre_match_interpreter() {
    run_cf_seeds(true);
}

#[test]
fn part_a_loop_regressions() {
    let cases: [(&str, &str); 5] = [
        (
            "while_countdown",
            "function f(n){while(n>0)n--;return n}\n\
             var s=0;for(var i=0;i<200;i++)s+=f(i%17);\n\
             console.log(s);",
        ),
        (
            "while_chain_walk",
            "function walk(e){while(e)e=e.r;return e===null?1:0}\n\
             var n={r:null};for(var i=0;i<10;i++)n={r:n};\n\
             var s=0;for(var j=0;j<200;j++)s+=walk(n);\n\
             console.log(s);",
        ),
        (
            "dowhile_return_tag",
            "function find(e){do{e=e.return}while(e&&5!==e.tag);return e?e.tag:-1}\n\
             var a={tag:5,return:null},b={tag:3,return:a},c={tag:1,return:b};\n\
             var d={tag:2,return:null},e0={tag:4,return:d};\n\
             var s=0;for(var i=0;i<200;i++)s+=find(i&1?c:e0);\n\
             console.log(s);",
        ),
        (
            "inline_loop_callee",
            "var s=0;\n\
             function f(n){while(n>3)n-=3;return n}\n\
             function h(a){var t=0;for(var j=0;j<20;j++)t+=f(j);return t}\n\
             for(var i=0;i<3000;i++)s+=h(i);\n\
             console.log(s);",
        ),
        (
            "osr_at_pc0",
            "var i=0;\n\
             while(i<100000){i++}\n\
             console.log(i);",
        ),
    ];

    let interp = Mode {
        name: "interp",
        make_cfg: nojit_cfg,
        #[cfg(feature = "jit")]
        noopt_env: false,
    };

    #[allow(unused_mut, clippy::useless_vec)]
    let mut modes = vec![interp];
    #[cfg(feature = "jit")]
    {
        modes.push(Mode {
            name: "baseline",
            make_cfg: || VmConfig {
                sync_jit: true,
                baseline_threshold: 1,
                hot_threshold: u32::MAX,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        modes.push(Mode {
            name: "noopt",
            make_cfg: || VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: true,
        });
        modes.push(Mode {
            name: "sync_default",
            make_cfg: || VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
        modes.push(Mode {
            name: "nobase_hot8_sync",
            make_cfg: || VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 8,
                ..VmConfig::default()
            },
            noopt_env: false,
        });
    }

    for (name, src) in cases {
        let expected = eval_captured(interp, src);
        assert!(
            expected.is_ok(),
            "interpreter failed for {name}: {expected:?}"
        );
        for &mode in &modes[1..] {
            let got = eval_captured(mode, src);
            assert_eq!(got, expected, "mismatch in mode {} for {name}", mode.name);
        }
    }
}

fn assert_interrupt_stops(mode: Mode, script: &str, sleep_ms: u64, max_ms: u64) {
    #[cfg(feature = "jit")]
    let _guard = NoOptGuard::enter(mode.noopt_env);
    let realm_res = Realm::with_config((mode.make_cfg)());
    assert!(
        realm_res.is_ok(),
        "Realm::with_config failed for {}: {realm_res:?}",
        mode.name
    );
    let Ok(mut realm) = realm_res else {
        return;
    };
    let handle = realm.stop_handle();
    let turn = realm.begin_turn();
    let start = Instant::now();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(sleep_ms));
        assert!(handle.request_stop(turn));
    });
    let res = realm.eval(script);
    let elapsed = start.elapsed();
    let _ = stopper.join();
    assert_eq!(
        res,
        Err(EcmaError::Timeout),
        "mode {} did not return Timeout (got {res:?})",
        mode.name
    );
    assert!(
        elapsed < Duration::from_millis(max_ms),
        "mode {} took too long to stop: {elapsed:?} >= {max_ms}ms",
        mode.name
    );
}

#[test]
fn infinite_loop_stops_on_interrupt_all_tiers() {
    let interp = Mode {
        name: "interp",
        make_cfg: nojit_cfg,
        #[cfg(feature = "jit")]
        noopt_env: false,
    };
    #[allow(unused_mut, clippy::useless_vec)]
    let mut modes = vec![(interp, "while(true){}")];
    #[cfg(feature = "jit")]
    {
        modes.push((
            Mode {
                name: "baseline",
                make_cfg: || VmConfig {
                    sync_jit: true,
                    baseline_threshold: 1,
                    hot_threshold: u32::MAX,
                    ..VmConfig::default()
                },
                noopt_env: false,
            },
            "function spin(f){while(f){}} spin(false); spin(false); spin(true);",
        ));
        modes.push((
            Mode {
                name: "noopt",
                make_cfg: || VmConfig {
                    sync_jit: true,
                    baseline_threshold: u32::MAX,
                    hot_threshold: 1,
                    ..VmConfig::default()
                },
                noopt_env: true,
            },
            "function spin(f){while(f){}} spin(false); spin(false); spin(true);",
        ));
        modes.push((
            Mode {
                name: "opt",
                make_cfg: || VmConfig {
                    sync_jit: true,
                    baseline_threshold: u32::MAX,
                    hot_threshold: 1,
                    ..VmConfig::default()
                },
                noopt_env: false,
            },
            "function spin(f){while(f){}} spin(false); spin(false); spin(true);",
        ));
        modes.push((
            Mode {
                name: "opt_osr",
                make_cfg: || VmConfig {
                    sync_jit: true,
                    baseline_threshold: u32::MAX,
                    hot_threshold: 1,
                    ..VmConfig::default()
                },
                noopt_env: false,
            },
            "while(true){}",
        ));
    }

    for (mode, script) in modes {
        assert_interrupt_stops(mode, script, 15, 100);
    }
}

#[cfg(feature = "jit")]
#[test]
fn infinite_loop_stops_on_watchdog_timeout() {
    let mode = Mode {
        name: "opt_watchdog",
        make_cfg: || VmConfig {
            sync_jit: true,
            baseline_threshold: u32::MAX,
            hot_threshold: 1,
            ..VmConfig::default()
        },
        noopt_env: false,
    };
    assert_interrupt_stops(
        mode,
        "function spin(f){while(f){}} spin(false); spin(false); spin(true);",
        30,
        150,
    );
}
