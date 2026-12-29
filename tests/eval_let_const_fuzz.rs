//! Regression tests for `let`/`const` scoping, TDZ, `with`, `switch`, and direct `eval`,
//! plus a deterministic differential fuzzer ported from `ev.mjs`.

#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use ecmar::{Realm, VmConfig};

fn nojit_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: u32::MAX,
        ..VmConfig::default()
    }
}

#[cfg(feature = "jit")]
fn hot_sync_cfg() -> VmConfig {
    VmConfig {
        hot_threshold: 8,
        sync_jit: true,
        ..VmConfig::default()
    }
}

#[cfg(feature = "jit")]
fn nobase_hot_sync_cfg() -> VmConfig {
    VmConfig {
        baseline_threshold: u32::MAX,
        hot_threshold: 8,
        sync_jit: true,
        ..VmConfig::default()
    }
}

fn eval_to_string(src: &str, cfg: VmConfig, label: &str) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm init");
    let val = realm
        .eval(src)
        .unwrap_or_else(|e| panic!("{label} failed: {e:?}\nsource:\n{src}"));
    realm.format_value(val)
}

fn assert_matches_all_modes(src: &str, expected: &str) {
    let interp = eval_to_string(src, nojit_cfg(), "NOJIT");
    assert_eq!(interp, expected, "NOJIT mismatch for:\n{src}");

    #[cfg(feature = "jit")]
    {
        let hot = eval_to_string(src, hot_sync_cfg(), "HOT=8 SYNC=1");
        assert_eq!(hot, expected, "HOT=8 SYNC=1 mismatch for:\n{src}");

        let nobase = eval_to_string(src, nobase_hot_sync_cfg(), "NOBASE=1 HOT=8 SYNC=1");
        assert_eq!(
            nobase, expected,
            "NOBASE=1 HOT=8 SYNC=1 mismatch for:\n{src}"
        );
    }
}

#[test]
fn wi_with_inner_let_const_shadows_object() {
    let src = r#"
        function runCase(fn) {
            var r;
            try { r = fn(); } catch (e) { r = "ERR"; }
            return String(r);
        }
        var cases = [
            ["plain-read", function () { with ({ b: 3 }) { { const b = 6; return b; } } }],
            ["plain-read-if", function () { with ({ b: 3 }) { if (1) { { const b = 6; return b; } } } }],
            ["let", function () { with ({ b: 3 }) { { let b = 6; return b; } } }],
            ["tdz-read", function () { with ({ b: 3 }) { { return b; const b = 6; } } }],
            ["tdz-write", function () { with ({ b: 3 }) { { b = 1; const b = 6; } } }],
            ["const-write", function () { with ({ b: 3 }) { { const b = 6; b = 1; } } }],
            ["ev-tdz", function () { with ({ b: 3 }) { { return eval("b"); const b = 6; } } }],
            ["ev-other", function () { var z = 1; with ({ d: 8 }) { { eval("z=d"); const d = 5; } } return z; }],
            ["param-shadowed-const", function (p) { with ({ p: 3 }) { { const p = 6; return p; } } }],
            ["param-shadowed-let", function (p) { with ({ p: 3 }) { { let p = 6; return p; } } }],
            ["param-tdz-read", function (p) { with ({ p: 3 }) { { return p; const p = 6; } } }],
            ["param-visible", function (p) { with ({ b: 3 }) { return p; } }],
            ["param-with-overrides", function (p) { with ({ p: 3 }) { return p; } }],
            ["param-eval-write", function (p) { with ({ b: 3 }) { { eval("p=7"); const b = 5; } } return p; }],
            ["nested-closure-param", function () { with ({ a: 4 }) { return (a => (() => a)())(8); } }],
            ["nested-closure-eval", function () { with ({ a: 4 }) { return (a => (() => eval("a"))())(8); } }],
        ];
        var out = [];
        for (var iter = 0; iter < 16; iter++) {
            out = [];
            for (var i = 0; i < cases.length; i++) {
                var name = cases[i][0];
                var fn = cases[i][1];
                out.push(name + "=" + runCase(function () { return fn(9); }));
            }
        }
        out.join(",");
    "#;
    let expected = [
        "plain-read=6",
        "plain-read-if=6",
        "let=6",
        "tdz-read=ERR",
        "tdz-write=ERR",
        "const-write=ERR",
        "ev-tdz=ERR",
        "ev-other=ERR",
        "param-shadowed-const=6",
        "param-shadowed-let=6",
        "param-tdz-read=ERR",
        "param-visible=9",
        "param-with-overrides=3",
        "param-eval-write=7",
        "nested-closure-param=8",
        "nested-closure-eval=8",
    ]
    .join(",");
    assert_matches_all_modes(src, &expected);
}

#[test]
fn tdz_early_write_to_const_throws_reference_error() {
    let src = r#"
        function runAll() {
            var out = [];
            {
                const f = () => { x = 1; };
                try { f(); out.push("NOERR"); } catch (e) { out.push(e.name); }
                const x = 2;
            }
            {
                const f = () => { x += 1; };
                try { f(); out.push("NOERR"); } catch (e) { out.push(e.name); }
                const x = 2;
            }
            {
                const f = () => { ++x; };
                try { f(); out.push("NOERR"); } catch (e) { out.push(e.name); }
                const x = 2;
            }
            try {
                { x = 1; const x = 2; }
                out.push("NOERR");
            } catch (e) {
                out.push(e.name);
            }
            try {
                { x += 1; const x = 2; }
                out.push("NOERR");
            } catch (e) {
                out.push(e.name);
            }
            try {
                { ++x; const x = 2; }
                out.push("NOERR");
            } catch (e) {
                out.push(e.name);
            }
            try {
                { x; let x = 2; }
                out.push("NOERR");
            } catch (e) {
                out.push(e.name);
            }
            try {
                { x = 1; let x = 2; }
                out.push("NOERR");
            } catch (e) {
                out.push(e.name);
            }
            return out.join(",");
        }
        var res = "";
        for (var i = 0; i < 16; i++) {
            res = runAll();
        }
        res;
    "#;
    let expected = [
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
        "ReferenceError",
    ]
    .join(",");
    assert_matches_all_modes(src, &expected);
}

#[test]
fn sw_skipped_let_in_switch_throws_reference_error() {
    let src = r#"
        function runCase(fn) {
            var r;
            try { r = fn(); } catch (e) { r = e.name; }
            return String(r);
        }
        function swPlain(p) { switch (p) { case 6: let s = 5; default: return s; } }
        function swClosure(p) { switch (p) { case 6: let s = 5; default: return (() => s)(); } }
        function swEval(p) { switch (p) { case 6: let s = 5; default: return eval("s"); } }
        function swTypeof(p) { switch (p) { case 6: let s = 5; default: return typeof s; } }
        function blockClosure(p) { { let g = () => s; let r = g(); let s = 1; return r; } }

        var out = [];
        for (var iter = 0; iter < 16; iter++) {
            out = [
                "plain=" + runCase(() => swPlain(1)),
                "closure=" + runCase(() => swClosure(1)),
                "eval=" + runCase(() => swEval(1)),
                "typeof=" + runCase(() => swTypeof(1)),
                "block=" + runCase(() => blockClosure(1)),
                "plain-hit=" + runCase(() => swPlain(6)),
                "closure-hit=" + runCase(() => swClosure(6)),
                "eval-hit=" + runCase(() => swEval(6)),
                "typeof-hit=" + runCase(() => swTypeof(6)),
            ];
        }
        out.join(",");
    "#;
    let expected = [
        "plain=ReferenceError",
        "closure=ReferenceError",
        "eval=ReferenceError",
        "typeof=ReferenceError",
        "block=ReferenceError",
        "plain-hit=5",
        "closure-hit=5",
        "eval-hit=5",
        "typeof-hit=number",
    ]
    .join(",");
    assert_matches_all_modes(src, &expected);
}

// ---------------------------------------------------------------------------
// Exact Rust port of ev.mjs random program generator (nested scopes + eval)
// ---------------------------------------------------------------------------

const NAMES: [&str; 4] = ["a", "b", "c", "d"];

fn js_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct EvGen {
    s: u32,
    id: usize,
    strict: bool,
}

impl EvGen {
    fn new(seed: u32) -> Self {
        Self {
            s: seed.wrapping_mul(2_654_435_761),
            id: 0,
            strict: false,
        }
    }

    fn r(&mut self, n: u32) -> u32 {
        let mut s = self.s;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.s = s;
        s % n
    }

    fn ex(&mut self, d: i32) -> String {
        match self.r(if d > 0 { 9 } else { 4 }) {
            0 | 3 => NAMES[self.r(4) as usize].to_owned(),
            1 => self.r(9).to_string(),
            2 => format!("({}+{})", NAMES[self.r(4) as usize], self.r(5)),
            4 => format!("eval({})", js_string_literal(&self.ex(d - 1))),
            5 => format!("(()=>{})()", self.ex(d - 1)),
            6 => {
                let inner = format!("(()=>{})", self.ex(d - 1));
                format!("eval({})()", js_string_literal(&inner))
            }
            7 => format!("(typeof {})", NAMES[self.r(4) as usize]),
            _ => format!("({}+{})", self.ex(d - 1), self.ex(d - 1)),
        }
    }

    fn st(&mut self, d: i32, strict: bool) -> String {
        let n = NAMES[self.r(4) as usize];
        match self.r(if d > 0 { 13 } else { 4 }) {
            0 => format!("{n}={};", self.ex(1)),
            1 => format!("L.push({});", self.ex(2)),
            2 => {
                let inner = format!("{n}={}", self.ex(1));
                format!("eval({});", js_string_literal(&inner))
            }
            3 => format!("L.push(eval({}));", js_string_literal(&self.ex(2))),
            4 => format!("{{let {n}={};{}}}", self.r(9), self.bl(d - 1)),
            5 => format!(
                "{{{}const {n}={};{}}}",
                self.bl(d - 1),
                self.r(9),
                self.bl(d - 1)
            ),
            6 => format!("for(let {n}=0,k=0;k<3;k++){{{}}}", self.bl(d - 1)),
            7 => format!(
                "try{{{}}}catch({n}){{{n}={n}&&{n}.name||{n};{}}}",
                self.bl(d - 1),
                self.bl(d - 1)
            ),
            8 => {
                let f = format!("f{}", self.id);
                self.id += 1;
                format!(
                    "function {f}({n}){{{}return {}}}L.push({f}({}));",
                    self.bl(d - 1),
                    self.ex(1),
                    self.r(9)
                )
            }
            9 => format!(
                "L.push(({n}=>{{{}return {}}})({}));",
                self.bl(d - 1),
                self.ex(1),
                self.r(9)
            ),
            10 => {
                if strict {
                    String::new()
                } else {
                    format!("with({{{n}:{}}}){{{}}}", self.r(9), self.bl(d - 1))
                }
            }
            11 => {
                let inner = format!("{{let {n}={};{}}}", self.r(9), self.bl(d - 1));
                format!("eval({});", js_string_literal(&inner))
            }
            _ => format!("if({}){{{}}}", self.ex(1), self.bl(d - 1)),
        }
    }

    fn bl(&mut self, d: i32) -> String {
        let mut o = String::new();
        let count = self.r(3) + 1;
        for _ in 0..count {
            let stmt = self.st(d, self.strict);
            if stmt.starts_with("let") || stmt.starts_with("const") {
                o.push_str(&format!("{{{stmt}}}catch(e){{L.push(e.name||e)}}"));
            } else {
                o.push_str(&format!("try{{{stmt}}}catch(e){{L.push(e.name||e)}}"));
            }
        }
        o
    }

    fn generate(&mut self) -> String {
        let mut o = String::from(
            "var L=[],__O=[];function ow(x){return typeof x==\"function\"?\"fn\":String(x)}\n",
        );
        for i in 0..4 {
            self.strict = self.r(3) == 0;
            let strict_dir = if self.strict { "\"use strict\";" } else { "" };
            let body = self.bl(3);
            o.push_str(&format!(
                "function m{i}(a,b){{{strict_dir}var c=1;let d=2;{body}L.push([a,b,c,d].map(ow).join())}}\n"
            ));
        }
        o.push_str(
            "for(var q=0;q<25;q++){for(const m of [m0,m1,m2,m3]){L=[];try{m(q%5,q%3)}catch(e){L.push(\"T\"+e.name)}if(q%6==0||q==24)__O.push(L.map(ow).join().slice(0,400))}}__O.join(\"\\n\");",
        );
        o
    }
}

#[test]
fn ev_mjs_fuzz_seeds() {
    const SEEDS: [u32; 8] = [1, 2, 3, 7, 13, 42, 99, 150];
    for seed in SEEDS {
        let src = EvGen::new(seed).generate();
        let interp = eval_to_string(&src, nojit_cfg(), &format!("seed={seed} NOJIT"));
        assert!(!interp.is_empty(), "seed={seed}: empty output");

        #[cfg(not(feature = "jit"))]
        {
            let repeat = eval_to_string(&src, nojit_cfg(), &format!("seed={seed} NOJIT repeat"));
            assert_eq!(repeat, interp, "seed={seed}: nondeterministic NOJIT output");
        }

        #[cfg(feature = "jit")]
        {
            let hot = eval_to_string(&src, hot_sync_cfg(), &format!("seed={seed} HOT=8 SYNC=1"));
            assert_eq!(hot, interp, "seed={seed}: HOT=8 SYNC=1 mismatch vs NOJIT");

            let nobase = eval_to_string(
                &src,
                nobase_hot_sync_cfg(),
                &format!("seed={seed} NOBASE=1 HOT=8 SYNC=1"),
            );
            assert_eq!(
                nobase, interp,
                "seed={seed}: NOBASE=1 HOT=8 SYNC=1 mismatch vs NOJIT"
            );
        }
    }
}

#[test]
fn nested_with_respects_intermediate_lexical_binding() {
    assert_matches_all_modes(
        r#"
        try {
            with ({ a: 6 }) {
                {
                    with ({ c: 7 }) {
                        a = a;
                    }
                    const a = 4;
                }
            }
            "no error";
        } catch (e) {
            e.name;
        }
        "#,
        "ReferenceError",
    );

    assert_matches_all_modes(
        r#"
        (function () {
            with ({ a: 6 }) {
                {
                    const a = 4;
                    with ({ c: 7 }) {
                        return a;
                    }
                }
            }
        })();
        "#,
        "4",
    );

    assert_matches_all_modes(
        r#"
        try {
            with ({ a: 7 }) {
                {
                    with ({ b: 2 }) {
                        eval('eval("a")');
                    }
                    const a = 0;
                }
            }
            "no error";
        } catch (e) {
            e.name;
        }
        "#,
        "ReferenceError",
    );
}
