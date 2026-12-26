//! Plan 25 Item D1 & D6 tests: `super` call resolution/inlining with prototype
//! mutation invalidation, and inline TypedArray stores (including `f64` values
//! such as `>= 2^31` `>>> 0`, negative numbers, `NaN`, `Infinity`, and
//! out-of-bounds indices) across all element kinds.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{Realm, VmConfig};

fn eval_formatted(source: &str, cfg: VmConfig, enable_jit: bool) -> String {
    let mut realm = Realm::with_config(cfg).expect("realm creation failed");
    #[cfg(feature = "jit")]
    realm.set_jit_enabled(enable_jit);
    #[cfg(not(feature = "jit"))]
    let _ = enable_jit;
    let val = realm.eval(source).expect("script eval failed");
    realm.format_value(val)
}

#[test]
fn super_call_inlining_1_and_3_classes_correctness_and_proto_mutation() {
    let script = r#"
        class A {
            constructor(x) {
                this.x = x;
            }
            area() {
                return this.x * this.x;
            }
        }
        class B extends A {
            area() {
                return super.area() + this.x;
            }
        }
        class C extends B {
            area() {
                return super.area() + 2;
            }
        }
        class D extends C {
            area() {
                return super.area() + 3;
            }
        }

        function runOne(b, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum = (sum + b.area()) | 0;
            }
            return sum;
        }

        function runPoly(list, n) {
            let sum = 0;
            const len = list.length;
            for (let i = 0; i < n; i++) {
                sum = (sum + list[i % len].area()) | 0;
            }
            return sum;
        }

        const b = new B(5);
        const list = [new B(3), new C(4), new D(5)];
        const before1 = runOne(b, 400);
        const before3 = runPoly(list, 600);

        // Mutate base prototype method mid-run; validity-cell guard must deopt
        // and subsequent calls must observe the new method.
        A.prototype.area = function () {
            return this.x * 10 + 1;
        };

        const after1 = runOne(b, 400);
        const after3 = runPoly(list, 600);

        [before1, before3, after1, after3].join(",");
    "#;

    let expected = eval_formatted(script, VmConfig::default(), false);
    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let actual = eval_formatted(script, cfg, true);
    assert_eq!(actual, expected);
}

#[test]
fn typed_array_u32_f64_store_inline_all_kinds() {
    let script = r#"
        function fillAndCheck(arr, vals) {
            const n = vals.length;
            for (let r = 0; r < 200; r++) {
                for (let i = 0; i < n; i++) {
                    arr[i] = vals[i];
                }
                // Out-of-bounds stores must be ignored without corrupting data.
                arr[n] = 12345;
                arr[-1] = 67890;
            }
            const out = [];
            for (let i = 0; i < arr.length; i++) {
                const v = arr[i];
                out.push(Number.isNaN(v) ? "NaN" : String(v));
            }
            return out.join(",");
        }

        const vals = [
            0,
            42,
            -1,
            -1.9,
            1.7,
            255,
            256,
            32767,
            -32768,
            65535,
            65536,
            2147483647,
            -2147483648,
            ((0x80000001) >>> 0),
            ((0xffffffff) >>> 0),
            4294967296.0,
            4294967295.9,
            (((0x98765432 >>> 0) + (0xabcdef01 >>> 0)) >>> 0),
            NaN,
            Infinity,
            -Infinity,
        ];

        const n = vals.length;
        const results = [
            "u32:" + fillAndCheck(new Uint32Array(n), vals),
            "i32:" + fillAndCheck(new Int32Array(n), vals),
            "u8:" + fillAndCheck(new Uint8Array(n), vals),
            "i8:" + fillAndCheck(new Int8Array(n), vals),
            "u16:" + fillAndCheck(new Uint16Array(n), vals),
            "i16:" + fillAndCheck(new Int16Array(n), vals),
            "u8c:" + fillAndCheck(new Uint8ClampedArray(n), vals),
            "f32:" + fillAndCheck(new Float32Array(n), vals),
            "f64:" + fillAndCheck(new Float64Array(n), vals),
        ];

        // Hot SHA-256-like Uint32Array recurrence producing f64 sums >= 2^31 and >= 2^32.
        const w = new Uint32Array(64);
        for (let i = 0; i < 16; i++) {
            w[i] = ((i + 1) * 0x9e3779b1) >>> 0;
        }
        for (let r = 0; r < 100; r++) {
            for (let i = 16; i < 64; i++) {
                const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
                const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
                // Intentionally omit >>> 0 on the outer sum to store f64 > 2^32 directly.
                w[i] = (s0 >>> 0) + w[i - 16] + (s1 >>> 0) + w[i - 7];
            }
        }
        let acc = 0;
        for (let i = 0; i < 64; i++) {
            acc = (acc ^ w[i]) >>> 0;
        }
        results.push("sha:" + acc);
        results.join("|");
    "#;

    let expected = eval_formatted(script, VmConfig::default(), false);
    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let actual = eval_formatted(script, cfg, true);
    assert_eq!(actual, expected);
}
