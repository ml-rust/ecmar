//! Plan 24 — Inline string constants & equality, all-kind TypedArray stores,
//! dense array holes, growth-by-one, and 2D arrays-of-arrays across GC.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

fn eval_with_configs(src: &str) -> EcmaResult<String> {
    let configs = [
        (
            "nojit",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
        ),
        (
            "sync",
            VmConfig {
                sync_jit: true,
                hot_threshold: 20,
                baseline_threshold: 5,
                jit_loop_free_threshold: 20,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
    ];

    let mut expected: Option<String> = None;
    for (name, cfg) in configs {
        let mut realm = Realm::with_config(cfg)?;
        let val = realm.eval(src)?;
        let formatted = realm.format_value(val);
        match &expected {
            None => expected = Some(formatted),
            Some(exp) => assert_eq!(&formatted, exp, "mismatch in config {name}"),
        }
    }
    Ok(expected.unwrap_or_default())
}

#[test]
fn string_const_and_strict_eq_inline() -> EcmaResult<()> {
    let src = r#"
(function() {
  function classify(op) {
    if (op === "+") return 1;
    if (op === "-") return 2;
    if (op === "*") return 3;
    if (op === "%") return 4;
    if (op === "(") return 5;
    if (op === ")") return 6;
    if (op === "") return 7;
    if (op === "ab") return 8;
    if (op === "num") return 9;
    if (op === "name") return 10;
    if (op === "hello") return 11;
    if (op === "abcdef") return 12;
    if (op === "abcdefg") return 13;
    if (op === "abcdefgh") return 14;
    if (op === "longer_than_eight") return 15;
    if (op === "café") return 16;
    if (op === "日本語") return 17;
    if (op === "\uD800") return 18;
    return -1;
  }

  function notEq(a, b) {
    return a !== b ? 1 : 0;
  }

  var ops = [
    "+" + "",
    "-" + "",
    "*" + "",
    "%" + "",
    "(" + "",
    ")" + "",
    "",
    "a" + "b",
    "nu" + "m",
    "na" + "me",
    "hel" + "lo",
    "abc" + "def",
    "abcd" + "efg",
    "abcd" + "efgh",
    "longer_than_" + "eight",
    "ca" + "fé",
    "日本" + "語",
    "\uD800" + "",
    "\uD801" + "",
    "ax"
  ];

  var sum = 0;
  for (var iter = 0; iter < 80; iter++) {
    for (var i = 0; i < ops.length; i++) {
      var s = ops[i];
      sum += classify(s);
      sum += classify(s + "");
      sum += notEq(s, "num");
      sum += notEq(s, s);
      if (s === "name") sum += 100;
      if (s !== "name") sum += 1;
    }
    var rope = "longer_";
    rope += "than_";
    rope += "eight";
    sum += classify(rope);
    if (rope === "longer_than_eight") sum += 2;
    if (rope !== "longer_than_eight") sum += 1000;
    if ("\uD800" === "\uD801") sum += 10000;
    if ("\uD800" !== "\uD801") sum += 3;
    if ("ab" === "ac") sum += 10000;
    if ("abc" === "abd") sum += 10000;
    if ("abcde" === "abcdf") sum += 10000;
    if ("abcdef" === "abcdez") sum += 10000;
    if ("abcdefg" === "abcdefz") sum += 10000;
    if ("abcdefgh" === "abcdefgz") sum += 10000;
  }
  return sum;
})()
"#;
    let res = eval_with_configs(src)?;
    assert_ne!(res, "NaN");
    Ok(())
}

#[test]
fn string_const_survives_gc() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: true,
        hot_threshold: 10,
        baseline_threshold: 5,
        jit_loop_free_threshold: 10,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
function tokenKind(tok) {
  if (tok === "num") return 1;
  if (tok === "name") return 2;
  if (tok === "return") return 3;
  if (tok === "+") return 4;
  return 0;
}
var acc = 0;
for (var i = 0; i < 60; i++) {
  acc += tokenKind("num") + tokenKind("name") + tokenKind("return") + tokenKind("+");
}
"#,
    )?;
    realm.collect_garbage();
    let v1 = realm.eval(
        r#"
(function() {
  var a = [];
  for (var i = 0; i < 200; i++) a.push({ x: i, s: "s" + i });
  var acc = 0;
  for (var j = 0; j < 60; j++) {
    acc += tokenKind("nu" + "m") + tokenKind("na" + "me") + tokenKind("ret" + "urn") + tokenKind("+" + "");
  }
  return acc;
})()
"#,
    )?;
    assert_eq!(realm.format_value(v1), "600");
    realm.collect_garbage();
    let v2 = realm
        .eval(r#"tokenKind("num") + tokenKind("name") + tokenKind("return") + tokenKind("+")"#)?;
    assert_eq!(realm.format_value(v2), "10");
    Ok(())
}

#[test]
fn typed_array_all_kinds_inline_stores() -> EcmaResult<()> {
    let src = r#"
(function() {
  var i8 = new Int8Array(64);
  var u8 = new Uint8Array(64);
  var u8c = new Uint8ClampedArray(64);
  var i16 = new Int16Array(64);
  var u16 = new Uint16Array(64);
  var i32 = new Int32Array(64);
  var u32 = new Uint32Array(64);
  var f32 = new Float32Array(64);
  var f64 = new Float64Array(64);

  for (var iter = 0; iter < 50; iter++) {
    for (var i = 0; i < 64; i++) {
      i8[i] = i - 32;
      u8[i] = (i * 7 + iter) & 255;
      u8c[i] = i * 6 - 50;
      i16[i] = (i - 32) * 1000;
      u16[i] = i * 1000;
      i32[i] = (i * 100000) | 0;
      u32[i] = (0x80000000 + i * 1234567 + iter) >>> 0;
      f32[i] = i * 0.5 + iter * 0.25;
      f64[i] = i * 1.125 + iter * 0.0625;
    }
    // Also exercise f64 clamp / non-SMI u32 stores directly.
    u8c[0] = 300.7;
    u8c[1] = -12.3;
    u8c[2] = 2.5;
    u8c[3] = 3.5;
    u32[0] = 4294967295;
    u32[1] = 2147483648;
  }

  var sum = 0;
  for (var k = 0; k < 64; k++) {
    sum += i8[k] + u8[k] + u8c[k] + i16[k] + u16[k] + i32[k] + (u32[k] % 10000) + f32[k] + f64[k];
  }
  return u32[0] + ":" + u32[1] + ":" + u8c[0] + ":" + u8c[1] + ":" + u8c[2] + ":" + u8c[3] + ":" + sum;
})()
"#;
    let res = eval_with_configs(src)?;
    assert!(res.starts_with("4294967295:2147483648:255:0:2:4:"));
    Ok(())
}

#[test]
fn array_holes_growth_by_one_and_nested() -> EcmaResult<()> {
    let clean_src = r#"
(function() {
  var holey = [1, , 3, , 5];
  var hsum = 0;
  for (var iter = 0; iter < 60; iter++) {
    for (var i = 0; i < holey.length; i++) {
      var v = holey[i];
      hsum += (v === undefined ? 0 : v);
    }
  }

  var gsum = 0;
  for (var r = 0; r < 60; r++) {
    var arr = [];
    for (var j = 0; j < 8; j++) {
      arr[arr.length] = j + r;
    }
    for (var j2 = 0; j2 < arr.length; j2++) {
      gsum += arr[j2];
    }
  }

  var grid = [];
  for (var gi = 0; gi < 8; gi++) {
    var row = [];
    for (var gj = 0; gj < 8; gj++) {
      row[row.length] = gi * 10 + gj;
    }
    grid[grid.length] = row;
  }
  var nsum = 0;
  for (var k = 0; k < 60; k++) {
    for (var x = 0; x < 8; x++) {
      for (var y = 0; y < 8; y++) {
        nsum += grid[x][y];
      }
    }
  }

  return hsum + ":" + gsum + ":" + nsum;
})()
"#;
    let clean_res = eval_with_configs(clean_src)?;
    assert_eq!(clean_res, "540:15840:147840");

    let polluted_src = r#"
(function() {
  Array.prototype[1] = 99;
  try {
    var holey = [1, , 3];
    var sum = 0;
    for (var i = 0; i < 60; i++) {
      sum += holey[0] + holey[1] + holey[2];
    }
    return sum;
  } finally {
    delete Array.prototype[1];
  }
})()
"#;
    let polluted_res = eval_with_configs(polluted_src)?;
    assert_eq!(polluted_res, "6180");
    Ok(())
}

#[test]
fn array_nested_survives_gc() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig {
        sync_jit: true,
        hot_threshold: 10,
        baseline_threshold: 5,
        jit_loop_free_threshold: 10,
        ..VmConfig::default()
    })?;
    realm.eval(
        r#"
var grid = [];
function buildGrid() {
  var g = [];
  for (var i = 0; i < 6; i++) {
    var row = [];
    for (var j = 0; j < 6; j++) {
      row[row.length] = i * 6 + j;
    }
    g[g.length] = row;
  }
  return g;
}
for (var t = 0; t < 40; t++) {
  grid = buildGrid();
}
"#,
    )?;
    realm.collect_garbage();
    let val = realm.eval(
        r#"
(function() {
  var s = 0;
  for (var iter = 0; iter < 40; iter++) {
    for (var i = 0; i < grid.length; i++) {
      for (var j = 0; j < grid[i].length; j++) {
        s += grid[i][j];
      }
    }
  }
  return s;
})()
"#,
    )?;
    assert_eq!(realm.format_value(val), "25200");
    Ok(())
}
