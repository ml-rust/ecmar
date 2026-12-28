//! Regression tests for preserving lone UTF-16 surrogates across builtins.

use ecmar::{Realm, VmConfig};

const LONE_SURROGATES_JS: &str = r#"
var B = ['\ud83d', 'a\ude00b', 'x\ud83d\ud83d\ude00y', '\u00e9\ude00', 'A\ud83dZ ', ' \ud83d '];
function h(s) {
  return Array.from({ length: s.length }, function (_, i) {
    return s.charCodeAt(i).toString(16);
  }).join('.');
}
var F = {
  up: s => s.toUpperCase(),
  low: s => s.toLowerCase(),
  lup: s => s.toLocaleUpperCase(),
  llow: s => s.toLocaleLowerCase(),
  repl: s => s.replace('\ud83d', '\ude01$&'),
  ra: s => s.replaceAll('\ude00', '<$`>'),
  ma: s => [...s.matchAll(/./gu)].join('_'),
  search: s => '' + s.search('\ude00') + s.indexOf('\ude00'),
  jp: s => JSON.parse('"' + s.replace(/\s/g, '') + '"'),
  raw: s => String.raw`\ud83d${s}`,
  sort: s => [s, '\uffff', '\ud83e', '\ue000'].sort().join(),
  tostr: s => String([s, [s]]),
  sym: s => Symbol(s).description,
  symt: s => Symbol(s).toString(),
  err: s => new Error(s).message,
  errs: s => String(new Error(s)),
  rxs: s => new RegExp(s.trim()).source,
  anchor: s => s.anchor(s),
};
var out = [];
for (var k in F) {
  for (var i = 0; i < B.length; i++) {
    var r = h(F[k](B[i]));
    if (r.indexOf('fffd') !== -1) throw new Error('lossy ' + k + ' ' + i + ': ' + r);
    out.push(k + ':' + i + ':' + r);
  }
}
out.join('\n');
"#;

#[test]
fn lone_surrogates_preserved_across_string_json_symbol_error_regexp_array() {
    let mut realm = Realm::new().expect("default realm");
    let res = realm.eval(LONE_SURROGATES_JS).expect("default mode");
    let expected = realm.format_value(res);

    let mut nojit = Realm::new().expect("nojit realm");
    nojit.set_jit_enabled(false);
    let res_nojit = nojit.eval(LONE_SURROGATES_JS).expect("nojit mode");
    assert_eq!(nojit.format_value(res_nojit), expected);

    #[cfg(feature = "jit")]
    {
        let mut sync = Realm::with_config(VmConfig {
            sync_jit: true,
            baseline_threshold: 1,
            hot_threshold: 2,
            ..VmConfig::default()
        })
        .expect("sync realm");
        let res_sync = sync.eval(LONE_SURROGATES_JS).expect("sync jit mode");
        assert_eq!(sync.format_value(res_sync), expected);
    }
}
