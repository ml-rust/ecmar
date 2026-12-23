//! Plan 05 Item G regression tests: strings with lone UTF-16 surrogates (C6).
//!
//! Expected values verified against Node.js.

use ecmar::{EcmaResult, Realm, VmConfig};

fn run_with_config(src: &str, config: VmConfig) -> EcmaResult<String> {
    let mut realm = Realm::with_config(config)?;
    let val = realm.eval(src)?;
    Ok(realm.format_value(val))
}

#[test]
fn plan05_strings_lone_surrogates() -> EcmaResult<()> {
    let src = r#"
(() => {
    const P = (n, f) => {
        let r;
        try { r = f(); } catch (e) { r = 'throw ' + e.name; }
        return n + ' | ' + (typeof r === 'string' ? r : JSON.stringify(r));
    };
    const E = f => { try { return String(f()); } catch (e) { return e.name; } };
    const out = [];
    out.push(P('sur lit', () => ['\ud83d'.length, '\ud83d'.charCodeAt(0), '\ud83d' === '\ude00', '\ud83d\ude00' === '😀', ('\ud83d' + '\ude00') === '😀', JSON.stringify('\ud83d')]));
    out.push(P('sur split', () => { const a = 'a😀b'.split(''); return [a.length, a[1].charCodeAt(0), a.join('') === 'a😀b']; }));
    out.push(P('sur slice', () => { const s = 'a😀b'; return [s.slice(0, 2).length, s.slice(0, 2).charCodeAt(1), s.slice(2).charCodeAt(0), (s.slice(0, 2) + s.slice(2)) === s, s.substring(1, 2).length]; }));
    out.push(P('sur charAt', () => ['😀'.charAt(0).charCodeAt(0), '😀'.at(1).charCodeAt(0), '😀'.at(1).length]));
    out.push(P('sur fromCharCode', () => { const h = String.fromCharCode(0xd83d), l = String.fromCharCode(0xde00); return [h.length, h.charCodeAt(0), h === l, h + l === '😀', [h, l].join('') === '😀', String.fromCharCode(0xd83d, 0xde00) === '😀', (h + l).length]; }));
    out.push(P('sur rev', () => 'a😀b'.split('').reverse().join('').length));
    out.push(P('sur build', () => { let o = ''; const s = 'x😀é'; for (let i = 0; i < s.length; i++) o += s[i]; return [o === s, o.length]; }));
    out.push(P('sur build2', () => { let o = ''; const s = 'x😀é'; for (let i = 0; i < s.length; i++) o += String.fromCharCode(s.charCodeAt(i)); return [o === s, o.length]; }));
    out.push(P('sur regex pair', () => ['a😀'.replace(/[\ud800-\udbff][\udc00-\udfff]/g, '_'), encodeURIComponent('😀')]));
    out.push(P('sur key', () => { const o = {}; o['\ud83d'] = 1; o['\ude00'] = 2; return Object.keys(o).length; }));
    out.push(P('sur well', () => ['\ud83d'.isWellFormed(), '\ud83d'.toWellFormed().charCodeAt(0), E(() => encodeURIComponent('\ud83d'))]));
    out.push(P('str surrogates', () => { const s = 'a😀b'; return [s.length, s.charCodeAt(1), s.charCodeAt(2), s[3], s[1] === '\ud83d', s[2] === '\ude00', (s[1] + s[2]) === ('😀'), s[1].length]; }));
    out.push(P('padEnd', () => ['a'.padEnd(2, '\ud83d').charCodeAt(1), 'a'.padEnd(2, '😀').charCodeAt(1), 'a'.padEnd(3, '😀').length]));
    out.push(P('indexOf', () => ['a😀b'.indexOf('\ud83d'), 'a😀b'.indexOf('\ude00'), 'a😀b'.lastIndexOf('\ude00'), 'a😀b'.includes('\ud83d'), '😀'.startsWith('\ud83d'), '😀'.endsWith('\ude00')]));
    out.push(P('localeCompare', () => ['\ud83d'.localeCompare('\ud83d'), '\ud83d'.localeCompare('\ufffd'), '\ud83d'.normalize('NFC').charCodeAt(0)]));
    out.push(P('map keys', () => { const m = new Map; m.set('\ud83d', 1); m.set('\ude00', 2); return [m.size, m.get('\ud83d'), m.get('\ude00'), m.get('\ufffd') === undefined]; }));
    out.push(P('json parse', () => { const s = JSON.parse('"\\ud83d"'); return [s.length, s.charCodeAt(0), s === '\ud83d', JSON.stringify(s)]; }));
    out.push(P('template', () => { const s = `\ud83d`; const p = `${'\ud83d'}${'\ude00'}`; return [s.length, s.charCodeAt(0), p === '😀']; }));
    out.push(P('forof', () => { const a = []; for (const c of 'a\ud83db') a.push(c.charCodeAt(0)); const b = []; for (const c of 'a😀b') b.push(c.length); return [a, b]; }));
    out.push(P('Array.from', () => { const a = Array.from('a\ud83db'); return a.map(c => c.charCodeAt(0)); }));
    out.push(P('encodeURI', () => [E(() => encodeURI('\ud83d')), E(() => encodeURIComponent('\ud83d')), encodeURIComponent('😀')]));
    return out.join('\n');
})()
"#;

    let expected = [
        r#"sur lit | [1,55357,false,true,true,"\"\\ud83d\""]"#,
        r#"sur split | [4,55357,true]"#,
        r#"sur slice | [2,55357,56832,true,1]"#,
        r#"sur charAt | [55357,56832,1]"#,
        r#"sur fromCharCode | [1,55357,false,true,true,true,2]"#,
        r#"sur rev | 4"#,
        r#"sur build | [true,4]"#,
        r#"sur build2 | [true,4]"#,
        r#"sur regex pair | ["a_","%F0%9F%98%80"]"#,
        r#"sur key | 2"#,
        r#"sur well | [false,65533,"URIError"]"#,
        r#"str surrogates | [4,55357,56832,"b",true,true,true,1]"#,
        r#"padEnd | [55357,55357,3]"#,
        r#"indexOf | [1,2,2,true,true,true]"#,
        r#"localeCompare | [0,-1,55357]"#,
        r#"map keys | [2,1,2,true]"#,
        r#"json parse | [1,55357,true,"\"\\ud83d\""]"#,
        r#"template | [1,55357,true]"#,
        r#"forof | [[97,55357,98],[1,2,1]]"#,
        r#"Array.from | [97,55357,98]"#,
        r#"encodeURI | ["URIError","URIError","%F0%9F%98%80"]"#,
    ]
    .join("\n");

    let modes = [
        (
            "interpreter",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
        ),
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                hot_threshold: 1,
                ..VmConfig::default()
            },
        ),
    ];
    for (name, config) in modes {
        let got = run_with_config(src, config)?;
        assert_eq!(got, expected, "mismatch in mode {name}");
    }
    Ok(())
}
