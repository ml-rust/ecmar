//! `TypedArray`, `DataView` and `BigInt` fast paths, including their bail-outs.

use ecmar::Realm;

fn eval(src: &str) -> String {
    let Ok(mut realm) = Realm::new() else {
        return "realm error".into();
    };
    match realm.eval(src) {
        Ok(value) => realm.format_value(value),
        Err(err) => format!("error: {err}"),
    }
}

#[test]
fn set_handles_overlap_and_conversion() {
    let src = "var a = new Uint8Array([1,2,3,4,5]); a.set(a.subarray(0,3), 1);\
               var b = new Int16Array(3); b.set(new Float64Array([1.9, -1.9, 65537]));\
               var c = new Uint8ClampedArray(2); c.set(new Int8Array([-1, 5]));\
               a.join() + '|' + b.join() + '|' + c.join()";
    assert_eq!(eval(src), "1,1,2,3,5|1,-1,1|0,5");
}

#[test]
fn bulk_methods_match_element_semantics() {
    let src = "var a = new Float64Array([3, NaN, 0, -0, 1]); a.sort();\
               var r = [a.join(), Object.is(a[0], -0), a.indexOf(NaN), a.includes(NaN),\
                        a.lastIndexOf(1)];\
               var w = new Uint16Array([1,2,3,4,5]); w.copyWithin(1, 0, 3); r.push(w.join());\
               w.reverse(); r.push(w.join(), w.slice(1, 3).join(), w.toSorted().join());\
               r.push(new Int32Array(4).fill(-2, 1, 3).join(), w.with(0, 9).join());\
               r.join(';')";
    assert_eq!(
        eval(src),
        "0,0,1,3,NaN;true;-1;true;2;1,1,2,3,5;5,3,2,1,1;3,2;1,1,2,3,5;0,-2,-2,0;9,3,2,1,1"
    );
}

#[test]
fn comparator_sort_and_callbacks_keep_bigints_alive() {
    let src = "var a = new BigInt64Array(64); for (var i = 0; i < 64; i++) a[i] = BigInt(63 - i);\
               a.sort(function(x, y) { var g = []; for (var k = 0; k < 500; k++) g.push({k: k});\
                 return x < y ? -1 : x > y ? 1 : 0; });\
               var f = a.filter(function(v) { return v % 2n === 0n; });\
               a[0] + ',' + a[63] + ',' + f.length + ',' + f[31] + ',' + a.indexOf(10n)";
    assert_eq!(eval(src), "0,63,32,62,10");
}

#[test]
fn detached_and_resizable_views() {
    let src = "var rb = new ArrayBuffer(8, {maxByteLength: 16}); var t = new Uint8Array(rb);\
               var r = [t.length]; rb.resize(4); r.push(t.length); rb.resize(16); r.push(t.length);\
               var b = new ArrayBuffer(4); var u = new Uint8Array(b); var d = new DataView(b);\
               b.transfer(); r.push(u.length, u[0]);\
               try { d.getUint8(0); } catch (e) { r.push(e.constructor.name); }\
               try { u.fill(1); } catch (e) { r.push(e.constructor.name); }\
               r.join()";
    assert_eq!(eval(src), "8,4,16,0,,TypeError,TypeError");
}

#[test]
fn data_view_endianness_and_bounds() {
    let src = "var d = new DataView(new ArrayBuffer(8)); d.setUint16(0, 0x1234, false);\
               var r = [d.getUint16(0, true), d.getUint16(0)];\
               d.setFloat32(4, 1.5, true); r.push(d.getFloat32(4, true));\
               try { d.getUint32(5); } catch (e) { r.push(e.constructor.name); }\
               r.join()";
    assert_eq!(eval(src), "13330,4660,1.5,RangeError");
}

#[test]
fn bigint_loop_stays_correct_across_tiers() {
    let src = "function run() { var acc = 12345678901234567n, step = 987654321n, hits = 0;\
                 for (var i = 0; i < 3000; i++) {\
                   var bi = BigInt(i + 1); var v = (acc + step * bi) - (bi << 3n);\
                   v = (v / 3n) + (v % 97n); v = ((v >> 1n) ^ (bi * 17n)) | (v & 0xffn);\
                   if (v > acc) acc = v; else acc = v + 1n;\
                   if (acc === v) hits++; if (-bi < 0n && ~bi <= bi) hits++;\
                   var c = bi; c++; if (c !== bi) hits++;\
                   acc = BigInt.asUintN(64, acc); }\
                 return typeof acc + ':' + hits; }\
               var a = run(); var b = run(); a === b ? a.split(':')[0] : a + ' ' + b";
    assert_eq!(eval(src), "bigint");
}

#[test]
fn bigint_width_functions() {
    let src = "var r = [BigInt.asIntN(8, 255n), BigInt.asUintN(8, -1n), BigInt.asUintN(0, 5n)];\
               try { BigInt.asIntN(8, 1); } catch (e) { r.push(e.constructor.name); }\
               try { BigInt.asIntN(-1, 1n); } catch (e) { r.push(e.constructor.name); }\
               r.join()";
    assert_eq!(eval(src), "-1,255,0,TypeError,RangeError");
}
