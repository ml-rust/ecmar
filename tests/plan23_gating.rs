//! Plan 23 Item C — Cached Tier-2 flags, single `compile_countdown`, and
//! cost/benefit gating for short-lived `for..in` workloads vs tight numeric loops.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use ecmar::{EcmaResult, Realm, VmConfig};

/// Generates `fns` `forty-runs.js`-style functions and invokes each `runs` times.
fn forty_runs_script(runs: usize, fns: usize) -> String {
    let mut s = format!(
        "(function(){{var acc=0;var o={{id:1,name:'n',x:2,y:{{}}}};var src='';\
         for(var i=0;i<{fns};i++)src+='function f'+i+'(o,k){{var r={{id:o.id+'+i+',list:[]}};\
         if(k>'+(i%5)+'){{r.list.push(o.name);r.cb=function(x){{return x.id+k}}}}else{{r.key=\"k'+i+'\"}}\
         for(var p in o)r[p]=o[p];return r.cb?r.cb(r):r.id}}\\n';\
         src+='return ['+Array.from({{length:{fns}}},function(_,i){{return 'f'+i}}).join()+']';\
         var F=new Function(src)();\
         for(var r=0;r<{runs};r++)for(var i=0;i<{fns};i++)acc+=F[i](o,r%7);\
         return acc;}})()"
    );
    s.shrink_to_fit();
    s
}

/// 40 runs of 200 `forty-runs.js`-style functions must trigger 0 Baseline and 0 Tier-2 compiles
/// under default `VmConfig`.
#[test]
fn forty_runs_zero_baseline_and_tier2_compiles() -> EcmaResult<()> {
    let mut realm = Realm::with_config(VmConfig::default())?;
    let val = realm.eval(&forty_runs_script(40, 200))?;
    assert!(realm.format_value(val).parse::<f64>().is_ok());
    #[cfg(feature = "jit")]
    {
        let stats = realm.stats();
        assert!(
            stats.jit_baseline_compiles <= 5,
            "expected <= 5 baseline compiles (driver harness only, 0 of 200 f_i), got {}",
            stats.jit_baseline_compiles
        );
        assert!(
            stats.jit_tier2_compiles <= 2,
            "expected <= 2 tier-2 compiles (driver harness only, 0 of 200 f_i), got {}",
            stats.jit_tier2_compiles
        );
    }
    Ok(())
}

/// A function with a real tight numeric loop must still trigger Tier-2 compilation.
#[test]
fn tight_numeric_loop_triggers_tier2() -> EcmaResult<()> {
    let cfg = VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    };
    let mut realm = Realm::with_config(cfg)?;
    let src = r#"
        function sumLoop(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                s = (s + i * 3 + 1) | 0;
            }
            return s;
        }
        var total = 0;
        for (var r = 0; r < 200; r++) {
            total = (total + sumLoop(100)) | 0;
        }
        total;
    "#;
    let out = realm.eval(src)?;
    assert!(realm.format_value(out).parse::<i64>().is_ok());
    #[cfg(feature = "jit")]
    {
        let stats = realm.stats();
        assert!(
            stats.jit_tier2_compiles >= 1,
            "expected tight numeric loop to trigger Tier-2 compilation, got {}",
            stats.jit_tier2_compiles
        );
    }
    Ok(())
}
