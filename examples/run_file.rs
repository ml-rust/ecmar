//! Run one trusted JavaScript file, print its console messages and its last value.
use ecmar::{JsValue, PropertyAttributes, Realm, ScriptOrigin, VmConfig};
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: cargo run --example run_file -- path/to/script.js")?;
    let path_str = path.to_string_lossy().into_owned();
    let source = fs::read_to_string(&path)?;
    let mut cfg = VmConfig::default();
    if env::var_os("SYNC").is_some() {
        cfg.sync_jit = true;
    }
    if env::var_os("GC_STRESS").is_some() {
        cfg.gc_stress = true;
    }
    if env::var_os("NOBASE").is_some() {
        cfg.baseline_threshold = u32::MAX;
    }
    if let Ok(v) = env::var("BASE") {
        cfg.baseline_threshold = v.parse()?;
    }
    if let Ok(v) = env::var("HOT") {
        cfg.hot_threshold = v.parse()?;
    }
    if let Ok(v) = env::var("JITCODE") {
        cfg.max_jit_code_bytes = v.parse()?;
    }
    let mut realm = Realm::with_config(cfg)?;
    if let Ok(v) = env::var("FUEL") {
        let fuel = if v == "0" { u64::MAX } else { v.parse()? };
        realm.set_fuel(fuel);
    }
    if env::var_os("NOJIT").is_some() {
        realm.set_jit_enabled(false);
    }
    if env::var_os("MULTI_REALM").is_some() {
        realm.register_host_fn(
            "__createRealm",
            Box::new(|vm, _args| {
                let id = vm.create_realm()?;
                let g = vm.realm_global(id).unwrap_or_else(JsValue::undefined);
                let obj = vm.heap.alloc_object(vm.object_proto())?;
                vm.define_property(obj, "global", g, PropertyAttributes::DATA_DEFAULT)?;
                let eval_fn = vm.alloc_host_fn(Box::new(move |vm, args| {
                    let src = args
                        .first()
                        .copied()
                        .map(|v| vm.format_value(v))
                        .unwrap_or_default();
                    vm.eval_in_realm(id, &src)
                }))?;
                vm.define_property(obj, "eval", eval_fn, PropertyAttributes::DATA_DEFAULT)?;
                Ok(JsValue::from_handle(obj))
            }),
        )?;
    }
    let mut skip_console = 0usize;
    let result = if env::var_os("SECOND_REALM").is_some() {
        let r1 = realm.create_realm()?;
        let _ = realm.eval_in_realm(r1, &source)?;
        let _ = realm.drain_microtasks();
        skip_console = realm.console_output().len();
        let r2 = realm.create_realm()?;
        realm
            .eval_in_realm(r2, &source)
            .map(|value| realm.format_value(value))
    } else {
        realm
            .eval_shared_with_origin(std::sync::Arc::from(source), ScriptOrigin::new(path_str))
            .map(|value| realm.format_value(value))
    };
    let outcome = result.and_then(|value| {
        realm.drain_microtasks()?;
        Ok(value)
    });
    if env::var_os("JITSTATS").is_some() {
        let s = realm.stats();
        let total = s
            .jit_baseline_compiles
            .saturating_add(s.jit_tier1_compiles)
            .saturating_add(s.jit_tier2_compiles)
            .saturating_add(s.jit_compile_failures)
            .saturating_add(s.jit_compiles_failed_no_room);
        eprintln!(
            "jit_code_bytes_in_use={} jit_compiles_skipped_no_room={} jit_compiles_failed_no_room={} jit_code_cleanups={} jit_code_evicted_fns={} jit_code_slabs_released={} jit_baseline_compiles={} jit_tier1_compiles={} jit_tier2_compiles={} jit_compile_failures={} jit_total_compiles={} jit_cranelift_compile_ms={:.2} jit_fg_cranelift_compiles={}",
            s.jit_code_bytes_in_use,
            s.jit_compiles_skipped_no_room,
            s.jit_compiles_failed_no_room,
            s.jit_code_cleanups,
            s.jit_code_evicted_fns,
            s.jit_code_slabs_released,
            s.jit_baseline_compiles,
            s.jit_tier1_compiles,
            s.jit_tier2_compiles,
            s.jit_compile_failures,
            total,
            s.jit_cranelift_compile_ns as f64 / 1_000_000.0,
            s.jit_fg_cranelift_compiles,
        );
        eprintln!(
            "jit_slow: construct={} super={} bound={} apply={} iter={} gen={} concat_n={} bg_inst={} bg_disc={} bg_disc_cell={} bg_disc_fn={} bg_disc_ic={} bg_disc_callee={} bg_disc_evict={} bg_disc_sup={} bg_disc_room={} bg_disc_unsup={}",
            s.jit_slow_construct,
            s.jit_slow_super_call,
            s.jit_slow_bound_call,
            s.jit_slow_apply,
            s.jit_slow_iter_step,
            s.jit_slow_gen_resume,
            s.jit_slow_concat_n,
            s.jit_bg_installed,
            s.jit_bg_discarded,
            s.jit_bg_discard_cell_changed,
            s.jit_bg_discard_fn_replaced,
            s.jit_bg_discard_ic_base_moved,
            s.jit_bg_discard_callee_changed,
            s.jit_bg_discard_evicted,
            s.jit_bg_discard_superseded,
            s.jit_bg_discard_no_room,
            s.jit_bg_discard_unsupported,
        );
        eprintln!(
            "jit_call_exits: poly={} call_apply={} native={} bound={} not_compiled={} cold_ic={} no_direct={} has_try={} has_rest={} uses_args={} class_ctor={} proxy={} non_callable={} spread={} construct={} setter_pub={} setter_priv={} getter_pub={} getter_priv={} priv_meth_in={} closure={} rest={} reentry={}",
            s.jit_exit_call_poly_target,
            s.jit_exit_call_fn_call_apply,
            s.jit_exit_call_native,
            s.jit_exit_call_bound,
            s.jit_exit_call_not_compiled,
            s.jit_exit_call_cold_ic,
            s.jit_exit_call_no_direct_target,
            s.jit_exit_call_has_try,
            s.jit_exit_call_has_rest,
            s.jit_exit_call_uses_arguments,
            s.jit_exit_call_class_ctor,
            s.jit_exit_call_proxy,
            s.jit_exit_call_non_callable,
            s.jit_exit_call_spread,
            s.jit_exit_construct_slow,
            s.jit_exit_setter_public,
            s.jit_exit_setter_private,
            s.jit_exit_getter_public,
            s.jit_exit_getter_private,
            s.jit_exit_private_method_or_in,
            s.jit_exit_closure_create,
            s.jit_exit_rest_array_alloc,
            s.jit_exit_reentry_from_jit,
        );
        eprintln!(
            "jit_inline: inlined={} refused(no_feedback={} not_js_proto={} no_snapshot={} not_pure={} large_no_opt={} budget={} poly_cap={})",
            s.jit_calls_inlined,
            s.jit_inline_refused_no_feedback,
            s.jit_inline_refused_not_js_proto,
            s.jit_inline_refused_no_snapshot,
            s.jit_inline_refused_not_pure,
            s.jit_inline_refused_large_fn_no_opt,
            s.jit_inline_refused_budget,
            s.jit_inline_refused_poly_cap,
        );
        if let Some(detail) = realm.format_jit_detail_stats() {
            eprint!("{detail}");
        }
        eprintln!(
            "script_cache: hits={} misses={} bytes={} evictions={}",
            s.script_cache_hits,
            s.script_cache_misses,
            s.script_cache_bytes,
            s.script_cache_evictions,
        );
        for info in realm.largest_optimized_fns(5) {
            eprintln!(
                "jit_opt_fn proto={} name={} ops={} code_bytes={} bytes_per_op={:.1}",
                info.proto_id,
                info.name,
                info.ops,
                info.code_bytes,
                info.bytes_per_op(),
            );
        }
    }
    for entry in realm.console_output().iter().skip(skip_console) {
        println!("{}", entry.message);
    }
    println!("Result: {}", outcome?);
    Ok(())
}
