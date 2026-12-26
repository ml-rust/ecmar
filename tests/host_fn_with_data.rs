//! Tests for re-entrant host functions with attached [`ecmar::HostData`].

use std::any::Any;
use std::cell::Cell;
use std::rc::Rc;

use ecmar::{EcmaError, EcmaResult, Handle, HostData, JsValue, Realm, Vm};

struct CounterData {
    count: Cell<i32>,
    bonus: i32,
}

impl HostData for CounterData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct TrackedData {
    kept: JsValue,
    dropped: Rc<Cell<bool>>,
}

impl HostData for TrackedData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(self.kept);
    }
}

impl Drop for TrackedData {
    fn drop(&mut self) {
        self.dropped.set(true);
    }
}

fn counter_host_fn(
    vm: &mut Vm,
    callee: Handle,
    this_val: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let delta = args
        .first()
        .copied()
        .and_then(|v| v.as_number())
        .unwrap_or(0.0) as i32;
    let this_num = this_val.as_number().unwrap_or(0.0) as i32;
    let current = {
        let data = vm
            .host_data::<CounterData>(callee)
            .ok_or_else(|| EcmaError::TypeError("missing CounterData".into()))?;
        let next = data.count.get() + delta + data.bonus + this_num;
        data.count.set(next);
        next
    };
    Ok(JsValue::from_int(current))
}

fn recursive_sum_fn(
    vm: &mut Vm,
    callee: Handle,
    _this_val: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let n = args
        .first()
        .copied()
        .and_then(|v| v.as_number())
        .unwrap_or(0.0) as i32;
    {
        let data = vm
            .host_data_mut::<CounterData>(callee)
            .ok_or_else(|| EcmaError::TypeError("missing CounterData".into()))?;
        data.count.set(data.count.get() + 1);
    }
    if n <= 0 {
        return Ok(JsValue::from_int(0));
    }
    let prev = vm.call_value(
        JsValue::from_handle(callee),
        JsValue::undefined(),
        &[JsValue::from_int(n - 1)],
    )?;
    let prev_n = prev.as_number().unwrap_or(0.0) as i32;
    Ok(JsValue::from_int(n + prev_n))
}

fn get_kept_fn(
    vm: &mut Vm,
    callee: Handle,
    _this_val: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let data = vm
        .host_data::<TrackedData>(callee)
        .ok_or_else(|| EcmaError::TypeError("missing TrackedData".into()))?;
    Ok(data.kept)
}

#[test]
fn host_fn_with_data_reads_this_args_and_mutates_data() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let f = realm.alloc_host_fn_with_data(
        counter_host_fn,
        Box::new(CounterData {
            count: Cell::new(0),
            bonus: 10,
        }),
        "add",
        2,
    )?;
    let h = f
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected handle".into()))?;
    realm.vm_mut().set_global("f", f);

    // 0 + 5 + 10 (bonus) + 3 (this) = 18
    let r1 = realm.eval("f.call(3, 5)")?;
    assert_eq!(r1.as_number(), Some(18.0));

    // Mutate via host_data_mut
    if let Some(data) = realm.host_data_mut::<CounterData>(h) {
        data.bonus = 1;
    }

    // 18 + 2 + 1 (bonus) + 0 (this undefined -> 0) = 21
    let r2 = realm.eval("f(2)")?;
    assert_eq!(r2.as_number(), Some(21.0));
    Ok(())
}

#[test]
fn host_fn_with_data_is_reentrant_in_loop() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let f = realm.alloc_host_fn_with_data(
        recursive_sum_fn,
        Box::new(CounterData {
            count: Cell::new(0),
            bonus: 0,
        }),
        "recSum",
        1,
    )?;
    let h = f
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected handle".into()))?;
    realm.vm_mut().set_global("recSum", f);

    // Call in a loop to exercise both interpreter and JIT paths.
    let res = realm.eval(
        "let total = 0; \
         for (let i = 0; i < 200; i++) { total = recSum(5); } \
         total;",
    )?;
    assert_eq!(res.as_number(), Some(15.0));

    let calls = realm
        .host_data::<CounterData>(h)
        .map(|d| d.count.get())
        .unwrap_or(0);
    // 200 iterations * 6 calls (5, 4, 3, 2, 1, 0)
    assert_eq!(calls, 1200);
    Ok(())
}

#[test]
fn host_fn_with_data_metadata_and_non_constructable() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let f = realm.alloc_host_fn_with_data(
        counter_host_fn,
        Box::new(CounterData {
            count: Cell::new(0),
            bonus: 0,
        }),
        "myFn",
        2,
    )?;
    realm.vm_mut().set_global("myFn", f);

    assert_eq!(realm.eval("typeof myFn")?.as_number(), None);
    let check = realm.eval(
        "(() => { \
            const nd = Object.getOwnPropertyDescriptor(myFn, 'name'); \
            const ld = Object.getOwnPropertyDescriptor(myFn, 'length'); \
            let threw = false; \
            try { new myFn(); } catch (e) { threw = e instanceof TypeError; } \
            return typeof myFn === 'function' \
                && myFn.name === 'myFn' \
                && myFn.length === 2 \
                && nd.value === 'myFn' \
                && nd.configurable === true \
                && nd.writable === false \
                && nd.enumerable === false \
                && ld.value === 2 \
                && ld.configurable === true \
                && ld.writable === false \
                && ld.enumerable === false \
                && !('prototype' in myFn) \
                && threw; \
        })()",
    )?;
    assert_eq!(check.as_bool(), Some(true));
    Ok(())
}

#[test]
fn regular_js_function_supports_host_data_and_gc() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let dropped_live = Rc::new(Cell::new(false));
    let dropped_dead = Rc::new(Cell::new(false));

    let g = realm.eval("function g() { return 1; } g")?;
    let gh = g
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected handle".into()))?;
    let kept = {
        let vm = realm.vm_mut();
        let o = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(o, "tag", JsValue::from_int(77), &mut vm.shapes)?;
        JsValue::from_handle(o)
    };
    realm.set_host_data(
        gh,
        Box::new(TrackedData {
            kept,
            dropped: Rc::clone(&dropped_live),
        }),
    )?;

    let dead = realm.eval("(function dead() {})")?;
    let dh = dead
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected handle".into()))?;
    realm.set_host_data(
        dh,
        Box::new(TrackedData {
            kept: JsValue::undefined(),
            dropped: Rc::clone(&dropped_dead),
        }),
    )?;
    let _ = dead;

    realm.vm_mut().collect_garbage();

    assert!(
        !dropped_live.get(),
        "live JS function host data must survive GC"
    );
    assert!(
        dropped_dead.get(),
        "dead JS function host data must be dropped by GC"
    );

    let tag = {
        let vm = realm.vm_mut();
        let kept_h = vm
            .host_data::<TrackedData>(gh)
            .and_then(|d| d.kept.as_handle())
            .ok_or_else(|| EcmaError::TypeError("missing kept object".into()))?;
        vm.get_property(JsValue::from_handle(kept_h), "tag")?
    };
    assert_eq!(tag.as_number(), Some(77.0));
    Ok(())
}

#[test]
fn host_fn_with_data_gc_traces_and_drops() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let dropped_live = Rc::new(Cell::new(false));
    let dropped_dead = Rc::new(Cell::new(false));

    let kept = {
        let vm = realm.vm_mut();
        let o = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(o, "answer", JsValue::from_int(42), &mut vm.shapes)?;
        JsValue::from_handle(o)
    };
    let live_fn = realm.alloc_host_fn_with_data(
        get_kept_fn,
        Box::new(TrackedData {
            kept,
            dropped: Rc::clone(&dropped_live),
        }),
        "live",
        0,
    )?;
    realm.vm_mut().set_global("liveFn", live_fn);

    let dead_fn = realm.alloc_host_fn_with_data(
        get_kept_fn,
        Box::new(TrackedData {
            kept: JsValue::undefined(),
            dropped: Rc::clone(&dropped_dead),
        }),
        "dead",
        0,
    )?;
    let _ = dead_fn;

    realm.vm_mut().collect_garbage();

    assert!(!dropped_live.get(), "live host fn data must survive GC");
    assert!(
        dropped_dead.get(),
        "dead host fn data must be dropped by GC"
    );

    let ans = realm.eval("liveFn().answer")?;
    assert_eq!(ans.as_number(), Some(42.0));

    realm.eval("liveFn = null;")?;
    realm.vm_mut().collect_garbage();
    assert!(
        dropped_live.get(),
        "host fn data must be dropped once unreachable"
    );
    Ok(())
}

#[test]
fn set_host_data_rejects_non_object_non_function() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let arr = realm.eval("[1, 2, 3]")?;
    let ah = arr
        .as_handle()
        .ok_or_else(|| EcmaError::TypeError("expected handle".into()))?;
    let err = realm.set_host_data(
        ah,
        Box::new(CounterData {
            count: Cell::new(0),
            bonus: 0,
        }),
    );
    assert!(matches!(
        err,
        Err(EcmaError::TypeError(msg)) if msg == "Cannot attach host data to non-object"
    ));
    Ok(())
}
