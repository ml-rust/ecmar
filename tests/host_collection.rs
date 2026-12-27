//! Integration tests for Web IDL legacy platform object [`HostCollection`] support.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ecmar::{EcmaResult, Handle, HostCollection, HostData, JsValue, Realm, Vm, VmConfig};

struct TestNodeList {
    items: RefCell<Vec<JsValue>>,
    named: RefCell<Vec<(String, JsValue)>>,
    writable: bool,
    deletable: bool,
    gc_on_read: Cell<bool>,
    mutate_on_read: Cell<bool>,
}

impl TestNodeList {
    fn new(
        items: Vec<JsValue>,
        named: Vec<(String, JsValue)>,
        writable: bool,
        deletable: bool,
    ) -> Self {
        Self {
            items: RefCell::new(items),
            named: RefCell::new(named),
            writable,
            deletable,
            gc_on_read: Cell::new(false),
            mutate_on_read: Cell::new(false),
        }
    }
}

impl HostData for TestNodeList {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for &v in self.items.borrow().iter() {
            visitor(v);
        }
        for (_, v) in self.named.borrow().iter() {
            visitor(*v);
        }
    }
}

impl HostCollection for TestNodeList {
    fn indexed_writable(&self) -> bool {
        self.writable
    }

    fn named_writable(&self) -> bool {
        self.writable
    }

    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(self.items.borrow().len() as u32)
    }

    fn get_index(&self, vm: &mut Vm, _this: Handle, index: u32) -> EcmaResult<Option<JsValue>> {
        if self.gc_on_read.get() {
            self.gc_on_read.set(false);
            vm.collect_garbage();
        }
        if self.mutate_on_read.get() {
            self.mutate_on_read.set(false);
            let next_val = JsValue::from_int(999);
            self.items.borrow_mut().push(next_val);
        }
        Ok(self.items.borrow().get(index as usize).copied())
    }

    fn set_index(
        &self,
        _vm: &mut Vm,
        _this: Handle,
        index: u32,
        value: JsValue,
    ) -> EcmaResult<Option<bool>> {
        if !self.writable {
            return Ok(Some(false));
        }
        let mut items = self.items.borrow_mut();
        let i = index as usize;
        if i < items.len() {
            items[i] = value;
            Ok(Some(true))
        } else {
            Ok(Some(false))
        }
    }

    fn delete_index(&self, _vm: &mut Vm, _this: Handle, index: u32) -> EcmaResult<Option<bool>> {
        if !self.deletable {
            return Ok(Some(false));
        }
        let mut items = self.items.borrow_mut();
        let i = index as usize;
        if i < items.len() {
            items.remove(i);
            Ok(Some(true))
        } else {
            Ok(Some(false))
        }
    }

    fn supports_named(&self) -> bool {
        true
    }

    fn supported_names(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<Vec<String>> {
        Ok(self.named.borrow().iter().map(|(k, _)| k.clone()).collect())
    }

    fn get_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<JsValue>> {
        Ok(self
            .named
            .borrow()
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v))
    }

    fn set_named(
        &self,
        _vm: &mut Vm,
        _this: Handle,
        name: &str,
        value: JsValue,
    ) -> EcmaResult<Option<bool>> {
        if !self.writable {
            return Ok(None);
        }
        let mut named = self.named.borrow_mut();
        if let Some((_, slot)) = named.iter_mut().find(|(k, _)| k == name) {
            *slot = value;
        } else {
            named.push((name.to_string(), value));
        }
        Ok(Some(true))
    }

    fn delete_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<bool>> {
        if !self.deletable {
            return Ok(Some(false));
        }
        let mut named = self.named.borrow_mut();
        if let Some(pos) = named.iter().position(|(k, _)| k == name) {
            named.remove(pos);
            Ok(Some(true))
        } else {
            Ok(Some(false))
        }
    }
}

struct ReadOnlyConstList;

impl HostData for ReadOnlyConstList {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl HostCollection for ReadOnlyConstList {
    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(4)
    }

    fn get_index(&self, _vm: &mut Vm, _this: Handle, index: u32) -> EcmaResult<Option<JsValue>> {
        if index < 4 {
            Ok(Some(JsValue::from_int(42)))
        } else {
            Ok(None)
        }
    }
}

fn make_string(vm: &mut Vm, s: &str) -> EcmaResult<JsValue> {
    vm.heap.alloc_string(s)
}

fn setup_node_list(
    realm: &mut Realm,
    writable: bool,
    deletable: bool,
) -> EcmaResult<(Handle, Rc<TestNodeList>)> {
    let vm = realm.vm_mut();
    let proto = vm.heap.alloc_object(None)?;
    let foo_val = make_string(vm, "from-proto")?;
    let _ = vm
        .heap
        .set_property(proto, "protoOnly", JsValue::from_int(77), &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "shadowed", foo_val, &mut vm.shapes)?;

    let obj = vm.heap.alloc_object(Some(proto))?;
    let a = make_string(vm, "alpha")?;
    let b = make_string(vm, "beta")?;
    let c = make_string(vm, "gamma")?;
    let named_foo = make_string(vm, "foo-val")?;
    let named_shadow = make_string(vm, "from-named")?;

    let coll = Rc::new(TestNodeList::new(
        vec![a, b, c],
        vec![
            ("foo".to_string(), named_foo),
            ("shadowed".to_string(), named_shadow),
        ],
        writable,
        deletable,
    ));
    let coll_dyn: Rc<dyn HostCollection> = coll.clone();
    vm.set_host_collection(obj, coll_dyn)?;
    vm.set_global("list", JsValue::from_handle(obj));
    Ok((obj, coll))
}

#[test]
fn indexed_named_reads_proto_and_expandos() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let _ = setup_node_list(&mut realm, false, false)?;

    let diag = realm.eval(
        r#"
        list.custom = 99;
        JSON.stringify([list[0], list[1], list[2], list[3], list.length, list.foo, list.protoOnly, list.shadowed, list.custom]);
        "#,
    )?;
    assert_eq!(
        realm.format_value(diag),
        r#"["alpha","beta","gamma",null,3,"foo-val",77,"from-proto",99]"#
    );
    Ok(())
}

#[test]
fn object_introspection_and_iteration() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let _ = setup_node_list(&mut realm, false, false)?;

    let diag = realm.eval(
        r#"
        const keys = Object.keys(list);
        const ownNames = Object.getOwnPropertyNames(list);
        const has0 = 0 in list;
        const hasFoo = "foo" in list;
        const has99 = 99 in list;
        const forInKeys = [];
        for (const k in list) {
            forInKeys.push(k);
        }
        const spread = { ...list };
        const sliced = Array.prototype.slice.call(list);
        const json = JSON.stringify(list);
        JSON.stringify({ keys, ownNames, has0, hasFoo, has99, forInKeys, spread0: spread[0], spreadFoo: spread.foo, sliced, json });
        "#,
    )?;
    let s = realm.format_value(diag);
    assert!(s.contains(r#""keys":["0","1","2","foo"]"#), "got: {s}");
    assert!(
        s.contains(r#""ownNames":["0","1","2","foo","shadowed"]"#),
        "got: {s}"
    );
    assert!(
        s.contains(r#""has0":true,"hasFoo":true,"has99":false"#),
        "got: {s}"
    );
    assert!(
        s.contains(r#""spread0":"alpha","spreadFoo":"foo-val""#),
        "got: {s}"
    );
    assert!(
        s.contains(r#""sliced":["alpha","beta","gamma"]"#),
        "got: {s}"
    );
    assert!(
        s.contains(
            r#""json":"{\"0\":\"alpha\",\"1\":\"beta\",\"2\":\"gamma\",\"foo\":\"foo-val\"}""#
        ),
        "got: {s}"
    );
    Ok(())
}

#[test]
fn strict_writes_deletes_and_define_property() -> EcmaResult<()> {
    // Read-only collection rejects strict writes/deletes and defineProperty.
    let mut ro_realm = Realm::new()?;
    let _ = setup_node_list(&mut ro_realm, false, false)?;

    let ro_ok = ro_realm.eval(
        r#"
        let writeThrew = false;
        try {
            (function () {
                "use strict";
                list[0] = "nope";
            })();
        } catch (e) {
            writeThrew = e instanceof TypeError;
        }

        let deleteThrew = false;
        try {
            (function () {
                "use strict";
                delete list[0];
            })();
        } catch (e) {
            deleteThrew = e instanceof TypeError;
        }

        const sloppyDelete = (delete list[0]) === false;

        let defineThrew = false;
        try {
            Object.defineProperty(list, "0", { value: "x" });
        } catch (e) {
            defineThrew = e instanceof TypeError;
        }

        writeThrew && deleteThrew && sloppyDelete && defineThrew && list[0] === "alpha";
        "#,
    )?;
    assert_eq!(ro_ok.as_bool(), Some(true));

    // Writable/deletable collection allows index and named mutation.
    let mut rw_realm = Realm::new()?;
    let _ = setup_node_list(&mut rw_realm, true, true)?;

    let rw_ok = rw_realm.eval(
        r#"
        "use strict";
        list[0] = "updated";
        list.bar = "added";
        const afterWrite = list[0] === "updated" && list.bar === "added";
        const delIdx = delete list[1];
        const delNamed = delete list.foo;
        afterWrite
            && delIdx === true
            && delNamed === true
            && list.length === 2
            && list.foo === undefined;
        "#,
    )?;
    assert_eq!(rw_ok.as_bool(), Some(true));
    Ok(())
}

#[test]
fn freeze_and_prevent_extensions_throw() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let _ = setup_node_list(&mut realm, false, false)?;

    let ok = realm.eval(
        r#"
        let freezeThrew = false;
        try {
            Object.freeze(list);
        } catch (e) {
            freezeThrew = e instanceof TypeError;
        }

        let preventThrew = false;
        try {
            Object.preventExtensions(list);
        } catch (e) {
            preventThrew = e instanceof TypeError;
        }

        freezeThrew && preventThrew;
        "#,
    )?;
    assert_eq!(ok.as_bool(), Some(true));
    Ok(())
}

#[test]
fn host_callback_mutates_collection_live() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let (_, coll) = setup_node_list(&mut realm, false, false)?;
    coll.mutate_on_read.set(true);

    let ok = realm.eval(
        r#"
        const before = list.length;
        const first = list[0];
        const after = list.length;
        const added = list[3];
        before === 3 && first === "alpha" && after === 4 && added === 999;
        "#,
    )?;
    assert_eq!(ok.as_bool(), Some(true));
    Ok(())
}

#[test]
fn gc_during_collection_callback_preserves_elements() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let (obj, coll) = {
        let vm = realm.vm_mut();
        let o = vm.heap.alloc_object(None)?;
        let elem = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(elem, "magic", JsValue::from_int(1234), &mut vm.shapes)?;
        let c = Rc::new(TestNodeList::new(
            vec![JsValue::from_handle(elem)],
            vec![],
            false,
            false,
        ));
        let c_dyn: Rc<dyn HostCollection> = c.clone();
        vm.set_host_collection(o, c_dyn)?;
        vm.set_global("list", JsValue::from_handle(o));
        (o, c)
    };
    let _ = obj;
    coll.gc_on_read.set(true);

    let val = realm.eval("list[0].magic")?;
    assert_eq!(val.as_number(), Some(1234.0));
    Ok(())
}

#[test]
fn jit_hot_loop_const_list_index_and_length() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    {
        let vm = realm.vm_mut();
        let obj = vm.heap.alloc_object(None)?;
        let coll: Rc<dyn HostCollection> = Rc::new(ReadOnlyConstList);
        vm.set_host_collection(obj, coll)?;
        vm.set_global("list", JsValue::from_handle(obj));
    }

    let val = realm.eval(
        r#"
        function sum(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc += list[0] + list.length;
            }
            return acc;
        }
        sum(50000);
        "#,
    )?;
    // Each iteration adds 42 + 4 = 46; 50,000 * 46 = 2,300,000.
    assert_eq!(val.as_number(), Some(2_300_000.0));
    Ok(())
}

struct IndexedOnlyList {
    len: u32,
}

impl HostData for IndexedOnlyList {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl HostCollection for IndexedOnlyList {
    fn has_named_properties(&self) -> bool {
        false
    }

    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(self.len)
    }

    fn get_index(&self, _vm: &mut Vm, _this: Handle, index: u32) -> EcmaResult<Option<JsValue>> {
        if index < self.len {
            Ok(Some(JsValue::from_int(index as i32)))
        } else {
            Ok(None)
        }
    }
}

struct NamedOverrideCollection {
    named: RefCell<Vec<(String, JsValue)>>,
    symbol_seen: Cell<u32>,
}

impl HostData for NamedOverrideCollection {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for (_, v) in self.named.borrow().iter() {
            visitor(*v);
        }
    }
}

impl HostCollection for NamedOverrideCollection {
    fn supports_indexed(&self) -> bool {
        false
    }

    fn supports_named(&self) -> bool {
        true
    }

    fn named_writable(&self) -> bool {
        false
    }

    fn named_enumerable(&self) -> bool {
        false
    }

    fn override_builtins(&self) -> bool {
        true
    }

    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(0)
    }

    fn get_index(&self, _vm: &mut Vm, _this: Handle, _index: u32) -> EcmaResult<Option<JsValue>> {
        Ok(None)
    }

    fn supported_names(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<Vec<String>> {
        Ok(self.named.borrow().iter().map(|(k, _)| k.clone()).collect())
    }

    fn get_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<JsValue>> {
        if name.starts_with('\u{1}') {
            self.symbol_seen.set(self.symbol_seen.get() + 1);
        }
        Ok(self
            .named
            .borrow()
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v))
    }
}

struct WritableNamedStore {
    named: RefCell<Vec<(String, JsValue)>>,
    symbol_seen: Cell<u32>,
}

impl HostData for WritableNamedStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for (_, v) in self.named.borrow().iter() {
            visitor(*v);
        }
    }
}

impl HostCollection for WritableNamedStore {
    fn supports_indexed(&self) -> bool {
        false
    }

    fn supports_named(&self) -> bool {
        true
    }

    fn named_writable(&self) -> bool {
        true
    }

    fn named_enumerable(&self) -> bool {
        true
    }

    fn override_builtins(&self) -> bool {
        false
    }

    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(0)
    }

    fn get_index(&self, _vm: &mut Vm, _this: Handle, _index: u32) -> EcmaResult<Option<JsValue>> {
        Ok(None)
    }

    fn supported_names(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<Vec<String>> {
        Ok(self.named.borrow().iter().map(|(k, _)| k.clone()).collect())
    }

    fn get_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<JsValue>> {
        if name.starts_with('\u{1}') {
            self.symbol_seen.set(self.symbol_seen.get() + 1);
        }
        Ok(self
            .named
            .borrow()
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v))
    }

    fn set_named(
        &self,
        _vm: &mut Vm,
        _this: Handle,
        name: &str,
        value: JsValue,
    ) -> EcmaResult<Option<bool>> {
        if name.starts_with('\u{1}') {
            self.symbol_seen.set(self.symbol_seen.get() + 1);
        }
        let mut named = self.named.borrow_mut();
        if let Some((_, slot)) = named.iter_mut().find(|(k, _)| k == name) {
            *slot = value;
        } else {
            named.push((name.to_string(), value));
        }
        Ok(Some(true))
    }

    fn delete_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<bool>> {
        if name.starts_with('\u{1}') {
            self.symbol_seen.set(self.symbol_seen.get() + 1);
        }
        let mut named = self.named.borrow_mut();
        if let Some(pos) = named.iter().position(|(k, _)| k == name) {
            named.remove(pos);
            Ok(Some(true))
        } else {
            Ok(Some(false))
        }
    }
}

#[test]
fn webidl_flags_override_builtins_symbols_and_private_fields() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    let (named_rc, store_rc) = {
        let vm = realm.vm_mut();

        let proto = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(proto, "id", JsValue::from_int(7), &mut vm.shapes)?;

        let list = vm.heap.alloc_object(Some(proto))?;
        let list_coll: Rc<dyn HostCollection> = Rc::new(IndexedOnlyList { len: 5 });
        vm.set_host_collection(list, list_coll)?;

        let named_proto = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(named_proto, "id", JsValue::from_int(7), &mut vm.shapes)?;
        let named = vm.heap.alloc_object(Some(named_proto))?;
        let named_rc = Rc::new(NamedOverrideCollection {
            named: RefCell::new(vec![
                ("a".to_string(), JsValue::from_int(1)),
                ("id".to_string(), JsValue::from_int(99)),
            ]),
            symbol_seen: Cell::new(0),
        });
        let named_dyn: Rc<dyn HostCollection> = named_rc.clone();
        vm.set_host_collection(named, named_dyn)?;

        let store_proto = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(store_proto, "id", JsValue::from_int(7), &mut vm.shapes)?;
        let store = vm.heap.alloc_object(Some(store_proto))?;
        let store_rc = Rc::new(WritableNamedStore {
            named: RefCell::new(vec![("a".to_string(), JsValue::from_int(2))]),
            symbol_seen: Cell::new(0),
        });
        let store_dyn: Rc<dyn HostCollection> = store_rc.clone();
        vm.set_host_collection(store, store_dyn)?;

        let plain = vm.heap.alloc_object(Some(proto))?;

        vm.set_global("list", JsValue::from_handle(list));
        vm.set_global("named", JsValue::from_handle(named));
        vm.set_global("store", JsValue::from_handle(store));
        vm.set_global("plain", JsValue::from_handle(plain));
        (named_rc, store_rc)
    };

    realm.eval(
        r#"
        Object.getPrototypeOf(list).m = function () { return 1; };
        Object.getPrototypeOf(named).m = function () { return 1; };
        Object.getPrototypeOf(store).m = function () { return 1; };
        "#,
    )?;

    let out = realm.eval(
        r#"
        const descIdx = Object.getOwnPropertyDescriptor(list, 0);
        const descNamed = Object.getOwnPropertyDescriptor(named, "a");
        const descStore = Object.getOwnPropertyDescriptor(store, "a");
        const namedId = named.id;
        const symGet = named[Symbol.iterator] === undefined && !(Symbol.iterator in named);
        Object.defineProperty(Object.getPrototypeOf(named), "me", { get() { return this; } });
        const getterThis = named.me === named;
        const namedKeys = Object.keys(named);
        const namedOwn = Object.getOwnPropertyNames(named);
        const namedForIn = [];
        for (const k in named) { namedForIn.push(k); }
        const storeOwn = Object.getOwnPropertyNames(store);
        const storeKeys = Object.keys(store);
        const namedJson = JSON.stringify(named);

        let strictRoNamedThrew = false;
        try {
            (function () { "use strict"; named.a = 123; })();
        } catch (e) {
            strictRoNamedThrew = e instanceof TypeError;
        }
        named.a = 456;
        const roNamedUnchanged = named.a === 1;

        let strictRoIdxThrew = false;
        try {
            (function () { "use strict"; list[0] = 9; })();
        } catch (e) {
            strictRoIdxThrew = e instanceof TypeError;
        }

        const mapped = [].map.call(list, x => x * 2);
        const idxOf = [].indexOf.call(list, 3);
        const arrFromLen = Array.from(list).length;
        const spreadLen = [...Array.prototype.values.call(list)].length;

        class R { constructor(o) { return o; } }
        class P extends R { #z = 5; static g(o) { return o.#z; } }
        new P(list);
        const priv = P.g(list);

        // Method/expando/named hot reads execute cleanly through shape/proto ICs.
        list.x = 1;
        plain.x = 1;
        let acc = 0;
        for (let i = 0; i < 2000; i++) {
            acc += list.m() + list.id + list.x + store.m() + store.a + named.a;
        }

        JSON.stringify({
            descIdx,
            descNamed,
            descStore,
            namedId,
            symGet,
            getterThis,
            namedKeys,
            namedOwn,
            namedForInHasA: namedForIn.includes("a"),
            storeOwn,
            storeKeys,
            namedJson,
            strictRoNamedThrew,
            roNamedUnchanged,
            strictRoIdxThrew,
            mapped,
            idxOf,
            arrFromLen,
            spreadLen,
            priv,
            acc,
        });
        "#,
    )?;
    let s = realm.format_value(out);
    assert!(
        s.contains(
            r#""descIdx":{"value":0,"writable":false,"enumerable":true,"configurable":true}"#
        ),
        "got: {s}"
    );
    assert!(
        s.contains(
            r#""descNamed":{"value":1,"writable":false,"enumerable":false,"configurable":true}"#
        ),
        "got: {s}"
    );
    assert!(
        s.contains(
            r#""descStore":{"value":2,"writable":true,"enumerable":true,"configurable":true}"#
        ),
        "got: {s}"
    );
    assert!(s.contains(r#""namedId":99"#), "got: {s}");
    assert!(s.contains(r#""symGet":true"#), "got: {s}");
    assert!(s.contains(r#""getterThis":true"#), "got: {s}");
    assert!(s.contains(r#""namedKeys":[]"#), "got: {s}");
    assert!(s.contains(r#""namedOwn":["a","id"]"#), "got: {s}");
    assert!(s.contains(r#""namedForInHasA":false"#), "got: {s}");
    assert!(s.contains(r#""storeOwn":["a"]"#), "got: {s}");
    assert!(s.contains(r#""storeKeys":["a"]"#), "got: {s}");
    assert!(s.contains(r#""namedJson":"{}""#), "got: {s}");
    assert!(s.contains(r#""strictRoNamedThrew":true"#), "got: {s}");
    assert!(s.contains(r#""roNamedUnchanged":true"#), "got: {s}");
    assert!(s.contains(r#""strictRoIdxThrew":true"#), "got: {s}");
    assert!(s.contains(r#""mapped":[0,2,4,6,8]"#), "got: {s}");
    assert!(s.contains(r#""idxOf":3"#), "got: {s}");
    assert!(s.contains(r#""arrFromLen":5"#), "got: {s}");
    assert!(s.contains(r#""spreadLen":5"#), "got: {s}");
    assert!(s.contains(r#""priv":5"#), "got: {s}");
    // 2000 * (1 + 7 + 1 + 1 + 2 + 1) = 26000.
    assert!(s.contains(r#""acc":26000"#), "got: {s}");
    assert_eq!(named_rc.symbol_seen.get(), 0);
    assert_eq!(store_rc.symbol_seen.get(), 0);

    // Late-added named property on override_builtins collection still shadows prototype.
    named_rc
        .named
        .borrow_mut()
        .push(("m".to_string(), JsValue::from_int(777)));
    let late = realm.eval("named.m")?;
    assert_eq!(late.as_number(), Some(777.0));
    Ok(())
}

const HOST_COLLECTION_RULES_JS: &str = include_str!("fixtures/host-collection-rules.js");

struct RuleCollection {
    indexed: bool,
    has_named: bool,
    writable: bool,
    enumerable: bool,
    override_builtins: bool,
    named: RefCell<Vec<(String, JsValue)>>,
}

impl RuleCollection {
    fn new(
        indexed: bool,
        has_named: bool,
        writable: bool,
        enumerable: bool,
        override_builtins: bool,
    ) -> Self {
        let named = if has_named {
            vec![
                ("a".to_string(), JsValue::from_int(1)),
                ("id".to_string(), JsValue::from_int(2)),
            ]
        } else {
            Vec::new()
        };
        Self {
            indexed,
            has_named,
            writable,
            enumerable,
            override_builtins,
            named: RefCell::new(named),
        }
    }
}

impl HostData for RuleCollection {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl HostCollection for RuleCollection {
    fn supports_indexed(&self) -> bool {
        self.indexed
    }

    fn supports_named(&self) -> bool {
        self.has_named
    }

    fn has_named_properties(&self) -> bool {
        self.has_named
    }

    fn named_writable(&self) -> bool {
        self.writable
    }

    fn named_enumerable(&self) -> bool {
        self.enumerable
    }

    fn override_builtins(&self) -> bool {
        self.override_builtins
    }

    fn length(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<u32> {
        Ok(if self.indexed { 10 } else { 0 })
    }

    fn get_index(&self, _vm: &mut Vm, _this: Handle, index: u32) -> EcmaResult<Option<JsValue>> {
        if self.indexed && index < 10 {
            Ok(Some(JsValue::from_int(index as i32)))
        } else {
            Ok(None)
        }
    }

    fn supported_names(&self, _vm: &mut Vm, _this: Handle) -> EcmaResult<Vec<String>> {
        Ok(self.named.borrow().iter().map(|(k, _)| k.clone()).collect())
    }

    fn get_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<JsValue>> {
        Ok(self
            .named
            .borrow()
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v))
    }

    fn set_named(
        &self,
        _vm: &mut Vm,
        _this: Handle,
        name: &str,
        value: JsValue,
    ) -> EcmaResult<Option<bool>> {
        if !self.writable {
            return Ok(Some(false));
        }
        let mut entries = self.named.borrow_mut();
        if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k == name) {
            *slot = value;
        } else {
            entries.push((name.to_string(), value));
        }
        Ok(Some(true))
    }

    fn delete_named(&self, _vm: &mut Vm, _this: Handle, name: &str) -> EcmaResult<Option<bool>> {
        if !self.writable {
            return Ok(Some(false));
        }
        let mut entries = self.named.borrow_mut();
        if let Some(pos) = entries.iter().position(|(k, _)| k == name) {
            entries.remove(pos);
            Ok(Some(true))
        } else {
            Ok(Some(true))
        }
    }
}

fn setup_rule_globals(realm: &mut Realm) -> EcmaResult<()> {
    let specs: [(&str, bool, bool, bool, bool, bool); 5] = [
        ("list", true, false, false, false, false),
        ("named", true, true, false, false, false),
        ("form", true, true, false, false, true),
        ("ds", false, true, true, true, true),
        ("store", false, true, true, true, false),
    ];
    let obj_proto = realm.eval("Object.prototype")?.as_handle();
    {
        let vm = realm.vm_mut();
        for (name, indexed, has_named, writable, enumerable, override_builtins) in specs {
            let proto = vm.heap.alloc_object(obj_proto)?;
            let _ = vm
                .heap
                .set_property(proto, "id", JsValue::from_int(7), &mut vm.shapes)?;
            let obj = vm.heap.alloc_object(Some(proto))?;
            let coll: Rc<dyn HostCollection> = Rc::new(RuleCollection::new(
                indexed,
                has_named,
                writable,
                enumerable,
                override_builtins,
            ));
            vm.set_host_collection(obj, coll)?;
            vm.set_global(name, JsValue::from_handle(obj));
        }
        let plain_proto = vm.heap.alloc_object(obj_proto)?;
        let _ = vm
            .heap
            .set_property(plain_proto, "id", JsValue::from_int(7), &mut vm.shapes)?;
        let plain = vm.heap.alloc_object(Some(plain_proto))?;
        vm.set_global("plain", JsValue::from_handle(plain));
    }
    realm.eval(
        r#"
        for (const g of [list, named, form, ds, store, plain]) {
            Object.getPrototypeOf(g).m = function () { return 1; };
        }
        "#,
    )?;
    Ok(())
}

fn console_lines(realm: &Realm) -> String {
    realm
        .console_output()
        .iter()
        .map(|entry| entry.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn host_collection_rules_matches_spec_and_proxy() -> EcmaResult<()> {
    // 1. Real HostCollection globals in JIT (sync_jit) mode.
    let mut jit_realm = Realm::with_config(VmConfig {
        sync_jit: true,
        ..VmConfig::default()
    })?;
    setup_rule_globals(&mut jit_realm)?;
    jit_realm.eval(HOST_COLLECTION_RULES_JS)?;
    let jit_out = console_lines(&jit_realm);
    assert_eq!(jit_out, "wrong 0 of 31", "jit output: {jit_out}");

    // 2. Real HostCollection globals in interpreter (NOJIT) mode.
    let mut nojit_realm = Realm::with_config(VmConfig {
        hot_threshold: u32::MAX,
        baseline_threshold: u32::MAX,
        jit_loop_free_threshold: u32::MAX,
        max_jit_code_bytes: 0,
        ..VmConfig::default()
    })?;
    nojit_realm.set_jit_enabled(false);
    setup_rule_globals(&mut nojit_realm)?;
    nojit_realm.eval(HOST_COLLECTION_RULES_JS)?;
    let nojit_out = console_lines(&nojit_realm);
    assert_eq!(nojit_out, "wrong 0 of 31", "nojit output: {nojit_out}");

    // 3. Pure-JS Proxy reference implementing Web IDL legacy platform object rules.
    let mut proxy_realm = Realm::new()?;
    proxy_realm.eval(
        r#"
        function isArrayIndex(key) {
            if (typeof key !== 'string') return false;
            var n = key >>> 0;
            return String(n) === key && n < 0xffffffff;
        }
        function makeWebIdlProxy(opts) {
            var proto = { m: function () { return 1; }, id: 7 };
            if (opts.indexed) {
                Object.defineProperty(proto, 'length', {
                    get: function () { return 10; },
                    enumerable: false,
                    configurable: true,
                });
            }
            var target = Object.create(proto);
            var map = Object.create(null);
            if (opts.named) {
                map.a = 1;
                map.id = 2;
            }
            function isVisibleNamed(key) {
                if (!opts.named || typeof key !== 'string' || isArrayIndex(key)) return false;
                if (!(key in map)) return false;
                if (!opts.override && (key in target)) return false;
                return true;
            }
            return new Proxy(target, {
                getOwnPropertyDescriptor: function (t, key) {
                    if (typeof key === 'symbol') return Reflect.getOwnPropertyDescriptor(t, key);
                    if (opts.indexed && isArrayIndex(key)) {
                        var idx = Number(key);
                        if (idx < 10) {
                            return { value: idx, writable: false, enumerable: true, configurable: true };
                        }
                    }
                    var own = Reflect.getOwnPropertyDescriptor(t, key);
                    if (opts.override && isVisibleNamed(key)) {
                        return {
                            value: map[key],
                            writable: opts.writable,
                            enumerable: opts.enumerable,
                            configurable: true,
                        };
                    }
                    if (own) return own;
                    if (isVisibleNamed(key)) {
                        return {
                            value: map[key],
                            writable: opts.writable,
                            enumerable: opts.enumerable,
                            configurable: true,
                        };
                    }
                    return undefined;
                },
                has: function (t, key) {
                    if (typeof key !== 'symbol') {
                        if (opts.indexed && isArrayIndex(key) && Number(key) < 10) return true;
                        if (isVisibleNamed(key)) return true;
                    }
                    return Reflect.has(t, key);
                },
                get: function (t, key, receiver) {
                    if (typeof key !== 'symbol') {
                        if (opts.indexed && isArrayIndex(key)) {
                            var idx = Number(key);
                            if (idx < 10) return idx;
                        }
                        if (opts.override && isVisibleNamed(key)) return map[key];
                        if (Reflect.has(t, key)) return Reflect.get(t, key, receiver);
                        if (isVisibleNamed(key)) return map[key];
                    }
                    return Reflect.get(t, key, receiver);
                },
                set: function (t, key, value, receiver) {
                    if (typeof key !== 'symbol' && opts.writable && opts.named && !isArrayIndex(key)) {
                        if (opts.override || !(key in target)) {
                            map[key] = value;
                            return true;
                        }
                    }
                    return Reflect.set(t, key, value, receiver);
                },
                deleteProperty: function (t, key) {
                    if (typeof key !== 'symbol' && opts.writable && opts.named && !isArrayIndex(key)) {
                        if (key in map) {
                            delete map[key];
                            return true;
                        }
                    }
                    return Reflect.deleteProperty(t, key);
                },
                defineProperty: function (t, key, desc) {
                    if (typeof key !== 'symbol' && opts.named && !isArrayIndex(key) && opts.writable && 'value' in desc) {
                        map[key] = desc.value;
                        return true;
                    }
                    return Reflect.defineProperty(t, key, desc);
                },
                ownKeys: function (t) {
                    var keys = [];
                    if (opts.indexed) {
                        for (var i = 0; i < 10; i++) keys.push(String(i));
                    }
                    if (opts.named) {
                        for (var k of Object.keys(map)) {
                            if (opts.override || !(k in target)) {
                                if (keys.indexOf(k) === -1) keys.push(k);
                            }
                        }
                    }
                    for (var rk of Reflect.ownKeys(t)) {
                        if (keys.indexOf(rk) === -1) keys.push(rk);
                    }
                    return keys;
                },
            });
        }
        var list = makeWebIdlProxy({ indexed: true, named: false, writable: false, enumerable: false, override: false });
        var named = makeWebIdlProxy({ indexed: true, named: true, writable: false, enumerable: false, override: false });
        var form = makeWebIdlProxy({ indexed: true, named: true, writable: false, enumerable: false, override: true });
        var ds = makeWebIdlProxy({ indexed: false, named: true, writable: true, enumerable: true, override: true });
        var store = makeWebIdlProxy({ indexed: false, named: true, writable: true, enumerable: true, override: false });
        var plain = Object.create({ m: function () { return 1; }, id: 7 });
        "#,
    )?;
    proxy_realm.eval(HOST_COLLECTION_RULES_JS)?;
    let proxy_out = console_lines(&proxy_realm);
    assert_eq!(proxy_out, "wrong 0 of 31", "proxy output: {proxy_out}");
    assert_eq!(jit_out, proxy_out);
    assert_eq!(nojit_out, proxy_out);
    Ok(())
}

#[test]
fn host_collection_named_read_cache_attack() -> EcmaResult<()> {
    for (mode, config) in [
        ("default", VmConfig::default()),
        (
            "sync_jit",
            VmConfig {
                sync_jit: true,
                ..VmConfig::default()
            },
        ),
    ] {
        let mut realm = Realm::with_config(config)?;
        let (named_rc, store_rc) = {
            let vm = realm.vm_mut();
            let named_proto = vm.heap.alloc_object(None)?;
            let named = vm.heap.alloc_object(Some(named_proto))?;
            let named_rc = Rc::new(RuleCollection::new(true, true, false, false, false));
            let named_dyn: Rc<dyn HostCollection> = named_rc.clone();
            vm.set_host_collection(named, named_dyn)?;

            let store_proto = vm.heap.alloc_object(None)?;
            let store = vm.heap.alloc_object(Some(store_proto))?;
            let store_rc = Rc::new(RuleCollection::new(false, true, true, true, false));
            let store_dyn: Rc<dyn HostCollection> = store_rc.clone();
            vm.set_host_collection(store, store_dyn)?;

            vm.set_global("named", JsValue::from_handle(named));
            vm.set_global("store", JsValue::from_handle(store));
            (named_rc, store_rc)
        };

        // Warm both readers so JIT compiles the fast host_collection_get_named path.
        realm.eval(
            r#"
            function readNamed() { return named.a; }
            function readStore() { return store.a; }
            var sum = 0;
            for (var i = 0; i < 5000; i++) sum += readNamed() + readStore();
            if (sum !== 10000) throw new Error('warmup sum ' + sum);
            "#,
        )?;

        // (d) Mutate underlying host map directly.
        named_rc
            .named
            .borrow_mut()
            .iter_mut()
            .find(|(k, _)| k == "a")
            .unwrap()
            .1 = JsValue::from_int(11);
        store_rc
            .named
            .borrow_mut()
            .iter_mut()
            .find(|(k, _)| k == "a")
            .unwrap()
            .1 = JsValue::from_int(22);
        let after_host_mut = realm.eval(
            r#"
            var s = 0;
            for (var i = 0; i < 2000; i++) s += readNamed() + readStore();
            s;
            "#,
        )?;
        assert_eq!(
            after_host_mut.as_number(),
            Some(66000.0),
            "{mode}: host map mutation"
        );

        // (a) Add `a` to Object.getPrototypeOf(named) -> prototype shadows non-override host.
        realm.eval("Object.getPrototypeOf(named).a = 42;")?;
        let after_proto_add = realm.eval(
            r#"
            var v = 0;
            for (var i = 0; i < 2000; i++) v = readNamed();
            v;
            "#,
        )?;
        assert_eq!(
            after_proto_add.as_number(),
            Some(42.0),
            "{mode}: prototype add attack"
        );

        // (b) Define own expando `a` on named via Object.defineProperty -> own expando wins.
        realm.eval(
            "Object.defineProperty(named, 'a', { value: 77, configurable: true, enumerable: true, writable: true });",
        )?;
        let after_define = realm.eval(
            r#"
            var v = 0;
            for (var i = 0; i < 2000; i++) v = readNamed();
            v;
            "#,
        )?;
        assert_eq!(
            after_define.as_number(),
            Some(77.0),
            "{mode}: own expando defineProperty attack"
        );

        // (c) Object.setPrototypeOf(store, { a: 99 }) -> new prototype shadows non-override host.
        realm.eval("Object.setPrototypeOf(store, { a: 99 });")?;
        let after_set_proto = realm.eval(
            r#"
            var v = 0;
            for (var i = 0; i < 2000; i++) v = readStore();
            v;
            "#,
        )?;
        assert_eq!(
            after_set_proto.as_number(),
            Some(99.0),
            "{mode}: setPrototypeOf attack"
        );
    }
    Ok(())
}

#[test]
fn host_collection_named_read_fast_path_runs() -> EcmaResult<()> {
    let mut realm = Realm::with_config(ecmar::VmConfig {
        sync_jit: true,
        ..ecmar::VmConfig::default()
    })?;
    setup_rule_globals(&mut realm)?;
    realm.eval(
        r#"
        function benchNamed(n) { var s = 0; for (var i = 0; i < n; i++) s += named.a; return s; }
        function benchStore(n) { var s = 0; for (var i = 0; i < n; i++) s += store.a; return s; }
        benchNamed(10000);
        benchStore(10000);
        "#,
    )?;
    let n = 500_000i32;
    let t0 = std::time::Instant::now();
    let r1 = realm.eval(&format!("benchNamed({n})"))?;
    let d1 = t0.elapsed().as_nanos() as f64 / f64::from(n);
    let t1 = std::time::Instant::now();
    let r2 = realm.eval(&format!("benchStore({n})"))?;
    let d2 = t1.elapsed().as_nanos() as f64 / f64::from(n);
    assert_eq!(r1.as_number(), Some(f64::from(n)));
    assert_eq!(r2.as_number(), Some(f64::from(n)));
    eprintln!("named.a={d1:.1}ns store.a={d2:.1}ns");
    Ok(())
}

const HOST_NAMED_READS_JS: &str = r#"
var n=0,bad=0;function eq(k,g,e){n++;if(g!==e){bad++;console.log('BAD '+k+' got '+String(g)+' expected '+String(e))}}
function loop(f,o,c){var v;for(var i=0;i<(c||3000);i++)v=f(o);return v}
function P(x){return {id:7,submit:function(){return 1},get g(){return this===x.o?'getter':'other'}}}
function mk(ovr){var x={};var p=P(x);var h=__host(true,false,false,ovr,p);x.o=h.o;h.p=p;return h}
[true,false].forEach(function(ovr){var w=ovr?'override ':'normal ';
 var a=mk(ovr),b=mk(ovr);
 // 1. The same reader first sees a form with the name, then one without it
 var r=new Function('o','return o.id');a.add('id',2);eq(w+'has name',loop(r,a.o),ovr?2:7);eq(w+'second object, no name',loop(r,b.o),7);
 // 2. The name is removed later
 var r2=new Function('o','return o.id');a.del('id');a.add('id',3);loop(r2,a.o);a.del('id');eq(w+'name removed',loop(r2,a.o),7);
 // 3. Method on the prototype
 var r3=new Function('o','return typeof o.submit');a.add('submit',5);eq(w+'submit named',loop(r3,a.o),ovr?'number':'function');a.del('submit');eq(w+'submit after removal',loop(r3,a.o),'function');
 // 4. Getter on the prototype
 var r4=new Function('o','return o.g');a.add('g',5);loop(r4,a.o);a.del('g');eq(w+'getter after removal',loop(r4,a.o),'getter');
 // 5. Own property on the object
 var c=mk(ovr),r5=new Function('o','return o.x');c.o.x=1;c.add('x',9);eq(w+'own and named',loop(r5,c.o),ovr?9:1);c.del('x');eq(w+'own after removal',loop(r5,c.o),1);
 // 6. Same shape, but no collection
 var d=mk(ovr),r6=new Function('o','return o.y');d.add('y',4);eq(w+'named y',loop(r6,d.o),4);eq(w+'plain object',loop(r6,Object.create(d.p)),undefined);eq(w+'plain with y',loop(r6,{y:8}),8);eq(w+'again',loop(r6,d.o),4);
 // 7. Name appears on Object.prototype
 var e=mk(ovr),r7=new Function('o','return o.late');e.add('late',4);loop(r7,e.o);Object.prototype.late='proto';eq(w+'late on Object.prototype',loop(r7,e.o),ovr?4:'proto');delete Object.prototype.late;eq(w+'late deleted',loop(r7,e.o),4);
 // 8. Another prototype
 var f=mk(ovr),r8=new Function('o','return o.k');f.add('k',4);loop(r8,f.o);Object.setPrototypeOf(f.o,{k:'np'});eq(w+'new prototype',loop(r8,f.o),ovr?4:'np');
 // 9. null, undefined, numbers after warm-up
 var t='';[null,undefined].forEach(function(v){try{r8(v)}catch(x){t+=x.name}});eq(w+'null',t,'TypeErrorTypeError');eq(w+'number',r8(5),undefined);
});
// 10. Many functions come and go. A cache entry of a dead function must not be used by a new one.
var h=mk(false);h.add('id',2);h.add('q0',10);h.add('zz',11);var wrong=0,first='';
for(var i=0;i<3000;i++){var name=['q0','id','zz','submit'][i%4];var f1=new Function('o','/*'+i+'*/return o.'+name);var v;for(var j=0;j<120;j++)v=f1(h.o);
 var ok=name=='q0'?v===10:name=='zz'?v===11:name=='id'?v===7:typeof v==='function';if(!ok){wrong++;first=first||i+' '+name+' '+String(v)}if(i%300==0){var junk=[];for(var j=0;j<30000;j++)junk.push({j:j})}}
eq('functions that come and go '+first,wrong,0);
console.log('wrong '+bad+' of '+n);
"#;

fn register_host_ctor(realm: &mut Realm) -> EcmaResult<()> {
    let vm = realm.vm_mut();
    let ctor = vm.alloc_host_fn(Box::new(|vm: &mut Vm, args: &[JsValue]| {
        let indexed = args.first().and_then(|v| v.as_bool()).unwrap_or(false);
        let writable = args.get(1).and_then(|v| v.as_bool()).unwrap_or(false);
        let enumerable = args.get(2).and_then(|v| v.as_bool()).unwrap_or(false);
        let override_builtins = args.get(3).and_then(|v| v.as_bool()).unwrap_or(false);
        let proto = args.get(4).and_then(|v| v.as_handle());

        let coll_rc = Rc::new(RuleCollection::new(
            indexed,
            true,
            writable,
            enumerable,
            override_builtins,
        ));
        coll_rc.named.borrow_mut().clear();

        let obj = vm.heap.alloc_object(proto)?;
        let coll: Rc<dyn HostCollection> = coll_rc.clone();
        vm.set_host_collection(obj, coll)?;

        let add_rc = Rc::clone(&coll_rc);
        let add_fn = vm.alloc_host_fn(Box::new(move |vm: &mut Vm, args: &[JsValue]| {
            let key = args
                .first()
                .and_then(|v| v.as_handle())
                .and_then(|h| vm.heap.get_string(h))
                .unwrap_or_default()
                .to_string();
            let val = args.get(1).copied().unwrap_or(JsValue::undefined());
            let mut list = add_rc.named.borrow_mut();
            if let Some((_, slot)) = list.iter_mut().find(|(k, _)| k == &key) {
                *slot = val;
            } else {
                list.push((key, val));
            }
            Ok(JsValue::undefined())
        }))?;

        let del_rc = Rc::clone(&coll_rc);
        let del_fn = vm.alloc_host_fn(Box::new(move |vm: &mut Vm, args: &[JsValue]| {
            let key = args
                .first()
                .and_then(|v| v.as_handle())
                .and_then(|h| vm.heap.get_string(h))
                .unwrap_or_default()
                .to_string();
            del_rc.named.borrow_mut().retain(|(k, _)| k != &key);
            Ok(JsValue::undefined())
        }))?;

        let wrap = vm.heap.alloc_object(None)?;
        let _ = vm
            .heap
            .set_property(wrap, "o", JsValue::from_handle(obj), &mut vm.shapes)?;
        let _ = vm.heap.set_property(wrap, "add", add_fn, &mut vm.shapes)?;
        let _ = vm.heap.set_property(wrap, "del", del_fn, &mut vm.shapes)?;
        Ok(JsValue::from_handle(wrap))
    }))?;
    vm.set_global("__host", ctor);
    Ok(())
}

#[test]
fn host_collection_named_reads_all_modes() -> EcmaResult<()> {
    let modes: [(&str, VmConfig, bool); 5] = [
        ("default", VmConfig::default(), true),
        (
            "HOT=50 SYNC=1",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "HOT=8 SYNC=1",
            VmConfig {
                hot_threshold: 8,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "NOJIT=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        (
            "BASE=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 10,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ];

    for (label, config, jit_enabled) in modes {
        let mut realm = Realm::with_config(config)?;
        if !jit_enabled {
            realm.set_jit_enabled(false);
        }
        register_host_ctor(&mut realm)?;
        realm.eval(HOST_NAMED_READS_JS)?;
        let out = console_lines(&realm);
        assert_eq!(out, "wrong 0 of 35", "{label}: {out}");
    }
    Ok(())
}

#[test]
fn host_collection_named_reads_two_vms_same_thread() -> EcmaResult<()> {
    for (label, make_cfg) in [
        ("default", VmConfig::default as fn() -> VmConfig),
        ("HOT=8 SYNC=1", || VmConfig {
            hot_threshold: 8,
            sync_jit: true,
            ..VmConfig::default()
        }),
    ] {
        let mut realm1 = Realm::with_config(make_cfg())?;
        let mut realm2 = Realm::with_config(make_cfg())?;
        register_host_ctor(&mut realm1)?;
        register_host_ctor(&mut realm2)?;

        realm1.eval(
            r#"
            var p1 = { id: 7 };
            var h1a = __host(true, false, false, true, p1);
            var h1b = __host(true, false, false, true, p1);
            h1a.add('id', 2);
            var r1 = new Function('o', 'return o.id');
            function read1(o, n) { var v; for (var i = 0; i < n; i++) v = r1(o); return v; }
            "#,
        )?;
        realm2.eval(
            r#"
            var p2 = { id: 99 };
            var h2 = __host(true, false, false, false, p2);
            h2.add('id', 2);
            var r2 = new Function('o', 'return o.id');
            function read2(o, n) { var v; for (var i = 0; i < n; i++) v = r2(o); return v; }
            "#,
        )?;

        assert_eq!(
            realm1.eval("read1(h1a.o, 2000)")?.as_number(),
            Some(2.0),
            "{label}: vm1 override hit"
        );
        assert_eq!(
            realm2.eval("read2(h2.o, 2000)")?.as_number(),
            Some(99.0),
            "{label}: vm2 normal proto wins"
        );
        assert_eq!(
            realm1.eval("read1(h1b.o, 2000)")?.as_number(),
            Some(7.0),
            "{label}: vm1 override miss falls back to proto"
        );
        assert_eq!(
            realm2.eval("read2(h2.o, 2000)")?.as_number(),
            Some(99.0),
            "{label}: vm2 normal proto unaffected after vm1"
        );
        assert_eq!(
            realm1.eval("read1(h1a.o, 2000)")?.as_number(),
            Some(2.0),
            "{label}: vm1 override hit unaffected after vm2"
        );
    }
    Ok(())
}

const HOST_COLLECTION_KEYS_JS: &str = r#"
var n = 0, bad = 0;
function eq(k, g, e) {
    n++;
    if (g !== e) {
        bad++;
        console.log('BAD ' + k + ' got ' + String(g) + ' expected ' + String(e));
    }
}
var P = {
    item: function () { return 'proto item'; },
    namedItem: function () { return 'proto namedItem'; },
};
Object.defineProperty(P, 'ro', { value: 'fixed', writable: false, configurable: true });
Object.defineProperty(P, 'go', { get: function () { return 'getter'; }, configurable: true });

// Web IDL key order: indices, supported names in collection order, own string expandos, symbols
var h = __host(true, false, true, false, P);
var o = h.o;
var base = Object.getOwnPropertyNames(o).join();
h.add('p1', 1);
h.add('50', 2);
h.add('b', 3);
var pre = base ? base + ',' : '';
eq('getOwnPropertyNames', Object.getOwnPropertyNames(o).join(), pre + 'p1,50,b');
eq('Reflect.ownKeys', Reflect.ownKeys(o).join(), pre + 'p1,50,b');
eq('Object.keys', Object.keys(o).join(), pre + 'p1,50,b');
eq('Object.values', Object.values(o).join(), '0,1,2,3,4,5,6,7,8,9,1,2,3');
eq('Object.entries', Object.entries(o).map(function (e) { return e[0]; }).join(), pre + 'p1,50,b');
eq('getOwnPropertyDescriptors', Reflect.ownKeys(Object.getOwnPropertyDescriptors(o)).length, Reflect.ownKeys(o).length);
var s = [];
for (var k in o) {
    if (Object.prototype.hasOwnProperty.call(o, k)) s.push(k);
}
eq('for in', s.join(), pre + 'p1,50,b');
var log = [];
Object.assign(new Proxy({}, { set: function (t, k, v) { log.push(k); return true; } }), o);
eq('Object.assign', log.join(), pre + 'p1,50,b');
o.zz = 1;
eq('own property last', Reflect.ownKeys(o).join(), pre + 'p1,50,b,zz');
var y = Symbol('y');
o[y] = 1;
eq('symbol last', Reflect.ownKeys(o).slice(-2).map(String).join(), 'zz,Symbol(y)');

// Prototype property assignment matrix: writable x override_builtins x strict
function rdItem(c) { var v; for (var i = 0; i < 3000; i++) v = c.item; return v; }
function rdNamed(c) { var v; for (var i = 0; i < 3000; i++) v = c.namedItem; return v; }
function wrItem(c, val) { for (var i = 0; i < 3000; i++) c.item = val; }
function wrItemStrict(c, val) { 'use strict'; for (var i = 0; i < 3000; i++) c.item = val; }
function wrNamed(c, val) { for (var i = 0; i < 3000; i++) c.namedItem = val; }
function wrNamedStrict(c, val) { 'use strict'; for (var i = 0; i < 3000; i++) c.namedItem = val; }
function wrRoStrict(c) { 'use strict'; c.ro = 'nope'; }
function wrGoStrict(c) { 'use strict'; c.go = 'nope'; }

var roConfigs = [
    ['ro-normal', false, false],
    ['ro-override', false, true],
];
for (var ci = 0; ci < roConfigs.length; ci++) {
    var cfg = roConfigs[ci];
    var label = cfg[0];
    var c1 = __host(true, cfg[1], true, cfg[2], P).o;
    eq(label + ' sloppy item before', typeof rdItem(c1), 'function');
    wrItem(c1, 'own');
    eq(label + ' sloppy own item', rdItem(c1), 'own');
    delete c1.item;
    eq(label + ' sloppy item after delete', typeof rdItem(c1), 'function');

    eq(label + ' sloppy namedItem before', typeof rdNamed(c1), 'function');
    wrNamed(c1, 'ownN');
    eq(label + ' sloppy own namedItem', rdNamed(c1), 'ownN');
    delete c1.namedItem;
    eq(label + ' sloppy namedItem after delete', typeof rdNamed(c1), 'function');

    var c2 = __host(true, cfg[1], true, cfg[2], P).o;
    wrItemStrict(c2, 'sOwn');
    eq(label + ' strict own item', rdItem(c2), 'sOwn');
    wrNamedStrict(c2, 'sOwnN');
    eq(label + ' strict own namedItem', rdNamed(c2), 'sOwnN');

    // Read-only data property and getter-only accessor on prototype still refuse.
    c2.ro = 'nope';
    eq(label + ' sloppy ro unchanged', c2.ro, 'fixed');
    var roThrew = false;
    try { wrRoStrict(c2); } catch (e) { roThrew = e instanceof TypeError; }
    eq(label + ' strict ro throws', roThrew, true);

    c2.go = 'nope';
    eq(label + ' sloppy go unchanged', c2.go, 'getter');
    var goThrew = false;
    try { wrGoStrict(c2); } catch (e) { goThrew = e instanceof TypeError; }
    eq(label + ' strict go throws', goThrew, true);
}
// Writable collections: set_named stores named values (prototype wins when !override_builtins,
// named wins when override_builtins; prototype getter-only accessor still refuses when !override_builtins).
var rwNormH = __host(true, true, true, false, P);
rwNormH.add('seed', 1);
var rwNorm = rwNormH.o;
wrItem(rwNorm, 'stored');
eq('rw-normal proto wins over named', typeof rdItem(rwNorm), 'function');
var rwGoThrew = false;
try { wrGoStrict(rwNorm); } catch (e) { rwGoThrew = e instanceof TypeError; }
eq('rw-normal strict go throws', rwGoThrew, true);
var rwOvr = __host(true, true, true, true, P).o;
wrItem(rwOvr, 'ovrVal');
eq('rw-override named wins', rdItem(rwOvr), 'ovrVal');

console.log('wrong ' + bad + ' of ' + n);
"#;

#[test]
fn host_collection_keys_and_proto_assign_all_modes() -> EcmaResult<()> {
    let modes: [(&str, VmConfig, bool); 4] = [
        ("default", VmConfig::default(), true),
        (
            "HOT=50 SYNC=1",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "NOJIT=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        (
            "BASE=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 10,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ];

    for (label, config, jit_enabled) in modes {
        let mut realm = Realm::with_config(config)?;
        if !jit_enabled {
            realm.set_jit_enabled(false);
        }
        register_host_ctor(&mut realm)?;
        realm.eval(HOST_COLLECTION_KEYS_JS)?;
        let out = console_lines(&realm);
        assert_eq!(out, "wrong 0 of 37", "{label}: {out}");
    }
    Ok(())
}

#[test]
fn override_builtins_dynamic_has_named_all_modes() -> EcmaResult<()> {
    struct PlainHostData;
    impl HostData for PlainHostData {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    let modes: [(&str, VmConfig, bool); 4] = [
        ("default", VmConfig::default(), true),
        (
            "HOT=50 SYNC=1",
            VmConfig {
                hot_threshold: 50,
                sync_jit: true,
                ..VmConfig::default()
            },
            true,
        ),
        (
            "NOJIT=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: u32::MAX,
                jit_loop_free_threshold: u32::MAX,
                max_jit_code_bytes: 0,
                ..VmConfig::default()
            },
            false,
        ),
        (
            "BASE=1",
            VmConfig {
                hot_threshold: u32::MAX,
                baseline_threshold: 10,
                jit_loop_free_threshold: u32::MAX,
                ..VmConfig::default()
            },
            true,
        ),
    ];

    let script = r#"
        var P = { inherited: 'proto' };
        var h = __host(false, false, true, true, P);
        var o = h.o;
        o.expando = 'own';

        function rdExpando(x) { return x.expando; }
        function rdInherited(x) { return x.inherited; }
        function rdMissing(x) { return x.missing; }

        var bad = 0;
        var n = 0;
        function eq(label, got, want) {
            n++;
            if (got !== want) {
                bad++;
                console.log('FAIL ' + label + ': got ' + got + ' want ' + want);
            }
        }

        // Phase 1: has_named_properties() == false (warm up own & proto ICs).
        for (var i = 0; i < 400; i++) {
            eq('p1-expando-' + i, rdExpando(o), 'own');
            eq('p1-inherited-' + i, rdInherited(o), 'proto');
            eq('p1-missing-' + i, rdMissing(o), undefined);
        }

        // Phase 2: flip has_named_properties() -> true.
        h.add('expando', 'namedOwn');
        h.add('inherited', 'namedProto');
        for (var i = 0; i < 400; i++) {
            eq('p2-expando-' + i, rdExpando(o), 'namedOwn');
            eq('p2-inherited-' + i, rdInherited(o), 'namedProto');
            eq('p2-missing-' + i, rdMissing(o), undefined);
        }

        // Phase 3: flip has_named_properties() -> false again (no stale cache).
        h.del('expando');
        h.del('inherited');
        for (var i = 0; i < 400; i++) {
            eq('p3-expando-' + i, rdExpando(o), 'own');
            eq('p3-inherited-' + i, rdInherited(o), 'proto');
            eq('p3-missing-' + i, rdMissing(o), undefined);
        }

        console.log('wrong ' + bad + ' of ' + n);
    "#;

    for (label, config, jit_enabled) in modes {
        let mut realm = Realm::with_config(config)?;
        if !jit_enabled {
            realm.set_jit_enabled(false);
        }
        register_host_ctor(&mut realm)?;
        // Sanity check cell-header flag behavior: normal object and HostData-only object
        // are never reported as host collections.
        {
            let vm = realm.vm_mut();
            let plain_obj = vm.heap.alloc_object(None)?;
            let hd_obj = vm.heap.alloc_object(None)?;
            vm.heap.set_host_data(hd_obj, Box::new(PlainHostData))?;
            assert!(
                !vm.heap.is_host_collection(plain_obj),
                "{label}: plain object"
            );
            assert!(
                !vm.heap.is_host_collection(hd_obj),
                "{label}: HostData-only object"
            );
            assert!(
                vm.heap.host_collection_rc(plain_obj).is_none(),
                "{label}: plain host_collection_rc"
            );
            assert!(
                vm.heap.host_collection_rc(hd_obj).is_none(),
                "{label}: HostData host_collection_rc"
            );
        }

        realm.eval(script)?;
        let out = console_lines(&realm);
        assert_eq!(out, "wrong 0 of 3600", "{label}: {out}");
    }
    // Timing sanity check (default JIT mode): measure form.expando (has_named=false)
    // and override named-miss (has_named=true, reading own expando).
    {
        let mut realm = Realm::with_config(VmConfig {
            fuel: u64::MAX,
            ..VmConfig::default()
        })?;
        register_host_ctor(&mut realm)?;
        let v = realm.eval(
            r#"
            var P = { inherited: 'proto' };
            var h = __host(false, false, true, true, P);
            var o = h.o;
            o.expando = 42;
            function loopExpando(x, n) { var s = 0; for (var i = 0; i < n; i++) s += x.expando; return s; }
            for (var w = 0; w < 120; w++) loopExpando(o, 100);
            var t0 = Date.now();
            var r0 = loopExpando(o, 2000000);
            var dt0 = Date.now() - t0;
            h.add('other', 1);
            function loopMiss(x, n) { var s = 0; for (var i = 0; i < n; i++) s += x.expando; return s; }
            for (var w = 0; w < 120; w++) loopMiss(o, 100);
            var t1 = Date.now();
            var r1 = loopMiss(o, 2000000);
            var dt1 = Date.now() - t1;
            'expando_no_named=' + (dt0 * 1e6 / 2000000).toFixed(2) + 'ns override_miss=' + (dt1 * 1e6 / 2000000).toFixed(2) + 'ns sum=' + (r0 === r1);
            "#,
        )?;
        println!("{}", realm.format_value(v));
    }
    Ok(())
}
