//! Integration tests for Web IDL legacy platform object [`HostCollection`] support.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ecmar::{EcmaResult, Handle, HostCollection, HostData, JsValue, Realm, Vm};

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
