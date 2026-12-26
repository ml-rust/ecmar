// Reproduces Speedometer page-thread profile without a browser:
// ~2,000 distinct functions, class components, closures, 5..15 object shapes
// at shared read sites, event callbacks, and virtual/JS-DOM tree updates.
// Each function runs between 10 and 1,000 times.
'use strict';

class BaseNode {
  constructor(tag, id) {
    this.tag = tag;
    this.id = id;
    this.parent = null;
    this.children = [];
    this.attrs = null;
    this.listeners = null;
    this.text = '';
  }
  appendChild(child) {
    child.parent = this;
    this.children.push(child);
    return child;
  }
  setAttr(k, v) {
    if (!this.attrs) this.attrs = {};
    this.attrs[k] = v;
  }
  getAttr(k) {
    return this.attrs ? this.attrs[k] : undefined;
  }
  addListener(type, fn) {
    if (!this.listeners) this.listeners = {};
    let list = this.listeners[type];
    if (!list) {
      list = [];
      this.listeners[type] = list;
    }
    list.push(fn);
  }
  dispatch(ev) {
    if (!this.listeners) return 0;
    const list = this.listeners[ev.type];
    if (!list) return 0;
    let sum = 0;
    for (let i = 0; i < list.length; i++) {
      sum += list[i](ev);
    }
    return sum;
  }
}

class ElementNode extends BaseNode {
  constructor(tag, id, cls) {
    super(tag, id);
    this.className = cls;
    this.dirty = true;
  }
  get childCount() {
    return this.children.length;
  }
  setText(t) {
    if (this.text !== t) {
      this.text = t;
      this.dirty = true;
    }
  }
}

// 12 distinct object shapes passed through the same polymorphic property readers
// (mimicking VDOM/fiber/style/event/component-props objects on real pages).
function makeItemShape(k, i) {
  switch (k % 12) {
    case 0:  return { id: i, kind: 0, value: i + 1, label: 'a' };
    case 1:  return { label: 'b', id: i, value: i + 2, kind: 1, active: true };
    case 2:  return { kind: 2, active: false, id: i, value: i + 3, label: 'c', extra: 1 };
    case 3:  return { value: i + 4, id: i, kind: 3, label: 'd', tag: 'div' };
    case 4:  return { tag: 'span', value: i + 5, id: i, kind: 4, label: 'e', w: 10 };
    case 5:  return { w: 12, h: 4, id: i, kind: 5, value: i + 6, label: 'f' };
    case 6:  return { id: i, x: 1, y: 2, value: i + 7, kind: 6, label: 'g' };
    case 7:  return { kind: 7, z: 3, value: i + 8, id: i, label: 'h', flag: 1 };
    case 8:  return { flag: 0, label: 'i', id: i, value: i + 9, kind: 8, cls: 'c' };
    case 9:  return { cls: 'd', id: i, kind: 9, value: i + 10, label: 'j', depth: 2 };
    case 10: return { depth: 3, value: i + 11, kind: 10, id: i, label: 'k', owner: 5 };
    default: return { owner: 6, label: 'l', kind: 11, id: i, value: i + 12, rank: 7 };
  }
}

// Polymorphic property readers (hit by 12 shapes + prototype chain lookups).
function readPoly(obj) {
  return (obj.id + obj.value + obj.kind + obj.label.length) | 0;
}
function readPolyProto(node) {
  return (node.id + node.childCount + node.tag.length + node.className.length) | 0;
}

// Build 2,000 distinct functions (component renderers, reducers, handlers).
const FN_COUNT = 2000;
const components = new Array(FN_COUNT);
for (let i = 0; i < FN_COUNT; i++) {
  const k = i & 7;
  // Distinct function bodies so each compiles/runs independently (10..600 runs each).
  const src =
    'return function comp_' + i + '(state, item, node, cb) {' +
    '  let acc = (state.count + item.value + item.id + item.kind) | 0;' +
    '  if (item.label) acc = (acc + item.label.length + ' + k + ') | 0;' +
    '  if (node) { node.setText("v" + (acc & 15)); acc = (acc + node.childCount) | 0; }' +
    '  if (cb) acc = (acc + cb(acc, item)) | 0;' +
    '  return acc;' +
    '};';
  components[i] = (new Function(src))();
}

// Event callback factory with closures.
function makeHandler(seed, multiplier) {
  let calls = 0;
  return function onEvent(ev) {
    calls++;
    return (ev.detail + ev.target.id + seed + calls * multiplier) | 0;
  };
}

// Build small JS DOM tree.
const root = new ElementNode('main', 0, 'app');
const nodes = [];
for (let i = 0; i < 64; i++) {
  const el = new ElementNode(i & 1 ? 'li' : 'div', i + 1, 'row-' + (i & 7));
  el.setAttr('data-idx', i);
  el.addListener('click', makeHandler(i, (i & 3) + 1));
  el.addListener('input', makeHandler(i + 17, 2));
  root.appendChild(el);
  nodes.push(el);
}

const items = [];
for (let i = 0; i < 96; i++) {
  items.push(makeItemShape(i, i));
}

// Mix of call frequencies:
// - 1,400 cold/warm functions run 15 times each
// - 500 medium functions run 80 times each
// - 100 hot functions run 500 times each
const state = { count: 1 };
let checksum = 0;

function runTick(tick) {
  let acc = 0;
  // 1) Polymorphic reads & tree updates
  for (let i = 0; i < items.length; i++) {
    acc = (acc + readPoly(items[i])) | 0;
  }
  for (let i = 0; i < nodes.length; i++) {
    acc = (acc + readPolyProto(nodes[i])) | 0;
    const ev = { type: (i & 1) ? 'click' : 'input', detail: (tick + i) & 31, target: nodes[i] };
    acc = (acc + nodes[i].dispatch(ev)) | 0;
  }
  return acc;
}

// Cold/warm band: 1,400 fns * 15 runs
for (let r = 0; r < 15; r++) {
  state.count = r;
  for (let i = 0; i < 1400; i++) {
    const it = items[(i + r) % items.length];
    const nd = nodes[(i + r) & 63];
    const cb = (i & 3) === 0 ? function (a, x) { return (a + x.id) | 0; } : null;
    checksum = (checksum + components[i](state, it, nd, cb)) | 0;
  }
}

// Medium band: 500 fns * 80 runs
for (let r = 0; r < 80; r++) {
  state.count = r + 15;
  checksum = (checksum + runTick(r)) | 0;
  for (let i = 1400; i < 1900; i++) {
    const it = items[(i + r) % items.length];
    const nd = nodes[(i + r) & 63];
    const cb = (i & 1) === 0 ? (a, x) => (a + x.value) | 0 : null;
    checksum = (checksum + components[i](state, it, nd, cb)) | 0;
  }
}

// Hot band: 100 fns * 500 runs
for (let r = 0; r < 500; r++) {
  state.count = r + 95;
  if ((r & 3) === 0) checksum = (checksum + runTick(r)) | 0;
  for (let i = 1900; i < 2000; i++) {
    const it = items[(i + r) % items.length];
    const nd = nodes[(i + r) & 63];
    checksum = (checksum + components[i](state, it, nd, null)) | 0;
  }
}

console.log('checksum', checksum);
