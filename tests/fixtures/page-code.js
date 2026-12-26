// Reproduces Speedometer page-thread profile without a browser:
// 5 bundled-style SPA subsystems, 70+ distinct non-trivial function bodies,
// static ES2022 source only (no `new Function` / `eval`), deterministic checksum.
'use strict';

// ============================================================================
// Global SPA Registry & Runtime Counters
// ============================================================================
var globalDispatchCount = 0;
var globalPatchCount = 0;
var globalRenderCount = 0;
var globalEventCount = 0;
var globalErrorCaught = 0;
var globalLastRoute = '/items';
var globalRegistry = {
  theme: 'light',
  locale: 'en-US',
  version: 1,
  featureFlags: { fastDiff: true, captureEvents: true, memoSelectors: true },
};

// ============================================================================
// Script 1 — Reactive Store & Reducers
// ============================================================================
const ACT_ADD = 'ITEM_ADD';
const ACT_TOGGLE = 'ITEM_TOGGLE';
const ACT_UPDATE = 'ITEM_UPDATE';
const ACT_REMOVE = 'ITEM_REMOVE';
const ACT_FILTER = 'FILTER_SET';
const ACT_TICK = 'BATCH_TICK';
const ACT_THEME = 'THEME_SET';

function createAction(type, payload, meta) {
  return {
    type: type,
    payload: payload,
    meta: {
      seq: (globalDispatchCount + 1) | 0,
      source: meta || 'ui',
    },
  };
}

function actionAddItem(id, title, category, priority) {
  return createAction(
    ACT_ADD,
    { id: id, title: title, category: category, priority: priority, done: false, weight: (id * 3 + priority) | 0 },
    'add'
  );
}

function actionToggleItem(id) {
  return createAction(ACT_TOGGLE, { id: id }, 'toggle');
}

function actionUpdateItem(id, patch) {
  return createAction(ACT_UPDATE, { id: id, patch: patch }, 'edit');
}

function actionRemoveItem(id) {
  return createAction(ACT_REMOVE, { id: id }, 'remove');
}

function actionSetFilter(query, category, sortBy, showDone) {
  return createAction(
    ACT_FILTER,
    { query: query, category: category, sortBy: sortBy, showDone: showDone },
    'filter'
  );
}

function actionBatchTick(tick, delta) {
  return createAction(ACT_TICK, { tick: tick, delta: delta }, 'scheduler');
}

function itemReducer(items, action) {
  switch (action.type) {
    case ACT_ADD: {
      const next = items.slice();
      next.push({ ...action.payload });
      return next;
    }
    case ACT_TOGGLE: {
      const targetId = action.payload.id;
      const out = new Array(items.length);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        out[i] = it.id === targetId ? { ...it, done: !it.done, weight: (it.weight + 1) | 0 } : it;
      }
      return out;
    }
    case ACT_UPDATE: {
      const targetId = action.payload.id;
      const patch = action.payload.patch;
      const out = new Array(items.length);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        out[i] = it.id === targetId ? { ...it, ...patch } : it;
      }
      return out;
    }
    case ACT_REMOVE: {
      const targetId = action.payload.id;
      const out = [];
      for (let i = 0; i < items.length; i++) {
        if (items[i].id !== targetId) out.push(items[i]);
      }
      return out;
    }
    case ACT_TICK: {
      const delta = action.payload.delta;
      const out = new Array(items.length);
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        out[i] = (i & 3) === (action.payload.tick & 3)
          ? { ...it, weight: (it.weight + delta) | 0 }
          : it;
      }
      return out;
    }
    default:
      return items;
  }
}

function filterReducer(filter, action) {
  switch (action.type) {
    case ACT_FILTER:
      return {
        ...filter,
        query: action.payload.query,
        category: action.payload.category,
        sortBy: action.payload.sortBy,
        showDone: action.payload.showDone,
      };
    case ACT_TICK:
      return { ...filter, rev: (filter.rev + 1) | 0 };
    default:
      return filter;
  }
}

function statsReducer(stats, action) {
  switch (action.type) {
    case ACT_ADD:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0, adds: (stats.adds + 1) | 0 };
    case ACT_REMOVE:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0, removes: (stats.removes + 1) | 0 };
    case ACT_TOGGLE:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0, toggles: (stats.toggles + 1) | 0 };
    case ACT_UPDATE:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0, edits: (stats.edits + 1) | 0 };
    case ACT_TICK:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0, lastTick: action.payload.tick };
    default:
      return { ...stats, totalOps: (stats.totalOps + 1) | 0 };
  }
}

function rootReducer(state, action) {
  const nextItems = itemReducer(state.items, action);
  const nextFilter = filterReducer(state.filter, action);
  const nextStats = statsReducer(state.stats, action);
  const nextTheme = action.type === ACT_THEME ? action.payload.theme : state.theme;
  if (
    nextItems === state.items &&
    nextFilter === state.filter &&
    nextStats === state.stats &&
    nextTheme === state.theme
  ) {
    return state;
  }
  return {
    ...state,
    items: nextItems,
    filter: nextFilter,
    stats: nextStats,
    theme: nextTheme,
    version: (state.version + 1) | 0,
  };
}

function loggerMiddleware(storeApi) {
  let historyCount = 0;
  let lastType = '';
  return function nextLogger(next) {
    return function handleLog(action) {
      historyCount = (historyCount + 1) | 0;
      lastType = typeof action === 'object' && action ? action.type : 'thunk';
      globalDispatchCount = (globalDispatchCount + 1) | 0;
      const res = next(action);
      if (lastType === ACT_FILTER) {
        globalLastRoute = '/items?q=' + (storeApi.getState().filter.query || '');
      }
      return res;
    };
  };
}

function validationMiddleware(storeApi) {
  return function nextValidator(next) {
    return function handleValidate(action) {
      if (action && typeof action === 'object') {
        if (typeof action.type !== 'string' || action.type.length === 0) {
          return storeApi.getState();
        }
      }
      return next(action);
    };
  };
}

function thunkMiddleware(storeApi) {
  return function nextThunk(next) {
    return function handleThunk(action) {
      if (typeof action === 'function') {
        return action(storeApi.dispatch, storeApi.getState);
      }
      return next(action);
    };
  };
}

function createStore(reducer, initialState, middlewares) {
  let currentState = initialState;
  const listeners = [];
  let version = 0;

  function getState() {
    return currentState;
  }

  function getVersion() {
    return version;
  }

  function subscribe(fn) {
    listeners.push(fn);
    return function unsubscribe() {
      const idx = listeners.indexOf(fn);
      if (idx >= 0) listeners.splice(idx, 1);
    };
  }

  function baseDispatch(action) {
    currentState = reducer(currentState, action);
    version = (version + 1) | 0;
    for (let i = 0; i < listeners.length; i++) {
      listeners[i](currentState, action);
    }
    return action;
  }

  let dispatch = baseDispatch;
  if (middlewares && middlewares.length > 0) {
    const api = {
      getState: getState,
      dispatch: function (a) { return dispatch(a); },
    };
    const chain = new Array(middlewares.length);
    for (let i = 0; i < middlewares.length; i++) {
      chain[i] = middlewares[i](api);
    }
    for (let i = chain.length - 1; i >= 0; i--) {
      dispatch = chain[i](dispatch);
    }
  }

  return {
    getState: getState,
    dispatch: dispatch,
    subscribe: subscribe,
    getVersion: getVersion,
  };
}

function createMemoSelector(compute) {
  let hasCache = false;
  let lastA = null;
  let lastB = null;
  let lastResult = null;
  let hits = 0;
  return function select(a, b) {
    if (hasCache && lastA === a && lastB === b) {
      hits = (hits + 1) | 0;
      return lastResult;
    }
    lastA = a;
    lastB = b;
    lastResult = compute(a, b);
    hasCache = true;
    return lastResult;
  };
}

const selectVisibleItems = createMemoSelector(function computeVisible(items, filter) {
  const cat = filter.category;
  const showDone = filter.showDone;
  const q = filter.query;
  const out = [];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (!showDone && it.done) continue;
    if (cat !== 'all' && it.category !== cat) continue;
    if (q.length > 0 && it.title.indexOf(q) < 0) continue;
    out.push(it);
  }
  return out;
});

const selectSummaryStats = createMemoSelector(function computeSummary(items, filter) {
  let doneCount = 0;
  let activeCount = 0;
  let weightSum = 0;
  let highPriority = 0;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.done) doneCount++;
    else activeCount++;
    weightSum = (weightSum + it.weight) | 0;
    if (it.priority >= 3) highPriority++;
  }
  return {
    total: items.length,
    doneCount: doneCount,
    activeCount: activeCount,
    weightSum: weightSum,
    highPriority: highPriority,
    filterRev: filter.rev,
  };
});

// ============================================================================
// Script 2 — Class Component Hierarchy
// ============================================================================
class BaseComponent {
  #state;
  #dirty;
  #renderCount;
  #id;

  constructor(id, initialState) {
    this.#id = id;
    this.#state = initialState || {};
    this.#dirty = true;
    this.#renderCount = 0;
    this.props = {};
    this.domNode = null;
  }

  get id() {
    return this.#id;
  }

  get dirty() {
    return this.#dirty;
  }

  set dirty(val) {
    this.#dirty = !!val;
  }

  get state() {
    return this.#state;
  }

  get renderCount() {
    return this.#renderCount;
  }

  setState(patch) {
    this.#state = { ...this.#state, ...patch };
    this.#dirty = true;
  }

  shouldUpdate(nextProps) {
    if (this.#dirty) return true;
    if (!nextProps) return false;
    return nextProps.version !== this.props.version;
  }

  render() {
    this.#renderCount = (this.#renderCount + 1) | 0;
    this.#dirty = false;
    globalRenderCount = (globalRenderCount + 1) | 0;
    return this.#renderCount;
  }

  mount(domNode) {
    this.domNode = domNode;
    this.#dirty = true;
    return this.render();
  }
}

class ListComponent extends BaseComponent {
  #lastCount;

  constructor(id) {
    super(id, { selectedId: -1, page: 0 });
    this.#lastCount = 0;
  }

  shouldUpdate(nextProps) {
    if (super.shouldUpdate(nextProps)) return true;
    return nextProps.itemCount !== this.#lastCount;
  }

  collectMetrics(items) {
    let sum = 0;
    for (let i = 0; i < items.length; i++) {
      sum = (sum + items[i].weight + (items[i].done ? 3 : 1)) | 0;
    }
    return sum;
  }

  renderEmpty() {
    return { tag: 'div', text: 'empty', count: 0 };
  }

  render(props) {
    const count = super.render();
    const items = (props && props.items) || [];
    this.#lastCount = items.length;
    if (items.length === 0) return this.renderEmpty();
    const metric = this.collectMetrics(items);
    return {
      tag: 'ul',
      count: count,
      itemsLen: items.length,
      metric: metric,
      selectedId: this.state.selectedId,
    };
  }
}

class RowComponent extends BaseComponent {
  #label;

  constructor(id, label) {
    super(id, { expanded: false, clicks: 0 });
    this.#label = label || '';
  }

  get label() {
    return this.#label;
  }

  set label(nextLabel) {
    if (this.#label !== nextLabel) {
      this.#label = nextLabel;
      this.dirty = true;
    }
  }

  toggle() {
    this.setState({ expanded: !this.state.expanded, clicks: (this.state.clicks + 1) | 0 });
  }

  computeScore(item) {
    const base = item ? (item.weight + item.priority * 7) : 0;
    return (base + (this.state.expanded ? 11 : 2) + this.#label.length) | 0;
  }

  render(props) {
    const count = super.render();
    const item = props && props.item;
    if (item && item.title !== this.#label) {
      this.#label = item.title;
    }
    return {
      tag: 'li',
      count: count,
      score: this.computeScore(item),
      labelLen: this.#label.length,
      done: item ? item.done : false,
    };
  }
}

class EditorComponent extends BaseComponent {
  #draft;

  constructor(id) {
    super(id, { valid: true, savedCount: 0 });
    this.#draft = '';
  }

  setDraft(text) {
    this.#draft = text;
    this.setState({ valid: this.validateDraft() });
  }

  validateDraft() {
    const s = this.#draft;
    if (s.length === 0 || s.length > 64) return false;
    return s[0] !== ' ';
  }

  commit() {
    if (!this.validateDraft()) return false;
    const saved = this.#draft;
    this.#draft = '';
    this.setState({ savedCount: (this.state.savedCount + 1) | 0, valid: false });
    return saved;
  }

  render(props) {
    const count = super.render();
    if (props && typeof props.draft === 'string') {
      this.#draft = props.draft;
    }
    return {
      tag: 'form',
      count: count,
      draftLen: this.#draft.length,
      valid: this.validateDraft(),
      saved: this.state.savedCount,
    };
  }
}

class FilterBar extends BaseComponent {
  #sortModes;

  constructor(id) {
    super(id, { query: '', sortIdx: 0, showDone: true });
    this.#sortModes = ['id', 'weight', 'priority', 'title'];
  }

  setQuery(q) {
    this.setState({ query: q });
  }

  cycleSort() {
    const next = (this.state.sortIdx + 1) % this.#sortModes.length;
    this.setState({ sortIdx: next });
    return this.#sortModes[next];
  }

  render(props) {
    const count = super.render();
    const mode = this.#sortModes[this.state.sortIdx];
    const active = props && props.activeCount ? props.activeCount : 0;
    return {
      tag: 'nav',
      count: count,
      modeLen: mode.length,
      queryLen: this.state.query.length,
      active: active,
    };
  }
}

function renderComponentPoly(comp, props) {
  let acc = comp.dirty ? 1 : 0;
  if (comp.shouldUpdate(props)) {
    const out = comp.render(props);
    acc = (acc + out.count + out.tag.length) | 0;
  }
  return (acc + comp.renderCount + comp.id) | 0;
}

// ============================================================================
// Script 3 — Virtual DOM & Tree Diff/Patch (12 shapes -> poly + mega ICs)
// ============================================================================
function makePropsShape(kind, id, title, val) {
  switch (kind % 12) {
    case 0:  return { id: id, kind: 0, value: val, label: title, role: 'item' };
    case 1:  return { label: title, id: id, value: val + 1, kind: 1, active: true };
    case 2:  return { kind: 2, active: false, id: id, value: val + 2, label: title, extra: 1 };
    case 3:  return { value: val + 3, id: id, kind: 3, label: title, tag: 'div' };
    case 4:  return { tag: 'span', value: val + 4, id: id, kind: 4, label: title, w: 10 };
    case 5:  return { w: 12, h: 4, id: id, kind: 5, value: val + 5, label: title };
    case 6:  return { id: id, x: 1, y: 2, value: val + 6, kind: 6, label: title };
    case 7:  return { kind: 7, z: 3, value: val + 7, id: id, label: title, flag: 1 };
    case 8:  return { flag: 0, label: title, id: id, value: val + 8, kind: 8, cls: 'c' };
    case 9:  return { cls: 'd', id: id, kind: 9, value: val + 9, label: title, depth: 2 };
    case 10: return { depth: 3, value: val + 10, kind: 10, id: id, label: title, owner: 5 };
    default: return { owner: 6, label: title, kind: 11, id: id, value: val + 11, rank: 7 };
  }
}

function makeVNodeShape(kind, key, tag, text, idx) {
  switch (kind % 12) {
    case 0:  return { tag: tag, key: key, text: text, idx: idx, props: { id: idx, className: 'vn-0' }, children: [] };
    case 1:  return { key: key, tag: tag, idx: idx, text: text, flag: 1, props: { id: idx, className: 'vn-1' }, children: [] };
    case 2:  return { idx: idx, text: text, tag: tag, key: key, role: 'row', props: { id: idx, className: 'vn-2' }, children: [] };
    case 3:  return { text: text, idx: idx, key: key, tag: tag, tabIndex: 0, props: { id: idx, className: 'vn-3' }, children: [] };
    case 4:  return { tag: tag, text: text, level: 2, key: key, idx: idx, props: { id: idx, className: 'vn-4' }, children: [] };
    case 5:  return { level: 3, tag: tag, key: key, idx: idx, text: text, props: { id: idx, className: 'vn-5' }, children: [] };
    case 6:  return { key: key, hidden: false, tag: tag, text: text, idx: idx, props: { id: idx, className: 'vn-6' }, children: [] };
    case 7:  return { hidden: true, idx: idx, tag: tag, key: key, text: text, props: { id: idx, className: 'vn-7' }, children: [] };
    case 8:  return { tag: tag, area: 'main', text: text, key: key, idx: idx, props: { id: idx, className: 'vn-8' }, children: [] };
    case 9:  return { area: 'list', key: key, tag: tag, idx: idx, text: text, props: { id: idx, className: 'vn-9' }, children: [] };
    case 10: return { idx: idx, mode: 'edit', tag: tag, key: key, text: text, props: { id: idx, className: 'vn-10' }, children: [] };
    default: return { mode: 'view', text: text, idx: idx, key: key, tag: tag, props: { id: idx, className: 'vn-11' }, children: [] };
  }
}

// 6-shape polymorphic reader (hits poly IC)
function readPolyProps6(p) {
  return (p.id + p.value + p.kind + p.label.length) | 0;
}

// 12-shape megamorphic reader (hits >8-shape megamorphic IC)
function readMegaProps12(p) {
  return (p.id + p.value + p.kind + p.label.length) | 0;
}

// 12-shape VNode metadata reader
function readVNodeMeta(vn) {
  return (vn.idx + vn.tag.length + vn.text.length + vn.props.className.length) | 0;
}

function vnode(tag, props, children, key) {
  return {
    tag: tag,
    props: props || {},
    children: children || [],
    key: key !== undefined ? key : null,
    text: '',
  };
}

function cloneVNodeShallow(node, extraProps) {
  return {
    ...node,
    props: { ...node.props, ...extraProps },
  };
}

function buildRowVNode(item, idx, selected) {
  const cls = selected ? 'row selected' : (item.done ? 'row done' : 'row');
  const badge = formatBadge(item.category, item.priority);
  const labelNode = vnode('span', { className: 'title', 'data-id': String(item.id) }, [], 't-' + item.id);
  labelNode.text = item.title;
  const badgeNode = vnode('span', { className: 'badge', 'data-kind': item.category }, [], 'b-' + item.id);
  badgeNode.text = badge;
  const weightNode = vnode('em', { className: 'weight' }, [], 'w-' + item.id);
  weightNode.text = String(item.weight);
  return vnode(
    'li',
    {
      className: cls,
      'data-idx': String(idx),
      'data-prio': String(item.priority),
      'data-done': item.done ? '1' : '0',
    },
    [labelNode, badgeNode, weightNode],
    'row-' + item.id
  );
}

function buildAppVNode(state, visibleItems, selectedId) {
  const activeOnly = visibleItems.filter(function (it) { return !it.done; });
  const totalWeight = visibleItems.reduce(function (acc, it) { return (acc + it.weight) | 0; }, 0);
  const rows = visibleItems.map(function (it, idx) {
    return buildRowVNode(it, idx, it.id === selectedId);
  });
  let tagBonus = 0;
  activeOnly.forEach(function (it) {
    tagBonus = (tagBonus + it.priority) | 0;
  });
  const header = vnode(
    'header',
    { className: 'app-header', 'data-weight': String(totalWeight), 'data-active': String(activeOnly.length) },
    [],
    'hdr'
  );
  header.text = 'items:' + visibleItems.length + '/' + tagBonus;
  const list = vnode(
    'ul',
    { className: 'item-list', 'data-theme': state.theme, 'data-ver': String(state.version) },
    rows,
    'list'
  );
  return vnode('section', { className: 'app-root', 'data-route': globalLastRoute }, [header, list], 'root');
}

function sameProps(prev, next) {
  let countPrev = 0;
  for (const k in prev) {
    countPrev++;
    if (prev[k] !== next[k]) return false;
  }
  let countNext = 0;
  for (const k in next) {
    countNext++;
  }
  return countPrev === countNext;
}

function patchAttrs(domNode, prevProps, nextProps) {
  let changes = 0;
  for (const k in prevProps) {
    if (!(k in nextProps)) {
      domNode.removeAttribute(k);
      changes++;
    }
  }
  for (const k in nextProps) {
    const val = nextProps[k];
    if (prevProps[k] !== val) {
      domNode.setAttribute(k, val);
      changes++;
    }
  }
  globalPatchCount = (globalPatchCount + changes) | 0;
  return changes;
}

function reconcileChildren(parentDom, prevChildren, nextChildren) {
  let ops = 0;
  const prevByKey = new Map();
  for (let i = 0; i < prevChildren.length; i++) {
    const pc = prevChildren[i];
    if (pc.key !== null) {
      prevByKey.set(pc.key, { vnode: pc, dom: parentDom.children[i] || null });
    }
  }
  const nextDomList = new Array(nextChildren.length);
  for (let i = 0; i < nextChildren.length; i++) {
    const nc = nextChildren[i];
    const hit = nc.key !== null ? prevByKey.get(nc.key) : null;
    if (hit && hit.dom) {
      ops = (ops + diffAndPatch(hit.dom, hit.vnode, nc, 1)) | 0;
      nextDomList[i] = hit.dom;
    } else {
      const created = new MiniDomNode(nc.tag, i + 1);
      created.parentNode = parentDom;
      patchAttrs(created, {}, nc.props);
      if (nc.text) created.setText(nc.text);
      for (let c = 0; c < nc.children.length; c++) {
        const ch = nc.children[c];
        const chDom = new MiniDomNode(ch.tag, c + 1);
        patchAttrs(chDom, {}, ch.props);
        if (ch.text) chDom.setText(ch.text);
        created.appendChild(chDom);
      }
      nextDomList[i] = created;
      ops++;
    }
  }
  parentDom.children = nextDomList;
  return ops;
}

function diffAndPatch(domNode, prevNode, nextNode, depth) {
  if (depth > 8) return 0;
  if (!prevNode) {
    let ops = patchAttrs(domNode, {}, nextNode.props);
    if (nextNode.text) domNode.setText(nextNode.text);
    return (ops + reconcileChildren(domNode, [], nextNode.children)) | 0;
  }
  let ops = 0;
  if (prevNode.tag !== nextNode.tag) {
    domNode.tag = nextNode.tag;
    ops++;
  }
  if (!sameProps(prevNode.props, nextNode.props)) {
    ops = (ops + patchAttrs(domNode, prevNode.props, nextNode.props)) | 0;
  }
  if (prevNode.text !== nextNode.text) {
    domNode.setText(nextNode.text);
    ops++;
  }
  if (prevNode.children.length > 0 || nextNode.children.length > 0) {
    ops = (ops + reconcileChildren(domNode, prevNode.children, nextNode.children)) | 0;
  }
  return ops;
}

function measureVNodeTree(node) {
  let acc = node.tag.length + node.text.length + node.children.length;
  for (let i = 0; i < node.children.length; i++) {
    acc = (acc + measureVNodeTree(node.children[i])) | 0;
  }
  return acc;
}

// ============================================================================
// Script 4 — Mini DOM & Event Delegation
// ============================================================================
class MiniClassList {
  constructor() {
    this.tokens = [];
  }
  add(tok) {
    if (this.tokens.indexOf(tok) < 0) this.tokens.push(tok);
  }
  remove(tok) {
    const idx = this.tokens.indexOf(tok);
    if (idx >= 0) this.tokens.splice(idx, 1);
  }
  toggle(tok) {
    const idx = this.tokens.indexOf(tok);
    if (idx >= 0) {
      this.tokens.splice(idx, 1);
      return false;
    }
    this.tokens.push(tok);
    return true;
  }
  contains(tok) {
    return this.tokens.indexOf(tok) >= 0;
  }
  toString() {
    return this.tokens.join(' ');
  }
  hash() {
    let h = 0;
    for (let i = 0; i < this.tokens.length; i++) {
      h = (h + this.tokens[i].length) | 0;
    }
    return h;
  }
}

class MiniDomNode {
  constructor(tag, id) {
    this.tag = tag;
    this.id = id;
    this.parentNode = null;
    this.children = [];
    this.attributes = {};
    this.classList = new MiniClassList();
    this.listeners = null;
    this.captureListeners = null;
    this.text = '';
    this.dirty = true;
  }
  get childCount() {
    return this.children.length;
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }
  insertBefore(child, ref) {
    const idx = this.children.indexOf(ref);
    child.parentNode = this;
    if (idx < 0) this.children.push(child);
    else this.children.splice(idx, 0, child);
    return child;
  }
  setAttribute(name, value) {
    this.attributes[name] = value;
    if (name === 'className' && typeof value === 'string') {
      this.classList.tokens = value.split(' ');
    }
    this.dirty = true;
  }
  getAttribute(name) {
    return this.attributes[name];
  }
  removeAttribute(name) {
    delete this.attributes[name];
    this.dirty = true;
  }
  setText(text) {
    if (this.text !== text) {
      this.text = text;
      this.dirty = true;
    }
  }
  addEventListener(type, fn, capture) {
    if (capture) {
      if (!this.captureListeners) this.captureListeners = {};
      let list = this.captureListeners[type];
      if (!list) {
        list = [];
        this.captureListeners[type] = list;
      }
      list.push(fn);
    } else {
      if (!this.listeners) this.listeners = {};
      let list = this.listeners[type];
      if (!list) {
        list = [];
        this.listeners[type] = list;
      }
      list.push(fn);
    }
  }
  removeEventListener(type, fn, capture) {
    const map = capture ? this.captureListeners : this.listeners;
    if (!map) return;
    const list = map[type];
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) list.splice(idx, 1);
  }
  matchesTag(tag) {
    return this.tag === tag;
  }
}

class MiniEvent {
  constructor(type, target, detail) {
    this.type = type;
    this.target = target;
    this.currentTarget = null;
    this.detail = detail;
    this.phase = 0;
    this.stopped = false;
    this.defaultPrevented = false;
  }
  stopPropagation() {
    this.stopped = true;
  }
  preventDefault() {
    this.defaultPrevented = true;
  }
}

function buildDomPath(target) {
  const path = [];
  let cur = target;
  while (cur) {
    path.push(cur);
    cur = cur.parentNode;
  }
  return path;
}

function dispatchEvent(target, ev) {
  const path = buildDomPath(target);
  const type = ev.type;
  let sum = 0;

  // Capture phase: root -> target (exclusive)
  ev.phase = 1;
  for (let i = path.length - 1; i > 0; i--) {
    const node = path[i];
    ev.currentTarget = node;
    const cmap = node.captureListeners;
    if (cmap) {
      const list = cmap[type];
      if (list) {
        for (let j = 0; j < list.length; j++) {
          try {
            sum = (sum + list[j](ev)) | 0;
          } catch (_err) {
            globalErrorCaught = (globalErrorCaught + 1) | 0;
          }
          globalEventCount = (globalEventCount + 1) | 0;
          if (ev.stopped) return sum;
        }
      }
    }
  }

  // Target & bubble phase: target -> root
  for (let i = 0; i < path.length; i++) {
    ev.phase = i === 0 ? 2 : 3;
    const node = path[i];
    ev.currentTarget = node;
    const bmap = node.listeners;
    if (bmap) {
      const list = bmap[type];
      if (list) {
        for (let j = 0; j < list.length; j++) {
          try {
            sum = (sum + list[j](ev)) | 0;
          } catch (_err) {
            globalErrorCaught = (globalErrorCaught + 1) | 0;
          }
          globalEventCount = (globalEventCount + 1) | 0;
          if (ev.stopped) return sum;
        }
      }
    }
  }
  return sum;
}

function makeClickHandler(id, weight, store) {
  let hits = 0;
  return function onClick(ev) {
    hits = (hits + 1) | 0;
    const tid = ev.target ? ev.target.id : 0;
    if ((hits & 15) === 0 && store) {
      store.dispatch(actionToggleItem((tid % 24) + 1));
    }
    return (hits * weight + id + tid + ev.phase) | 0;
  };
}

function makeInputHandler(id, prefix) {
  let totalChars = 0;
  return function onInput(ev) {
    const s = typeof ev.detail === 'string' ? ev.detail : prefix;
    let h = 0;
    for (let i = 0; i < s.length; i++) {
      h = (h + s.charCodeAt(i)) | 0;
    }
    totalChars = (totalChars + s.length) | 0;
    return (h + totalChars + id) | 0;
  };
}

function makeKeyHandler(id, filterBar) {
  let presses = 0;
  return function onKey(ev) {
    presses = (presses + 1) | 0;
    if (ev.detail === 's' && filterBar) {
      filterBar.cycleSort();
    }
    return (presses + id + ev.phase) | 0;
  };
}

function makeVolatileHandler(id) {
  let calls = 0;
  return function onVolatile(ev) {
    calls = (calls + 1) | 0;
    if ((calls % 29) === 0) {
      throw new Error('transient-' + id);
    }
    return (calls + ev.target.id) | 0;
  };
}

function indexScanDom(node) {
  let acc = 0;
  const tag = node.tag;
  for (let i = 0; i < tag.length; i++) {
    acc = (acc + tag.charCodeAt(i)) | 0;
  }
  const ch = node.children;
  for (let i = 0; i < ch.length; i++) {
    acc = (acc + indexScanDom(ch[i])) | 0;
  }
  return (acc + node.classList.hash()) | 0;
}

// ============================================================================
// Script 5 — Template / String Builder & Tokenizer
// ============================================================================
function escapeHtml(str) {
  let out = '';
  let last = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    let rep = null;
    if (ch === '&') rep = '&amp;';
    else if (ch === '<') rep = '&lt;';
    else if (ch === '>') rep = '&gt;';
    else if (ch === '"') rep = '&quot;';
    else if (ch === "'") rep = '&#39;';
    if (rep !== null) {
      if (i > last) out += str.slice(last, i);
      out += rep;
      last = i + 1;
    }
  }
  if (last === 0) return str;
  if (last < str.length) out += str.slice(last);
  return out;
}

function serializeStyle(styleObj) {
  const parts = [];
  for (const k in styleObj) {
    parts.push(k + ':' + styleObj[k]);
  }
  return parts.join(';');
}

function serializeClasses(classMap) {
  const parts = [];
  for (const k in classMap) {
    if (classMap[k]) parts.push(k);
  }
  return parts.join(' ');
}

function parseQueryString(qs) {
  const out = {};
  const start = qs.length > 0 && qs[0] === '?' ? 1 : 0;
  const pairs = qs.slice(start).split('&');
  for (let i = 0; i < pairs.length; i++) {
    const seg = pairs[i];
    if (seg.length === 0) continue;
    const eq = seg.indexOf('=');
    if (eq < 0) {
      out[seg] = 'true';
    } else {
      const k = seg.slice(0, eq);
      const v = seg.slice(eq + 1);
      out[k] = v;
    }
  }
  return out;
}

function tokenizeFilterExpr(expr) {
  const tokens = [];
  let i = 0;
  const n = expr.length;
  while (i < n) {
    const c = expr[i];
    if (c === ' ' || c === '\t') {
      i++;
      continue;
    }
    if (c === '=' || c === ':' || c === '>' || c === '<' || c === '!') {
      let op = c;
      if (i + 1 < n && expr[i + 1] === '=') {
        op = c + '=';
        i += 2;
      } else {
        i++;
      }
      tokens.push({ kind: 'OP', val: op });
      continue;
    }
    const code = expr.charCodeAt(i);
    if (code >= 48 && code <= 57) {
      let j = i + 1;
      while (j < n && expr.charCodeAt(j) >= 48 && expr.charCodeAt(j) <= 57) j++;
      tokens.push({ kind: 'NUM', val: expr.slice(i, j) });
      i = j;
      continue;
    }
    let j = i + 1;
    while (j < n) {
      const nc = expr[j];
      if (nc === ' ' || nc === '=' || nc === ':' || nc === '>' || nc === '<' || nc === '!') break;
      j++;
    }
    tokens.push({ kind: 'IDENT', val: expr.slice(i, j) });
    i = j;
  }
  return tokens;
}

function evalFilterTokens(tokens, item) {
  let score = 0;
  for (let i = 0; i + 2 < tokens.length; i += 3) {
    const key = tokens[i].val;
    const op = tokens[i + 1].val;
    const rhs = tokens[i + 2].val;
    if (key === 'cat' && op === ':') {
      if (item.category === rhs) score = (score + 10) | 0;
    } else if (key === 'prio' && op === '>=') {
      if (item.priority >= parseInt(rhs, 10)) score = (score + 7) | 0;
    } else if (key === 'done' && op === '=') {
      const want = rhs === '1' || rhs === 'true';
      if (item.done === want) score = (score + 5) | 0;
    } else if (key === 'title' && op === ':') {
      if (item.title.indexOf(rhs) >= 0) score = (score + 13) | 0;
    }
  }
  return score;
}

function buildHtmlSnippet(node, depth) {
  if (depth > 4) return '';
  const attrs = [];
  for (const k in node.props) {
    attrs.push(k + '="' + escapeHtml(String(node.props[k])) + '"');
  }
  const open = attrs.length > 0 ? '<' + node.tag + ' ' + attrs.join(' ') + '>' : '<' + node.tag + '>';
  if (node.children.length === 0) {
    return open + escapeHtml(node.text) + '</' + node.tag + '>';
  }
  const inner = new Array(node.children.length);
  for (let i = 0; i < node.children.length; i++) {
    inner[i] = buildHtmlSnippet(node.children[i], depth + 1);
  }
  return open + inner.join('') + '</' + node.tag + '>';
}

function formatBadge(kind, priority) {
  if (kind === 'work') return priority >= 3 ? 'W!' : 'W';
  if (kind === 'home') return priority >= 3 ? 'H!' : 'H';
  if (kind === 'ops') return priority >= 3 ? 'O!' : 'O';
  return 'G';
}

// Small-count helper functions (called 15-150 times to mirror Speedometer tier mix)
function helperTrimPrefix(s, p) {
  return s.indexOf(p) === 0 ? s.slice(p.length) : s;
}

function helperPadLeft(s, len, ch) {
  let out = s;
  while (out.length < len) out = ch + out;
  return out;
}

function helperCountChar(s, ch) {
  let c = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === ch) c++;
  }
  return c;
}

function helperExtractTag(s) {
  const lt = s.indexOf('<');
  const gt = s.indexOf('>', lt + 1);
  if (lt < 0 || gt < 0) return '';
  return s.slice(lt + 1, gt);
}

function helperParseHexByte(s, pos) {
  const c0 = s.charCodeAt(pos);
  const c1 = s.charCodeAt(pos + 1);
  const hi = c0 >= 97 ? c0 - 87 : c0 >= 65 ? c0 - 55 : c0 - 48;
  const lo = c1 >= 97 ? c1 - 87 : c1 >= 65 ? c1 - 55 : c1 - 48;
  return ((hi & 15) << 4) | (lo & 15);
}

function helperSplitPairs(s, sep) {
  const parts = s.split(sep);
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i].length > 0) out.push(parts[i]);
  }
  return out;
}

function helperJoinNonEmpty(arr, sep) {
  const out = [];
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] && arr[i].length > 0) out.push(arr[i]);
  }
  return out.join(sep);
}

function helperCompareSemver(a, b) {
  const pa = a.split('.');
  const pb = b.split('.');
  for (let i = 0; i < 3; i++) {
    const na = parseInt(pa[i] || '0', 10);
    const nb = parseInt(pb[i] || '0', 10);
    if (na !== nb) return na < nb ? -1 : 1;
  }
  return 0;
}

function helperTruncate(s, maxLen) {
  if (s.length <= maxLen) return s;
  return s.slice(0, maxLen - 3) + '...';
}

function helperCamelToKebab(s) {
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 65 && code <= 90) {
      out += '-' + String.fromCharCode(code + 32);
    } else {
      out += s[i];
    }
  }
  return out;
}

function helperKebabToCamel(s) {
  const parts = s.split('-');
  let out = parts[0] || '';
  for (let i = 1; i < parts.length; i++) {
    const p = parts[i];
    if (p.length > 0) {
      const code = p.charCodeAt(0);
      const head = (code >= 97 && code <= 122) ? String.fromCharCode(code - 32) : p[0];
      out += head + p.slice(1);
    }
  }
  return out;
}

function helperHashStringFNV(s) {
  let h = 2166136261 | 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) | 0;
  }
  return h;
}

function helperQuoteAttr(val) {
  return '"' + escapeHtml(val) + '"';
}

function helperStripComments(s) {
  const idx = s.indexOf('//');
  return idx >= 0 ? s.slice(0, idx) : s;
}

function helperFormatMoney(cents) {
  const neg = cents < 0;
  const abs = neg ? -cents : cents;
  const dollars = (abs / 100) | 0;
  const rem = abs % 100;
  return (neg ? '-' : '') + '$' + dollars + '.' + (rem < 10 ? '0' + rem : String(rem));
}

function helperPluralize(word, n) {
  return n === 1 ? word : word + 's';
}

function helperExtractPathBase(p) {
  const idx = p.lastIndexOf('/');
  return idx >= 0 ? p.slice(idx + 1) : p;
}

function helperMergeClassStrings(a, b) {
  const seen = {};
  const out = [];
  const pa = a.split(' ');
  for (let i = 0; i < pa.length; i++) {
    const t = pa[i];
    if (t && !seen[t]) {
      seen[t] = true;
      out.push(t);
    }
  }
  const pb = b.split(' ');
  for (let i = 0; i < pb.length; i++) {
    const t = pb[i];
    if (t && !seen[t]) {
      seen[t] = true;
      out.push(t);
    }
  }
  return out.join(' ');
}

// ============================================================================
// Initialization & Workload Driver
// ============================================================================
const CATEGORIES = ['work', 'home', 'ops', 'gen'];
const INITIAL_ITEMS = [];
for (let i = 1; i <= 24; i++) {
  INITIAL_ITEMS.push({
    id: i,
    title: 'task-' + CATEGORIES[i & 3] + '-' + i,
    category: CATEGORIES[i & 3],
    priority: (i % 4) + 1,
    done: (i % 5) === 0,
    weight: (i * 7 + 3) | 0,
  });
}

const initialState = {
  items: INITIAL_ITEMS,
  filter: { query: '', category: 'all', sortBy: 'id', showDone: true, rev: 0 },
  stats: { totalOps: 0, adds: 0, removes: 0, toggles: 0, edits: 0, lastTick: 0 },
  theme: 'light',
  version: 0,
};

const store = createStore(rootReducer, initialState, [
  thunkMiddleware,
  validationMiddleware,
  loggerMiddleware,
]);

let subscriberSum = 0;
store.subscribe(function onStoreChange(st) {
  subscriberSum = (subscriberSum + st.version + st.items.length) | 0;
});

// Build component instances
const listComp = new ListComponent(1);
const filterBar = new FilterBar(2);
const editorComp = new EditorComponent(3);
const rowComps = new Array(16);
for (let i = 0; i < 16; i++) {
  rowComps[i] = new RowComponent(10 + i, 'row-' + i);
}
const allComponents = [listComp, filterBar, editorComp];
for (let i = 0; i < rowComps.length; i++) allComponents.push(rowComps[i]);

// Build polymorphic object pools (6-shape and 12-shape)
const poly6Items = new Array(24);
const mega12Items = new Array(24);
const mega12VNodes = new Array(24);
for (let i = 0; i < 24; i++) {
  poly6Items[i] = makePropsShape(i % 6, i + 1, 'p' + (i % 6), i * 3);
  mega12Items[i] = makePropsShape(i % 12, i + 1, 'm' + (i % 12), i * 5);
  mega12VNodes[i] = makeVNodeShape(i % 12, 'k' + i, (i & 1) ? 'div' : 'li', 'txt' + i, i);
}

// Build mini DOM tree with capture & bubble handlers
const domRoot = new MiniDomNode('main', 0);
domRoot.setAttribute('className', 'spa-root app');
const domList = new MiniDomNode('ul', 100);
domRoot.appendChild(domList);
domRoot.addEventListener('click', makeClickHandler(900, 1, null), true);
domList.addEventListener('click', makeClickHandler(901, 2, null), true);
domList.addEventListener('click', makeClickHandler(902, 3, store), false);
domRoot.addEventListener('input', makeInputHandler(903, 'root'), false);
domRoot.addEventListener('keydown', makeKeyHandler(904, filterBar), false);

const domRows = new Array(24);
for (let i = 0; i < 24; i++) {
  const row = new MiniDomNode('li', i + 1);
  row.setAttribute('className', 'row idx-' + (i & 7));
  row.addEventListener('click', makeClickHandler(i + 1, (i & 3) + 1, null), false);
  row.addEventListener('click', makeVolatileHandler(i + 1), false);
  row.addEventListener('input', makeInputHandler(i + 1, 'val-' + i), false);
  row.addEventListener('keydown', makeKeyHandler(i + 1, filterBar), false);
  domList.appendChild(row);
  domRows[i] = row;
}

// Run small-count warm/cold helper suite (15-150 calls each)
let checksum = 0;
for (let i = 0; i < 18; i++) {
  checksum = (checksum + helperTrimPrefix('data-item-' + i, 'data-').length) | 0;
  checksum = (checksum + helperPadLeft(String(i), 6, '0').length) | 0;
  checksum = (checksum + helperCountChar('a/b/c/d/' + i, '/')) | 0;
  checksum = (checksum + helperExtractTag('<span class="x">' + i + '</span>').length) | 0;
  checksum = (checksum + helperParseHexByte('1a2b3c4d', (i & 3) * 2)) | 0;
  checksum = (checksum + helperSplitPairs('a:b::c:' + i, ':').length) | 0;
  checksum = (checksum + helperJoinNonEmpty(['x', '', 'y', null, 'z' + i], '-').length) | 0;
  checksum = (checksum + helperCompareSemver('1.2.' + i, '1.2.9')) | 0;
  checksum = (checksum + helperTruncate('long-label-value-' + i, 12).length) | 0;
}
for (let i = 0; i < 65; i++) {
  checksum = (checksum + helperCamelToKebab('backgroundColorItem' + (i & 7)).length) | 0;
  checksum = (checksum + helperKebabToCamel('border-top-width-' + (i & 7)).length) | 0;
  checksum = (checksum + helperHashStringFNV('key-' + i + '-' + (i & 3))) | 0;
  checksum = (checksum + helperQuoteAttr('val<"' + i + '">').length) | 0;
  checksum = (checksum + helperStripComments('code = ' + i + ' // note').length) | 0;
  checksum = (checksum + helperFormatMoney(i * 137 + 5).length) | 0;
  checksum = (checksum + helperPluralize('item', i & 3).length) | 0;
  checksum = (checksum + helperExtractPathBase('/app/src/comp-' + i + '.js').length) | 0;
  checksum = (checksum + helperMergeClassStrings('btn primary', 'primary active-' + (i & 7)).length) | 0;
}

// Pre-compile filter expressions
const filterExprs = [
  'cat:work prio>=2 done=0',
  'cat:ops prio>=1 title:task',
  'done=0 prio>=3',
  'cat:home done=1',
];
const queryStrings = [
  '?tab=all&sort=weight&page=2&q=task',
  '?tab=ops&sort=priority&filter=active',
  '?q=home&showDone=0&rev=7',
];

// Initial VDOM mount
let prevVTree = null;
const FRAME_CYCLES = 5200;
let nextNewId = 100;

for (let frame = 0; frame < FRAME_CYCLES; frame++) {
  // 1) Store dispatches, middleware & memoized selectors
  store.dispatch(actionBatchTick(frame, (frame & 3) + 1));
  store.dispatch(actionToggleItem((frame % 24) + 1));
  if ((frame & 3) === 0) {
    store.dispatch(actionUpdateItem((frame % 24) + 1, { title: 'task-' + CATEGORIES[frame & 3] + '-' + (frame & 31) }));
  }
  if ((frame % 7) === 0) {
    store.dispatch(actionSetFilter('', frame % 3 === 0 ? 'all' : CATEGORIES[frame & 3], 'weight', (frame & 1) === 0));
  }
  if ((frame % 11) === 0) {
    const addedId = nextNewId++;
    store.dispatch(actionAddItem(addedId, 'dyn-' + addedId, CATEGORIES[frame & 3], (frame % 4) + 1));
    if (store.getState().items.length > 28) {
      store.dispatch(actionRemoveItem(addedId - 4));
    }
  }
  if ((frame % 13) === 0) {
    store.dispatch(function thunkOp(dispatch) {
      dispatch(createAction(ACT_THEME, { theme: (frame & 1) ? 'dark' : 'light' }, 'thunk'));
    });
  }

  const st = store.getState();
  const visible = selectVisibleItems(st.items, st.filter);
  const summary = selectSummaryStats(st.items, st.filter);
  // Repeat selector read with same refs to hit memo cache
  const summaryCached = selectSummaryStats(st.items, st.filter);
  checksum = (checksum + summary.weightSum + summaryCached.activeCount + store.getVersion()) | 0;

  // 2) Polymorphic & megamorphic property reads
  for (let i = 0; i < poly6Items.length; i++) {
    checksum = (checksum + readPolyProps6(poly6Items[i])) | 0;
  }
  for (let i = 0; i < mega12Items.length; i++) {
    checksum = (checksum + readMegaProps12(mega12Items[i])) | 0;
    checksum = (checksum + readVNodeMeta(mega12VNodes[i])) | 0;
  }

  // 3) Class component hierarchy polymorphic rendering
  if ((frame & 3) === 0) {
    editorComp.setDraft('item-' + frame);
    if ((frame & 7) === 0) editorComp.commit();
    filterBar.setQuery(frame & 1 ? 'task' : '');
    filterBar.cycleSort();
  }
  const sharedProps = {
    version: st.version,
    items: visible,
    itemCount: visible.length,
    activeCount: summary.activeCount,
    draft: 'edit-' + (frame & 15),
  };
  for (let i = 0; i < allComponents.length; i++) {
    const comp = allComponents[i];
    if (i >= 3 && visible.length > 0) {
      sharedProps.item = visible[(i + frame) % visible.length];
    }
    checksum = (checksum + renderComponentPoly(comp, sharedProps)) | 0;
  }

  // 4) Virtual DOM build + keyed diff/patch + measure
  const nextVTree = buildAppVNode(st, visible, (frame % 24) + 1);
  const patchedTree = cloneVNodeShallow(nextVTree, { 'data-frame': String(frame) });
  const patchOps = diffAndPatch(domRoot, prevVTree, patchedTree, 0);
  prevVTree = patchedTree;
  checksum = (checksum + patchOps + measureVNodeTree(patchedTree)) | 0;

  // 5) Mini DOM event capture/bubble dispatch with try/catch
  for (let e = 0; e < 8; e++) {
    const target = domRows[(frame * 3 + e) % 24];
    const type = e % 3 === 0 ? 'click' : (e % 3 === 1 ? 'input' : 'keydown');
    const detail = type === 'keydown' ? (e & 1 ? 's' : 'x') : 'ev-' + (frame + e);
    const ev = new MiniEvent(type, target, detail);
    checksum = (checksum + dispatchEvent(target, ev)) | 0;
  }

  // 6) Template / string builder & tokenizer
  const tokens = tokenizeFilterExpr(filterExprs[frame & 3]);
  for (let i = 0; i < visible.length; i++) {
    checksum = (checksum + evalFilterTokens(tokens, visible[i])) | 0;
  }
  const qsObj = parseQueryString(queryStrings[frame % 3]);
  checksum = (checksum + serializeStyle({ color: st.theme === 'dark' ? '#fff' : '#111', padding: '4px' }).length) | 0;
  checksum = (checksum + serializeClasses({ active: true, dark: st.theme === 'dark', empty: visible.length === 0 }).length) | 0;
  if (qsObj.tab) checksum = (checksum + qsObj.tab.length) | 0;

  if ((frame & 3) === 0) {
    const html = buildHtmlSnippet(patchedTree, 0);
    checksum = (checksum + html.length + indexScanDom(domRoot)) | 0;
  }
}

checksum = (
  checksum +
  subscriberSum +
  globalDispatchCount +
  globalPatchCount +
  globalRenderCount +
  globalEventCount +
  globalErrorCaught +
  globalLastRoute.length +
  globalRegistry.version
) | 0;

console.log('checksum', checksum);
