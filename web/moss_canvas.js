import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SNAP = 16; // one image token, so snapped boxes and LoRA masks line up to the pixel
const COLORS = ["#ff7a6b", "#5ab8ff", "#ffd05a", "#6fdc8c", "#c99bff", "#ff9fd0", "#5fe0d0", "#ffab5c"];
const KINDS = { character: "Person", object: "Object", text: "Text" };
const SHAPES = [["1:1", 1], ["4:5", 4 / 5], ["3:4", 3 / 4], ["2:3", 2 / 3], ["9:16", 9 / 16], ["5:4", 5 / 4], ["4:3", 4 / 3], ["3:2", 3 / 2], ["16:9", 16 / 9], ["21:9", 21 / 9]];
const SIZES = [["1 MP", 1], ["1.5 MP", 1.5], ["1.8 MP", 1.8], ["2 MP", 2], ["2.2 MP", 2.2], ["2.5 MP", 2.5], ["3 MP", 3], ["4 MP", 4]];

document.head.append(Object.assign(document.createElement("link"), {
  rel: "stylesheet", href: new URL("./moss_canvas.css", import.meta.url).href,
}));

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const copy = (v) => JSON.parse(JSON.stringify(v));
/** A picture side from a saved layout, or null when it is not usable. */
const side = (v) => (Number.isFinite(v) ? clamp(Math.round(v / SNAP) * SNAP, 256, 4096) : null);
const newId = () => Math.random().toString(36).slice(2, 10);
const shortName = (name) => name.split(/[\\/]/).pop().replace(/\.safetensors$/, "");

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "style") for (const [k, v] of Object.entries(value)) node.style.setProperty(k, v);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c != null && c !== false));
  return node;
}

// ---- LoRA picker ----

let loraList = null;
const fetchLoras = (fresh) => {
  if (!loraList || fresh) {
    loraList = api.fetchApi("/moss_canvas/loras").then((r) => {
      if (!r.ok) throw new Error(r.statusText);
      return r.json();
    });
    loraList.catch(() => { loraList = null; });
  }
  return loraList;
};

let closePicker = null;
function pickLora(anchor, family, onPick) {
  closePicker?.();
  let items = [], shown = [], hot = 0, showAll = false;
  const list = el("div", { className: "list" });
  const search = el("input", { type: "search", placeholder: "Search LoRAs" });
  const all = el("input", { type: "checkbox", onchange: () => { showAll = all.checked; fill(); } });
  const box = el("div", { className: "mc-pick" }, search, list, el("label", {}, all, "Also show LoRAs made for other models"));
  const close = () => { box.remove(); document.removeEventListener("pointerdown", outside, true); closePicker = null; };
  const outside = (e) => { if (!box.contains(e.target)) close(); };
  const choose = (name) => { close(); onPick(name); };

  function mark(scroll) {
    list.querySelectorAll(".item").forEach((n, i) => {
      n.classList.toggle("hot", i === hot);
      if (scroll && i === hot) n.scrollIntoView({ block: "nearest" });
    });
  }
  function fill() {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    shown = items.filter((i) => (showAll || i.kind === family) && words.every((w) => i.name.toLowerCase().includes(w)));
    hot = 0;
    list.replaceChildren();
    let folder = null;
    shown.forEach((item, i) => {
      const at = Math.max(item.name.lastIndexOf("\\"), item.name.lastIndexOf("/"));
      const dir = at < 0 ? "" : item.name.slice(0, at);
      if (dir !== folder) { folder = dir; if (dir) list.append(el("div", { className: "folder" }, dir)); }
      list.append(el("div", { className: "item", title: item.name, onclick: () => choose(item.name), onpointermove: () => { if (hot !== i) { hot = i; mark(); } } }, shortName(item.name)));
    });
    if (!shown.length) list.append(el("div", { className: "folder" }, items.length ? "No LoRA matches." : "No LoRAs found."));
    mark();
  }
  search.addEventListener("input", fill);
  box.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Escape") close();
    else if (e.key === "Enter" && shown[hot]) choose(shown[hot].name);
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      hot = clamp(hot + (e.key === "ArrowDown" ? 1 : -1), 0, Math.max(shown.length - 1, 0));
      mark(true);
    }
  });
  box.addEventListener("wheel", (e) => e.stopPropagation());
  document.body.append(box);
  const r = anchor.getBoundingClientRect();
  box.style.left = clamp(r.left, 8, Math.max(8, innerWidth - box.offsetWidth - 8)) + "px";
  box.style.height = "400px";
  box.style.top = (r.bottom + 408 < innerHeight ? r.bottom + 6 : Math.max(8, r.top - 406)) + "px";
  document.addEventListener("pointerdown", outside, true);
  closePicker = close;
  list.append(el("div", { className: "folder" }, "Loading"));
  search.focus();
  fetchLoras(true).then((l) => { items = l; fill(); }, (e) => {
    list.replaceChildren(el("div", { className: "folder" }, "Could not load the LoRA list: " + e.message));
  });
}

// ---- the canvas ----

/** A copy of canvas data with everything in place. */
function normal(d) {
  d = d && typeof d === "object" ? copy(d) : {};
  const data = {
    boxes: Array.isArray(d.boxes) ? d.boxes : [],
    overlaps: Array.isArray(d.overlaps) ? d.overlaps : [],
    scene_loras: Array.isArray(d.scene_loras) ? d.scene_loras : [],
    scene_scope: d.scene_scope === "outside" ? "outside" : "everywhere",
  };
  for (const b of data.boxes) b.id ??= newId();
  return data;
}

class MossCanvas {
  constructor(node) {
    this.node = node;
    this.family = node.comfyClass === "KreaCanvas" ? "krea2" : "moss"; // which LoRAs the picker lists
    this.data = { boxes: [], overlaps: [], scene_loras: [], scene_scope: "everywhere" };
    this.sel = null; // index of the selected box, null shows the scene
    this.past = [];
    this.future = [];
    this.linkedSize = null;
    this.backdrop = null;
    this.outlines = {}; // box id: points of the body found in the last image
    this.showBack = true;

    const btn = (label, title, onclick) => el("button", { type: "button", title, onclick }, label);
    this.shape = el("select", { title: "Picture shape", onchange: () => this.applySize() },
      ...SHAPES.map(([n, v]) => el("option", { value: v }, n)));
    this.mega = el("select", { title: "Picture size", onchange: () => this.applySize() }, ...SIZES.map(([n, v]) => el("option", { value: v }, n)));
    this.sizeText = el("span", { className: "mc-dim" });
    this.undoBtn = btn("Undo", "Undo (Ctrl+Z)", () => this.undo());
    this.redoBtn = btn("Redo", "Redo (Ctrl+Y)", () => this.redo());
    this.backBtn = btn("", "Show or hide the picture behind the boxes", () => { this.showBack = !this.showBack; this.draw(); });
    this.file = el("input", { type: "file", accept: "image/*", onchange: () => { this.loadGuide(this.file.files[0]); this.file.value = ""; } });
    this.loadBtn = btn("Load image", "Put a picture behind the boxes to draw on. It is not used for the render, and the result replaces it. You can also drop a picture on the canvas.", () => this.file.click());
    this.stage = el("div", { className: "mc-stage" });
    this.room = el("div", { className: "mc-room" }, this.stage);
    this.tabs = el("div", { className: "mc-tabs" });
    this.panel = el("div", { className: "mc-panel" });
    // Holds the keyboard focus while boxes are edited. ComfyUI leaves keys typed in a text field alone,
    // otherwise Ctrl+Z would also undo in the graph and Delete would remove the node.
    this.keys = el("textarea", { className: "mc-keys", readOnly: true, "aria-label": "Canvas" });
    this.root = el("div", { className: "mc" }, this.keys,
      el("div", { className: "mc-bar" }, this.shape, this.mega, this.sizeText, el("span", { className: "gap" }), this.loadBtn, this.backBtn, this.undoBtn, this.redoBtn),
      this.room, this.tabs, this.panel, this.layoutBar(btn));

    this.stage.addEventListener("pointerdown", (e) => this.pointerDown(e));
    this.stage.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); });
    // a dropped picture would otherwise open as a workflow
    this.stage.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); e.stopPropagation(); } });
    this.stage.addEventListener("drop", (e) => {
      const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
      if (!file) return;
      e.preventDefault();
      e.stopPropagation();
      this.loadGuide(file);
    });
    this.root.addEventListener("keydown", (e) => this.keyDown(e));
    // scrolling the panel must not zoom the graph
    this.panel.addEventListener("wheel", (e) => { if (this.panel.scrollHeight > this.panel.clientHeight) e.stopPropagation(); }, { passive: true });
    this.observer = new ResizeObserver(() => this.fit());
    this.observer.observe(this.room);
    this.refresh();
  }

  // state

  getValue() { return JSON.stringify(this.data); }

  setValue(value) {
    let d;
    try { d = typeof value === "string" ? JSON.parse(value || "{}") : value; } catch { d = null; }
    this.data = normal(d);
    this.sel = null;
    this.past = [];
    this.future = [];
    this.refresh();
  }

  /** Take over a layout that another extension keeps (see embed). Ctrl+Z brings the old boxes back. */
  receive({ canvas, width, height } = {}) {
    const before = this.getValue(), past = this.past;
    let sized = false;
    for (const [name, v] of [["width", side(width)], ["height", side(height)]]) {
      const w = this.widget(name);
      if (!w || !v || w.value === v || this.isLinked(name)) continue;
      w.value = v;
      w.callback?.(v);
      sized = true;
    }
    this.setValue(canvas);
    this.past = this.getValue() === before ? past : [...past, before].slice(-100);
    this.refresh();
    if (sized) this.grow();
  }

  /** Remember the state before a change. Repeats with the same tag (typing, sliding) become one undo step. */
  save(tag = null) {
    if (tag && tag === this.lastTag) return;
    this.lastTag = tag;
    this.past.push(this.getValue());
    if (this.past.length > 100) this.past.shift();
    this.future = [];
  }
  touched() {
    this.node.graph?.setDirtyCanvas?.(true, true);
    const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
    (tracker?.captureCanvasState ?? tracker?.checkState)?.call(tracker); // marks the workflow as changed
  }
  change(fn, tag) { this.save(tag); fn(); this.refresh(); this.touched(); }
  step(from, to) {
    if (!from.length) return;
    to.push(this.getValue());
    this.data = JSON.parse(from.pop());
    this.lastTag = null;
    if (this.sel !== null && this.sel >= this.data.boxes.length) this.sel = null;
    this.refresh();
    this.touched();
  }
  undo() { this.step(this.past, this.future); }
  redo() { this.step(this.future, this.past); }

  focus() { this.keys.focus({ preventScroll: true }); }

  widget(name) { return this.node.widgets?.find((w) => w.name === name); }
  isLinked(name) { return this.node.inputs?.some((i) => (i.widget?.name ?? i.name) === name && i.link != null); }
  get size() {
    const read = (name, i) => (this.isLinked(name) && this.linkedSize ? this.linkedSize[i] : Number(this.widget(name)?.value) || 1024);
    return [read("width", 0), read("height", 1)];
  }
  /** Let the two lists show the real shape and size, which also come from the workflow or the fields above. */
  showSize() {
    const [w, h] = this.size;
    const show = (list, known, value, label) => {
      // sides are rounded to whole tokens, so the numbers are never exact
      const off = ([, v]) => Math.abs(Math.log(value / v));
      const near = known.reduce((a, b) => (off(b) < off(a) ? b : a));
      list.querySelector(".own")?.remove();
      if (off(near) < 0.03) { list.value = near[1]; return; }
      list.prepend(el("option", { value, className: "own" }, label));
      list.value = value;
    };
    const mp = (w * h) / (1024 * 1024), short = (v) => +v.toFixed(2);
    show(this.shape, SHAPES, w / h, w >= h ? `${short(w / h)}:1` : `1:${short(h / w)}`);
    show(this.mega, SIZES, mp, `${short(mp)} MP`);
  }
  applySize(ratio = Number(this.shape.value)) {
    const area = Number(this.mega.value) * 1024 * 1024;
    const round = (v) => clamp(Math.round(v / SNAP) * SNAP, 256, 4096);
    for (const [name, v] of [["width", round(Math.sqrt(area * ratio))], ["height", round(Math.sqrt(area / ratio))]]) {
      const w = this.widget(name);
      if (w) { w.value = v; w.callback?.(v); }
    }
    // keep the boxes on the token grid of the new size
    const [w, h] = this.size;
    for (const b of this.data.boxes) {
      const x0 = this.snap(b.x, 0, {}), y0 = this.snap(b.y, 1, {});
      b.w = Math.max(this.snap(b.x + b.w, 0, {}) - x0, SNAP / w);
      b.h = Math.max(this.snap(b.y + b.h, 1, {}) - y0, SNAP / h);
      b.x = Math.min(x0, 1 - b.w);
      b.y = Math.min(y0, 1 - b.h);
    }
    this.refresh();
    this.grow();
    this.touched();
  }

  // saved layouts

  /** [{ name, width, height, canvas }]. Kept in the node's properties, so they travel with the workflow file. */
  get layouts() {
    const list = this.node.properties?.stagehand_layouts;
    return Array.isArray(list) ? list : [];
  }
  layoutBar(btn) {
    this.layoutName = el("input", { type: "text", placeholder: "Layout name", oninput: () => this.showLayouts(), onkeydown: (e) => { if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) this.saveLayout(); } });
    this.layoutSave = btn("Save layout", "", () => this.saveLayout());
    this.layoutList = el("select", { title: "Saved layouts", onchange: () => this.showLayouts() });
    this.layoutLoad = btn("Load layout", "Replace the boxes with this layout. Ctrl+Z brings the old boxes back.", () => this.loadLayout());
    this.layoutDelete = btn("Delete", "Remove this layout from the workflow", () => this.deleteLayout());
    return el("div", { className: "mc-bar mc-layouts" }, this.layoutName, this.layoutSave, el("span", { className: "gap" }), this.layoutList, this.layoutLoad, this.layoutDelete);
  }
  showLayouts(pick = this.layoutList.value) {
    const names = this.layouts.map((l) => l.name), name = this.layoutName.value.trim();
    this.layoutList.replaceChildren(...(names.length ? names.map((n) => el("option", { value: n }, n)) : [el("option", { value: "" }, "No saved layouts")]));
    this.layoutList.value = names.includes(pick) ? pick : names[0] ?? "";
    this.layoutList.disabled = this.layoutLoad.disabled = this.layoutDelete.disabled = !names.length;
    this.layoutSave.disabled = !name;
    this.layoutSave.title = names.includes(name) ? "Replace the saved layout with this name" : "Keep the boxes, their texts and LoRAs, and the picture size in this workflow. Save the workflow to keep them.";
  }
  setLayouts(list, pick) {
    (this.node.properties ??= {}).stagehand_layouts = list;
    this.showLayouts(pick);
    this.touched();
  }
  saveLayout() {
    const name = this.layoutName.value.trim();
    if (!name) return;
    const [width, height] = this.size;
    const saved = { name, width, height, canvas: copy(this.data) };
    const known = this.layouts.some((l) => l.name === name);
    this.setLayouts(known ? this.layouts.map((l) => (l.name === name ? saved : l)) : [...this.layouts, saved], name);
  }
  loadLayout() {
    const saved = this.layouts.find((l) => l.name === this.layoutList.value);
    if (!saved) return;
    this.save();
    this.data = normal(saved.canvas);
    this.sel = null;
    for (const name of ["width", "height"]) {
      const w = this.widget(name);
      if (w && saved[name] && !this.isLinked(name)) { w.value = saved[name]; w.callback?.(saved[name]); }
    }
    this.layoutName.value = saved.name; // saving again updates the layout that was loaded
    this.refresh();
    this.grow();
    this.touched();
  }
  deleteLayout() { this.setLayouts(this.layouts.filter((l) => l.name !== this.layoutList.value)); }

  // the picture behind the boxes: the last result, or one that was loaded to draw on

  /** The loaded picture. Saved with the workflow, but not part of the prompt. */
  get guide() { return this.node.properties?.stagehand_guide; }
  async loadGuide(file) {
    if (!file) return;
    try {
      const { width, height } = await createImageBitmap(file);
      const body = new FormData();
      body.append("image", file);
      body.append("subfolder", "stagehand");
      const saved = await api.fetchApi("/upload/image", { method: "POST", body });
      if (!saved.ok) throw new Error(saved.statusText);
      const { name, subfolder, type } = await saved.json();
      const last = (await this.renders()).find((r) => this.imageOf(r));
      (this.node.properties ??= {}).stagehand_guide = { filename: name, subfolder, type, after: last?.prompt ?? null };
      this.showBack = true;
      this.showGuide();
      // give the canvas the shape of the picture, at the same size
      if (!this.isLinked("width") && !this.isLinked("height")) this.applySize(width / height);
      this.touched();
    } catch (e) {
      app.extensionManager?.toast?.add({ severity: "error", summary: "Could not load the image", detail: e.message, life: 6000 });
    }
  }
  showGuide() {
    this.backdrop = this.url(this.guide);
    this.outlines = {};
    this.draw();
  }
  url({ filename, subfolder = "", type = "output" }) { return api.apiURL("/view?" + new URLSearchParams({ filename, subfolder, type })); }
  /** The renders of this workflow, newest first. */
  async renders() {
    if (!this.workflow) return [];
    try { return await (await api.fetchApi("/moss_canvas/results?" + new URLSearchParams({ workflow: this.workflow }))).json(); } catch { return []; }
  }
  imageOf(render) { return Object.entries(render.images).findLast(([id]) => this.gets(id))?.[1]; }
  get workflow() { return (this.node.graph?.rootGraph ?? this.node.graph)?.id; }
  /** Whether the image of this node was made with this canvas. */
  gets(id) {
    const source = this.node.graph?.getNodeById?.(Number(inner(id))) ?? this.node.graph?.getNodeById?.(inner(id));
    return !!source && feeds(this.node, source);
  }
  /** Show the image and the outlines of a render that just finished, or else of the last one of this workflow. */
  async recall(done) {
    if (this.guide && !done) this.showGuide();
    const renders = await this.renders();
    const at = renders.findIndex((r) => (done ? r.prompt === done.prompt : this.imageOf(r)));
    if (at < 0 || !canvases.has(this)) return;
    if (this.guide) {
      if (!done && renders[at].prompt === this.guide.after) return; // nothing was made since it was loaded
      delete this.node.properties.stagehand_guide;
      this.touched();
    }
    this.backdrop = this.url(done?.image ?? this.imageOf(renders[at]));
    // a render that reused everything up to the image has no outlines of its own, they come from the one before
    const own = (r) => Object.entries(r.outlines).find(([id]) => inner(id) === String(this.node.id))?.[1];
    this.outlines = renders.slice(at).map(own).find(Boolean) ?? {};
    this.draw();
  }

  color(i) { return this.data.boxes[i].color ?? COLORS[i % COLORS.length]; }
  freeColor() {
    const used = this.data.boxes.map((_, i) => this.color(i));
    return COLORS.find((c) => !used.includes(c)) ?? COLORS[this.data.boxes.length % COLORS.length];
  }
  title(i) {
    const b = this.data.boxes[i];
    const words = (b.kind === "text" && b.text ? `"${b.text}"` : b.caption || "").trim();
    return `${i + 1} ${words ? words.slice(0, 28) : KINDS[b.kind]}`;
  }

  // overlaps

  claims(b) { return b.kind === "character" || (b.loras ?? []).some((l) => l.name && l.on !== false && l.strength !== 0); }

  /** Every pair of boxes that share some ground, with the one that owns it. Mirrors Layout.owner in layout.py. */
  overlaps() {
    const out = [], list = this.data.boxes;
    for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) {
      const a = list[i], b = list[j];
      if (a.on === false || b.on === false || (!this.claims(a) && !this.claims(b))) continue;
      const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y);
      const w = Math.min(a.x + a.w, b.x + b.w) - x, h = Math.min(a.y + a.h, b.y + b.h) - y;
      if (w < 1e-6 || h < 1e-6) continue;
      const set = this.data.overlaps.find((o) => (o.a === a.id && o.b === b.id) || (o.a === b.id && o.b === a.id));
      const owner = set ? (set.owner === a.id ? i : j) : this.claims(a) !== this.claims(b) ? (this.claims(a) ? i : j) : j;
      out.push({ i, j, owner, x, y, w, h, shown: !!set || (this.claims(a) && this.claims(b)) });
    }
    return out;
  }
  setOwner(i, j, owner) {
    this.change(() => {
      const [a, b] = [this.data.boxes[i].id, this.data.boxes[j].id];
      this.data.overlaps = this.data.overlaps.filter((o) => !([a, b].includes(o.a) && [a, b].includes(o.b)));
      this.data.overlaps.push({ a, b, owner: this.data.boxes[owner].id });
    });
  }

  // pointer

  at(e) {
    const r = this.stage.getBoundingClientRect(); // includes the graph's zoom
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }
  snap(v, axis, e) {
    const size = this.size[axis];
    const grid = e.altKey ? 1 : SNAP;
    return clamp((Math.round((v * size) / grid) * grid) / size, 0, 1);
  }

  pointerDown(e) {
    if (e.button !== 0) return;
    if (e.target.closest(".mc-own")) { e.stopPropagation(); return; } // its click switches the owner
    e.preventDefault();
    e.stopPropagation();
    this.focus();
    const grip = e.target.closest(".mc-grip");
    const hit = e.target.closest(".mc-box");
    const [px, py] = this.at(e);
    const before = this.getValue();
    let mode, box, start, moved = false;

    if (grip && !e.shiftKey) { mode = grip.dataset.dir; box = this.data.boxes[this.sel]; }
    else if (hit && !e.shiftKey) {
      mode = "move";
      this.sel = Number(hit.dataset.i);
      box = this.data.boxes[this.sel];
      this.refresh();
    } else { mode = "new"; }
    if (box) start = { ...box };

    const move = (ev) => {
      const [x, y] = this.at(ev);
      if (!moved && Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) < 4) return;
      if (!moved) {
        moved = true;
        if (mode === "new") {
          box = { id: newId(), kind: "character", caption: "", text: "", loras: [], color: this.freeColor(), x: 0, y: 0, w: 0, h: 0 };
          this.data.boxes.push(box);
          this.sel = this.data.boxes.length - 1;
        }
      }
      if (mode === "new") {
        const [x0, x1] = [this.snap(px, 0, ev), this.snap(x, 0, ev)].sort((a, b) => a - b);
        const [y0, y1] = [this.snap(py, 1, ev), this.snap(y, 1, ev)].sort((a, b) => a - b);
        Object.assign(box, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
      } else if (mode === "move") {
        box.x = clamp(this.snap(start.x + x - px, 0, ev), 0, 1 - start.w);
        box.y = clamp(this.snap(start.y + y - py, 1, ev), 0, 1 - start.h);
      } else {
        const least = [SNAP / this.size[0], SNAP / this.size[1]];
        let [x0, y0, x1, y1] = [start.x, start.y, start.x + start.w, start.y + start.h];
        if (mode.includes("w")) x0 = Math.min(this.snap(x0 + x - px, 0, ev), x1 - least[0]);
        if (mode.includes("e")) x1 = Math.max(this.snap(x1 + x - px, 0, ev), x0 + least[0]);
        if (mode.includes("n")) y0 = Math.min(this.snap(y0 + y - py, 1, ev), y1 - least[1]);
        if (mode.includes("s")) y1 = Math.max(this.snap(y1 + y - py, 1, ev), y0 + least[1]);
        Object.assign(box, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
      }
      this.draw();
    };
    const up = () => {
      removeEventListener("pointermove", move, true);
      removeEventListener("pointerup", up, true);
      removeEventListener("pointercancel", up, true);
      let made = false;
      if (mode === "new") {
        // a slip of the mouse is not a box
        if (box && (box.w * this.size[0] < 2 * SNAP || box.h * this.size[1] < 2 * SNAP)) { this.data.boxes.pop(); box = null; }
        if (!box) this.sel = null;
        made = !!box;
      }
      if (this.getValue() !== before) {
        this.past.push(before);
        this.future = [];
        this.lastTag = null;
        this.touched();
      }
      this.refresh();
      if (made) this.panel.querySelector("textarea")?.focus({ preventScroll: true });
    };
    addEventListener("pointermove", move, true);
    addEventListener("pointerup", up, true);
    addEventListener("pointercancel", up, true);
  }

  // keys

  keyDown(e) {
    e.stopPropagation(); // ComfyUI's shortcuts would delete or copy the node
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { app.queuePrompt(0); return; }
    if (e.target !== this.keys && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    const key = e.key.toLowerCase();
    const ctrl = e.ctrlKey || e.metaKey;
    const arrows = { arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1] };
    if (ctrl && key === "z") e.shiftKey ? this.redo() : this.undo();
    else if (ctrl && key === "y") this.redo();
    else if (this.sel === null) return;
    else if (key === "delete" || key === "backspace") this.remove();
    else if (ctrl && key === "d") this.duplicate();
    else if (key === "escape") { this.sel = null; this.refresh(); }
    else if (key === "[") this.reorder(-1);
    else if (key === "]") this.reorder(1);
    else if (arrows[key]) {
      const b = this.data.boxes[this.sel], [dx, dy] = arrows[key], px = e.altKey ? 1 : SNAP;
      this.change(() => {
        b.x = clamp(b.x + (dx * px) / this.size[0], 0, 1 - b.w);
        b.y = clamp(b.y + (dy * px) / this.size[1], 0, 1 - b.h);
      }, "nudge" + this.sel);
    } else return;
    e.preventDefault();
  }

  remove() {
    this.change(() => {
      const [{ id }] = this.data.boxes.splice(this.sel, 1);
      this.data.overlaps = this.data.overlaps.filter((o) => o.a !== id && o.b !== id);
      this.sel = null;
    });
    this.focus(); }
  duplicate() {
    this.change(() => {
      const b = copy(this.data.boxes[this.sel]);
      b.id = newId();
      b.color = this.freeColor();
      b.x = b.x + b.w * 1.5 <= 1 ? b.x + b.w / 2 : Math.max(0, b.x - b.w / 2);
      this.data.boxes.push(b);
      this.sel = this.data.boxes.length - 1;
    });
  }
  reorder(by) {
    const to = this.sel + by, list = this.data.boxes;
    if (to < 0 || to >= list.length) return;
    this.change(() => {
      list.forEach((b, i) => { b.color = this.color(i); }); // keep colours when the order changes
      [list[this.sel], list[to]] = [list[to], list[this.sel]];
      this.sel = to;
    });
  }

  // drawing

  /** Room for a picture as wide as the node, within reason for tall shapes. */
  wantedHeight() {
    const [w, h] = this.size;
    const around = 338; // toolbar, tabs, panel and saved layouts
    return Math.round(around + clamp(((this.node.size[0] - 30) * h) / w, 240, 720));
  }
  /** Make the node tall enough after its shape changed, keeping the width. */
  grow() {
    const node = this.node;
    const least = node.computeSize?.()[1] ?? node.size[1];
    node.setSize([node.size[0], least]);
    node.setDirtyCanvas?.(true, true);
  }

  fit() {
    if (!this.embedded) this.root.style.minHeight = this.wantedHeight() + "px"; // Nodes 2.0 sizes nodes by their content
    const [w, h] = this.size, rw = this.room.clientWidth, rh = this.room.clientHeight;
    if (!rw || !rh) return;
    const s = Math.min(rw / w, rh / h);
    Object.assign(this.stage.style, { width: w * s + "px", height: h * s + "px", left: (this.embedded ? 0 : (rw - w * s) / 2) + "px", top: (rh - h * s) / 2 + "px" });
  }

  draw() {
    const [W, H] = this.size;
    this.fit();
    const linked = this.isLinked("width") || this.isLinked("height");
    this.sizeText.textContent = `${W} × ${H}${linked ? " (linked)" : ""}`;
    this.showSize();
    this.shape.disabled = this.mega.disabled = linked;
    this.backBtn.disabled = !this.backdrop;
    this.backBtn.hidden = !!this.embedded && !this.guide; // renders are only shown in the node
    this.backBtn.textContent = this.guide ? "Your image" : "Last image";
    this.backBtn.classList.toggle("on", !!this.backdrop && this.showBack);
    this.undoBtn.disabled = !this.past.length;
    this.redoBtn.disabled = !this.future.length;

    const children = [];
    if (this.backdrop && this.showBack) children.push(el("img", { className: `mc-back${this.guide ? " guide" : ""}`, src: this.backdrop, draggable: false, onerror: (e) => e.target.remove() }));
    if (!this.data.boxes.length) children.push(el("div", { className: "mc-hint" }, "Drag here to draw a box for each person, object or text"));
    this.data.boxes.forEach((b, i) => {
      const sel = i === this.sel, loras = (b.loras ?? []).filter((l) => l.name && l.on !== false);
      const box = el("div", {
        className: `mc-box${sel ? " sel" : ""}${loras.length ? " lora" : ""}${b.on === false ? " off" : ""}`,
        style: { "--c": this.color(i), left: b.x * 100 + "%", top: b.y * 100 + "%", width: b.w * 100 + "%", height: b.h * 100 + "%" },
      },
      el("div", { className: "mc-tag" }, el("span", {}, `${i + 1} ${KINDS[b.kind]}`)),
      loras.length > 0 && el("div", { className: "mc-note chip" }, loras.map((l) => shortName(l.name)).join(" + ")),
      el("div", { className: "mc-note" }, (b.kind === "text" && b.text ? `"${b.text}" ` : "") + (b.caption ?? "")));
      box.dataset.i = i;
      if (sel) {
        box.append(el("div", { className: "mc-size" }, `${Math.round(b.w * W)} × ${Math.round(b.h * H)}`));
        for (const [dir, x, y] of [["nw", 0, 0], ["n", 50, 0], ["ne", 100, 0], ["e", 100, 50], ["se", 100, 100], ["s", 50, 100], ["sw", 0, 100], ["w", 0, 50]]) {
          const cursor = { nw: "nwse", se: "nwse", ne: "nesw", sw: "nesw", n: "ns", s: "ns", e: "ew", w: "ew" }[dir] + "-resize";
          const grip = el("div", { className: "mc-grip", style: { left: x + "%", top: y + "%", cursor } });
          grip.dataset.dir = dir;
          box.append(grip);
        }
      }
      children.push(box);
    });
    for (const o of this.overlaps()) {
      if (!o.shown) continue; // a plain object or text inside a person: nothing to settle unless chosen
      const other = o.owner === o.i ? o.j : o.i;
      children.push(el("div", {
        className: "mc-overlap",
        style: { "--c": this.color(o.owner), left: o.x * 100 + "%", top: o.y * 100 + "%", width: o.w * 100 + "%", height: o.h * 100 + "%" },
      }, el("button", {
        type: "button", className: "mc-own",
        title: `Box ${o.owner + 1} owns this overlap and box ${other + 1} is blocked here. Click to switch.`,
        onclick: () => { this.setOwner(o.i, o.j, other); this.focus(); },
      }, `${o.owner + 1} blocks ${other + 1}`)));
    }
    if (this.backdrop && this.showBack) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("class", "mc-bodies");
      svg.setAttribute("viewBox", "0 0 1 1");
      svg.setAttribute("preserveAspectRatio", "none");
      this.data.boxes.forEach((b, i) => {
        if (!this.outlines[b.id]?.length) return;
        const shape = document.createElementNS(svg.namespaceURI, "polygon");
        shape.setAttribute("points", this.outlines[b.id].map((p) => p.join(",")).join(" "));
        shape.style.setProperty("--c", this.color(i));
        svg.append(shape);
      });
      if (svg.children.length) children.push(svg);
    }
    this.stage.classList.toggle("bodies", children.at(-1)?.classList.contains("mc-bodies") ?? false);
    this.stage.replaceChildren(...children);
  }

  refresh() {
    this.draw();
    this.tabs.replaceChildren(
      el("button", { type: "button", className: this.sel === null ? "cur" : "", onclick: () => { this.sel = null; this.refresh(); } }, "Scene LoRAs"),
      ...this.data.boxes.map((b, i) => el("button", {
        type: "button", className: i === this.sel ? "cur" : "", style: { "--c": this.color(i) },
        onclick: () => { this.sel = i; this.refresh(); },
      }, el("i"), el("span", {}, this.title(i)))));
    const panel = this.sel === null ? this.scenePanel() : this.boxPanel(this.sel);
    this.panel.replaceChildren(...panel.filter(Boolean));
    this.panel.style.setProperty("--c", this.sel === null ? "#9aa0aa" : this.color(this.sel));
    this.showLayouts();
  }

  scenePanel() {
    const d = this.data;
    return [
      el("div", { className: "mc-dim" }, "LoRAs here are not tied to a box, for example a style. " + (this.embedded ? "Describe the whole picture in the prompt." : "Describe the picture in the Scene field above.")),
      ...this.loraRows(d.scene_loras, "scene"),
      d.scene_loras.length > 0 && el("div", { className: "mc-row" }, el("span", {}, "Apply"),
        ...[["everywhere", "Everywhere"], ["outside", "Only outside the boxes"]].map(([v, label]) =>
          el("button", { type: "button", className: d.scene_scope === v ? "on" : "", onclick: () => this.change(() => { d.scene_scope = v; }) }, label))),
    ];
  }

  boxPanel(i) {
    const b = this.data.boxes[i];
    b.loras ??= [];
    const typing = (key) => (e) => { this.save(key + i); b[key] = e.target.value; this.draw(); this.renameTab(i); this.touched(); };
    const hints = {
      character: "Describe this person: looks, clothes, pose. Include the LoRA's trigger word.",
      object: "Describe this object or area.",
      text: "Describe the lettering: font, colour, what it is written on.",
    };
    return [
      el("div", { className: "mc-row" },
        ...Object.entries(KINDS).map(([k, label]) => el("button", { type: "button", className: b.kind === k ? "on" : "", onclick: () => this.change(() => { b.kind = k; }) }, label)),
        el("span", { className: "fill" }),
        el("button", { type: "button", title: "Move one step back ([)", disabled: i === 0, onclick: () => this.reorder(-1) }, "Back"),
        el("button", { type: "button", title: "Move one step to the front (])", disabled: i === this.data.boxes.length - 1, onclick: () => this.reorder(1) }, "Front"),
        el("button", { type: "button", title: "Keep the box but leave it out of the image", onclick: () => this.change(() => { b.on = b.on === false; }) }, b.on === false ? "Enable" : "Disable"),
        el("button", { type: "button", title: "Duplicate (Ctrl+D)", onclick: () => this.duplicate() }, "Copy"),
        el("button", { type: "button", title: "Delete (Del)", onclick: () => this.remove() }, "Delete")),
      b.kind === "text" && el("input", { type: "text", value: b.text ?? "", placeholder: "The exact words to show", oninput: typing("text") }),
      el("textarea", { value: b.caption ?? "", placeholder: hints[b.kind], oninput: typing("caption") }),
      this.isLinked(`caption_${i + 1}`) && el("div", { className: "mc-dim" }, `The caption_${i + 1} input replaces this text whenever it is not empty.`),
      ...this.overlaps().filter((o) => o.i === i || o.j === i).map((o) => {
        const other = o.i === i ? o.j : o.i;
        const pick = (owner, label, title) => el("button", { type: "button", title, className: o.owner === owner ? "on" : "", onclick: () => this.setOwner(o.i, o.j, owner) }, label);
        return el("div", { className: "mc-row" },
          el("span", { className: "fill mc-cut" }, `Overlap with ${this.title(other)}`),
          pick(i, "This box", `Use box ${i + 1} there and block box ${other + 1}`),
          pick(other, `Box ${other + 1}`, `Use box ${other + 1} there and block box ${i + 1}`));
      }),
      ...this.loraRows(b.loras, "box" + i),
    ];
  }
  renameTab(i) { const span = this.tabs.children[i + 1]?.querySelector("span"); if (span) span.textContent = this.title(i); }

  loraRows(loras, id) {
    const rows = loras.map((l, n) => {
      const set = (v) => {
        if (!Number.isFinite(v)) return;
        this.save(`strength${id}.${n}`);
        l.strength = v;
        this.touched();
      };
      const number = el("input", { type: "number", step: 0.05, value: l.strength, title: "Strength", oninput: () => { set(parseFloat(number.value)); range.value = l.strength; } });
      const range = el("input", { type: "range", min: 0, max: 2, step: 0.05, value: l.strength, title: "Strength", oninput: () => { set(parseFloat(range.value)); number.value = l.strength; } });
      return el("div", { className: `mc-lora${l.on === false ? " off" : ""}` },
        el("div", { className: "mc-row" },
          el("input", { type: "checkbox", checked: l.on !== false, title: "Use this LoRA", onchange: () => this.change(() => { l.on = l.on === false; }) }),
          el("button", { type: "button", className: "fill name", title: l.name, onclick: (e) => pickLora(e.currentTarget, this.family, (name) => this.change(() => { l.name = name; })) }, shortName(l.name)),
          el("button", { type: "button", title: "Remove this LoRA", onclick: () => this.change(() => { loras.splice(n, 1); }) }, "Remove")),
        el("div", { className: "mc-row" }, range, number));
    });
    rows.push(el("div", { className: "mc-row" }, el("button", {
      type: "button", onclick: (e) => pickLora(e.currentTarget, this.family, (name) => this.change(() => { loras.push({ name, strength: 1, on: true }); })),
    }, loras.length ? "Add another LoRA" : "Add LoRA")));
    return rows;
  }
}

// ---- the canvas inside another extension ----

/**
 * A canvas that is not a node's own, for an extension that keeps several layouts.
 * A layout is { canvas, width, height, guide }: the boxes, the picture size and the picture loaded behind them.
 * Give a layout to the canvas of a node with node.mossCanvas.receive(layout).
 *
 * target: returns the canvas node the layouts are for, or null. Its wired inputs and its model apply here too.
 * onChange: called with the layout after every change by the user.
 */
function embed({ target = () => null, onChange = () => {} } = {}) {
  const width = { name: "width", value: 1024 }, height = { name: "height", value: 1024 };
  let guide = null;
  // what MossCanvas needs from a node
  const ui = new MossCanvas({
    widgets: [width, height], outputs: [], size: [0, 0], graph: null, setSize() {},
    get comfyClass() { return target()?.comfyClass; },
    get inputs() { return target()?.inputs; },
    properties: {
      get stagehand_guide() { return guide; },
      set stagehand_guide(v) { guide = v; },
    },
  });
  ui.embedded = true;
  ui.root.classList.add("embedded");
  ui.root.style.minHeight = "";
  const read = () => ({ canvas: copy(ui.data), width: width.value, height: height.value, ...(guide && { guide: copy(guide) }) });
  const touched = ui.touched;
  ui.touched = () => { onChange(read()); touched.call(ui); };

  /** Show a layout, or an empty canvas in the size of the target. */
  function load(layout, undoable = false) {
    const node = target()?.mossCanvas, past = undoable ? [...ui.past, ui.getValue()] : [];
    ui.family = target()?.comfyClass === "KreaCanvas" ? "krea2" : "moss";
    ui.linkedSize = node?.size ?? null;
    width.value = side(layout?.width) ?? node?.size[0] ?? 1024;
    height.value = side(layout?.height) ?? node?.size[1] ?? 1024;
    guide = typeof layout?.guide?.filename === "string" ? copy(layout.guide) : null;
    ui.backdrop = guide && ui.url(guide);
    ui.outlines = {};
    ui.setValue(layout?.canvas);
    ui.past = past;
    ui.refresh();
  }
  load(null);
  return {
    element: ui.root,
    load,
    /** Put a layout in place of the current one, as a change by the user. */
    replace(layout) { load(layout, true); ui.touched(); },
    dispose() { ui.observer.disconnect(); closePicker?.(); },
  };
}

window.stagehand = { embed };

// ---- wiring ----

/** Does this node's output depend on the canvas? Then its pictures belong behind the boxes. */
/** The node's own number; nodes in a subgraph are "outer:inner". */
const inner = (id) => String(id).split(":").pop();

function feeds(from, target, seen = new Set()) {
  if (!from || seen.has(from)) return false;
  seen.add(from);
  for (const output of from.outputs ?? []) {
    for (const id of output.links ?? []) {
      const links = from.graph?.links;
      const link = links?.get?.(id) ?? links?.[id];
      const next = link && from.graph.getNodeById(link.target_id);
      if (next && (next === target || feeds(next, target, seen))) return true;
    }
  }
  return false;
}

const canvases = new Set();

app.registerExtension({
  name: "moss.canvas",

  getCustomWidgets() {
    return {
      MOSS_CANVAS(node, name) {
        const ui = new MossCanvas(node);
        const widget = node.addDOMWidget(name, "MOSS_CANVAS", ui.root, {
          getValue: () => ui.getValue(),
          setValue: (v) => ui.setValue(v),
          getMinHeight: () => ui.wantedHeight(),
          hideOnZoom: false,
        });
        node.mossCanvas = ui;
        return { widget, minWidth: 520, minHeight: 560 };
      },
    };
  },

  nodeCreated(node) {
    const ui = node.mossCanvas;
    if (!ui) return;
    canvases.add(ui);
    node.setSize([Math.max(node.size[0], 620), node.size[1]]);
    ui.grow();
    for (const name of ["width", "height"]) {
      const w = ui.widget(name);
      if (!w) continue;
      const callback = w.callback;
      w.callback = function (...args) {
        const result = callback?.apply(this, args);
        ui.draw();
        return result;
      };
    }
    const executed = node.onExecuted;
    node.onExecuted = function (output) {
      executed?.apply(this, arguments);
      if (output?.moss_canvas_size) { ui.linkedSize = output.moss_canvas_size; ui.draw(); }
    };
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function () {
      const result = connections?.apply(this, arguments);
      ui.refresh();
      return result;
    };
    const load = node.configure;
    node.configure = function (info) {
      // saved before a setting existed: make room for it, or every later value lands in the wrong field
      let values = info?.widgets_values;
      if (Array.isArray(values)) {
        if (ui.family === "krea2") {
          if (values.length === 12) values = values.toSpliced(5, 0, 2); // plan_steps
          if (values.length === 13) values = values.toSpliced(11, 0, "YOLO"); // segmenter
          if (values.length === 14) values = values.toSpliced(11, 0, false); // draft
        } else {
          if (values.length === 10) values = values.toSpliced(9, 0, "YOLO");
          if (values.length === 11) values = values.toSpliced(9, 0, false);
        }
        info = { ...info, widgets_values: values };
      }
      return load.call(this, info);
    };
    const configure = node.onConfigure;
    node.onConfigure = function () {
      const result = configure?.apply(this, arguments);
      ui.refresh(); // width and height have their saved values now
      return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function () {
      canvases.delete(ui);
      ui.observer.disconnect();
      closePicker?.();
      return removed?.apply(this, arguments);
    };
  },

  setup() {
    api.addEventListener("moss_canvas_outlines", ({ detail }) => {
      for (const ui of canvases) {
        // other workflows can have a node with the same number
        if (inner(detail.node) !== String(ui.node.id) || (detail.workflow && detail.workflow !== ui.workflow)) continue;
        if (ui.guide) continue; // they belong to the picture that is being made, not to the loaded one
        ui.outlines = detail.outlines;
        ui.draw();
      }
    });
    api.addEventListener("executed", ({ detail }) => {
      const image = detail?.output?.images?.at(-1);
      if (image?.filename) for (const ui of canvases) if (ui.gets(detail.node)) ui.recall({ prompt: detail.prompt_id, image });
    });
  },

  // a workflow was opened, or opened again
  afterConfigureGraph() { for (const ui of canvases) ui.recall(); },
});
