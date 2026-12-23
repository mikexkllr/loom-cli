// The part of the DOM that the desktop page uses, small enough to read. Turning
// a string into HTML is deliberately impossible: every way to do it throws, so
// a renderer that starts to build markup from text fails these tests.

const VOID = new Set(["br", "hr", "img", "input", "link", "meta"]);
const BOOLEAN = ["hidden", "open", "disabled", "checked", "selected", "multiple", "autofocus"];
const STRING = ["id", "href", "src", "title", "alt", "type", "placeholder", "download", "method", "start", "rows", "spellcheck", "autocomplete"];
const escape = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

class Node {
  parentNode = null;
  childNodes = [];
  get lastChild() { return this.childNodes.at(-1) ?? null; }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(text) { this.replaceChildren(...(String(text) ? [String(text)] : [])); }
  append(...items) {
    for (const item of items) {
      const node = item instanceof Node ? item : new Text(String(item));
      if (node.contains(this)) throw new Error("HierarchyRequestError");
      node.remove();
      node.parentNode = this;
      this.childNodes.push(node);
    }
  }
  remove() {
    const siblings = this.parentNode?.childNodes;
    if (siblings) siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
  }
  replaceChildren(...items) {
    [...this.childNodes].forEach((n) => n.remove());
    this.append(...items);
  }
  contains(other) {
    for (let n = other; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
}

class Text extends Node {
  constructor(data) { super(); this.data = data; }
  get textContent() { return this.data; }
}

export class Element extends Node {
  attributes = new Map();
  listeners = new Map();
  value = "";
  scrollTop = 0;
  scrollHeight = 0;
  clientHeight = 0;
  #style = {};
  constructor(tag, document) { super(); this.localName = tag.toLowerCase(); this.ownerDocument = document; }
  get tagName() { return this.localName.toUpperCase(); }
  get children() { return this.childNodes.filter((n) => n instanceof Element); }

  setAttribute(name, value) { this.attributes.set(name.toLowerCase(), String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  get className() { return this.getAttribute("class") ?? ""; }
  set className(value) { this.setAttribute("class", value); }
  get classList() {
    const read = () => new Set(this.className.split(/\s+/).filter(Boolean));
    const toggle = (name, on = !read().has(name)) => {
      const all = read();
      on ? all.add(name) : all.delete(name);
      this.className = [...all].join(" ");
      return !!on;
    };
    return { contains: (n) => read().has(n), add: (n) => toggle(n, true), remove: (n) => toggle(n, false), toggle };
  }
  get style() { return this.#style; }
  set style(text) { this.setAttribute("style", text); }
  get dataset() {
    const name = (key) => `data-${key.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;
    return new Proxy({}, {
      get: (_, key) => this.attributes.get(name(key)),
      set: (_, key, value) => { this.setAttribute(name(key), value); return true; },
    });
  }

  set innerHTML(_) { throw new Error("innerHTML was used"); }
  set outerHTML(_) { throw new Error("outerHTML was used"); }
  set srcdoc(_) { throw new Error("srcdoc was used"); }
  insertAdjacentHTML() { throw new Error("insertAdjacentHTML was used"); }

  addEventListener(type, fn) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]); }
  dispatch(type, init = {}) {
    const event = {
      type, target: this, defaultPrevented: false, stopped: false, ...init,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this.stopped = true; },
    };
    for (let n = this; n && !event.stopped; n = n.parentNode) {
      for (const fn of n.listeners?.get(type) ?? []) fn.call(n, event);
      n[`on${type}`]?.(event);
    }
    return event;
  }
  click() {
    if (this.dispatch("click").defaultPrevented) return;
    if (this.localName === "button" && (this.type || "submit") === "submit") this.closest("form")?.requestSubmit(this);
  }
  requestSubmit(button) {
    if (this.dispatch("submit").defaultPrevented || this.method !== "dialog") return;
    const dialog = this.closest("dialog");
    dialog.open = false;
    dialog.returnValue = button?.value ?? "";
    dialog.dispatch("close");
  }
  showModal() { this.open = true; }
  focus() { this.ownerDocument.activeElement = this; }
  blur() {}
  select() {}
  scrollIntoView() {}
  setPointerCapture() {}
  getBoundingClientRect() { return { left: 0, top: 0, bottom: 0, width: 0, height: 0 }; }

  matches(selector) {
    const parts = selector.trim().split(/\s+/);
    const own = parts.pop();
    const fits = [...own.matchAll(/([.#]?)([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g)].every(([, kind, name, attr, value]) =>
      attr ? this.attributes.has(attr) && (value === undefined || this.getAttribute(attr) === value)
        : kind === "." ? this.classList.contains(name) : kind === "#" ? this.id === name : this.localName === name);
    return fits && (!parts.length || !!this.parentNode?.closest?.(parts.join(" ")));
  }
  closest(selector) {
    for (let n = this; n instanceof Element; n = n.parentNode) if (n.matches(selector)) return n;
    return null;
  }
  querySelectorAll(selector) { return this.children.flatMap((n) => [...(n.matches(selector) ? [n] : []), ...n.querySelectorAll(selector)]); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}
for (const name of BOOLEAN) Object.defineProperty(Element.prototype, name, {
  get() { return this.attributes.has(name); },
  set(on) { on ? this.attributes.set(name, "") : this.attributes.delete(name); },
});
for (const name of STRING) Object.defineProperty(Element.prototype, name, {
  get() { return this.getAttribute(name) ?? ""; },
  set(value) { this.setAttribute(name, value); },
});

export function createDocument(source = "<html><body></body></html>") {
  const document = new Element("#document", null);
  Object.assign(document, {
    hidden: false, activeElement: null,
    createElement: (tag) => new Element(tag, document),
    getElementById: (id) => document.querySelector(`#${id}`),
  });
  // Enough of a parser for the page's own, well-formed index.html.
  let at = document;
  for (const [, close, tag, attrs, text] of source.matchAll(/<(\/?)([a-z]\w*)((?:\s+[\w-]+(?:="[^"]*")?)*)\s*>|([^<]+)|<![^>]*>/gi)) {
    if (text !== undefined) { if (text.trim()) at.append(text.trim()); }
    else if (close) at = at.parentNode;
    else if (tag) {
      const node = document.createElement(tag);
      for (const [, name, value] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) node.setAttribute(name, value ?? "");
      at.append(node);
      if (!VOID.has(tag)) at = node;
    }
  }
  document.documentElement = document.querySelector("html");
  document.body = document.querySelector("body");
  return document;
}

// What the browser would show for these nodes, written as HTML.
export function html(nodes) {
  return [nodes].flat().map((n) => {
    if (typeof n === "string") return escape(n);
    if (n instanceof Text) return escape(n.data);
    const attrs = [...n.attributes].filter(([k, v]) => k !== "class" || v).map(([k, v]) => (v === "" ? ` ${k}` : ` ${k}="${escape(v)}"`)).join("");
    return `<${n.localName}${attrs}>${VOID.has(n.localName) ? "" : `${html(n.childNodes)}</${n.localName}>`}`;
  }).join("");
}

export const walk = (nodes) => [nodes].flat().filter((n) => n instanceof Element).flatMap((n) => [n, ...walk(n.childNodes)]);
