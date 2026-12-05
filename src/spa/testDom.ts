import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { vi } from "vitest";

type Listener = (event: FakeEvent) => void;
type ListenerEntry = { fn: Listener; capture: boolean };

export class FakeEvent {
  readonly type: string;
  readonly bubbles: boolean;
  readonly cancelable: boolean;
  defaultPrevented = false;
  cancelBubble = false;
  immediateStopped = false;
  target: FakeEventTarget | null = null;
  currentTarget: FakeEventTarget | null = null;
  eventPhase = 0;
  readonly isTrusted = false;
  readonly timeStamp = Date.now();

  constructor(type: string, init: { bubbles?: boolean; cancelable?: boolean } = {}) {
    this.type = type;
    this.bubbles = init.bubbles ?? false;
    this.cancelable = init.cancelable ?? false;
  }

  preventDefault(): void {
    if (this.cancelable) this.defaultPrevented = true;
  }

  stopPropagation(): void {
    this.cancelBubble = true;
  }

  stopImmediatePropagation(): void {
    this.cancelBubble = true;
    this.immediateStopped = true;
  }

  composedPath(): FakeEventTarget[] {
    const path: FakeEventTarget[] = [];
    let cur: FakeEventTarget | null = this.target;
    while (cur !== null) {
      path.push(cur);
      cur = cur instanceof FakeNode ? cur.parentNode : null;
    }
    if (this.target instanceof FakeNode && this.target.ownerDocument) {
      const doc = this.target.ownerDocument;
      if (path[path.length - 1] !== doc) path.push(doc);
      if (doc.defaultView) path.push(doc.defaultView);
    }
    return path;
  }
}

export class FakeMouseEvent extends FakeEvent {
  readonly button: number;
  readonly buttons: number;
  readonly metaKey: boolean;
  readonly altKey: boolean;
  readonly ctrlKey: boolean;
  readonly shiftKey: boolean;
  readonly detail: number;
  readonly view: FakeWindow | null;

  constructor(
    type: string,
    init: {
      bubbles?: boolean;
      cancelable?: boolean;
      button?: number;
      buttons?: number;
      metaKey?: boolean;
      altKey?: boolean;
      ctrlKey?: boolean;
      shiftKey?: boolean;
      detail?: number;
      view?: FakeWindow | null;
    } = {},
  ) {
    super(type, { bubbles: init.bubbles ?? true, cancelable: init.cancelable ?? true });
    this.button = init.button ?? 0;
    this.buttons = init.buttons ?? 1;
    this.metaKey = init.metaKey ?? false;
    this.altKey = init.altKey ?? false;
    this.ctrlKey = init.ctrlKey ?? false;
    this.shiftKey = init.shiftKey ?? false;
    this.detail = init.detail ?? 1;
    this.view = init.view ?? null;
  }
}

class FakeEventTarget {
  private readonly listeners = new Map<string, ListenerEntry[]>();

  addEventListener(type: string, fn: Listener | null, options?: boolean | { capture?: boolean }): void {
    if (typeof fn !== "function") return;
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const list = this.listeners.get(type) ?? [];
    if (!list.some((entry) => entry.fn === fn && entry.capture === capture)) {
      list.push({ fn, capture });
      this.listeners.set(type, list);
    }
  }

  removeEventListener(type: string, fn: Listener | null, options?: boolean | { capture?: boolean }): void {
    if (typeof fn !== "function") return;
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const list = this.listeners.get(type);
    if (!list) return;
    const next = list.filter((entry) => !(entry.fn === fn && entry.capture === capture));
    if (next.length === 0) this.listeners.delete(type);
    else this.listeners.set(type, next);
  }

  invokeListeners(event: FakeEvent, capture: boolean): void {
    const list = this.listeners.get(event.type);
    if (!list) return;
    for (const entry of [...list]) {
      if (entry.capture !== capture) continue;
      event.currentTarget = this;
      entry.fn.call(this, event);
      if (event.immediateStopped) return;
    }
  }

  dispatchEvent(event: FakeEvent): boolean {
    event.target = this;
    const path = event.composedPath();
    // Capture phase (window -> document -> ... -> parent)
    event.eventPhase = 1;
    for (let i = path.length - 1; i >= 1; i--) {
      path[i].invokeListeners(event, true);
      if (event.cancelBubble) return !event.defaultPrevented;
    }
    // Target phase
    event.eventPhase = 2;
    this.invokeListeners(event, true);
    if (!event.immediateStopped) {
      this.invokeListeners(event, false);
    }
    if (event.cancelBubble || !event.bubbles) return !event.defaultPrevented;
    // Bubble phase (parent -> ... -> document -> window)
    event.eventPhase = 3;
    for (let i = 1; i < path.length; i++) {
      path[i].invokeListeners(event, false);
      if (event.cancelBubble) break;
    }
    return !event.defaultPrevented;
  }
}

export class FakeNode extends FakeEventTarget {
  static readonly ELEMENT_NODE = 1;
  static readonly TEXT_NODE = 3;
  static readonly COMMENT_NODE = 8;
  static readonly DOCUMENT_NODE = 9;
  static readonly DOCUMENT_FRAGMENT_NODE = 11;

  readonly nodeType: number;
  readonly nodeName: string;
  ownerDocument: FakeDocument | null;
  parentNode: FakeNode | null = null;
  readonly childNodes: FakeNode[] = [];
  protected _nodeValue: string | null = null;

  constructor(nodeType: number, nodeName: string, ownerDocument: FakeDocument | null) {
    super();
    this.nodeType = nodeType;
    this.nodeName = nodeName;
    this.ownerDocument = ownerDocument;
  }

  get firstChild(): FakeNode | null {
    return this.childNodes[0] ?? null;
  }

  get lastChild(): FakeNode | null {
    return this.childNodes[this.childNodes.length - 1] ?? null;
  }

  get nextSibling(): FakeNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
  }

  get previousSibling(): FakeNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx > 0 ? (this.parentNode.childNodes[idx - 1] ?? null) : null;
  }

  get parentElement(): FakeElement | null {
    return this.parentNode instanceof FakeElement ? this.parentNode : null;
  }

  get nodeValue(): string | null {
    return this._nodeValue;
  }

  set nodeValue(value: string | null) {
    this._nodeValue = value === null ? null : String(value);
  }

  get textContent(): string {
    if (this.nodeType === FakeNode.TEXT_NODE || this.nodeType === FakeNode.COMMENT_NODE) {
      return this._nodeValue ?? "";
    }
    return this.childNodes.map((child) => child.textContent).join("");
  }

  set textContent(value: string) {
    if (this.nodeType === FakeNode.TEXT_NODE || this.nodeType === FakeNode.COMMENT_NODE) {
      this._nodeValue = String(value);
      return;
    }
    for (const child of this.childNodes) child.parentNode = null;
    this.childNodes.length = 0;
    const text = String(value);
    if (text !== "" && this.ownerDocument) {
      this.appendChild(this.ownerDocument.createTextNode(text));
    }
  }

  appendChild<T extends FakeNode>(child: T): T {
    if (child.nodeType === FakeNode.DOCUMENT_FRAGMENT_NODE) {
      for (const item of [...child.childNodes]) this.appendChild(item);
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }

  insertBefore<T extends FakeNode>(child: T, ref: FakeNode | null): T {
    if (ref === null) return this.appendChild(child);
    if (child.nodeType === FakeNode.DOCUMENT_FRAGMENT_NODE) {
      for (const item of [...child.childNodes]) this.insertBefore(item, ref);
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    const idx = this.childNodes.indexOf(ref);
    if (idx < 0) return this.appendChild(child);
    child.parentNode = this;
    this.childNodes.splice(idx, 0, child);
    return child;
  }

  removeChild<T extends FakeNode>(child: T): T {
    const idx = this.childNodes.indexOf(child);
    if (idx >= 0) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  contains(other: FakeNode | null): boolean {
    let cur: FakeNode | null = other;
    while (cur !== null) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }
}

export class FakeText extends FakeNode {
  constructor(text: string, ownerDocument: FakeDocument) {
    super(FakeNode.TEXT_NODE, "#text", ownerDocument);
    this._nodeValue = String(text);
  }
  get data(): string {
    return this._nodeValue ?? "";
  }
  set data(value: string) {
    this._nodeValue = String(value);
  }
}

export class FakeComment extends FakeNode {
  constructor(text: string, ownerDocument: FakeDocument) {
    super(FakeNode.COMMENT_NODE, "#comment", ownerDocument);
    this._nodeValue = String(text);
  }
}

export class FakeDocumentFragment extends FakeNode {
  constructor(ownerDocument: FakeDocument) {
    super(FakeNode.DOCUMENT_FRAGMENT_NODE, "#document-fragment", ownerDocument);
  }
}

function camelToKebab(prop: string): string {
  return prop.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
}

export class FakeElement extends FakeNode {
  readonly tagName: string;
  readonly namespaceURI: string;
  readonly attributes = new Map<string, string>();
  readonly style: Record<string, string> = {};
  readonly dataset: Record<string, string>;
  disabled = false;
  value = "";
  checked = false;
  selected = false;
  defaultSelected = false;

  constructor(tagName: string, ownerDocument: FakeDocument, namespaceURI = "http://www.w3.org/1999/xhtml") {
    const upper = namespaceURI === "http://www.w3.org/1999/xhtml" ? tagName.toUpperCase() : tagName;
    super(FakeNode.ELEMENT_NODE, upper, ownerDocument);
    this.tagName = upper;
    this.namespaceURI = namespaceURI;
    const attrs = this.attributes;
    this.dataset = new Proxy<Record<string, string>>(
      {},
      {
        get(_target, prop) {
          if (typeof prop !== "string") return undefined;
          return attrs.get(`data-${camelToKebab(prop)}`);
        },
        set(_target, prop, val) {
          if (typeof prop === "string") attrs.set(`data-${camelToKebab(prop)}`, String(val));
          return true;
        },
        deleteProperty(_target, prop) {
          if (typeof prop === "string") attrs.delete(`data-${camelToKebab(prop)}`);
          return true;
        },
      },
    );
  }

  get id(): string {
    return this.attributes.get("id") ?? "";
  }
  set id(val: string) {
    this.attributes.set("id", String(val));
  }

  get name(): string {
    return this.attributes.get("name") ?? "";
  }
  set name(val: string) {
    this.attributes.set("name", String(val));
  }

  get type(): string {
    return this.attributes.get("type") ?? (this.tagName === "INPUT" ? "text" : "");
  }
  set type(val: string) {
    this.attributes.set("type", String(val));
  }

  get className(): string {
    return this.attributes.get("class") ?? "";
  }
  set className(val: string) {
    this.attributes.set("class", String(val));
  }

  get lang(): string {
    return this.attributes.get("lang") ?? "";
  }
  set lang(val: string) {
    this.attributes.set("lang", String(val));
  }

  get href(): string {
    return this.attributes.get("href") ?? "";
  }
  set href(val: string) {
    this.attributes.set("href", String(val));
  }

  get target(): string {
    return this.attributes.get("target") ?? "";
  }
  set target(val: string) {
    this.attributes.set("target", String(val));
  }

  get tabIndex(): number {
    const raw = this.attributes.get("tabindex");
    return raw === undefined ? -1 : Number(raw);
  }
  set tabIndex(val: number) {
    this.attributes.set("tabindex", String(val));
  }

  get innerHTML(): string {
    return this.textContent;
  }
  set innerHTML(val: string) {
    this.textContent = val;
  }

  get children(): FakeElement[] {
    return this.childNodes.filter((n): n is FakeElement => n instanceof FakeElement);
  }

  get options(): FakeElement[] {
    return findElements(this, (el) => el.tagName === "OPTION");
  }

  getAttribute(name: string): string | null {
    return this.attributes.get(name.toLowerCase()) ?? null;
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name.toLowerCase(), String(value));
  }

  removeAttribute(name: string): void {
    this.attributes.delete(name.toLowerCase());
  }

  hasAttribute(name: string): boolean {
    return this.attributes.has(name.toLowerCase());
  }

  setAttributeNS(_ns: string | null, name: string, value: string): void {
    this.attributes.set(name, String(value));
  }

  removeAttributeNS(_ns: string | null, name: string): void {
    this.attributes.delete(name);
  }

  focus(): void {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }

  blur(): void {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = this.ownerDocument.body;
    }
  }

  closest(selector: string): FakeElement | null {
    const parts = selector.split(",").map((s) => s.trim().toLowerCase());
    let cur: FakeNode | null = this;
    while (cur instanceof FakeElement) {
      for (const part of parts) {
        if (part.startsWith(".")) {
          const cls = part.slice(1);
          if (cur.className.split(/\s+/).includes(cls)) return cur;
        } else if (cur.tagName.toLowerCase() === part) {
          return cur;
        }
      }
      cur = cur.parentNode;
    }
    return null;
  }

  click(): void {
    this.dispatchEvent(new FakeMouseEvent("click", { bubbles: true, cancelable: true, button: 0 }));
  }

  scrollIntoView(): void {}

  attachEvent(): void {}
  detachEvent(): void {}
}

export class FakeHTMLElement extends FakeElement {}
export class FakeSVGElement extends FakeElement {}
export class FakeHTMLIFrameElement extends FakeHTMLElement {}

export class FakeDocument extends FakeNode {
  readonly documentElement: FakeHTMLElement;
  readonly head: FakeHTMLElement;
  readonly body: FakeHTMLElement;
  defaultView: FakeWindow | null = null;
  activeElement: FakeElement | null = null;
  private cookieJar: string;

  constructor(initialCookie = "") {
    super(FakeNode.DOCUMENT_NODE, "#document", null);
    this.ownerDocument = this;
    this.cookieJar = initialCookie;
    this.documentElement = new FakeHTMLElement("html", this);
    this.head = new FakeHTMLElement("head", this);
    this.body = new FakeHTMLElement("body", this);
    this.documentElement.appendChild(this.head);
    this.documentElement.appendChild(this.body);
    this.appendChild(this.documentElement);
    this.activeElement = this.body;
  }

  get cookie(): string {
    return this.cookieJar;
  }

  set cookie(value: string) {
    this.cookieJar = this.cookieJar === "" ? value : `${this.cookieJar}; ${value}`;
  }

  createElement(tagName: string): FakeHTMLElement {
    return new FakeHTMLElement(tagName, this);
  }

  createElementNS(ns: string, tagName: string): FakeElement {
    return ns === "http://www.w3.org/2000/svg"
      ? new FakeSVGElement(tagName, this, ns)
      : new FakeElement(tagName, this, ns);
  }

  createTextNode(text: string): FakeText {
    return new FakeText(text, this);
  }

  createComment(text: string): FakeComment {
    return new FakeComment(text, this);
  }

  createDocumentFragment(): FakeDocumentFragment {
    return new FakeDocumentFragment(this);
  }

  getElementById(id: string): FakeElement | null {
    return findElements(this.documentElement, (el) => el.id === id)[0] ?? null;
  }
}

export type FakeStorage = {
  data: Map<string, string>;
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
};

export function createMemoryStorage(initial: Record<string, string> = {}): FakeStorage {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, String(value));
    },
    removeItem: (key) => {
      data.delete(key);
    },
  };
}

export class FakeWindow extends FakeEventTarget {
  readonly document: FakeDocument;
  readonly localStorage: FakeStorage;
  readonly location: { origin: string; href: string; pathname: string; search: string; hash: string };
  readonly history = { pushState() {}, replaceState() {}, back() {}, forward() {}, go() {} };
  readonly navigator = { userAgent: "node" };
  readonly Node = FakeNode;
  readonly Element = FakeElement;
  readonly HTMLElement = FakeHTMLElement;
  readonly SVGElement = FakeSVGElement;
  readonly HTMLIFrameElement = FakeHTMLIFrameElement;
  readonly Event = FakeEvent;
  readonly MouseEvent = FakeMouseEvent;
  readonly KeyboardEvent = FakeEvent;
  readonly CustomEvent = FakeEvent;

  constructor(document: FakeDocument, storage: FakeStorage, origin: string) {
    super();
    this.document = document;
    this.localStorage = storage;
    this.location = { origin, href: `${origin}/`, pathname: "/", search: "", hash: "" };
    document.defaultView = this;
  }
}

export function findElements(root: FakeNode, predicate: (el: FakeElement) => boolean): FakeElement[] {
  const out: FakeElement[] = [];
  const walk = (node: FakeNode) => {
    if (node instanceof FakeElement && predicate(node)) out.push(node);
    for (const child of node.childNodes) walk(child);
  };
  walk(root);
  return out;
}

export interface MountedHarness {
  window: FakeWindow;
  document: FakeDocument;
  container: FakeHTMLElement;
  storage: FakeStorage;
  mount(element: ReactNode): void;
  mountAsync(element: ReactNode): Promise<void>;
  rerender(element: ReactNode): void;
  unmount(): void;
  click(el: FakeElement, init?: ConstructorParameters<typeof FakeMouseEvent>[1]): FakeMouseEvent;
  findAll(predicate: (el: FakeElement) => boolean): FakeElement[];
  findByTag(tagName: string): FakeElement[];
  findByTestId(testId: string): FakeElement | null;
  findButton(label: string): FakeElement | null;
}

export function installTestDom(options: {
  origin?: string;
  cookie?: string;
  storage?: Record<string, string>;
} = {}): MountedHarness {
  const storage = createMemoryStorage(options.storage);
  const document = new FakeDocument(options.cookie ?? "");
  const window = new FakeWindow(document, storage, options.origin ?? "http://localhost:3101");
  const container = document.createElement("div");
  container.id = "root";
  document.body.appendChild(container);

  (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
  vi.stubGlobal("window", window);
  vi.stubGlobal("document", document);
  vi.stubGlobal("history", window.history);
  vi.stubGlobal("localStorage", storage);
  vi.stubGlobal("Node", FakeNode);
  vi.stubGlobal("Element", FakeElement);
  vi.stubGlobal("HTMLElement", FakeHTMLElement);
  vi.stubGlobal("SVGElement", FakeSVGElement);
  vi.stubGlobal("HTMLIFrameElement", FakeHTMLIFrameElement);
  vi.stubGlobal("Event", FakeEvent);
  vi.stubGlobal("MouseEvent", FakeMouseEvent);
  vi.stubGlobal("KeyboardEvent", FakeEvent);
  vi.stubGlobal("CustomEvent", FakeEvent);

  let root: Root | null = null;

  return {
    window,
    document,
    container,
    storage,
    mount(element: ReactNode) {
      act(() => {
        root ??= createRoot(container as unknown as HTMLElement);
        root.render(element);
      });
    },
    async mountAsync(element: ReactNode) {
      await act(async () => {
        root ??= createRoot(container as unknown as HTMLElement);
        root.render(element);
      });
    },
    rerender(element: ReactNode) {
      act(() => {
        if (!root) root = createRoot(container as unknown as HTMLElement);
        root.render(element);
      });
    },
    unmount() {
      if (root) {
        const current = root;
        root = null;
        act(() => {
          current.unmount();
        });
      }
    },
    click(el: FakeElement, init?: ConstructorParameters<typeof FakeMouseEvent>[1]) {
      const event = new FakeMouseEvent("click", { bubbles: true, cancelable: true, button: 0, view: window, ...init });
      act(() => {
        el.dispatchEvent(event);
      });
      return event;
    },
    findAll(predicate) {
      return findElements(container, predicate);
    },
    findByTag(tagName: string) {
      const upper = tagName.toUpperCase();
      return findElements(container, (el) => el.tagName === upper);
    },
    findByTestId(testId: string) {
      return findElements(container, (el) => el.getAttribute("data-testid") === testId)[0] ?? null;
    },
    findButton(label: string) {
      return (
        findElements(container, (el) => el.tagName === "BUTTON" && el.textContent.trim() === label)[0] ?? null
      );
    },
  };
}
