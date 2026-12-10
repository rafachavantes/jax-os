import { createElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "@/spa/testDom";

type FakeModel = {
  uri: { toString(): string };
  value: string;
  language: string;
  disposed: boolean;
  getValue(): string;
  setValue(value: string): void;
  dispose(): void;
};

const state = vi.hoisted(() => ({
  workers: [] as string[],
  editors: [] as {
    model: FakeModel | null;
    disposed: boolean;
    command?: () => void;
    type(value: string): void;
  }[],
  diffs: [] as {
    opts: Record<string, unknown>;
    model?: { original: FakeModel; modified: FakeModel };
    updateOptions: ReturnType<typeof vi.fn>;
    disposed: boolean;
  }[],
  disposedModels: [] as string[],
}));

vi.mock("monaco-editor", () => {
  const models = new Map<string, FakeModel>();
  const editorListeners = new Map<object, (() => void)[]>();
  const keyOf = (uri: { toString(): string }) => uri.toString();
  const notifyModel = (model: FakeModel) => {
    for (const editor of state.editors) {
      if (editor.disposed || editor.model !== model) continue;
      for (const listener of editorListeners.get(editor) ?? []) listener();
    }
  };
  const createModel = (value: string, language: string, uri: { toString(): string }): FakeModel => {
    const model: FakeModel = {
      uri, value, language, disposed: false,
      getValue: () => model.value,
      setValue: (next: string) => {
        model.value = next;
        notifyModel(model);
      },
      dispose: () => {
        model.disposed = true;
        models.delete(keyOf(uri));
        state.disposedModels.push(keyOf(uri));
      },
    };
    models.set(keyOf(uri), model);
    return model;
  };
  return {
    __test: state,
    Uri: {
      file: (p: string) => ({ scheme: "file", path: p, toString: () => `file://${p}` }),
      parse: (raw: string) => ({ scheme: raw.split(":")[0], path: raw, toString: () => raw }),
    },
    KeyMod: { CtrlCmd: 2048 },
    KeyCode: { KeyS: 49 },
    editor: {
      getModel: (uri: { toString(): string }) => models.get(keyOf(uri)) ?? null,
      createModel,
      setModelLanguage: (model: FakeModel, language: string) => { model.language = language; },
      defineTheme: vi.fn(),
      setTheme: vi.fn(),
      create: (host: unknown, opts: unknown) => {
        const listeners: (() => void)[] = [];
        const editor = {
          opts, model: null as FakeModel | null, disposed: false, command: undefined as (() => void) | undefined,
          setModel(model: FakeModel) { editor.model = model; },
          addCommand(_key: number, fn: () => void) { editor.command = fn; },
          onDidChangeModelContent(fn: () => void) { listeners.push(fn); return { dispose: vi.fn() }; },
          getValue: () => editor.model?.getValue() ?? "",
          type(value: string) {
            editor.model?.setValue(value);
          },
          revealLineInCenter: vi.fn(),
          setPosition: vi.fn(),
          updateOptions: vi.fn(),
          dispose: vi.fn(() => { editor.disposed = true; }),
        };
        editorListeners.set(editor, listeners);
        state.editors.push(editor);
        return editor;
      },
      createDiffEditor: (_host: unknown, opts: Record<string, unknown>) => {
        const diff = {
          opts, disposed: false, model: undefined as { original: FakeModel; modified: FakeModel } | undefined,
          setModel(model: { original: FakeModel; modified: FakeModel }) { diff.model = model; },
          updateOptions: vi.fn(),
          dispose: vi.fn(() => { diff.disposed = true; }),
        };
        state.diffs.push(diff);
        return diff;
      },
    },
  };
});

import * as monacoMock from "monaco-editor";
import { disposeUnattachedModels, monacoFilePath } from "./editorState";
import { langOf } from "./fileViewerMeta";
import { MonacoDiffEditor, MonacoEditor } from "./MonacoEditors";

const fakeMonaco = monacoMock as unknown as {
  editor: {
    getModel(uri: { toString(): string }): FakeModel | null;
  };
  Uri: { file(path: string): { toString(): string } };
};

function environment(): { getWorker(moduleId: string, label: string): Worker } {
  const scope = globalThis as unknown as {
    MonacoEnvironment?: { getWorker(moduleId: string, label: string): Worker };
    self?: { MonacoEnvironment?: { getWorker(moduleId: string, label: string): Worker } };
  };
  const env = scope.MonacoEnvironment ?? scope.self?.MonacoEnvironment;
  if (!env) throw new Error("MonacoEnvironment was not configured");
  return env;
}

let dom: MountedHarness;

beforeEach(() => {
  state.workers.length = 0;
  state.editors.length = 0;
  state.diffs.length = 0;
  state.disposedModels.length = 0;
  dom = installTestDom();
  vi.stubGlobal("Worker", class {
    constructor(public url: URL) {
      state.workers.push(String(url));
    }
  });
  vi.stubGlobal("getComputedStyle", () => ({ color: "rgb(1, 2, 3)", getPropertyValue: () => "#123456" }));
  vi.stubGlobal("MutationObserver", class {
    observe() {}
    disconnect() {}
  });
});

afterEach(() => {
  dom.unmount();
  vi.unstubAllGlobals();
});

function renderEditor(props: Partial<Parameters<typeof MonacoEditor>[0]> = {}) {
  dom.mount(createElement(MonacoEditor, {
    value: "const a = 1;", language: "typescript", path: "repos/demo/a.ts", ...props,
  }));
}

describe("MonacoEditors — worker label routing", () => {
  it("routes every language alias to its own ESM worker, defaulting to editor.worker.js", () => {
    renderEditor();
    const cases: [string, string][] = [
      ["typescript", "ts.worker"],
      ["javascript", "ts.worker"],
      ["css", "css.worker"],
      ["scss", "css.worker"],
      ["less", "css.worker"],
      ["html", "html.worker"],
      ["handlebars", "html.worker"],
      ["razor", "html.worker"],
      ["json", "json.worker"],
      ["plaintext", "editor.worker"],
    ];
    for (const [label, expected] of cases) {
      state.workers.length = 0;
      environment().getWorker("", label);
      expect(state.workers).toHaveLength(1);
      expect(state.workers[0]).toContain(expected);
    }
  });
});

describe("MonacoEditors — MonacoEditor wiring", () => {
  it("propagates edits through onChange and binds Ctrl/Cmd+S to the save callback", () => {
    const onChange = vi.fn();
    const onSave = vi.fn();
    renderEditor({ onChange, onSave });
    const editor = state.editors[0];
    editor.type("const b = 2;");
    expect(onChange).toHaveBeenCalledWith("const b = 2;");
    editor.command?.();
    expect(onSave).toHaveBeenCalledTimes(1);
  });

  it("F7: suppresses onChange during controlled value prop sync while still forwarding user typing", () => {
    const onChange = vi.fn();
    renderEditor({ value: "const a = 1;", onChange });
    const editor = state.editors[0];
    dom.rerender(createElement(MonacoEditor, {
      value: "const a = 2;", language: "typescript", path: "repos/demo/a.ts", onChange,
    }));
    expect(editor.model?.getValue()).toBe("const a = 2;");
    expect(onChange).not.toHaveBeenCalled();

    editor.type("const a = 3;");
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith("const a = 3;");
  });

  it("creates distinct monaco.Uri.file models for #, ? and %20 names and disposes only retired ones", () => {
    const paths = ["repos/demo/foo#1.ts", "repos/demo/bar?v=2.ts", "repos/demo/baz%20.ts"];
    renderEditor({ path: paths[0] });
    for (const p of paths.slice(1)) dom.rerender(createElement(MonacoEditor, { value: "x", language: "typescript", path: p }));
    const uris = paths.map((p) => String(fakeMonaco.Uri.file(monacoFilePath(p))));
    expect(new Set(uris).size).toBe(3);
    expect(state.editors[0].model).toBeTruthy();
    const first = fakeMonaco.editor.getModel(fakeMonaco.Uri.file(monacoFilePath(paths[0])));
    const second = fakeMonaco.editor.getModel(fakeMonaco.Uri.file(monacoFilePath(paths[1])));
    expect(first).toBeTruthy();
    expect(second).toBeTruthy();
    expect(first).not.toBe(second);

    disposeUnattachedModels(
      (p) => fakeMonaco.editor.getModel(fakeMonaco.Uri.file(monacoFilePath(p))),
      [paths[0], paths[1]],
      paths[2],
    );
    expect(first?.disposed).toBe(true);
    expect(second?.disposed).toBe(true);
    const third = fakeMonaco.editor.getModel(fakeMonaco.Uri.file(monacoFilePath(paths[2])));
    expect(third?.disposed).toBe(false);
  });
});

describe("MonacoEditors — MonacoDiffEditor private model isolation", () => {
  it("creates and disposes only its jaxos-diff-* models, leaving the live file:/// model intact", () => {
    dom.mount(createElement("div", null,
      createElement(MonacoEditor, { value: "live", language: "typescript", path: "repos/demo/keep.ts" }),
      createElement(MonacoDiffEditor, { original: "a", modified: "b", language: "typescript" }),
    ));
    const live = fakeMonaco.editor.getModel(fakeMonaco.Uri.file(monacoFilePath("repos/demo/keep.ts")));
    expect(live).toBeTruthy();
    const diff = state.diffs[0];
    expect(String(diff.model?.original.uri)).toMatch(/^jaxos-diff-original:\/\/\//);
    expect(String(diff.model?.modified.uri)).toMatch(/^jaxos-diff-modified:\/\/\//);

    dom.unmount();
    expect(diff.disposed).toBe(true);
    expect(diff.model?.original.disposed).toBe(true);
    expect(diff.model?.modified.disposed).toBe(true);
    expect(live?.disposed).toBe(false);
    expect(state.disposedModels).not.toContain(String(live?.uri));
  });
});

describe("MonacoEditors — MonacoDiffEditor options and Go/SQL/XML/SVG langOf", () => {
  it("omits optional ignoreTrimWhitespace and useInlineViewWhenSpaceIsLimited when undefined", () => {
    dom.mount(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "typescript",
      }),
    );
    const diff = state.diffs[0];
    expect(diff.opts).toEqual({
      automaticLayout: true,
      readOnly: true,
      renderSideBySide: true,
    });
    expect("ignoreTrimWhitespace" in diff.opts).toBe(false);
    expect("useInlineViewWhenSpaceIsLimited" in diff.opts).toBe(false);
    expect(diff.updateOptions).not.toHaveBeenCalled();

    dom.rerender(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "typescript",
        renderSideBySide: false,
      }),
    );
    expect(diff.updateOptions).toHaveBeenCalledTimes(1);
    const updated = diff.updateOptions.mock.calls[0][0] as Record<string, unknown>;
    expect(updated).toEqual({ readOnly: true, renderSideBySide: false });
    expect("ignoreTrimWhitespace" in updated).toBe(false);
    expect("useInlineViewWhenSpaceIsLimited" in updated).toBe(false);
  });

  it("forwards explicit renderSideBySide, ignoreTrimWhitespace, and useInlineViewWhenSpaceIsLimited on create and updateOptions", () => {
    dom.mount(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "go",
        readOnly: true,
        renderSideBySide: false,
        ignoreTrimWhitespace: true,
        useInlineViewWhenSpaceIsLimited: false,
      }),
    );
    const diff = state.diffs[0];
    expect(diff.opts).toEqual({
      automaticLayout: true,
      readOnly: true,
      renderSideBySide: false,
      ignoreTrimWhitespace: true,
      useInlineViewWhenSpaceIsLimited: false,
    });
    expect(diff.updateOptions).not.toHaveBeenCalled();

    dom.rerender(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "go",
        readOnly: true,
        renderSideBySide: true,
        ignoreTrimWhitespace: false,
        useInlineViewWhenSpaceIsLimited: false,
      }),
    );
    expect(diff.updateOptions).toHaveBeenCalledTimes(1);
    expect(diff.updateOptions).toHaveBeenCalledWith({
      readOnly: true,
      renderSideBySide: true,
      ignoreTrimWhitespace: false,
      useInlineViewWhenSpaceIsLimited: false,
    });
  });

  it("restores Monaco built-in defaults when optional props transition from explicit to undefined", () => {
    dom.mount(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "go",
        ignoreTrimWhitespace: false,
        useInlineViewWhenSpaceIsLimited: false,
      }),
    );
    const diff = state.diffs[0];
    expect(diff.opts).toEqual({
      automaticLayout: true,
      readOnly: true,
      renderSideBySide: true,
      ignoreTrimWhitespace: false,
      useInlineViewWhenSpaceIsLimited: false,
    });

    dom.rerender(
      createElement(MonacoDiffEditor, {
        original: "a",
        modified: "b",
        language: "go",
      }),
    );
    expect(diff.updateOptions).toHaveBeenCalledTimes(1);
    expect(diff.updateOptions).toHaveBeenCalledWith({
      readOnly: true,
      renderSideBySide: true,
      ignoreTrimWhitespace: true,
      useInlineViewWhenSpaceIsLimited: true,
    });
  });

  it("maps go, sql, xml, and svg extensions in langOf", () => {
    expect(langOf("internal/executions/diff.go")).toBe("go");
    expect(langOf("internal/db/migrations/0014.sql")).toBe("sql");
    expect(langOf("assets/config.xml")).toBe("xml");
    expect(langOf("assets/logo.svg")).toBe("xml");
  });
});
