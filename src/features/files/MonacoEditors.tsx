"use client";

// Direct monaco-editor ESM wrapper (no @monaco-editor/react, no CDN loader).
// Loaded only from a client-mounted React.lazy() boundary, so Next.js SSR never
// evaluates monaco-editor and Vite splits Monaco + its 5 workers into async chunks.
import { useEffect, useLayoutEffect, useRef } from "react";
import * as monaco from "monaco-editor";
import { applyMonacoTheme } from "./monacoTheme";
import { monacoFilePath } from "./editorState";

export type MonacoApi = typeof monaco;
export type MonacoEditorHandle = monaco.editor.IStandaloneCodeEditor;

let environmentConfigured = false;

// Configure self.MonacoEnvironment ONCE, using the standard web-worker pattern
// supported by both Vite 8 and Next.js 15 (Webpack 5) with no bundler-specific
// `?worker` syntax. Every language alias is mapped explicitly.
export function configureMonacoEnvironment(): void {
  if (environmentConfigured) return;
  const scope = (typeof self !== "undefined" ? self : globalThis) as typeof globalThis & {
    MonacoEnvironment?: { getWorker: (moduleId: string, label: string) => Worker };
  };
  scope.MonacoEnvironment = {
    getWorker(_moduleId: string, label: string) {
      if (label === "typescript" || label === "javascript") {
        return new Worker(new URL("./monacoWorkers/ts.worker.ts", import.meta.url), { type: "module" });
      }
      if (label === "css" || label === "scss" || label === "less") {
        return new Worker(new URL("./monacoWorkers/css.worker.ts", import.meta.url), { type: "module" });
      }
      if (label === "html" || label === "handlebars" || label === "razor") {
        return new Worker(new URL("./monacoWorkers/html.worker.ts", import.meta.url), { type: "module" });
      }
      if (label === "json") {
        return new Worker(new URL("./monacoWorkers/json.worker.ts", import.meta.url), { type: "module" });
      }
      return new Worker(new URL("./monacoWorkers/editor.worker.ts", import.meta.url), { type: "module" });
    },
  };
  environmentConfigured = true;
}

function watchTheme(): { disconnect: () => void } {
  if (typeof MutationObserver === "undefined") return { disconnect: () => {} };
  const observer = new MutationObserver(() => applyMonacoTheme(monaco));
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return observer;
}

function modelFor(path: string, value: string, language: string): monaco.editor.ITextModel {
  const uri = monaco.Uri.file(monacoFilePath(path));
  return monaco.editor.getModel(uri) ?? monaco.editor.createModel(value, language, uri);
}

export type MonacoEditorProps = {
  value: string;
  language: string;
  path: string;
  readOnly?: boolean;
  onChange?: (value: string) => void;
  onSave?: () => void;
  onMount?: (editor: MonacoEditorHandle, api: MonacoApi) => void;
  options?: monaco.editor.IStandaloneEditorConstructionOptions;
};

// Owns its editable model, keyed by monaco.Uri.file(monacoFilePath(path)) so
// filenames containing '#', '?' or '%' encode safely and match FileEditor's
// own lookup/disposal. The model itself outlives unmount (FileEditor's
// disposeUnattachedModels is the single disposal point for retired tabs).
export function MonacoEditor({ value, language, path, readOnly = false, onChange, onSave, onMount, options }: MonacoEditorProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const editorRef = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const modelRef = useRef<monaco.editor.ITextModel | null>(null);
  const okayRef = useRef<{ value: string; language: string; readOnly: boolean; path: string }>({
    value, language, readOnly, path,
  });
  const callbacks = useRef({ onChange, onSave });
  const createdPath = useRef<string | null>(null);
  const syncingRef = useRef(false);

  useLayoutEffect(() => {
    okayRef.current = { value, language, readOnly, path };
    callbacks.current = { onChange, onSave };
  });

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    configureMonacoEnvironment();
    applyMonacoTheme(monaco);
    const current = okayRef.current;
    const model = modelFor(current.path, current.value, current.language);
    modelRef.current = model;
    createdPath.current = current.path;
    const observer = watchTheme();
    const editor = monaco.editor.create(host, {
      ...options,
      automaticLayout: true,
      readOnly: current.readOnly,
    });
    editorRef.current = editor;
    editor.setModel(model);
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => callbacks.current.onSave?.());
    const contentSub = editor.onDidChangeModelContent(() => {
      if (syncingRef.current) return;
      callbacks.current.onChange?.(editor.getValue());
    });
    onMount?.(editor, monaco);
    return () => {
      contentSub.dispose();
      observer.disconnect();
      editor.dispose();
      editorRef.current = null;
      modelRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- create once; later props sync through the effects below
  }, []);

  useEffect(() => {
    if (path === createdPath.current) return;
    const editor = editorRef.current;
    if (!editor) return;
    const model = modelFor(path, value, language);
    modelRef.current = model;
    createdPath.current = path;
    editor.setModel(model);
  }, [path, value, language]);

  useEffect(() => {
    const model = modelRef.current;
    if (!model || model.getValue() === value) return;
    syncingRef.current = true;
    try {
      model.setValue(value);
    } finally {
      syncingRef.current = false;
    }
  }, [value]);

  useEffect(() => {
    const model = modelRef.current;
    if (model) monaco.editor.setModelLanguage(model, language);
  }, [language]);

  useEffect(() => {
    editorRef.current?.updateOptions({ readOnly });
  }, [readOnly]);

  return <div ref={hostRef} className="h-full w-full" data-monaco="editor" />;
}

export type MonacoDiffEditorProps = {
  original: string;
  modified: string;
  language: string;
  readOnly?: boolean;
  renderSideBySide?: boolean;
  ignoreTrimWhitespace?: boolean;
  useInlineViewWhenSpaceIsLimited?: boolean;
};

let diffSequence = 0;

// Creates exactly two PRIVATE instance-scoped models under dedicated
// jaxos-diff-* URIs and disposes ONLY those on unmount — never MonacoEditor's
// live file:/// models.
export function MonacoDiffEditor({
  original,
  modified,
  language,
  readOnly = true,
  renderSideBySide = true,
  ignoreTrimWhitespace,
  useInlineViewWhenSpaceIsLimited,
}: MonacoDiffEditorProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const diffRef = useRef<monaco.editor.IStandaloneDiffEditor | null>(null);
  const modelsRef = useRef<{ original: monaco.editor.ITextModel; modified: monaco.editor.ITextModel } | null>(null);
  const valuesRef = useRef({
    original,
    modified,
    language,
    readOnly,
    renderSideBySide,
    ignoreTrimWhitespace,
    useInlineViewWhenSpaceIsLimited,
  });
  const didInitOptionsRef = useRef(false);
  const prevOptionalRef = useRef({
    ignoreTrimWhitespace,
    useInlineViewWhenSpaceIsLimited,
  });

  useLayoutEffect(() => {
    valuesRef.current = {
      original,
      modified,
      language,
      readOnly,
      renderSideBySide,
      ignoreTrimWhitespace,
      useInlineViewWhenSpaceIsLimited,
    };
  });

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    configureMonacoEnvironment();
    applyMonacoTheme(monaco);
    const id = `${Date.now().toString(36)}-${++diffSequence}`;
    const current = valuesRef.current;
    const originalModel = monaco.editor.createModel(
      current.original,
      current.language,
      monaco.Uri.parse(`jaxos-diff-original:///${id}`),
    );
    const modifiedModel = monaco.editor.createModel(
      current.modified,
      current.language,
      monaco.Uri.parse(`jaxos-diff-modified:///${id}`),
    );
    modelsRef.current = { original: originalModel, modified: modifiedModel };
    const observer = watchTheme();
    const createOptions: monaco.editor.IStandaloneDiffEditorConstructionOptions = {
      automaticLayout: true,
      readOnly: current.readOnly,
      renderSideBySide: current.renderSideBySide,
    };
    if (current.ignoreTrimWhitespace !== undefined) {
      createOptions.ignoreTrimWhitespace = current.ignoreTrimWhitespace;
    }
    if (current.useInlineViewWhenSpaceIsLimited !== undefined) {
      createOptions.useInlineViewWhenSpaceIsLimited = current.useInlineViewWhenSpaceIsLimited;
    }
    const diff = monaco.editor.createDiffEditor(host, createOptions);
    diffRef.current = diff;
    diff.setModel({ original: originalModel, modified: modifiedModel });
    return () => {
      observer.disconnect();
      diff.dispose();
      originalModel.dispose();
      modifiedModel.dispose();
      diffRef.current = null;
      modelsRef.current = null;
      didInitOptionsRef.current = false;
      prevOptionalRef.current = {
        ignoreTrimWhitespace: undefined,
        useInlineViewWhenSpaceIsLimited: undefined,
      };
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- models are instance-private; content and options sync below
  }, []);

  useEffect(() => {
    const models = modelsRef.current;
    if (models && models.original.getValue() !== original) models.original.setValue(original);
  }, [original]);

  useEffect(() => {
    const models = modelsRef.current;
    if (models && models.modified.getValue() !== modified) models.modified.setValue(modified);
  }, [modified]);

  useEffect(() => {
    const models = modelsRef.current;
    if (!models) return;
    monaco.editor.setModelLanguage(models.original, language);
    monaco.editor.setModelLanguage(models.modified, language);
  }, [language]);

  useEffect(() => {
    if (!didInitOptionsRef.current) {
      didInitOptionsRef.current = true;
      prevOptionalRef.current = {
        ignoreTrimWhitespace,
        useInlineViewWhenSpaceIsLimited,
      };
      return;
    }
    const diff = diffRef.current;
    if (!diff) return;
    const prev = prevOptionalRef.current;
    const nextOptions: monaco.editor.IDiffEditorOptions = {
      readOnly,
      renderSideBySide,
    };
    if (ignoreTrimWhitespace !== undefined || prev.ignoreTrimWhitespace !== undefined) {
      nextOptions.ignoreTrimWhitespace = ignoreTrimWhitespace ?? true;
    }
    if (useInlineViewWhenSpaceIsLimited !== undefined || prev.useInlineViewWhenSpaceIsLimited !== undefined) {
      nextOptions.useInlineViewWhenSpaceIsLimited = useInlineViewWhenSpaceIsLimited ?? true;
    }
    prevOptionalRef.current = {
      ignoreTrimWhitespace,
      useInlineViewWhenSpaceIsLimited,
    };
    diff.updateOptions(nextOptions);
  }, [readOnly, renderSideBySide, ignoreTrimWhitespace, useInlineViewWhenSpaceIsLimited]);

  return <div ref={hostRef} className="h-full w-full" data-monaco="diff" />;
}
