"use client";
import { apiGetJson, apiPostJson, apiUrl } from "@/api/client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import type { Monaco, OnMount } from "@monaco-editor/react";
import dynamic from "next/dynamic";
import { useLocale, useTranslations } from "use-intl";
import { ChevronLeft } from "lucide-react";
import { useEffect, useRef, useState, useLayoutEffect } from "react";
import type { Envelope } from "@/lib/api";
import type { FileRead, Root } from "@/types/files";
import { tabKey, type EditState } from "@/lib/filesState";
import { breadcrumbSegments } from "@/lib/breadcrumb";
import { Breadcrumb } from "@/components/files/Breadcrumb";
import { saveEdit, type SaveResult } from "@/lib/fileSave";
import { reloadEdit, reloadReadResult } from "@/lib/fileReload";
import { parseCsv } from "@/components/files/CsvTable";
import { useFilesWorkspace } from "@/components/files/FilesWorkspaceProvider";
import { repoOf, shouldRevealLine } from "@/lib/filesWorkspace";
// side-effect: points @monaco-editor/react at /monaco-vs/vs (self-hosted, no CDN)
import "@/components/files/monacoLoader";
import { DiffOverlay, FileOverlayViewers, HtmlPreview, MarkdownPreview, SvgPreview, type OverlayKind } from "./FileOverlayViewers";
import { chipToneClass, statusChip, syncReadCacheAfterSave, applyPollOutcome, disposeUnattachedModels } from "./editorState";
import { IMAGE_CAP, csvDelimiterFor, isImage, langOf, viewerFor } from "./fileViewerMeta";
import { applyMonacoTheme, beforeMonacoMount } from "./monacoTheme";
const Editor = dynamic(() => import("@monaco-editor/react"), { ssr: false });
type FileRef = { root: Root; rel: string };
type Props = { file: FileRef | null; onClose?: () => void };
export function FileEditor({ file, onClose }: Props) {
  const t = useTranslations("files");
  const locale = useLocale();
  const ws = useFilesWorkspace();
  const key = file ? tabKey(file) : null;
  const edit = key ? ws.getEdit(key) : undefined;
  const m = edit;
  const pending = useRef(new Set<symbol>());
  const locked = !!file && (ws.isLocked(file.root, file.rel) || !!edit?.pathLocked);

  const isMd = !!file && langOf(file.rel) === "markdown";
  const isHtml = !!file && langOf(file.rel) === "html";
  const [preview, setPreview] = useState(isMd || isHtml);
  const [imgError, setImgError] = useState(false);
  useEffect(() => setPreview(isMd || isHtml), [key, isMd, isHtml]);
  useEffect(() => setImgError(false), [key, file?.root, file?.rel, edit?.baseHash]);
  const [diffOpen, setDiffOpen] = useState(false);
  useEffect(() => setDiffOpen(false), [key]);
  useEffect(() => { if (!m?.stale) setDiffOpen(false); }, [m?.stale]);

  const qc = useQueryClient();
  const q = useQuery<Envelope<FileRead>>({
    queryKey: ["files", "read", file?.root, file?.rel],
    queryFn: async () =>
      await apiGetJson<Envelope<FileRead>>(`/api/files/read?root=${file!.root}&rel=${encodeURIComponent(file!.rel)}`),
    enabled: !!file,
    staleTime: 30_000,
    refetchInterval: 5000,
  });
  const read = q.data?.ok ? q.data.data : null;
  const failed = q.isError || (q.data && !q.data.ok);

  // Seed page edit state when a TEXT read resolves and no edit exists yet (never via defaultValue).
  useEffect(() => {
    if (!key || !read || read.binary || edit) return;
    ws.onSeed(key, read.content, read.hash);
  }, [key, read, edit, ws.onSeed]);

  useEffect(() => {
    if (!key || !read || read.binary || !edit) return;
    applyPollOutcome({ hash: read.hash, content: read.content }, edit, (patch) => ws.onEdit(key, edit.id, patch));
  }, [key, read, edit, ws.onEdit]);

  const dirty = !!edit && edit.content !== edit.savedContent;

  async function save() {
    if (!file || !key || !edit || locked) return;
    const submitted = edit;
    const capturedKey = key;
    const readKey = ["files", "read", file.root, file.rel];
    await saveEdit(submitted, pending.current, async () => {
      return apiPostJson<SaveResult>("/api/files/write", { root: file.root, rel: file.rel,
          content: submitted.content, baseHash: submitted.baseHash });
    }, (patch) => {
      syncReadCacheAfterSave(patch, submitted.content, (envelope) => qc.setQueryData<Envelope<FileRead>>(readKey, envelope));
      ws.onEdit(capturedKey, submitted.id, patch);
    });
  }

  async function reload() {
    if (!file || !key || !edit || locked) return;
    const capturedKey = key;
    const capturedQ = q;
    await reloadEdit({
      getCurrent: () => ws.getEdit(capturedKey),
      read: async () => reloadReadResult(await capturedQ.refetch()),
      patch: (id, patch) => ws.onEdit(capturedKey, id, patch),
      pending: pending.current,
    });
  }

  function overwriteStale() {
    if (!file || !key || !edit || locked || !read || read.binary) return;
    ws.onEdit(key, edit.id, { baseHash: read.hash, stale: false });
    setDiffOpen(false);
  }

  // Ctrl/Cmd+S: registered once on mount; a ref keeps it pointing at the latest save closure.
  const saveRef = useRef<() => void>(() => {});
  useLayoutEffect(() => { saveRef.current = () => void save(); });

  // ThemeToggle flips data-theme client-side with no event/context — watch the attribute directly.
  const editorRef = useRef<Parameters<OnMount>[0] | null>(null);
  const [mountTick, setMountTick] = useState(0);
  const observerRef = useRef<MutationObserver | null>(null);
  const beforeMount = beforeMonacoMount;
  const monacoRef = useRef<Monaco | null>(null);
  const onMount: OnMount = (editor, monaco) => {
    monacoRef.current = monaco;
    editorRef.current = editor;
    setMountTick((tick) => tick + 1);
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => saveRef.current());
    if (observerRef.current) return;
    const obs = new MutationObserver(() => applyMonacoTheme(monaco));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    observerRef.current = obs;
  };
  useEffect(() => {
    const monaco = monacoRef.current;
    if (!monaco) return;
    const attached = file ? `${file.root}/${file.rel}` : null;
    disposeUnattachedModels(
      (path) => monaco.editor.getModel(monaco.Uri.parse(path)),
      ws.retiredModels,
      attached,
    );
  }, [file, ws.retiredModels]);
  useEffect(() => {
    const request = ws.lineRevealRequest;
    if (!shouldRevealLine(request, key) || !edit) return;
    const editor = editorRef.current;
    if (!editor) return;
    editor.revealLineInCenter(request!.line);
    editor.setPosition({ lineNumber: request!.line, column: 1 });
    ws.consumeLineReveal(request!.version);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mirrors FileTree's reveal effect: only a NEW request should re-fire.
  }, [ws.lineRevealRequest, key, edit, mountTick]);
  useEffect(() => () => observerRef.current?.disconnect(), []);

  if (!file || !key) {
    return (
      <div className="flex flex-1 items-start p-5 font-mono text-[12.5px] text-muted">
        {t("selectHint")}
        <span className="ml-1 inline-block h-[15px] w-2 bg-brand [animation:jax-blink_1.1s_infinite]" />
      </div>
    );
  }

  const isSvg = file.rel.split(".").pop()?.toLowerCase() === "svg";
  const showImage = !!read?.binary && isImage(file.rel) && read.size <= IMAGE_CAP;
  const ext = file.rel.split(".").pop()?.toLowerCase() ?? "";
  const isCsv = ext === "csv" || ext === "tsv";
  const csvDelimiter = csvDelimiterFor(ext);
  const csvRows = isCsv && read && !read.binary ? Math.max(parseCsv(read.content, csvDelimiter).length - 1, 0) : 0;
  const kind = read ? viewerFor(ext, read.size, isCsv ? { rows: csvRows } : undefined) : null;
  const rawSrc = apiUrl(`/api/files/raw?root=${file.root}&rel=${encodeURIComponent(file.rel)}${
    edit?.baseHash || read?.hash ? `&h=${edit?.baseHash || read?.hash}` : ""
  }`);
  const downloadHref = apiUrl(`/api/files/download?root=${file.root}&rel=${encodeURIComponent(file.rel)}`);
  const mediaKind = kind === "pdf" || kind === "audio" || kind === "video" ? kind : null;
  const overlay: OverlayKind | null = q.isLoading
    ? "loading"
    : failed
      ? "error"
      : mediaKind
        ? mediaKind
        : read?.binary
          ? showImage ? "image" : kind === "placeholder" ? "placeholder" : "binary"
          : isCsv
            ? (kind === "placeholder" ? "placeholder" : kind === "csvTooBig" ? "csvTooBig" : "csv")
            : kind === "placeholder" ? "placeholder" : null;

  return (
    <>
      <div className="flex h-[46px] flex-none items-center gap-3 border-b border-line bg-surface px-4">
        {onClose ? (
          <>
            <button type="button" onClick={onClose} aria-label={t("backToFolders")} className="flex-none rounded p-1 text-muted transition hover:bg-surface-3 hover:text-body-ink">
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="min-w-0 flex-1 truncate text-[13px] font-semibold text-ink">{file.rel.split("/").pop()}</span>
          </>
        ) : (
          <Breadcrumb rootLabel={file.root} ariaLabel={t("breadcrumbLabel")} segments={breadcrumbSegments(file.rel, false)}
            onRootClick={() => {
              // The FILE'S OWN repo root, never "" (that would mean the global repos root).
              const scope = repoOf(file);
              ws.requestReveal(file.root, scope.kind === "repo" ? scope.name : "", true);
            }}
            onSegmentClick={(rel, isDir) => ws.requestReveal(file.root, rel, isDir)} />
        )}
        <div className="ml-auto flex items-center gap-3">
        {overlay === null ? (
          <>
            {isMd || isHtml || (isSvg && overlay === null) ? (
              <button
                type="button"
                onClick={() => setPreview((p) => !p)}
                className="rounded-md border border-line px-2.5 py-1 text-[11px] font-medium text-body-ink transition-transform hover:bg-surface-2 active:scale-95"
              >
                {t(preview ? (isHtml ? "htmlCode" : "edit") : "preview")}
              </button>
            ) : null}
            {(() => {
              const chip = statusChip(m, dirty, t);
              if (!chip) return null;
              if (chip.kind === "stale") {
                return (
                  <button
                    onClick={() => setDiffOpen(true)}
                    disabled={m?.saving || m?.reloading || locked}
                    className="rounded-md border border-warning px-2.5 py-1 text-[11px] font-medium text-warning transition-transform active:scale-95 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {chip.text}
                  </button>
                );
              }
              return (
                <span aria-live="polite" className={chipToneClass(chip.tone)}>
                  {chip.text}
                </span>
              );
            })()}
            <button
              type="button"
              onClick={() => void save()}
              disabled={!dirty || m?.saving || m?.reloading || locked}
              className="rounded-md bg-brand px-3 py-1.5 text-[12px] font-semibold text-on-brand transition-transform active:scale-95 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {t("save")}
            </button>
          </>
        ) : null}
          {locked ? (
            <span aria-disabled="true" title={t("downloadSavedHint")} className="cursor-not-allowed text-[11px] font-medium text-muted opacity-50">
              {t("download")}
            </span>
          ) : (
            <a
              href={downloadHref}
              download
              title={t("downloadSavedHint")}
              className="rounded-md border border-line px-2.5 py-1 text-[11px] font-medium text-body-ink transition-transform hover:bg-surface-2 active:scale-95"
            >
              {t("download")}
            </a>
          )}
        </div>
      </div>
      <div className="relative min-h-0 flex-1">
        <Editor
          height="100%"
          // path is Uri.parse()d by monaco — use "root/rel" (plain path form), NOT tabKey's "root:rel".
          path={`${file.root}/${file.rel}`}
          language={langOf(file.rel)}
          value={edit?.content ?? ""}
          theme="jax"
          beforeMount={beforeMount}
          onMount={onMount}
            onChange={(v) => {
            if (!edit || locked) return;
            ws.onEdit(key, edit.id, { content: v ?? "", justSaved: false });
            ws.onUserEdit();
          }}
          options={{
            minimap: { enabled: false },
            scrollBeyondLastLine: false,
            readOnly: locked,
          }}
        />
        {isMd && preview && edit && overlay === null ? <MarkdownPreview content={edit.content} /> : null}
        {isHtml && preview && edit && overlay === null ? <HtmlPreview title={file.rel} content={edit.content} /> : null}
        {isSvg && preview && overlay === null ? (
          <SvgPreview rel={file.rel} rawSrc={rawSrc} dirty={dirty} imgError={imgError} onImgError={() => setImgError(true)} t={t} />
        ) : null}
        {diffOpen && m?.stale && overlay === null && read && !read.binary ? (
          <DiffOverlay
            rel={file.rel} original={read.content ?? ""} modified={edit?.content ?? ""}
            onOverwrite={overwriteStale} onReload={() => { void reload(); setDiffOpen(false); }} t={t}
          />
        ) : null}
        {overlay !== null ? (
          <FileOverlayViewers
            overlay={overlay} rel={file.rel} read={read} rawSrc={rawSrc} csvDelimiter={csvDelimiter}
            imgError={imgError} onImgError={() => setImgError(true)}
            loadError={q.data && !q.data.ok ? q.data.error : undefined} locale={locale} t={t}
          />
        ) : null}
      </div>
    </>
  );
}
