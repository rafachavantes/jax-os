"use client";

import dynamic from "next/dynamic";
import { CsvTable } from "@/components/files/CsvTable";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { Markdown } from "@/components/kanban/Markdown";
import type { FileRead } from "@/types/files";
import { fmtSize, langOf, wrapHtmlForPreview } from "./fileViewerMeta";
import { beforeMonacoMount } from "./monacoTheme";

const DiffEditor = dynamic(() => import("@monaco-editor/react").then((mod) => mod.DiffEditor), { ssr: false });

export type OverlayKind = "loading" | "error" | "image" | "binary" | "pdf" | "audio" | "video" | "csv" | "csvTooBig" | "placeholder";

type Translator = (key: string) => string;

export function MarkdownPreview({ content }: { content: string }) {
  return (
    <div className="absolute inset-0 overflow-auto bg-base p-4">
      <Markdown>{content}</Markdown>
    </div>
  );
}

export function HtmlPreview({ title, content }: { title: string; content: string }) {
  return (
    <iframe
      title={title}
      sandbox=""
      srcDoc={wrapHtmlForPreview(content)}
      className="absolute inset-0 h-full w-full border-0 bg-base"
    />
  );
}

export function SvgPreview({
  rel, rawSrc, dirty, imgError, onImgError, t,
}: { rel: string; rawSrc: string; dirty: boolean; imgError: boolean; onImgError: () => void; t: Translator }) {
  return (
    <div className="absolute inset-0 overflow-auto bg-base p-4">
      {dirty ? (
        <p aria-live="polite" className="mb-2 text-[12px] text-muted">{t("svgDirtyPreview")}</p>
      ) : null}
      {imgError ? (
        <p aria-live="polite" className="text-[12px] text-danger">{t("imageLoadError")}</p>
      ) : (
        // eslint-disable-next-line @next/next/no-img-element -- loopback raw endpoint, never DOM-injected SVG
        <img src={rawSrc} alt={rel} onError={onImgError} className="max-w-full" />
      )}
    </div>
  );
}

export function DiffOverlay({
  rel, original, modified, onOverwrite, onReload, t,
}: { rel: string; original: string; modified: string; onOverwrite: () => void; onReload: () => void; t: Translator }) {
  return (
    <div className="absolute inset-0 z-10 flex flex-col bg-surface-inset">
      <div className="flex flex-none items-center justify-between border-b border-line px-4 py-2">
        <span className="text-[12px] text-body-ink">{t("diffTitle")}</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOverwrite}
            className="rounded-md border border-line px-2.5 py-1 text-[11px] font-medium text-body-ink transition-transform hover:bg-surface-2 active:scale-95"
          >
            {t("diffOverwrite")}
          </button>
          <button
            type="button"
            onClick={onReload}
            className="rounded-md bg-brand px-2.5 py-1 text-[11px] font-semibold text-on-brand transition-transform active:scale-95"
          >
            {t("diffReload")}
          </button>
        </div>
      </div>
      <div className="min-h-0 flex-1">
        <DiffEditor
          height="100%"
          language={langOf(rel)}
          original={original}
          modified={modified}
          theme="jax"
          beforeMount={beforeMonacoMount}
          options={{ readOnly: true, renderSideBySide: true }}
        />
      </div>
    </div>
  );
}

export function FileOverlayViewers({
  overlay, rel, read, rawSrc, csvDelimiter, imgError, onImgError, loadError, locale, t,
}: {
  overlay: OverlayKind;
  rel: string;
  read: FileRead | null;
  rawSrc: string;
  csvDelimiter: string;
  imgError: boolean;
  onImgError: () => void;
  loadError: string | undefined;
  locale: string;
  t: Translator;
}) {
  return (
    <div className="absolute inset-0 overflow-auto bg-surface-inset">
      {overlay === "loading" ? (
        <div className="p-4">
          <div className="h-4 w-40 animate-pulse rounded bg-surface-2" />
        </div>
      ) : overlay === "error" ? (
        <div className="p-4">
          <SourceWarning label={t("loadError")} detail={loadError} />
        </div>
      ) : overlay === "image" && read ? (
        <div className="flex h-full flex-col items-center justify-center gap-2 p-6">
          {imgError ? (
            <p aria-live="polite" className="text-[12px] text-danger">{t("imageLoadError")}</p>
          ) : (
            // eslint-disable-next-line @next/next/no-img-element -- loopback raw endpoint, next/image adds nothing here
            <img
              src={rawSrc}
              alt={rel}
              onError={onImgError}
              className="min-h-0 max-w-full flex-1 object-contain"
            />
          )}
          <span className="font-mono text-[11px] text-muted">{fmtSize(read.size, locale)}</span>
        </div>
      ) : overlay === "pdf" ? (
        <iframe title={rel} src={rawSrc} className="h-full w-full border-0" />
      ) : overlay === "audio" ? (
        <div className="flex h-full items-center justify-center p-6">
          {/* eslint-disable-next-line jsx-a11y/media-has-caption -- source file, no track available */}
          <audio controls src={rawSrc} className="w-full max-w-md" />
        </div>
      ) : overlay === "video" ? (
        <div className="flex h-full items-center justify-center p-6">
          {/* eslint-disable-next-line jsx-a11y/media-has-caption -- source file, no track available */}
          <video controls src={rawSrc} className="max-h-full max-w-full" />
        </div>
      ) : overlay === "csv" && read && !read.binary ? (
        <CsvTable content={read.content} delimiter={csvDelimiter} />
      ) : overlay === "csvTooBig" ? (
        <div className="flex h-full flex-col items-center justify-center gap-1 p-6 text-center">
          <span className="text-[13px] text-body-ink">{t("csvTooManyRows")}</span>
        </div>
      ) : read ? (
        <div className="flex h-full flex-col items-center justify-center gap-1 p-6 text-center">
          <span className="text-[13px] text-body-ink">{t("binaryPlaceholder")}</span>
          <span className="font-mono text-[11px] text-muted">{fmtSize(read.size, locale)}</span>
        </div>
      ) : null}
    </div>
  );
}
