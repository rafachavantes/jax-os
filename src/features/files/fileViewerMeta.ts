// Client-safe mirrors of the server's viewer caps (files.ts imports node:fs).

// file extension → monaco language id (only ids our bundle ships; toml has no
// native monaco language → ini gives sane key=value highlighting). Default plaintext.
const extToLang: Record<string, string> = {
  ts: "typescript",
  tsx: "typescript",
  js: "javascript",
  jsx: "javascript",
  json: "json",
  md: "markdown",
  markdown: "markdown",
  css: "css",
  scss: "scss",
  html: "html",
  htm: "html",
  py: "python",
  sh: "shell",
  yaml: "yaml",
  yml: "yaml",
  toml: "ini",
  go: "go",
  sql: "sql",
  xml: "xml",
  svg: "xml",
};

export function langOf(rel: string): string {
  return extToLang[rel.split(".").pop()?.toLowerCase() ?? ""] ?? "plaintext";
}

// ponytail: client-safe mirror of the server image gate (files.ts helpers pull
// node:fs) — same precedent as UPLOAD_CAP in FileTree.
const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "gif", "webp", "svg"]);
export const IMAGE_CAP = 5 * 1024 * 1024;
export function isImage(rel: string): boolean {
  return IMAGE_EXTS.has(rel.split(".").pop()?.toLowerCase() ?? "");
}

// Client-safe mirrors of Part 1's server caps — same reasoning as IMAGE_CAP: files.ts imports node:fs and must never be imported from client code.
const READ_CAP = 2 * 1024 * 1024;
const RAW_PDF_CAP = 20 * 1024 * 1024;
const RAW_MEDIA_CAP = 64 * 1024 * 1024;
const AUDIO_EXTS = new Set(["mp3", "wav", "ogg", "m4a", "aac"]);
const VIDEO_EXTS = new Set(["mp4", "webm", "mov"]);
const CSV_ROW_CAP = 5000;

export type ViewerKind = "markdown" | "html" | "pdf" | "image" | "csv" | "csvTooBig" | "audio" | "video" | "text" | "placeholder";

// Full spec §8 decision table as one pure, fully-tested function (spec §11's "viewerFor" bullet); consumed below only for the NEW kinds this task adds — see this task's "ponytail scope note".
export function viewerFor(ext: string, size: number, meta?: { rows: number }): ViewerKind {
  const e = ext.toLowerCase();
  if (e === "md" || e === "markdown") return size <= READ_CAP ? "markdown" : "placeholder";
  if (e === "html" || e === "htm") return size <= READ_CAP ? "html" : "placeholder";
  if (e === "pdf") return size <= RAW_PDF_CAP ? "pdf" : "placeholder";
  if (IMAGE_EXTS.has(e)) return size <= IMAGE_CAP ? "image" : "placeholder";
  if (e === "csv" || e === "tsv") {
    if (size > READ_CAP) return "placeholder";
    return meta && meta.rows > CSV_ROW_CAP ? "csvTooBig" : "csv";
  }
  if (AUDIO_EXTS.has(e)) return size <= RAW_MEDIA_CAP ? "audio" : "placeholder";
  if (VIDEO_EXTS.has(e)) return size <= RAW_MEDIA_CAP ? "video" : "placeholder";
  return size <= READ_CAP ? "text" : "placeholder";
}

// Extracted, not inline in JSX (which this repo has no DOM harness to test) — round 1 F4.
export function csvDelimiterFor(ext: string): string {
  return ext.toLowerCase() === "tsv" ? "\t" : ",";
}

const PREVIEW_CSP = "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:\">";

// HTML preview (spec §5 item 10): the user's markup is never parsed/regex-matched —
// it goes into the body of OUR OWN document shell, whose head holds only the CSP meta.
// Regexing raw HTML for a <head> tag lets a fake one inside a comment (`<!-- <head> -->`)
// steal the injection, leaving the real document uncontrolled — an empty sandboxed
// srcdoc iframe still can't fetch a live URL for exfiltration without a CSP.
// Browsers hoist/ignore any nested html/head/body the user's markup contains, so its
// own <style>/<body> content still renders; only our head (and its CSP) governs the page.
export function wrapHtmlForPreview(html: string): string {
  return `<!DOCTYPE html><html><head>${PREVIEW_CSP}</head><body>${html}</body></html>`;
}

export function fmtSize(n: number, locale: string): string {
  const nf = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 });
  if (n >= 1024 * 1024) return `${nf.format(n / 1048576)} MB`;
  if (n >= 1024) return `${nf.format(n / 1024)} KB`;
  return `${new Intl.NumberFormat(locale).format(n)} B`;
}
