import type { Envelope } from "@/lib/api";
import type { FileRead, Root } from "@/types/files";
import type { EditPatch, EditState } from "@/lib/filesState";

// The exact path form MonacoEditor uses for monaco.Uri.file(...): a leading "/"
// with any extra leading slashes stripped. NEVER Uri.parse on a raw path.
export function monacoFilePath(path: string): string {
  return "/" + path.replace(/^\/+/, "");
}

export function disposeUnattachedModels(
  getModel: (path: string) => { dispose: () => void } | null,
  retired: readonly string[],
  attached: string | null,
) {
  for (const path of retired) {
    if (path === attached) continue;
    getModel(path)?.dispose();
  }
}
// Poll-driven staleness decision (pure, unit-tested directly): a background
// refetch's hash differing from the edit's own baseline means disk changed.
// Clean buffer -> silently adopt the new content as the new baseline. Dirty
// buffer -> surface staleness without touching the user's unsaved edits.
export function pollOutcome(
  diskHash: string,
  edit: EditState,
): { action: "none" } | { action: "adopt" } | { action: "stale" } {
  if (diskHash === edit.baseHash) return { action: "none" };
  if (edit.content === edit.savedContent) return { action: "adopt" };
  return { action: "stale" };
}

// Applies pollOutcome's decision via `patch` — the WIRING is under test here,
// not just the bare decision (F3). The "adopt" patch mirrors reloadEdit's own
// successful-reload shape (fileReload.ts), clearing justSaved/reloadKept too (F4).
export function applyPollOutcome(
  disk: { hash: string; content: string },
  edit: EditState,
  patch: (patch: EditPatch) => void,
): { action: "none" } | { action: "adopt" } | { action: "stale" } {
  const outcome = pollOutcome(disk.hash, edit);
  if (outcome.action === "adopt") {
    patch({
      content: disk.content, savedContent: disk.content, baseHash: disk.hash,
      stale: false, justSaved: false, reloadKept: false,
    });
  } else if (outcome.action === "stale" && !edit.stale) {
    patch({ stale: true });
  }
  return outcome;
}

// Called from save()'s patch callback: a successful save (justSaved with a
// fresh baseHash) writes the read query cache to the just-saved content/hash,
// so a poll landing right after a save compares against saved state instead
// of the pre-save disk snapshot (diff review 13b2b3d5fb4c F1). No-ops for
// every other save outcome (stale/unconfirmed/writeErr/auditWarning).
export function syncReadCacheAfterSave(
  patch: EditPatch,
  content: string,
  setReadCache: (envelope: Envelope<FileRead>) => void,
): void {
  if (!patch.justSaved || !patch.baseHash) return;
  setReadCache({
    ok: true,
    data: { binary: false, content, hash: patch.baseHash, size: new TextEncoder().encode(content).length },
  });
}

// Keys are "root:rel" (same shape as tabKey, filesState.ts:42-44; rel === ""
// is the root itself). Root plus every ancestor directory of `rel`, including
// `rel` itself when it names a directory (not the file at a breadcrumb's end).
export function ancestorKeys(root: Root, rel: string, targetIsDir: boolean): string[] {
  const keys = [`${root}:`];
  if (rel === "") return keys;
  const parts = rel.split("/");
  const upTo = targetIsDir ? parts.length : parts.length - 1;
  let acc = "";
  for (let i = 0; i < upTo; i++) {
    acc = acc ? `${acc}/${parts[i]}` : parts[i];
    keys.push(`${root}:${acc}`);
  }
  return keys;
}

export type ChipInfo = { kind: "stale" | "text"; tone: "warning" | "danger" | "muted"; text: string };

// Collapses the nine independent save/reload states into ONE prioritized
// selection over the SAME EditState fields (cold review round 2 decision §5
// item 4) — exactly one is shown at a time. "stale" is actionable (opens the
// diff panel); every other state is a plain text chip.
export function statusChip(m: EditState | undefined, dirty: boolean, t: (key: string) => string): ChipInfo | null {
  if (!m) return null;
  if (m.stale) return { kind: "stale", tone: "warning", text: t("staleReload") };
  if (m.unconfirmed) return { kind: "text", tone: "warning", text: t("checkCurrentState") };
  if (m.auditWarning) return { kind: "text", tone: "warning", text: t("savedAuditPending") };
  if (m.auditUnavailable) return { kind: "text", tone: "danger", text: t("auditUnavailable") };
  if (m.writeErr) return { kind: "text", tone: "danger", text: t("writeError") };
  if (m.reloadKept) return { kind: "text", tone: "warning", text: t("reloadKept") };
  if (m.reloading) return { kind: "text", tone: "muted", text: t("reloading") };
  if (m.saving) return { kind: "text", tone: "muted", text: t("saving") };
  if (m.justSaved && !dirty) return { kind: "text", tone: "muted", text: t("saved") };
  return null;
}

export function chipToneClass(tone: "warning" | "danger" | "muted"): string {
  return tone === "danger" ? "text-[11px] text-danger" : tone === "warning" ? "text-[11px] text-warning" : "text-[11px] text-muted";
}
