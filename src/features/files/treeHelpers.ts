import { apiFetch } from "@/api/client";
import type { Envelope } from "@/lib/api";
import type { DirListing, FileGitStatus, RepoRef, Root } from "@/types/files";
import { File, FileArchive, FileAudio, FileCode, FileImage, FileJson, FileText, FileVideo, Folder, FolderOpen } from "lucide-react";
import type { MenuItem } from "@/components/files/ContextMenu";
import { affectedPath } from "@/lib/filesWorkspace";
import { ancestorKeys } from "./editorState";

export const ROOT_ITEM_ID = "@root";

// Per-extension icon (spec §5 item 9 "per-extension icons"). Falls through to a generic File icon —
// ponytail: one flat lookup, not a MIME-sniffing service; matches viewerFor's own extension groups
// (Task 8) without importing from it (that file is not safe to import from a tree row for the same
// client/server boundary reason mediaMime isn't imported directly, see Task 8's own note).
const EXT_ICON: [ext: string[], icon: typeof FileCode][] = [
  [["ts", "tsx", "js", "jsx", "py", "sh", "css", "scss"], FileCode],
  [["json", "yaml", "yml", "toml"], FileJson],
  [["md", "markdown", "html", "htm", "txt"], FileText],
  [["png", "jpg", "jpeg", "gif", "webp", "svg"], FileImage],
  [["mp3", "wav", "ogg", "m4a", "aac"], FileAudio],
  [["mp4", "webm", "mov"], FileVideo],
  [["zip", "tar", "gz"], FileArchive],
];
export function iconForEntry(name: string, isDir: boolean, open: boolean): typeof FileCode {
  if (isDir) return open ? FolderOpen : Folder;
  const ext = name.split(".").pop()?.toLowerCase() ?? "";
  for (const [exts, icon] of EXT_ICON) if (exts.includes(ext)) return icon;
  return File;
}

// Git-status tint (spec §5 item 9 "git-status tinting"). One DS tone per status — matches the
// PRIORITY order gitStatus.ts's parseGitStatusPorcelain already uses server-side.
export const GIT_TINT: Record<FileGitStatus, string> = {
  modified: "text-warning", added: "text-success", deleted: "text-danger", untracked: "text-muted",
};
export function gitStatusTint(status: FileGitStatus | null): string {
  return status ? GIT_TINT[status] : "";
}

export type TreeNode = { id: string; root: Root; rel: string; name: string; isDir: boolean; gitStatus: FileGitStatus | null; parentRel: string };

// Maps one /api/files/tree response into headless-tree's {id, data}[] shape (spec §5 item 9's data
// source: the EXISTING lazy per-directory call, unchanged — only its consumer changes, Part 1's own
// note). Pure and fixture-tested directly (no fetch, no DOM).
export function buildTreeChildren(listing: DirListing, root: Root, rel: string): { id: string; data: TreeNode }[] {
  const mk = (name: string, isDir: boolean, gitStatus: FileGitStatus | null) => {
    const childRel = rel ? `${rel}/${name}` : name;
    return { id: `${root}:${childRel}`, data: { id: `${root}:${childRel}`, root, rel: childRel, name, isDir, gitStatus, parentRel: rel } };
  };
  return [
    ...listing.dirs.map((d) => mk(d.name, true, d.gitStatus)),
    ...listing.files.map((f) => mk(f.name, false, f.gitStatus)),
  ];
}

// Sequential reveal (spec §5 #9, fixing FI-2): awaits each level's loadChildrenIds before toggling
// the next, deeper ancestor — the tree's own cache (and cache.current below) is only correct for a
// key once its PARENT's children resolve; toggling every ancestor in one tick (the old
// revealAncestors) left every key but the shallowest a placeholder, so only the root expanded.
export async function revealAncestorsSequential(
  tree: { loadChildrenIds: (itemId: string) => Promise<string[]> },
  expanded: Set<string>,
  onToggle: (key: string) => void,
  root: Root,
  rel: string,
  targetIsDir: boolean,
): Promise<void> {
  for (const key of ancestorKeys(root, rel, targetIsDir)) {
    if (expanded.has(key)) continue;
    onToggle(key);
    await tree.loadChildrenIds(key);
  }
}

export type DirFetchOutcome = { ok: true; children: { id: string; data: TreeNode }[] } | { ok: false };

// Error contract (F2): an `{ok:false}` envelope AND a thrown fetch/JSON failure both mean the
// directory is unavailable, distinct from a successful `{ok:true, data:[]}` empty listing. Pure
// aside from the injected fetch, so both failure paths and the quiet-empty path are spy-tested
// without mounting a tree.
export async function fetchDirChildren(root: Root, rel: string, fetchImpl: typeof fetch = fetch): Promise<DirFetchOutcome> {
  try {
    const envelope: Envelope<DirListing> = await (await apiFetch(`/api/files/tree?root=${root}&rel=${encodeURIComponent(rel)}`, undefined, fetchImpl)).json();
    if (!envelope.ok) return { ok: false };
    return { ok: true, children: buildTreeChildren(envelope.data, root, rel) };
  } catch {
    return { ok: false };
  }
}

// Diffs headless-tree's own next expandedItems array against our externally-owned `prev` Set (the
// SAME Set ws.expanded already is), ignoring the synthetic super-root id — never part of the
// external contract. Pure so the sync logic below is testable without mounting the tree at all.
export function diffExpanded(prev: Set<string>, next: readonly string[]): { added: string[]; removed: string[] } {
  const nextSet = new Set(next.filter((k) => k !== ROOT_ITEM_ID));
  const added: string[] = [];
  const removed: string[] = [];
  for (const k of nextSet) if (!prev.has(k)) added.push(k);
  for (const k of prev) if (!nextSet.has(k)) removed.push(k);
  return { added, removed };
}

// Given every row's own computed menu items and which row (if any) currently has the menu open,
// picks the ONE row to render (round 3 F1). Pure so a no-jsdom harness can prove exactly one row's
// items come back, never a mix of several rows' items for one shared position.
export function pickActiveMenu(
  rows: { id: string; items: MenuItem[] }[],
  selection: { id: string; x: number; y: number } | null,
): { pos: { x: number; y: number }; items: MenuItem[] } | null {
  if (!selection) return null;
  const row = rows.find((r) => r.id === selection.id);
  return row ? { pos: { x: selection.x, y: selection.y }, items: row.items } : null;
}

function splitKey(key: string): [Root, string] {
  const i = key.indexOf(":");
  return [key.slice(0, i) as Root, key.slice(i + 1)];
}

export function scopeRootId(scope: RepoRef): string {
  return scope.kind === "vault" ? "vault:" : `repos:${scope.name}`;
}

// Scope switch (spec §5, see Global Constraints, round-1 F1): the async data loader caches
// ROOT_ITEM_ID's OWN children mapping — i.e. which single child id "@root" currently resolves to —
// independently of the `dataLoader` closure's own identity. Invalidating the NEW scope root's own
// children does nothing, because ROOT_ITEM_ID itself still has the OLD scope's rootId cached as its
// one child: ROOT_ITEM_ID must be invalidated, never scopeRootId(ws.scope). Extracted as a pure
// function, the same way reloadAffectedDirectory/refreshExpandedDirectories already are, so the
// invalidation TARGET is asserted directly instead of trusted.
export function invalidateRootOnScopeChange(tree: { getItemInstance: (id: string) => { invalidateChildrenIds: () => void | Promise<void> } }): void {
  void tree.getItemInstance(ROOT_ITEM_ID).invalidateChildrenIds();
}

// Refresh button (spec §5): invalidates the scope root AND every ws.expanded key actually under it
// (ws.expanded is global/unscoped — a different scope's stale key must never be touched). Reuses
// affectedPath, the same "under that path" predicate rename/delete reconciliation already uses.
export function refreshExpandedDirectories(
  tree: { getItemInstance: (id: string) => { invalidateChildrenIds: () => void | Promise<void> } },
  scopeRootId: string,
  expanded: Set<string>,
): Promise<void> {
  const [scopeRoot, scopeRel] = splitKey(scopeRootId);
  const under = [...expanded].filter((key) => {
    if (key === scopeRootId) return false;
    const [root, rel] = splitKey(key);
    return affectedPath({ root, rel }, scopeRoot, scopeRel);
  });
  return Promise.all([scopeRootId, ...under].map((id) => tree.getItemInstance(id).invalidateChildrenIds())).then(() => {});
}

// F2: asks headless-tree to reload exactly the swept directory's children (invalidateChildrenIds
// clears its cache for that id and refetches via the SAME dataLoader above). Pure over a duck-typed
// tree so the wiring — the right id, called exactly once — is spy-testable without mounting a tree.
export function reloadAffectedDirectory(
  tree: { getItemInstance: (id: string) => { invalidateChildrenIds: () => void } },
  sweep: { root: Root; rel: string } | null,
): void {
  if (!sweep) return;
  tree.getItemInstance(`${sweep.root}:${sweep.rel}`).invalidateChildrenIds();
}
