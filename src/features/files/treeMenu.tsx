"use client";

import { useEffect, useRef } from "react";
import type { ItemInstance } from "@headless-tree/core";
import { ChevronDown, ChevronRight, File, Folder, MoreHorizontal, Upload } from "lucide-react";
import type { InlineEdit, OpNote } from "@/lib/filesWorkspace";
import type { Root } from "@/types/files";
import type { MenuItem } from "@/components/files/ContextMenu";
import { useFilesTreeWorkspace } from "@/components/files/FilesWorkspaceProvider";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { gitStatusTint, iconForEntry, type TreeNode } from "./treeHelpers";

function stem(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(0, dot) : name;
}

// One inline text row shared by "new file/folder" and "rename" (AC6, unchanged from Build B2).
export function InlineNameInput({ initial, selectStem, onCommit, onCancel }: {
  initial: string; selectStem: boolean; onCommit: (name: string) => void; onCancel: () => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.focus();
    if (selectStem) el.setSelectionRange(0, stem(initial).length);
    else el.select();
  }, [initial, selectStem]);
  return (
    <input
      ref={ref}
      defaultValue={initial}
      onKeyDown={(e) => {
        if (e.key === "Enter") onCommit((e.target as HTMLInputElement).value);
        else if (e.key === "Escape") onCancel();
      }}
      onBlur={(e) => onCommit(e.target.value)}
      className="min-w-0 flex-1 rounded border border-line bg-surface px-1 py-0.5 text-[13px] text-body-ink"
    />
  );
}

export function RowMenuTrigger({ label, onOpen }: { label: string; onOpen: (x: number, y: number) => void }) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={(e) => { e.stopPropagation(); const r = e.currentTarget.getBoundingClientRect(); onOpen(r.left, r.bottom); }}
      className="flex-none rounded p-1 text-muted transition hover:bg-surface-3 hover:text-body-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand"
    >
      <MoreHorizontal className="h-3.5 w-3.5" />
    </button>
  );
}

// Unchanged from Build B2 (round 1 F6) — rename/delete/copy-path, identical for a dir or file row.
export function commonItems(
  t: (k: string) => string,
  ws: Pick<ReturnType<typeof useFilesTreeWorkspace>, "beginRename" | "remove">,
  root: Root, rel: string, parentRel: string, name: string,
): MenuItem[] {
  return [
    { id: "rename", label: t("rename"), onSelect: () => ws.beginRename(root, rel, parentRel, name) },
    { id: "copyPath", label: t("copyPath"), onSelect: () => { void navigator.clipboard.writeText(`${root}/${rel}`); } },
    { id: "delete", label: t("delete"), danger: true, hint: t("deleteHint"), onSelect: () => ws.remove(root, rel, parentRel, name) },
  ];
}

// round 3 F5: upload is otherwise only a root-row toolbar button — every directory needs a way in,
// so the menu carries it too, reusing the same upload input/handler via `onUpload`.
export function dirMenuItems(
  t: (k: string) => string,
  ws: Pick<ReturnType<typeof useFilesTreeWorkspace>, "beginCreate" | "beginRename" | "remove" | "downloadZip">,
  root: Root, rel: string, parentRel: string, name: string, isRoot: boolean,
  onUpload: (root: Root, rel: string) => void,
): MenuItem[] {
  const create = [
    { id: "newFile", label: t("newFile"), onSelect: () => ws.beginCreate(root, rel, "file") },
    { id: "newFolder", label: t("newFolder"), onSelect: () => ws.beginCreate(root, rel, "folder") },
    { id: "upload", label: t("upload"), onSelect: () => onUpload(root, rel) },
  ];
  const zip = { id: "zip", label: t("downloadZip"), onSelect: () => void ws.downloadZip(root, rel, name) };
  if (isRoot) return [...create, zip, { id: "copyPath", label: t("copyPath"), onSelect: () => { void navigator.clipboard.writeText(`${root}/${rel}`); } }];
  const [rename, copyPath, del] = commonItems(t, ws, root, rel, parentRel, name);
  return [...create, rename, zip, copyPath, del];
}

// Unchanged from Build B2 (round 1 F6).
export function inlineRowProps(ws: Pick<ReturnType<typeof useFilesTreeWorkspace>, "commitInline" | "cancelInline">) {
  return { onCommit: ws.commitInline, onCancel: ws.cancelInline };
}

// Unchanged from Build B2 (round 1 F6).
export function undoHandler(undoTrash: ReturnType<typeof useFilesTreeWorkspace>["undoTrash"], note: OpNote) {
  return () => undoTrash(note.id, note.undo!.root, note.undo!.trashRel);
}

// One rendered tree row (folder/file, inline rename/create, per-extension icon, git tint, menu).
export function TreeRow({
  item, isRoot, isSelected, isOpen, locked, failed, renamingHere, creatingHere, inline, ws, t, itemRefs, onOpenFilePinned, onUploadClick, menuOpen,
}: {
  item: ItemInstance<TreeNode>;
  isRoot: boolean;
  isSelected: boolean;
  isOpen: boolean;
  locked: boolean;
  failed: boolean;
  renamingHere: boolean;
  creatingHere: boolean;
  inline: InlineEdit | null;
  ws: ReturnType<typeof useFilesTreeWorkspace>;
  t: (k: string) => string;
  itemRefs: React.RefObject<Map<string, HTMLElement>>;
  onOpenFilePinned: (root: Root, rel: string) => void;
  onUploadClick: () => void;
  menuOpen: (x: number, y: number) => void;
}) {
  const d = item.getItemData();
  const level = item.getItemMeta().level;
  const open = item.isExpanded();
  const RowIcon = iconForEntry(d.name, d.isDir, open);
  const guides = Array.from({ length: level }, (_, i) => (
    <span key={i} className="w-4 flex-none self-stretch border-l border-line/60" />
  ));
  // Item 4 (spec): an open editor tab wins over a plain tree selection — surface-3 + sage (accent)
  // left bar, vs. selection's brand-soft + brand left bar. Both keep the SAME 3px rail width.
  const rowTone = isOpen ? "border-accent bg-surface-3" : isSelected ? "border-brand bg-brand-soft" : "border-transparent";
  const labelTone = isOpen || isSelected ? "font-semibold text-ink" : !d.isDir ? gitStatusTint(d.gitStatus) : "";
  return (
    <div>
      <div
        className={`group flex items-stretch rounded-md border-l-[3px] hover:bg-surface-2 ${rowTone}`}
        onContextMenu={(e) => { e.preventDefault(); menuOpen(e.clientX, e.clientY); }}
      >
        {guides}
        {renamingHere && inline ? (
          <div className="flex flex-1 items-center gap-1.5 py-1 pr-2">
            <RowIcon className={`h-3.5 w-3.5 flex-none ${d.isDir ? "text-warning" : "text-muted"}`} />
            <InlineNameInput initial={inline.kind === "rename" ? inline.curName : ""} selectStem={!d.isDir} {...inlineRowProps(ws)} />
          </div>
        ) : (
          <button
            {...item.getProps()}
            ref={(el) => {
              item.registerElement(el);
              if (el) itemRefs.current.set(item.getId(), el); else itemRefs.current.delete(item.getId());
            }}
            onDoubleClick={() => { if (!d.isDir) onOpenFilePinned(d.root, d.rel); }}
            disabled={locked}
            className={`flex flex-1 items-center gap-1.5 py-1 pr-2 text-left text-[13px] text-body-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand disabled:cursor-not-allowed disabled:opacity-50 ${
              level === 0 ? "font-semibold" : ""
            }`}
          >
            {d.isDir ? (open ? <ChevronDown className="h-3.5 w-3.5 flex-none text-muted" /> : <ChevronRight className="h-3.5 w-3.5 flex-none text-muted" />) : (
              <span className="h-3.5 w-3.5 flex-none" />
            )}
            <RowIcon className={`h-3.5 w-3.5 flex-none ${d.isDir ? "text-warning" : gitStatusTint(d.gitStatus) || "text-muted"}`} />
            <span className={`truncate ${labelTone}`}>{d.name}</span>
            {isOpen ? <span className="ml-auto flex-none text-[10px] font-semibold text-brand">{t("openTag")}</span> : null}
          </button>
        )}
        {isRoot ? (
          <button
            type="button"
            title={t("upload")}
            aria-label={t("upload")}
            onClick={onUploadClick}
            disabled={locked}
            className="flex-none rounded p-1 text-muted opacity-0 transition hover:bg-surface-3 hover:text-body-ink group-hover:opacity-100 [@media(hover:none)]:opacity-100 focus-visible:opacity-100 disabled:cursor-not-allowed disabled:hover:bg-transparent disabled:hover:text-muted"
          >
            <Upload className="h-3.5 w-3.5" />
          </button>
        ) : null}
        <RowMenuTrigger label={t("moreActions")} onOpen={menuOpen} />
      </div>
      {creatingHere && inline ? (
        <div className="flex items-center gap-1.5 py-1 pr-2">
          {Array.from({ length: level + 1 }, (_, i) => (
            <span key={i} className="w-4 flex-none self-stretch border-l border-line/60" />
          ))}
          {inline.kind === "create" && inline.fileKind === "folder" ? (
            <Folder className="h-3.5 w-3.5 flex-none text-warning" />
          ) : (
            <File className="h-3.5 w-3.5 flex-none text-muted" />
          )}
          <InlineNameInput initial="" selectStem={false} {...inlineRowProps(ws)} />
        </div>
      ) : null}
      {d.isDir && open && item.isLoading() ? (
        <div className="py-1 pr-2" style={{ paddingLeft: (level + 1) * 16 + 8 }}>
          <div className="h-4 animate-pulse rounded bg-surface-2" />
        </div>
      ) : null}
      {d.isDir && open && !item.isLoading() && failed ? (
        <div className="py-1 pr-2" style={{ paddingLeft: (level + 1) * 16 + 8 }}>
          <SourceWarning label={t("unavailable")} />
        </div>
      ) : null}
    </div>
  );
}
