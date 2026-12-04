"use client";
import { apiUrl } from "@/api/client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTree } from "@headless-tree/react";
import { asyncDataLoaderFeature, hotkeysCoreFeature, selectionFeature } from "@headless-tree/core";
import { Folder, ListCollapse, RefreshCw, ScanSearch } from "lucide-react";
import { useTranslations } from "use-intl";
import type { RepoRef, Root } from "@/types/files";
import type { InlineEdit } from "@/lib/filesWorkspace";
import { relativeToScope, scopedRel, serializeScope } from "@/lib/filesWorkspace";
import { breadcrumbSegments } from "@/lib/breadcrumb";
import { fetchRepoNames, repoNamesFromListing } from "@/lib/fileSearch";
import { useGeneralSettings, vaultUsable } from "@/lib/settingsQuery";
import { ContextMenu, useContextMenu, type MenuItem } from "@/components/files/ContextMenu";
import { useFilesTreeWorkspace } from "@/components/files/FilesWorkspaceProvider";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { RepoSwitcher } from "@/components/files/RepoSwitcher";
import { Breadcrumb } from "@/components/files/Breadcrumb";
import {
  ROOT_ITEM_ID, diffExpanded, fetchDirChildren, invalidateRootOnScopeChange, pickActiveMenu,
  refreshExpandedDirectories, reloadAffectedDirectory, revealAncestorsSequential, scopeRootId, type TreeNode,
} from "./treeHelpers";
import { TreeRow, commonItems, dirMenuItems, undoHandler } from "./treeMenu";

type FileTreeProps = {
  expanded: Set<string>;
  onToggle: (key: string) => void;
  onOpenFile: (root: Root, rel: string) => void;
  onOpenFilePinned: (root: Root, rel: string) => void;
  activeFile: { root: Root; rel: string } | null;
};

function splitKey(key: string): [Root, string] {
  const i = key.indexOf(":");
  return [key.slice(0, i) as Root, key.slice(i + 1)];
}

export function FileTree({ expanded, onToggle, onOpenFile, onOpenFilePinned, activeFile }: FileTreeProps) {
  const t = useTranslations("files");
  const { data: settings } = useGeneralSettings();
  const vaultEnabled = vaultUsable(settings);
  const ws = useFilesTreeWorkspace();
  const treeScope: RepoRef = ws.scope.kind === "all" ? { kind: "repo", name: "" } : ws.scope;
  const repoNamesQuery = useQuery({ queryKey: ["files", "repoNames"], queryFn: () => fetchRepoNames(), staleTime: 60_000 });
  const repoNames = repoNamesQuery.data?.ok ? repoNamesFromListing(repoNamesQuery.data.data) : [];
  const repoNamesFailed = repoNamesQuery.isError || (repoNamesQuery.data != null && !repoNamesQuery.data.ok);
  const menu = useContextMenu();
  const uploadRef = useRef<HTMLInputElement>(null);
  const uploadTargetRef = useRef<{ root: Root; rel: string } | null>(null);
  const cache = useRef(new Map<string, TreeNode>());
  const itemRefs = useRef(new Map<string, HTMLElement>());
  const [failedDirs, setFailedDirs] = useState<Set<string>>(new Set());
  const [refreshing, setRefreshing] = useState(false);

  const currentScopeRootId = scopeRootId(treeScope);
  const dataLoader = useMemo(() => {
    const rootId = scopeRootId(treeScope);
    const rootRoot: Root = treeScope.kind === "vault" ? "vault" : "repos";
    const rootRel = treeScope.kind === "vault" ? "" : treeScope.name;
    const rootLabel = treeScope.kind === "vault" ? t("roots.vault") : treeScope.name;
    const scopeRoot: TreeNode = { id: rootId, root: rootRoot, rel: rootRel, name: rootLabel, isDir: true, gitStatus: null, parentRel: "" };
    return {
      getItem: (itemId: string): TreeNode =>
        itemId === ROOT_ITEM_ID ? { id: ROOT_ITEM_ID, root: "repos", rel: "", name: "", isDir: true, gitStatus: null, parentRel: "" }
          : itemId === rootId ? scopeRoot
            : cache.current.get(itemId) ?? { id: itemId, root: "repos", rel: "", name: "", isDir: false, gitStatus: null, parentRel: "" },
      getChildrenWithData: async (itemId: string) => {
        if (itemId === ROOT_ITEM_ID) return [{ id: rootId, data: scopeRoot }];
        const [root, rel] = splitKey(itemId);
        const outcome = await fetchDirChildren(root, rel);
        setFailedDirs((prev) => {
          if (outcome.ok === !prev.has(itemId)) return prev;
          const next = new Set(prev);
          if (outcome.ok) next.delete(itemId); else next.add(itemId);
          return next;
        });
        if (!outcome.ok) return [];
        for (const c of outcome.children) cache.current.set(c.id, c.data);
        return outcome.children;
      },
    };
  }, [t, treeScope]);

  // A fresh array here re-renders forever (React error 301) — memoize on the Set.
  const expandedItems = useMemo(() => [ROOT_ITEM_ID, ...expanded], [expanded]);
  const selectedItems = useMemo(() => (ws.selected ? [`${ws.selected.root}:${ws.selected.rel}`] : []), [ws.selected]);
  const tree = useTree<TreeNode>({
    rootItemId: ROOT_ITEM_ID,
    getItemName: (item) => item.getItemData().name,
    isItemFolder: (item) => item.getItemData().isDir,
    dataLoader,
    state: { expandedItems, selectedItems },
    setExpandedItems: (updaterOrValue) => {
      const prevArr = [ROOT_ITEM_ID, ...expanded];
      const next = typeof updaterOrValue === "function" ? updaterOrValue(prevArr) : updaterOrValue;
      const { added, removed } = diffExpanded(expanded, next);
      for (const k of added) onToggle(k);
      for (const k of removed) onToggle(k);
    },
    setSelectedItems: (updaterOrValue) => {
      const next = typeof updaterOrValue === "function" ? updaterOrValue(selectedItems) : updaterOrValue;
      const id = next[next.length - 1];
      if (!id) return;
      const [root, rel] = splitKey(id);
      const data = cache.current.get(id) ?? (id === currentScopeRootId ? dataLoader.getItem(id) : undefined);
      ws.setSelected(root, rel, data?.isDir ?? false);
    },
    onPrimaryAction: (item) => {
      const d = item.getItemData();
      if (!d.isDir) onOpenFile(d.root, d.rel);
    },
    features: [hotkeysCoreFeature, asyncDataLoaderFeature, selectionFeature],
  });

  // Scope switch: force a refetch by invalidating the SYNTHETIC root (skipped on first mount).
  const scopeMountRef = useRef(true);
  useEffect(() => {
    if (scopeMountRef.current) { scopeMountRef.current = false; return; }
    invalidateRootOnScopeChange(tree);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `tree` is this mount's stable instance.
  }, [serializeScope(ws.scope)]);

  useEffect(() => {
    reloadAffectedDirectory(tree, ws.treeSweep);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only a new treeSweep should re-trigger.
  }, [ws.treeSweep]);

  useEffect(() => {
    if (!ws.revealRequest) return;
    const { root, rel, targetIsDir, version } = ws.revealRequest;
    void revealAncestorsSequential(tree, expanded, onToggle, root, rel, targetIsDir).then(() => {
      ws.consumeReveal(version);
      requestAnimationFrame(() => itemRefs.current.get(`${root}:${rel}`)?.scrollIntoView({ block: "nearest" }));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only a new revealRequest should re-trigger.
  }, [ws.revealRequest]);

  const inline = ws.inline as InlineEdit | null;
  const menuRows: { id: string; items: MenuItem[] }[] = [];
  async function handleRefresh() {
    setRefreshing(true);
    await refreshExpandedDirectories(tree, currentScopeRootId, expanded);
    setRefreshing(false);
  }

  const scopeRoot: Root = ws.scope.kind === "vault" ? "vault" : "repos";
  function navigateScope(rel: string, isDir: boolean) {
    const fullRel = scopedRel(treeScope, rel);
    ws.setSelected(scopeRoot, fullRel, isDir);
    ws.requestReveal(scopeRoot, fullRel, isDir);
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex-none space-y-2 bg-surface pb-2">
        <div className="flex items-center gap-2">
          <RepoSwitcher scope={ws.scope} onChange={ws.setScope} />
          {ws.scope.kind !== "all" ? (
            <>
              <button
                type="button" title={t("revealActive")} aria-label={t("revealActive")} disabled={!activeFile}
                onClick={() => activeFile && ws.requestReveal(activeFile.root, activeFile.rel, false)}
                className="flex h-10 w-10 flex-none items-center justify-center rounded-lg border border-line-strong bg-surface-2 text-muted transition hover:bg-surface-3 hover:text-body-ink disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ScanSearch className="h-3.5 w-3.5" />
              </button>
              <button
                type="button" title={t("collapseAll")} aria-label={t("collapseAll")}
                onClick={() => { for (const k of expanded) onToggle(k); }}
                className="flex h-10 w-10 flex-none items-center justify-center rounded-lg border border-line-strong bg-surface-2 text-muted transition hover:bg-surface-3 hover:text-body-ink"
              >
                <ListCollapse className="h-3.5 w-3.5" />
              </button>
              <button type="button" title={t("refreshTree")} aria-label={t("refreshTree")} disabled={refreshing} onClick={() => void handleRefresh()}
                className="flex h-10 w-10 flex-none items-center justify-center rounded-lg border border-line-strong bg-surface-2 text-body-ink transition hover:bg-surface-3 disabled:cursor-not-allowed disabled:opacity-40">
                <RefreshCw className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`} />
              </button>
            </>
          ) : null}
        </div>
        <div className="min-w-0 px-1">
          <Breadcrumb rootLabel={t("filesRoot")} rootClickable={ws.scope.kind !== "all"} ariaLabel={t("breadcrumbLabel")} finalClickable={false}
            segments={ws.scope.kind === "all" ? [] : [
              { label: ws.scope.kind === "vault" ? t("scopeVault") : ws.scope.name, rel: "", isDir: true, collapsed: false },
              ...breadcrumbSegments(ws.selected ? relativeToScope(ws.scope, ws.selected.rel) : "", ws.selected?.isDir ?? false),
            ]}
            onRootClick={() => ws.setScope({ kind: "all" })} onSegmentClick={navigateScope} />
        </div>
      </div>
      <div className="jax-scroll min-h-0 flex-1 overflow-y-auto">
      {ws.scope.kind === "all" ? (
        repoNamesFailed ? (
          <div className="p-2"><SourceWarning label={t("unavailable")} /></div>
        ) : (
          <div className="flex flex-col gap-0.5 px-1 pb-1 pt-1">
            {repoNames.map((name) => (
              <button key={name} type="button" onClick={() => ws.setScope({ kind: "repo", name })}
                className="flex h-9 w-full items-center gap-1.5 rounded-md px-2 text-left text-[13px] text-body-ink hover:bg-surface-2">
                <Folder className="h-3.5 w-3.5 flex-none text-warning" /><span className="truncate">{name}</span>
              </button>
            ))}
            {vaultEnabled ? (
              <button type="button" onClick={() => ws.setScope({ kind: "vault" })}
                className="flex h-9 w-full items-center gap-1.5 rounded-md px-2 text-left text-[13px] text-body-ink hover:bg-surface-2">
                <Folder className="h-3.5 w-3.5 flex-none text-warning" /><span className="truncate">{t("scopeVault")}</span>
              </button>
            ) : null}
          </div>
        )
      ) : (
        <>
      {ws.opNotes.map((note) => (
        <p
          key={note.id}
          role="status"
          aria-live="polite"
          className={`px-2 py-1 text-[12px] ${
            note.tone === "pending" ? "text-muted"
              : note.tone === "ok" ? "text-body-ink"
                : note.tone === "warning" ? "text-warning"
                  : "text-danger"
          }`}
        >
          {note.text}
          {note.undo ? (
            <button type="button" onClick={undoHandler(ws.undoTrash, note)} className="ml-2 underline">
              {t("undo")}
            </button>
          ) : null}
        </p>
      ))}
      {refreshing ? <p role="status" aria-live="polite" className="px-2 py-1 text-[12px] text-muted">{t("refreshingTree")}</p> : null}
      <div {...tree.getContainerProps(t("treeLabel"))} className="flex flex-col gap-0.5 px-1 pb-1 pt-1">
        {tree.getItems().map((item) => {
          const d = item.getItemData();
          const isRoot = item.getId() === currentScopeRootId;
          const isSelected = !!ws.selected && ws.selected.root === d.root && ws.selected.rel === d.rel;
          const isOpen = !!activeFile && activeFile.root === d.root && activeFile.rel === d.rel;
          const renamingHere = inline?.kind === "rename" && inline.root === d.root && inline.entryRel === d.rel;
          const creatingHere = d.isDir && item.isExpanded() && inline?.kind === "create" && inline.root === d.root && inline.dirRel === d.rel;
          const items: MenuItem[] = d.isDir
            ? dirMenuItems(t, ws, d.root, d.rel, d.parentRel, d.name, isRoot, (uRoot, uRel) => {
                uploadTargetRef.current = { root: uRoot, rel: uRel };
                uploadRef.current?.click();
              })
            : [
                { id: "download", label: t("download"), onSelect: () => { window.location.href = apiUrl(`/api/files/download?root=${d.root}&rel=${encodeURIComponent(d.rel)}`); } },
                ...commonItems(t, ws, d.root, d.rel, d.parentRel, d.name),
              ];
          menuRows.push({ id: item.getId(), items });
          return (
            <TreeRow
              key={item.getId()}
              item={item}
              isRoot={isRoot}
              isSelected={isSelected}
              isOpen={isOpen}
              locked={ws.isLocked(d.root, d.rel)}
              failed={failedDirs.has(item.getId())}
              renamingHere={renamingHere}
              creatingHere={creatingHere}
              inline={inline}
              ws={ws}
              t={t}
              itemRefs={itemRefs}
              onOpenFilePinned={onOpenFilePinned}
              onUploadClick={() => { uploadTargetRef.current = { root: d.root, rel: d.rel }; uploadRef.current?.click(); }}
              menuOpen={(x, y) => menu.open(item.getId(), x, y)}
            />
          );
        })}
      </div>
        </>
      )}
      </div>
      {(() => {
        const activeMenu = pickActiveMenu(menuRows, menu.selection);
        return activeMenu ? <ContextMenu pos={activeMenu.pos} items={activeMenu.items} onClose={menu.close} /> : null;
      })()}
      <input
        ref={uploadRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          const target = uploadTargetRef.current;
          if (files.length > 0 && target) ws.uploadMany(target.root, target.rel, files);
        }}
      />
    </div>
  );
}
