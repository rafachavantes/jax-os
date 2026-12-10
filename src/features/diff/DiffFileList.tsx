"use client";

import { useMemo, useState } from "react";
import { useTranslations } from "use-intl";
import type { DiffFileEntry, DiffFileStatus } from "@/types/diff";

export const DIFF_STATUS_CLASS: Record<DiffFileStatus, string> = {
  added: "text-success",
  modified: "text-warning",
  deleted: "text-danger",
  renamed: "text-info",
};

export function diffFileKey(
  file: Pick<DiffFileEntry, "status" | "oldPath" | "path" | "unsupportedPath">,
  origIndex?: number,
): string {
  return JSON.stringify([
    file.status,
    file.oldPath ?? "",
    file.path,
    file.unsupportedPath ? (origIndex ?? -1) : -1,
  ]);
}

function splitDisplayPath(rel: string): { name: string; dir: string } {
  const idx = rel.lastIndexOf("/");
  if (idx < 0) return { name: rel, dir: "" };
  return { name: rel.slice(idx + 1), dir: rel.slice(0, idx) };
}

export type DiffFileListProps = {
  files: DiffFileEntry[];
  selectedPath: string | null;
  onSelect: (path: string) => void;
};

export function DiffFileList({
  files,
  selectedPath,
  onSelect,
}: DiffFileListProps) {
  const t = useTranslations("diff");
  const [query, setQuery] = useState("");
  const showFilter = files.length > 8;

  const visibleFiles = useMemo(() => {
    const indexed = files.map((file, origIndex) => ({ file, origIndex }));
    const q = query.trim().toLowerCase();
    if (!showFilter || q === "") return indexed;
    return indexed.filter(
      ({ file: f }) => f.path.toLowerCase().includes(q) || (f.oldPath?.toLowerCase().includes(q) ?? false),
    );
  }, [files, query, showFilter]);

  return (
    <aside className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-line bg-surface">
      {showFilter ? (
        <div className="border-b border-line p-2">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t("filterPlaceholder")}
            aria-label={t("filterLabel")}
            className="h-8 w-full rounded-md border border-line bg-surface-2 px-2.5 text-[12px] text-ink placeholder:text-muted outline-none focus:border-line-strong"
          />
        </div>
      ) : null}

      <div className="jax-scroll min-h-0 flex-1 overflow-y-auto py-1">
        {visibleFiles.length === 0 ? (
          <p className="px-3 py-4 text-[12px] text-muted">{t("noMatchingFiles")}</p>
        ) : (
          visibleFiles.map(({ file, origIndex }) => {
            const isSelected = !file.unsupportedPath && selectedPath === file.path;
            const { name, dir } = splitDisplayPath(file.path);
            return (
              <button
                key={diffFileKey(file, origIndex)}
                type="button"
                disabled={Boolean(file.unsupportedPath)}
                aria-current={isSelected ? "true" : undefined}
                title={file.oldPath ? `${file.oldPath} → ${file.path}` : file.path}
                onClick={() => {
                  if (!file.unsupportedPath) onSelect(file.path);
                }}
                className={`flex w-full items-center gap-2 border-l-2 px-2.5 py-2 text-left transition-colors ${
                  file.unsupportedPath
                    ? "cursor-not-allowed border-transparent text-muted opacity-60"
                    : isSelected
                      ? "border-brand bg-surface-2 text-ink"
                      : "border-transparent text-body-ink hover:bg-surface-2/60"
                }`}
              >
                <span
                  aria-label={t(`statusLabel.${file.status}`)}
                  className={`w-3.5 flex-none text-center font-mono text-[11px] font-bold ${DIFF_STATUS_CLASS[file.status]}`}
                >
                  {t(`badges.${file.status}`)}
                </span>
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="truncate text-[12.5px] font-medium">{name}</span>
                  {dir ? <span className="truncate font-mono text-[10.5px] text-muted">{dir}</span> : null}
                </span>
                {file.unsupportedPath ? (
                  <span className="flex-none rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[10px] text-muted">
                    {t("badges.unsupported")}
                  </span>
                ) : file.sensitive ? (
                  <span className="flex-none rounded bg-warning-soft px-1.5 py-0.5 font-mono text-[10px] text-warning">
                    {t("badges.sensitive")}
                  </span>
                ) : file.binary ? (
                  <span className="flex-none rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[10px] text-muted">
                    {t("badges.binary")}
                  </span>
                ) : (
                  <span className="flex flex-none items-center gap-1 font-mono text-[11px]">
                    <span className="text-success">+{file.added}</span>
                    <span className="text-danger">-{file.deleted}</span>
                  </span>
                )}
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
}
