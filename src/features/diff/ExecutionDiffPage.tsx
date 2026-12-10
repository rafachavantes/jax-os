"use client";

import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ChevronLeft, ChevronRight, GitBranch, Lock, RefreshCw } from "lucide-react";
import { Link, matchPath, useLocation, useNavigate, useSearchParams } from "react-router";
import { useTranslations } from "use-intl";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { langOf } from "@/features/files/fileViewerMeta";
import { fetchEnvelope } from "@/lib/api";
import { diffApiFileUrl, diffApiSummaryUrl } from "@/lib/diffUrl";
import type { DiffFileContent, DiffSummary, DiffUnavailableReason } from "@/types/diff";
import { DIFF_STATUS_CLASS, diffFileKey, DiffFileList } from "./DiffFileList";

const MonacoDiffEditor = lazy(() =>
  import("@/features/files/MonacoEditors").then((mod) => ({ default: mod.MonacoDiffEditor })),
);

const DESKTOP_MEDIA_QUERY = "(min-width: 1024px)";

const KNOWN_UNAVAILABLE_REASONS = new Set<DiffUnavailableReason>([
  "commits-pruned",
  "no-commits-yet",
  "branch-not-found",
  "no-base-branch",
  "no-merge-base",
  "no-commits",
  "git-version-unsupported",
  "repo-attributes-unsupported",
]);

function matchesDesktopViewport(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return true;
  return window.matchMedia(DESKTOP_MEDIA_QUERY).matches;
}

function unavailableMessageKey(reason: DiffUnavailableReason | undefined): string {
  if (reason && KNOWN_UNAVAILABLE_REASONS.has(reason)) {
    return `unavailable.${reason}`;
  }
  return "unavailable.unknown";
}

function resolveInAppOrigin(state: unknown): string | null {
  if (state && typeof state === "object" && "from" in state) {
    const from = (state as { from?: unknown }).from;
    if (typeof from === "string" && from.startsWith("/") && !from.startsWith("//")) {
      return from;
    }
  }
  return null;
}

function hasBrowserHistoryBack(): boolean {
  if (typeof window === "undefined") return true;
  const state = (window.history as { state?: unknown } | undefined)?.state;
  if (state && typeof state === "object" && "idx" in state) {
    const idx = (state as { idx?: unknown }).idx;
    if (typeof idx === "number") return idx > 0;
  }
  return true;
}

export function ExecutionDiffPage() {
  const t = useTranslations("diff");
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();

  const inAppOrigin = resolveInAppOrigin(location.state);
  const backHref = inAppOrigin ?? "/executions";
  const shouldPopHistory = inAppOrigin !== null && hasBrowserHistoryBack();
  const onDiffRoute = matchPath({ path: "/executions/diff", end: true }, location.pathname) !== null;
  const project = (searchParams.get("project") ?? "").trim();
  const run = (searchParams.get("run") ?? "").trim() || undefined;
  const branch = run ? undefined : ((searchParams.get("branch") ?? "").trim() || undefined);
  const base = run ? undefined : ((searchParams.get("base") ?? "").trim() || undefined);
  const fileParam = searchParams.get("file") || null;
  const hasProject = project !== "";

  const target = useMemo(() => ({ project, run, branch, base }), [project, run, branch, base]);
  const targetKey = `${project}\0${run ?? ""}\0${branch ?? ""}\0${base ?? ""}`;

  const [viewportDesktop, setViewportDesktop] = useState<boolean>(() => matchesDesktopViewport());
  const [layoutOverride, setLayoutOverride] = useState<"split" | "unified" | null>(null);
  const [ignoreWhitespace, setIgnoreWhitespace] = useState(false);
  const [retriedScopes, setRetriedScopes] = useState<Record<string, true>>({});
  const [exhaustedScopes, setExhaustedScopes] = useState<Record<string, true>>({});
  const [staleRecoveringScope, setStaleRecoveringScope] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const staleInFlightRef = useRef<string | null>(null);
  const staleAttemptSeqRef = useRef(0);
  const mountedRef = useRef(true);
  const fileParamRef = useRef(fileParam);
  useLayoutEffect(() => {
    fileParamRef.current = fileParam;
  }, [fileParam]);

  useEffect(() => {
    setIsRefreshing(false);
  }, [targetKey]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mql = window.matchMedia(DESKTOP_MEDIA_QUERY);
    setViewportDesktop(mql.matches);
    if (typeof mql.addEventListener !== "function") return;
    const onChange = (event: MediaQueryListEvent) => setViewportDesktop(event.matches);
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, []);

  const renderSideBySide = layoutOverride !== null ? layoutOverride === "split" : viewportDesktop;

  const summaryQueryKey = useMemo(
    () => ["executions-diff", project, run ?? "", branch ?? "", base ?? ""] as const,
    [project, run, branch, base],
  );

  const summaryQuery = useQuery({
    queryKey: summaryQueryKey,
    queryFn: ({ signal }) => fetchEnvelope<DiffSummary>(diffApiSummaryUrl(target), signal),
    enabled: hasProject,
    staleTime: 10_000,
    retry: false,
  });

  const { refetch: refetchSummary } = summaryQuery;
  const summary = summaryQuery.data?.data ?? null;
  const files = useMemo(() => (summary?.available ? summary.files : []), [summary]);
  const indexedSelectableFiles = useMemo(
    () =>
      files
        .map((file, origIndex) => ({ file, origIndex }))
        .filter(({ file }) => !file.unsupportedPath),
    [files],
  );
  const selectableFiles = useMemo(
    () => indexedSelectableFiles.map(({ file }) => file),
    [indexedSelectableFiles],
  );

  const selectedEntry = useMemo(() => {
    if (selectableFiles.length === 0) return null;
    if (fileParam) {
      const matched = selectableFiles.find((f) => f.path === fileParam);
      if (matched) return matched;
    }
    return selectableFiles[0];
  }, [selectableFiles, fileParam]);

  const selectedPath = selectedEntry?.path ?? null;
  const selectedIndex = selectedPath ? selectableFiles.findIndex((f) => f.path === selectedPath) : -1;

  const fileScopeKey = `${targetKey}\0${selectedPath ?? ""}\0${summary?.baseSha ?? ""}\0${summary?.headSha ?? ""}`;
  const fileScopeKeyRef = useRef(fileScopeKey);
  useLayoutEffect(() => {
    fileScopeKeyRef.current = fileScopeKey;
  }, [fileScopeKey]);

  const isRetriedScope = Boolean(retriedScopes[fileScopeKey]);
  const isExhaustedScope = Boolean(exhaustedScopes[fileScopeKey]);
  const isRecoveringStale = staleRecoveringScope === fileScopeKey;

  useEffect(() => {
    if (!onDiffRoute) return;
    if (!summary?.available) return;
    if (selectedPath === null) {
      if (fileParam !== null) {
        setSearchParams(
          (prev) => {
            const next = new URLSearchParams(prev);
            next.delete("file");
            return next;
          },
          { replace: true, state: location.state },
        );
      }
      return;
    }
    if (fileParam === selectedPath) return;
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        next.set("file", selectedPath);
        return next;
      },
      { replace: true, state: location.state },
    );
  }, [onDiffRoute, summary?.available, selectedPath, fileParam, setSearchParams, location.state]);

  const shouldFetchFile = Boolean(
    hasProject
      && !summaryQuery.isError
      && summary?.available
      && selectedEntry
      && !selectedEntry.unsupportedPath
      && !selectedEntry.binary
      && !selectedEntry.sensitive
      && !isRecoveringStale
      && !isExhaustedScope
      && !isRefreshing,
  );

  const fileTargetKeyPrefix = useMemo(
    () => ["executions-diff-file", project, run ?? "", branch ?? "", base ?? ""] as const,
    [project, run, branch, base],
  );

  const fileQueryKey = useMemo(
    () => [
      ...fileTargetKeyPrefix,
      summary?.baseSha ?? "",
      summary?.headSha ?? "",
      selectedPath ?? "",
    ] as const,
    [fileTargetKeyPrefix, summary?.baseSha, summary?.headSha, selectedPath],
  );

  const fileQuery = useQuery({
    queryKey: fileQueryKey,
    queryFn: ({ signal }) =>
      fetchEnvelope<DiffFileContent>(
        diffApiFileUrl({
          ...target,
          path: selectedPath ?? "",
          baseSha: summary?.baseSha,
          headSha: summary?.headSha,
        }),
        signal,
      ),
    enabled: shouldFetchFile,
    staleTime: Infinity,
    retry: false,
  });

  const fileData = fileQuery.data?.data ?? null;
  const isStaleResponse = Boolean(fileData?.stale);
  const isStaleExhausted = isExhaustedScope || (isStaleResponse && isRetriedScope);

  const runSummaryRecovery = useCallback(
    (
      attemptScope: string | null,
      attemptFileKey: readonly string[] | null,
      attemptPath: string | null,
      prevBaseSha: string,
      prevHeadSha: string,
      consumeAutoRetry: boolean,
    ) => {
      const attemptId = ++staleAttemptSeqRef.current;
      staleInFlightRef.current = attemptScope;
      setStaleRecoveringScope(attemptScope);

      const clearInFlight = () => {
        if (staleInFlightRef.current === attemptScope && staleAttemptSeqRef.current === attemptId) {
          staleInFlightRef.current = null;
        }
        if (mountedRef.current && staleAttemptSeqRef.current === attemptId) {
          setStaleRecoveringScope((cur) => (cur === attemptScope ? null : cur));
        }
      };

      void refetchSummary()
        .then(async (refetched) => {
          if (!mountedRef.current || staleAttemptSeqRef.current !== attemptId) {
            clearInFlight();
            return;
          }
          if (!attemptScope || fileScopeKeyRef.current !== attemptScope) {
            clearInFlight();
            return;
          }
          if (refetched.isError) {
            clearInFlight();
            setExhaustedScopes((prev) => ({ ...prev, [attemptScope]: true }));
            return;
          }
          const nextSummary = refetched.data?.data ?? null;
          if (
            nextSummary?.available
            && nextSummary.baseSha === prevBaseSha
            && nextSummary.headSha === prevHeadSha
            && attemptFileKey
            && attemptPath
          ) {
            if (consumeAutoRetry) {
              setRetriedScopes((prev) => ({ ...prev, [attemptScope]: true }));
            }
            queryClient.removeQueries({ queryKey: attemptFileKey, exact: true });
            try {
              const nextFile = await queryClient.fetchQuery({
                queryKey: attemptFileKey,
                queryFn: ({ signal }) =>
                  fetchEnvelope<DiffFileContent>(
                    diffApiFileUrl({
                      ...target,
                      path: attemptPath,
                      baseSha: nextSummary.baseSha,
                      headSha: nextSummary.headSha,
                    }),
                    signal,
                  ),
                staleTime: 0,
                retry: false,
              });
              if (nextFile.data?.stale) {
                queryClient.removeQueries({ queryKey: attemptFileKey, exact: true });
                if (
                  mountedRef.current
                  && staleAttemptSeqRef.current === attemptId
                  && fileScopeKeyRef.current === attemptScope
                ) {
                  setExhaustedScopes((prev) => ({ ...prev, [attemptScope]: true }));
                }
              }
            } catch {
              // Error state is recorded on the canonical query key so fileErrorMessage renders.
            } finally {
              clearInFlight();
            }
            return;
          }
          if (attemptFileKey) {
            queryClient.removeQueries({ queryKey: attemptFileKey, exact: true });
          }
          clearInFlight();
        })
        .catch(() => {
          clearInFlight();
          if (!mountedRef.current || staleAttemptSeqRef.current !== attemptId) return;
          if (!attemptScope || fileScopeKeyRef.current !== attemptScope) return;
          setExhaustedScopes((prev) => ({ ...prev, [attemptScope]: true }));
        });
    },
    [refetchSummary, queryClient, target],
  );

  useEffect(() => {
    if (!isStaleResponse || !summary?.available || !selectedPath) return;
    if (isRecoveringStale || isExhaustedScope || isRefreshing || staleInFlightRef.current === fileScopeKey) return;

    if (isRetriedScope) {
      if (!isExhaustedScope) {
        setExhaustedScopes((prev) => ({ ...prev, [fileScopeKey]: true }));
      }
      return;
    }

    runSummaryRecovery(fileScopeKey, fileQueryKey, selectedPath, summary.baseSha, summary.headSha, true);
  }, [
    isStaleResponse,
    summary?.available,
    summary?.baseSha,
    summary?.headSha,
    selectedPath,
    fileScopeKey,
    fileQueryKey,
    isRetriedScope,
    isExhaustedScope,
    isRecoveringStale,
    isRefreshing,
    runSummaryRecovery,
  ]);

  function handleSelectFile(path: string) {
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        next.set("file", path);
        return next;
      },
      { replace: true, state: location.state },
    );
  }

  function handleRetryScope() {
    const retryScope = summary?.available && selectedPath ? fileScopeKey : null;
    if (retryScope) {
      setRetriedScopes((prev) => {
        if (!(retryScope in prev)) return prev;
        const next = { ...prev };
        delete next[retryScope];
        return next;
      });
      setExhaustedScopes((prev) => {
        if (!(retryScope in prev)) return prev;
        const next = { ...prev };
        delete next[retryScope];
        return next;
      });
    }
    runSummaryRecovery(
      retryScope,
      retryScope ? fileQueryKey : null,
      retryScope ? selectedPath : null,
      summary?.baseSha ?? "",
      summary?.headSha ?? "",
      false,
    );
  }

  async function handleRefresh() {
    const attemptId = ++staleAttemptSeqRef.current;
    staleInFlightRef.current = null;
    setStaleRecoveringScope(null);
    setRetriedScopes({});
    setExhaustedScopes({});
    setIsRefreshing(true);

    void queryClient.invalidateQueries({
      queryKey: fileTargetKeyPrefix,
      refetchType: "none",
    });

    try {
      const refetched = await refetchSummary();
      if (!mountedRef.current || staleAttemptSeqRef.current !== attemptId) return;
      setIsRefreshing(false);

      if (refetched.isError) return;
      const nextSummary = refetched.data?.data ?? null;
      if (!nextSummary?.available) return;

      const nextSelectable = nextSummary.files.filter((f) => !f.unsupportedPath);
      const currentFileParam = fileParamRef.current;
      const nextEntry = nextSelectable.length === 0
        ? null
        : (currentFileParam ? nextSelectable.find((f) => f.path === currentFileParam) : undefined)
          ?? nextSelectable[0];

      if (
        nextEntry
        && !nextEntry.unsupportedPath
        && !nextEntry.binary
        && !nextEntry.sensitive
      ) {
        const nextFileKey = [
          ...fileTargetKeyPrefix,
          nextSummary.baseSha,
          nextSummary.headSha,
          nextEntry.path,
        ] as const;
        await queryClient.refetchQueries(
          { queryKey: nextFileKey, exact: true },
          { cancelRefetch: false },
        );
      }
    } catch {
      if (mountedRef.current && staleAttemptSeqRef.current === attemptId) {
        setIsRefreshing(false);
      }
    }
  }

  const summaryErrorMessage = summaryQuery.isError
    ? (summaryQuery.error instanceof Error ? summaryQuery.error.message : t("loadError"))
    : null;
  const fileErrorMessage = fileQuery.isError
    ? (fileQuery.error instanceof Error ? fileQuery.error.message : t("fileLoadError"))
    : null;

  return (
    <div className="mx-auto flex h-full min-h-[520px] w-full max-w-[1600px] flex-col gap-3 [animation:jax-rise_.4s_ease]">
      <header className="flex flex-none flex-wrap items-center gap-2 rounded-lg border border-line bg-surface px-3.5 py-2.5">
        <Link
          to={backHref}
          onClick={(event) => {
            if (
              shouldPopHistory
              && !event.defaultPrevented
              && event.button === 0
              && !event.metaKey
              && !event.altKey
              && !event.ctrlKey
              && !event.shiftKey
            ) {
              event.preventDefault();
              void navigate(-1);
            }
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-[12px] font-medium text-body-ink transition-colors hover:bg-surface-2 hover:text-ink"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
          {t("back")}
        </Link>

        {hasProject ? (
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="truncate text-[13.5px] font-semibold text-ink">
              {summary?.project ?? project}
            </span>
            {summary?.branch ? (
              <span
                title={summary.branch}
                className="inline-flex max-w-[200px] items-center gap-1 truncate rounded border border-line bg-surface-2 px-2 py-0.5 font-mono text-[11px] text-body-ink sm:max-w-[280px]"
              >
                <GitBranch className="h-3 w-3 flex-none text-muted" aria-hidden />
                <span className="min-w-0 truncate">{summary.branch}</span>
              </span>
            ) : null}
            {summary?.available && summary.baseSha && summary.headSha ? (
              <span className="rounded border border-line bg-surface-2 px-2 py-0.5 font-mono text-[11px] text-muted">
                {summary.baseSha.slice(0, 7)}..{summary.headSha.slice(0, 7)}
              </span>
            ) : null}
            {summary?.available ? (
              <span className="flex items-center gap-1.5 font-mono text-[11.5px]">
                <span className="font-semibold text-success">+{summary.totalAdded}</span>
                <span className="font-semibold text-danger">-{summary.totalDeleted}</span>
                <span className="font-sans text-muted">
                  · {t("filesCount", { count: summary.totalFiles })}
                </span>
              </span>
            ) : null}
          </div>
        ) : null}

        <div className="ml-auto flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label={t("viewMode")}
            className="inline-flex overflow-hidden rounded-md border border-line bg-surface-2"
          >
            <button
              type="button"
              aria-pressed={renderSideBySide}
              onClick={() => setLayoutOverride("split")}
              className={`px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
                renderSideBySide
                  ? "bg-brand-soft font-semibold text-brand"
                  : "text-muted hover:text-body-ink"
              }`}
            >
              {t("split")}
            </button>
            <button
              type="button"
              aria-pressed={!renderSideBySide}
              onClick={() => setLayoutOverride("unified")}
              className={`border-l border-line px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
                !renderSideBySide
                  ? "bg-brand-soft font-semibold text-brand"
                  : "text-muted hover:text-body-ink"
              }`}
            >
              {t("unified")}
            </button>
          </div>

          <button
            type="button"
            aria-pressed={ignoreWhitespace}
            onClick={() => setIgnoreWhitespace((v) => !v)}
            className={`rounded-md border px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
              ignoreWhitespace
                ? "border-brand-soft-border bg-brand-soft text-brand"
                : "border-line text-muted hover:text-body-ink"
            }`}
          >
            {t("ignoreWhitespace")}
          </button>

          <button
            type="button"
            disabled={!hasProject || summaryQuery.isFetching || isRefreshing}
            onClick={() => void handleRefresh()}
            className="inline-flex items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${summaryQuery.isFetching || isRefreshing ? "animate-spin" : ""}`} aria-hidden />
            {summaryQuery.isFetching || isRefreshing ? t("refreshing") : t("refresh")}
          </button>
        </div>
      </header>

      {!hasProject ? (
        <div className="flex flex-col gap-3">
          <SourceWarning label={t("missingProject")} />
          <div>
            <Link to="/executions" className="text-[12.5px] font-semibold text-brand">
              {t("backToExecutions")}
            </Link>
          </div>
        </div>
      ) : summaryQuery.isLoading ? (
        <div className="flex flex-1 flex-col gap-3 rounded-lg border border-line bg-surface p-5">
          <div className="h-4 w-48 animate-pulse rounded bg-surface-2" />
          <p className="text-[12.5px] text-muted">{t("loadingSummary")}</p>
        </div>
      ) : summaryErrorMessage ? (
        <div className="flex flex-col gap-3">
          <SourceWarning label={t("loadError")} detail={summaryErrorMessage} />
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleRetryScope}
              className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink hover:bg-surface-2"
            >
              {t("retry")}
            </button>
            <Link to="/executions" className="text-[12.5px] font-semibold text-brand">
              {t("backToExecutions")}
            </Link>
          </div>
        </div>
      ) : summary && !summary.available ? (
        <section className="flex flex-col gap-2 rounded-lg border border-line bg-surface p-6">
          <h2 className="text-[14px] font-semibold text-ink">{t("unavailableTitle")}</h2>
          <p className="text-[13px] text-body-ink">{t(unavailableMessageKey(summary.unavailableReason))}</p>
        </section>
      ) : summary && summary.files.length === 0 ? (
        <section className="rounded-lg border border-line bg-surface p-6 text-[13px] text-muted">
          {t("empty")}
        </section>
      ) : summary ? (
        <>
          {summary.truncated ? (
            <div
              role="status"
              className="flex-none rounded-lg border border-line bg-surface-2 px-3 py-1.5 text-[11.5px] text-muted"
            >
              {t("truncated", { shown: summary.files.length, total: summary.totalFiles })}
            </div>
          ) : null}

          {selectableFiles.length > 0 ? (
            <div className="flex flex-none items-center gap-2 rounded-lg border border-line bg-surface px-3 py-2 lg:hidden">
              <button
                type="button"
                aria-label={t("prevFile")}
                disabled={selectedIndex <= 0}
                onClick={() => {
                  if (selectedIndex > 0) handleSelectFile(selectableFiles[selectedIndex - 1].path);
                }}
                className="flex h-8 w-8 flex-none items-center justify-center rounded-md border border-line text-body-ink hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft className="h-4 w-4" aria-hidden />
              </button>
              <select
                aria-label={t("selectFile")}
                value={selectedPath ?? ""}
                onChange={(e) => handleSelectFile(e.target.value)}
                className="h-8 min-w-0 flex-1 rounded-md border border-line bg-surface-2 px-2 font-mono text-[12px] text-ink outline-none focus:border-line-strong"
              >
                {indexedSelectableFiles.map(({ file: f, origIndex }) => (
                  <option key={diffFileKey(f, origIndex)} value={f.path}>
                    {f.path}
                  </option>
                ))}
              </select>
              <span className="flex-none font-mono text-[11px] text-muted">
                {t("filePosition", { current: selectedIndex + 1, total: selectableFiles.length })}
              </span>
              <button
                type="button"
                aria-label={t("nextFile")}
                disabled={selectedIndex < 0 || selectedIndex >= selectableFiles.length - 1}
                onClick={() => {
                  if (selectedIndex >= 0 && selectedIndex < selectableFiles.length - 1) {
                    handleSelectFile(selectableFiles[selectedIndex + 1].path);
                  }
                }}
                className="flex h-8 w-8 flex-none items-center justify-center rounded-md border border-line text-body-ink hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronRight className="h-4 w-4" aria-hidden />
              </button>
            </div>
          ) : null}

          <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 lg:grid-cols-[280px_1fr]">
            <div className="hidden min-h-0 lg:flex lg:flex-col">
              <DiffFileList
                files={summary.files}
                selectedPath={selectedPath}
                onSelect={handleSelectFile}
              />
            </div>

            <section className="flex min-h-[420px] min-w-0 flex-col overflow-hidden rounded-lg border border-line bg-surface-inset">
              {selectedEntry ? (
                <>
                  <div className="flex flex-none flex-wrap items-center gap-2 border-b border-line bg-surface px-3.5 py-2">
                    <span className={`font-mono text-[11px] font-bold ${DIFF_STATUS_CLASS[selectedEntry.status]}`}>
                      {t(`statusLabel.${selectedEntry.status}`)}
                    </span>
                    <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink">
                      {selectedEntry.oldPath ? `${selectedEntry.oldPath} → ${selectedEntry.path}` : selectedEntry.path}
                    </span>
                    {fileData?.symlink ? (
                      <span className="rounded border border-line bg-surface-2 px-1.5 py-0.5 text-[10.5px] font-medium text-muted">
                        {t("symlinkBadge")}
                      </span>
                    ) : null}
                    {!selectedEntry.binary && !selectedEntry.sensitive ? (
                      <span className="flex flex-none items-center gap-1.5 font-mono text-[11px]">
                        <span className="text-success">+{selectedEntry.added}</span>
                        <span className="text-danger">-{selectedEntry.deleted}</span>
                      </span>
                    ) : null}
                  </div>

                  <div className="relative min-h-0 flex-1">
                    {isRecoveringStale ? (
                      <div className="flex h-full items-center justify-center p-6 text-[13px] text-muted">
                        {t("staleRefreshing")}
                      </div>
                    ) : isStaleExhausted ? (
                      <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
                        <p className="text-[13px] text-muted">{t("staleExhausted")}</p>
                        <button
                          type="button"
                          onClick={handleRetryScope}
                          className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink hover:bg-surface-2"
                        >
                          {t("retry")}
                        </button>
                      </div>
                    ) : isStaleResponse ? (
                      <div className="flex h-full items-center justify-center p-6 text-[13px] text-muted">
                        {t("staleRefreshing")}
                      </div>
                    ) : selectedEntry.sensitive || fileData?.sensitive ? (
                      <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center">
                        <Lock className="h-5 w-5 text-warning" aria-hidden />
                        <p className="text-[13px] text-body-ink">{t("sensitiveNotice")}</p>
                      </div>
                    ) : selectedEntry.binary || fileData?.binary ? (
                      <div className="flex h-full items-center justify-center p-6 text-[13px] text-muted">
                        {t("binaryNotice")}
                      </div>
                    ) : fileData?.tooLarge ? (
                      <div className="flex h-full items-center justify-center p-6 text-[13px] text-muted">
                        {t("tooLargeNotice")}
                      </div>
                    ) : fileQuery.isLoading ? (
                      <div className="flex h-full flex-col gap-2 p-5">
                        <div className="h-4 w-44 animate-pulse rounded bg-surface-2" />
                        <p className="text-[12px] text-muted">{t("loadingFile")}</p>
                      </div>
                    ) : fileErrorMessage ? (
                      <div className="flex flex-col gap-3 p-4">
                        <SourceWarning label={t("fileLoadError")} detail={fileErrorMessage} />
                        <div>
                          <button
                            type="button"
                            onClick={() => void fileQuery.refetch()}
                            className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink hover:bg-surface-2"
                          >
                            {t("retry")}
                          </button>
                        </div>
                      </div>
                    ) : fileData ? (
                      <Suspense
                        fallback={
                          <div className="p-4 text-[12px] text-muted">{t("loadingFile")}</div>
                        }
                      >
                        <MonacoDiffEditor
                          readOnly
                          renderSideBySide={renderSideBySide}
                          ignoreTrimWhitespace={ignoreWhitespace}
                          useInlineViewWhenSpaceIsLimited={false}
                          language={langOf(selectedEntry.path)}
                          original={fileData.original}
                          modified={fileData.modified}
                        />
                      </Suspense>
                    ) : null}
                  </div>
                </>
              ) : (
                <div className="flex h-full items-center justify-center p-6 text-[13px] text-muted">
                  {t("noSelectableFiles")}
                </div>
              )}
            </section>
          </div>
        </>
      ) : null}
    </div>
  );
}

export default ExecutionDiffPage;
