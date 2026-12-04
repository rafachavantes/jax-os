"use client";

import { useTranslations } from "use-intl";
import { useState } from "react";
import { applySavedOrder, layoutMap, type CockpitSnapshot, type PrScope } from "@/lib/cockpitLayout";
import {
  beginSave, cancelOrganize, draftDrop, draftMove, draftWidth, enterOrganize,
  initialOrganizeState, reloadOrganize, saveConflicted, saveFailed, saveSucceeded,
  useCockpitPrefsMutation, useCockpitSnapshot, useCockpitWrites, type CockpitWriteData, type OrganizeState,
} from "@/lib/cockpitPrefsQuery";
import { boardEntries, cardKey, hiddenBoardCards, sessionDisplay, type Mission, type MissionBucket, type MissionBucketSummary, type MissionCard } from "@/lib/mission";
import { PrefsButtons, ProjectCard } from "./ProjectCard";
import { renderBoardEntry } from "./boardEntry";
import { PitCounts } from "./PitCounts";
import { ProjectLayoutControls } from "./ProjectLayoutControls";
import { SourceWarning } from "./SourceWarning";

type Props = {
  navigation?: React.ReactNode;
  mission: Mission;
  reposRoot: string;
  counts: Record<string, number> | null;
  // Optional: an existing test file calls this component with no `filter` at all —
  // undefined/null both mean "show every card" (Decision 3's click-to-filter).
  filter?: MissionBucket | null;
  expandedDir: string | null;
  onToggleExpand: (dir: string) => void;
  // M2 compact Projects controls: the removed PitCounts row's counts/filter live here now.
  bucketSummary?: MissionBucketSummary | null;
  onToggleFilter?: (bucket: MissionBucket) => void;
};

// Decision 17: the two summary segments' TEXT only — the "mostrar"/"gerenciar" disclosure
// toggles and the joining " · " between them are Part 2's JSX. `t` is the caller's OWN
// `useTranslations("mission.projects")` (already scoped, matching this component's existing
// `t("hiddenBar", ...)` call) — never re-prefixed with "projects." here.
// dropped the autoHidden half's inline name list ("(Sample Project Name
// (SPN))") — it wrapped badly on the phone. Both halves are now plain ICU-plural counts; names
// only ever show once a segment is expanded (the per-project rows below, unchanged).
export function hiddenAutoHiddenSummary(
  hiddenCount: number,
  autoHiddenCount: number,
  t: (key: string, values?: Record<string, unknown>) => string,
): { autoHidden: string | null; hidden: string | null } {
  const autoHidden = autoHiddenCount > 0 ? t("autoHiddenBar", { count: autoHiddenCount }) : null;
  const hidden = hiddenCount > 0 ? t("hiddenBar", { count: hiddenCount }) : null;
  return { autoHidden, hidden };
}

// Round-1 F9: pulled out of the component so the toggled-open branch has a direct, non-rendering test.
export function disclosureVisibleCards(showAuto: boolean, showHidden: boolean, autoHiddenCards: MissionCard[], hiddenCards: MissionCard[]): { auto: MissionCard[]; hidden: MissionCard[] } {
  return { auto: showAuto ? autoHiddenCards : [], hidden: showHidden ? hiddenCards : [] };
}

// Decision 17: one summary line with two local disclosure toggles; the per-project rows
// (PrefsButtons, unchanged) render below only when their own segment is revealed.
function ProjectVisibilityDisclosure({
  autoHiddenText, hiddenText, autoHiddenCards, hiddenCards,
}: { autoHiddenText: string | null; hiddenText: string | null; autoHiddenCards: MissionCard[]; hiddenCards: MissionCard[] }) {
  const t = useTranslations("mission");
  const [showAuto, setShowAuto] = useState(false);
  const [showHidden, setShowHidden] = useState(false);
  const visible = disclosureVisibleCards(showAuto, showHidden, autoHiddenCards, hiddenCards);
  return (
    <div className="flex flex-col gap-1.5 text-[11px] text-muted">
      <span>
        {autoHiddenText ? (
          <>
            {autoHiddenText}
            {" · "}
            {/* "gerenciar" (below) only toggles the manually-hidden half
                (setShowHidden never touches showAuto/autoHiddenCards) — collapsed cards have no
                other reveal path, so this stays a separate lowercase toggle rather than folding
                into gerenciar. */}
            <button type="button" className="font-semibold text-body-ink underline" onClick={() => setShowAuto((s) => !s)}>{t("projects.autoHiddenShow")}</button>
          </>
        ) : null}
        {autoHiddenText && hiddenText ? " · " : null}
        {hiddenText ? (
          <>
            {hiddenText}
            {" · "}
            <button type="button" className="font-semibold text-body-ink underline" onClick={() => setShowHidden((s) => !s)}>{t("actions.manage")}</button>
          </>
        ) : null}
      </span>
      {visible.auto.map((c) => (
        <div key={c.dir} className="flex items-center justify-between gap-2">
          <span className="truncate text-body-ink">{c.name}</span>
          <PrefsButtons dir={c.dir} prefs={c.prefs} bucket="autoHidden" />
        </div>
      ))}
      {visible.hidden.map((c) => (
        <div key={cardKey(c)} className="flex items-center justify-between gap-2">
          <span className="truncate text-body-ink">{c.name}{c.scope?.kind === "session" ? ` · ${sessionDisplay(c.scope).text || t("board.newSession")}` : ""}</span>
          <PrefsButtons dir={c.scope?.kind === "session" ? cardKey(c) : c.dir} prefs={c.prefs} bucket="hidden" />
        </div>
      ))}
    </div>
  );
}

// Diff review F5: a pointer drop that actually changes order announces exactly what a
// keyboard/button move announces, at the resulting actual position. Reuses `draftDrop` (no
// duplicated insertion math); no-op drops, unknown identities, an absent draft or a pending save
// all leave state and live region untouched. Exported because it is the component's own drop
// decision and the only seam a DOM-less test can drive.
export function announceDrop(
  state: OrganizeState,
  cards: { dir: string; name: string }[],
  dragged: string,
  target: string,
  t: (key: string, values?: Record<string, unknown>) => string,
): { next: OrganizeState; announcement: string | null } {
  const before = state.draft;
  if (before === null) return { next: state, announcement: null };
  const next = draftDrop(state, dragged, target);
  if (next.draft === null || next.draft === before) return { next: state, announcement: null };
  // A drop can produce a fresh array with the SAME order (dragging an entry onto the one right
  // after it): still a no-op, so announce nothing.
  if (next.draft.length === before.length && next.draft.every((e, i) => e.project === before[i].project)) {
    return { next: state, announcement: null };
  }
  const position = next.draft.findIndex((e) => e.project === dragged);
  if (position < 0) return { next: state, announcement: null };
  const name = cards.find((c) => c.dir === dragged)?.name ?? dragged;
  return { next, announcement: t("organize.moved", { name, position: position + 1 }) };
}

export function ProjectsColumn({ navigation, mission, reposRoot, counts, filter = null, expandedDir, onToggleExpand, bucketSummary = null, onToggleFilter }: Props) {
  const t = useTranslations("mission.projects");
  const tMission = useTranslations("mission");
  const tSource = useTranslations("mission.source");
  const { readiness, model } = mission;

  // One polling preference snapshot (10s, shared with the page's PR query gate) plus the
  // Organize draft, which a poll never overwrites. Unavailable prefs leave the default
  // urgency/time/dir order and third widths in force, with Save/Reset disabled (plan F2).
  const snapshotQuery = useCockpitSnapshot();
  const writes = useCockpitWrites();
  const cockpitMutation = useCockpitPrefsMutation();
  const snapshot = snapshotQuery.data?.data ?? null;
  const preferencesUnavailable = snapshotQuery.isError && snapshot === null;
  const [organize, setOrganize] = useState(initialOrganizeState);
  const [scopeBusy, setScopeBusy] = useState(false);
  const [scopeError, setScopeError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const layout = organize.draft ?? snapshot?.layout ?? null;
  const orderedCards = applySavedOrder(model.cards, layout);
  const widths = layoutMap(layout);
  const prScope: PrScope = snapshot?.prScope ?? "mine";

  function startOrganize() {
    if (!snapshot || organize.status === "saving") return;
    setOrganize(enterOrganize(snapshot, model.cards.filter((c) => c.visibility === "visible")));
    setAnnouncement("");
  }

  function moveProject(dir: string, delta: -1 | 1) {
    if (organize.status === "saving" || organize.draft === null) return;
    const index = organize.draft.findIndex((e) => e.project === dir);
    const next = index + delta;
    if (index < 0 || next < 0 || next >= organize.draft.length) return;
    const name = model.cards.find((c) => c.dir === dir)?.name ?? dir;
    setAnnouncement(t("organize.moved", { name, position: next + 1 }));
    setOrganize((state) => draftMove(state, dir, delta));
  }

  function dropProject(dragged: string, target: string) {
    const { next, announcement: message } = announceDrop(
      organize, model.cards, dragged, target, t as (key: string, values?: Record<string, unknown>) => string,
    );
    if (message === null) return;
    setAnnouncement(message);
    setOrganize(next);
  }

  async function persistLayout() {
    if (organize.status === "saving" || organize.draft === null || organize.baseRevision === null) return;
    const started = beginSave(organize);
    setOrganize(started);
    try {
      const result = (await cockpitMutation.mutateAsync({ action: "layout-save", expectedRevision: started.baseRevision!, projects: started.draft! })) as CockpitWriteData;
      writes.apply(result.snapshot);
      setOrganize(result.conflict ? saveConflicted(started, result.snapshot) : saveSucceeded(result.snapshot));
    } catch (e) {
      setOrganize(saveFailed(started, e instanceof Error ? e.message : String(e)));
    }
  }

  async function resetLayoutOverride() {
    if (organize.status === "saving") return;
    // Diff review F4: a draft is bound to the revision it was built from (enterOrganize). Reset
    // while Organize is open must submit THAT revision — sending a newer polled revision would
    // silently overwrite the polled change instead of surfacing the expected conflict. Outside
    // Organize there is no draft, so the current snapshot revision is the correct base.
    const revision = organize.draft !== null ? organize.baseRevision : snapshot?.revision ?? null;
    if (revision === null) return;
    const started: typeof organize = organize.draft !== null ? beginSave(organize) : { ...organize, status: "saving" };
    setOrganize(started);
    try {
      const result = (await cockpitMutation.mutateAsync({ action: "layout-reset", expectedRevision: revision })) as CockpitWriteData;
      writes.apply(result.snapshot);
      setOrganize(result.conflict ? saveConflicted(started, result.snapshot) : saveSucceeded(result.snapshot));
    } catch (e) {
      setOrganize(saveFailed(started, e instanceof Error ? e.message : String(e)));
    }
  }

  function cancelEditing() {
    const latest = snapshot ?? organize.baseline;
    if (latest) setOrganize(cancelOrganize(latest));
  }

  function reloadFromServer() {
    const latest = snapshot ?? organize.baseline;
    if (!latest) return;
    writes.apply(latest);
    setOrganize(reloadOrganize(latest, model.cards.filter((c) => c.visibility === "visible")));
  }

  async function chooseScope(scope: PrScope) {
    if (scope === prScope || scopeBusy) return;
    setScopeBusy(true);
    setScopeError(null);
    try {
      const next = (await cockpitMutation.mutateAsync({ action: "pr-scope", scope })) as CockpitSnapshot;
      writes.apply(next);
    } catch (e) {
      setScopeError(e instanceof Error ? e.message : String(e));
    } finally {
      setScopeBusy(false);
    }
  }

  // `projects` is the one source that gates whether `model.cards` means anything at all (Task 7's
  // buildModel falls back to an empty scan when `projects` hasn't resolved) — `hub`/`prs` failing
  // or still loading never blanks this column, only individual card fields (Finding 5's principle,
  // applied here too).
  // Post-merge cold review, Finding 4 (MEDIUM): a failed BACKBONE source that ISN'T `projects`
  // (e.g. `hub` down while `projects` is still in flight, `pending` now names it — Task 7) used
  // to match neither branch below and fall through to `model.cards.length === 0`, which reads as
  // a genuine "no projects" empty state. `projects` unresolved — pending in either the `loading`
  // or the `failed` readiness — keeps the skeleton up regardless of which other source failed;
  // the empty state is reachable only once `projects` itself has actually resolved ok.
  const projectsUnresolved =
    (readiness.kind === "loading" && readiness.pending.includes("projects")) ||
    (readiness.kind === "failed" && readiness.pending.includes("projects"));

  // Phase 3 §10: non-visible cards never render in the main grid — each gets a per-project
  // management row below instead. Declared here (not in the else branch that builds `body`)
  // because the return JSX below consumes them too.
  const hiddenCards = hiddenBoardCards(model.cards);
  const autoHiddenCards = model.cards.filter((c) => c.visibility === "autoHidden");

  let body: React.ReactNode;
  if (readiness.kind === "failed" && readiness.failed.includes("projects")) {
    body = <SourceWarning label={t("unavailable")} detail={readiness.failed.map((s) => tSource(s)).join(", ")} />;
  } else if (projectsUnresolved) {
    body = (
      <>
        {readiness.kind === "failed" ? (
          <SourceWarning label={t("unavailable")} detail={readiness.failed.map((s) => tSource(s)).join(", ")} />
        ) : null}
        <div className="h-40 animate-pulse rounded-lg border border-line bg-surface" />
      </>
    );
  } else if (model.cards.length === 0) {
    body = (
      <p className="rounded-lg border border-line bg-surface px-5 py-8 text-sm text-muted">
        {t("empty")}
      </p>
    );
  } else {
    // Decision 3: the `working` filter also matches `waiting` cards, same fold
    // bucketOf() already applies to the count pills — so the filtered grid always matches the
    // pill's own count (spec §7). Groups (spec §5) show only matching cards and disappear when
    // none match; boardEntries owns both rules.
    const entries = boardEntries(orderedCards, filter);
    body = entries.length > 0 ? (
      // flex-wrap instead of the 1→2→3→4 column grid — at most 3 cards per row
      // (30% basis + gaps), and a partial row's cards grow to fill the line (2 cards = half each,
      // 1 = full). Tablet 2 per row, phone 1. The expanded card takes a 2-of-3 basis.
      <div className="project-grid">
        {entries.map((entry) => renderBoardEntry(entry, {
          expandedDir, onToggleExpand, counts, widths,
          organize: organize.draft !== null ? {
            draft: organize.draft,
            disabled: organize.status === "saving",
            onMove: moveProject,
            onWidth: (dir, width) => setOrganize((state) => draftWidth(state, dir, width)),
            onDrop: dropProject,
          } : undefined,
        }))}
      </div>
    ) : (
      // ponytail: reuses the same "empty" copy as the zero-projects case above rather
      // than a new "no cards match this filter" string — a minor wording imprecision,
      // not a new acceptance criterion; add a dedicated key if this reads confusingly
      // at visual validation.
      <p className="rounded-lg border border-line bg-surface px-5 py-8 text-sm text-muted">
        {t("empty")}
      </p>
    );
  }

  return (
    <div className="flex min-w-0 flex-col gap-3.5">
      <ProjectLayoutControls
        navigation={navigation}
        unavailable={preferencesUnavailable}
        organize={organize}
        onEnter={startOrganize}
        onSave={() => void persistLayout()}
        onCancel={cancelEditing}
        onReset={() => void resetLayoutOverride()}
        onReload={reloadFromServer}
        prScope={prScope}
        scopeBusy={scopeBusy}
        scopeError={scopeError}
        onScope={(scope) => void chooseScope(scope)}
        filterControl={bucketSummary && onToggleFilter && (bucketSummary.counts || filter !== null) ? (
          <div className="flex min-w-0 flex-wrap items-center gap-2 text-[11px] text-muted">
            <details className="relative min-w-0">
              <summary className="cursor-pointer list-none font-semibold text-body-ink [&::-webkit-details-marker]:hidden">
                {t("controls.filter")}: {filter !== null ? tMission(`states.${filter}`) : t("controls.filterAll")}
              </summary>
              {bucketSummary.counts ? (
                <div className="absolute left-0 z-20 mt-2 w-72 max-w-[calc(100vw-3rem)] rounded-md border border-line bg-surface p-3">
                  <PitCounts
                    counts={bucketSummary.counts}
                    active={filter}
                    onToggle={onToggleFilter}
                    hiddenCount={model.hiddenCount}
                    autoHiddenCount={model.autoHiddenCount}
                    compact
                  />
                </div>
              ) : null}
            </details>
            {filter !== null ? (
              <button type="button" className="rounded border border-line px-1.5 py-0.5 font-semibold text-body-ink" onClick={() => onToggleFilter(filter)}>
                {t("controls.filterClear")}
              </button>
            ) : null}
          </div>
        ) : null}
      >
        <span className="break-all font-mono text-[11px] text-muted">{reposRoot}</span>
        {(() => {
          const summary = hiddenAutoHiddenSummary(hiddenCards.length, autoHiddenCards.length, t as (key: string, values?: Record<string, unknown>) => string);
          if (!summary.hidden && !summary.autoHidden) return null;
          return (
            <ProjectVisibilityDisclosure autoHiddenText={summary.autoHidden} hiddenText={summary.hidden} autoHiddenCards={autoHiddenCards} hiddenCards={hiddenCards} />
          );
        })()}
        {model.uncardedProjectNames.length > 0 ? (
          <>
            <details className="group text-[11px] text-muted">
              <summary className="cursor-pointer list-none [&::-webkit-details-marker]:hidden">
                {t("uncarded", { count: model.uncardedProjectNames.length })}
                {" · "}
                <span className="font-semibold text-body-ink underline group-open:hidden">{t("uncardedShow")}</span>
                <span className="hidden font-semibold text-body-ink underline group-open:inline">{t("uncardedHide")}</span>
              </summary>
              <span>{t("uncardedNames", { names: model.uncardedProjectNames.join(", ") })}</span>
            </details>
            {model.historicalTruncated ? <span className="text-[11px] text-muted">{t("uncardedTruncated")}</span> : null}
          </>
        ) : model.historicalTruncated ? <span className="text-[11px] text-muted">{t("hubListTruncated")}</span> : null}
      </ProjectLayoutControls>
      <span aria-live="polite" className="sr-only">{announcement}</span>
      {/* the two live sources warn independently — a failed tmux collector is a
          visible source warning (never a quiet healthy zero-agents board), and a failed Codex
          collector must not hide the (fully known) tmux/projects state. */}
      {model.tmuxSource === "failed" ? (
        <SourceWarning label={t("tmuxUnavailable")} detail={tSource("tmux")} />
      ) : null}
      {model.codexSource === "failed" ? (
        <SourceWarning label={t("codexUnavailable")} detail={tSource("codex")} />
      ) : model.codexSource === "truncated" ? (
        <span className="text-[11px] text-muted">{t("codexTruncated")}</span>
      ) : null}
      {body}
      {model.skipped > 0 ? (
        <span className="text-[11px] text-muted">{t("skipped", { count: model.skipped })}</span>
      ) : null}
    </div>
  );
}
