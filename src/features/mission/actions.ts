import { apiFetch } from "@/api/client";
import type { Envelope } from "@/lib/api";
import type { ProjectStage } from "@/types/mission";
import type { CancelRequest, MissionBucket, MissionBucketSummary, MissionCard, MissionCounts, MissionModel, MissionPendingQuestion, MissionReadiness, MissionState, PendingAction, StripPresentation, StripTitle, StripWarning } from "./types";

// Finding 8 (branch review, LOW): the title/warning branch was inline JSX in InboxStrip, so a
// mistake there could only be caught by rendering the component — the repo has no react-testing
// infra and adding one is out of scope for a LOW finding. Pulled the decision into this pure
// function instead so the adversarial readiness/model combinations are tested directly, the same
// way buildMission's own branches are.
//
// M2 plan F1: attention membership comes only from projects/hub (queries + panes), never from
// PRs. `readiness` still describes the whole page (buildMission is unchanged — per-card PR
// unavailable/partial/error stays visible, and a true projects/hub failure stays visible here),
// but a PR-only pending/degraded source must not make a fully known attention set look
// uncertain: a non-empty board with zero known requests is allowed the confident empty title,
// and a genuinely empty board too. This supersedes the historical rule that PR pending/failed
// must prevent a confident empty attention strip, including branch F3's zero-card PR-only
// warning: only projects/hub failures get a warning here now.
export function stripPresentation(readiness: MissionReadiness, model: MissionModel): StripPresentation {
  // `prs` is the one source that no longer produces attention; every other pending/failed source
  // (projects, hub) still leaves membership genuinely unknown.
  const attentionPending = readiness.kind === "loading" && readiness.pending.some((s) => s !== "prs");
  const title: StripTitle =
    readiness.kind === "failed" || attentionPending
      ? { kind: "unknown" }
      : model.inboxTotalCount === 0
        ? { kind: "empty" }
        : { kind: "count", count: model.inboxTotalCount };

  const warning: StripWarning =
    readiness.kind === "failed"
      ? { kind: "source", sources: readiness.failed }
      : attentionPending && model.inbox.length === 0
        ? { kind: "skeleton" }
        : { kind: "none" };

  return { title, warning };
}
// The four-pill fold (spec §7/§8): MissionState's six values fold into four buckets.
// Exported so the count strip, topbar pill, and click-filter share ONE fold.
const BUCKET_RANK: readonly MissionBucket[] = ["needs-you", "stuck", "working", "idle"];

export function bucketOf(headline: MissionState): MissionBucket | null {
  if (headline === "waiting") return "working";
  if (headline === "unknown") return null;
  return headline;
}

// Gated on readiness (mirrors stripPresentation's gate, spec §7): loading/failed must
// never render a confident "0 working" -- caller shows a skeleton when null. `degraded`
// (prs-only) computes normally; a PR outage never affects card headlines.
export function summarizeBuckets(readiness: MissionReadiness, cards: MissionCard[]): MissionBucketSummary {
  if (readiness.kind === "loading" || readiness.kind === "failed") return { counts: null, worst: null };
  const counts: MissionCounts = { "needs-you": 0, stuck: 0, working: 0, idle: 0 };
  for (const card of cards) {
    // A hidden card is off the board, so it is off the pills too: a hidden project whose
    // status.md still carries `gate: awaiting-approval` counted as a phantom "needs you" that no
    // visible card explained (2026-09-21). Same rule as the inbox strip.
    if (card.visibility !== "visible") continue;
    const bucket = bucketOf(card.headline);
    if (bucket) counts[bucket] += 1;
  }
  let worst: MissionBucket = "idle";
  for (const bucket of BUCKET_RANK) {
    if (counts[bucket] > 0) {
      worst = bucket;
      break;
    }
  }
  return { counts, worst };
}

// round-1 F7: the click-to-filter toggle (Decision 3). Lives here rather than in
// `page.tsx` because the App Router rejects non-page named exports from a page module
// ("toggleFilter is not a valid Page export field" — Next build type error).
export function toggleFilter(current: MissionBucket | null, clicked: MissionBucket): MissionBucket | null {
  return current === clicked ? null : clicked;
}
// Client-safe mirror of the pipeline vocabulary (spec §8). NEVER import
// projects.ts's own unexported STAGES constant — it imports node:fs and would break
// the client bundle; only ProjectStage itself is `import type`-ed here.
export const PIPELINE_STAGES: ProjectStage[] = ["spec", "build", "review", "test", "ship"];

export function stageDotIndex(stage: ProjectStage): number {
  return PIPELINE_STAGES.indexOf(stage); // -1 for an unrecognized value — no dot lit, never a crash
}
// ---- Phase 2 (Mission Control B): pure card helpers, spec §6 / §9 ---------------------------

// Merge question contract: the "Approve merge" button is lit by the hook's deterministic
// merge-question alone (merge_ask exactly 1 AND a branch). Old rows carry a Jev fraction or no
// branch and stay ineligible. `typeof` (not `!== null`): the optional fields arrive as undefined.
export function isMergeAskEligible(mergeAsk: number | null, mergeBranch?: string | null): boolean {
  return mergeAsk === 1 && typeof mergeBranch === "string";
}

// parseIndexedReply's grammar (src/lib/workflow.ts:156-187): one `<n>: <i>` or `<n>: <i,j>` line per
// question, in question order — the ONLY reply shape claimAnswer accepts (round-2 F1).
export function composeIndexedReply(pq: MissionPendingQuestion, selections: number[][]): string {
  return pq.questions.map((_, i) => `${i + 1}: ${[...(selections[i] ?? [])].sort((a, b) => a - b).join(",")}`).join("\n");
}
// Round-3 F4: ONE pending interaction per card. A structured question first — card.pendingQuestions[0]
// is the first LIVE pane, in pane order, with an open question (buildModel's per-pane loop appends and
// never reorders); otherwise the first needs-you session (tmux panes, in session/pane order, then native
// Codex sessions — the order card.sessions is already built in) whose capsule has an event id. Every
// other session's question/capsule is reachable only through its own link this phase.
export function selectPendingAction(card: MissionCard, eventId?: number): PendingAction | null {
  // F2: an explicit eventId (a specific inbox row) targets that pendingQuestion directly, instead
  // of always defaulting to pendingQuestions[0] — otherwise every row for the same card would answer
  // the first row's event. Omitted eventId keeps the original default-single-action behaviour.
  const pq = eventId === undefined ? card.pendingQuestions[0] : card.pendingQuestions.find((q) => q.eventId === eventId);
  if (pq) return { kind: "question", pendingQuestion: pq };
  if (eventId !== undefined) return null;
  for (const s of card.sessions) {
    if (s.transport === "tmux") {
      for (const p of s.panes) {
        if (p.state === "needs-you" && p.capsuleEventId !== null) {
          return {
            kind: "freeform", pane: p.pane, eventId: p.capsuleEventId, capsuleStatus: p.capsuleStatus,
            transport: "tmux", role: p.role, mergeAsk: p.capsuleMergeAsk, question: p.capsuleQuestion,
            answerable: p.capsuleAnswerable ?? true,
            mergeBranch: p.capsuleMergeBranch, mergeTarget: p.capsuleMergeTarget,
          };
        }
      }
    } else if (s.state === "needs-you" && s.capsuleEventId !== null) {
      return {
        kind: "freeform", pane: s.threadId, eventId: s.capsuleEventId, capsuleStatus: s.capsuleStatus,
        transport: "codex", role: null, mergeAsk: s.capsuleMergeAsk ?? null, question: s.capsuleQuestion ?? null,
        answerable: s.capsuleAnswerable ?? true,
        mergeBranch: s.capsuleMergeBranch, mergeTarget: s.capsuleMergeTarget,
      };
    }
  }
  return null;
}
// Spec §6's opening predicate (round-2 F3): the ONE place "is there a real question to
// answer" is decided, used identically by the card face, the strip, and both their tests.
export function hasQuestionText(card: Pick<MissionCard, "pendingQuestions">): boolean {
  const q = card.pendingQuestions[0]?.questions[0]?.question;
  return typeof q === "string" && q.trim().length > 0;
}
// ---- Task 9: the one fetch wrapper the card's action buttons use ---------------------------
// Mirrors src/components/kanban/PropertiesSidebar.tsx's write() classification (same envelope
// family, src/lib/api.ts's Envelope<T>, already imported at the top of this file) but keeps
// `data` on success, which every Fase 2 route returns and kanban's write() discards — written
// locally rather than imported, to avoid a mission-to-kanban cross-feature dependency for one
// function. Never throws.
export async function postWorkflowAction<T>(url: string, body: unknown): Promise<Envelope<T>> {
  let res: Response;
  try {
    res = await apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    return { ok: false, error: "network error" };
  }
  let json: unknown;
  try {
    json = await res.json();
  } catch {
    return { ok: false, error: "invalid response" };
  }
  if (json && typeof json === "object" && !Array.isArray(json) && "ok" in json) return json as Envelope<T>;
  return { ok: false, error: "unexpected response" };
}


// The card's own newest in-flight run. Never on a grouped project card (the header is not a
// run); a waiting card only when it stands in for a session, so a 2→1 transition keeps Cancel.
export function cancelAction(card: Pick<MissionCard, "headline" | "activeRun" | "scope" | "key" | "group">): CancelRequest | null {
  if (!card.activeRun || card.group !== undefined) return null;
  const sessionBacked = card.scope !== undefined || card.key !== undefined;
  const allowed = card.headline === "working" || card.headline === "stuck" || (card.headline === "waiting" && sessionBacked);
  return allowed ? { url: "/api/workflow/cancel", body: { run_id: card.activeRun.runId } } : null;
}

export function inFlightRunIds(card: Pick<MissionCard, "activeRun" | "activeRuns">): Set<string> {
  const ids = new Set((card.activeRuns ?? []).map((r) => r.runId));
  if (card.activeRun) ids.add(card.activeRun.runId);
  return ids;
}

// The confirmation posts the run id PINNED when the dialog opened, and only while that run is
// still in flight — never whatever replaced it (spec §10).
export function confirmCancel(pinnedRunId: string, card: Pick<MissionCard, "activeRun" | "activeRuns">): CancelRequest | null {
  return inFlightRunIds(card).has(pinnedRunId) ? { url: "/api/workflow/cancel", body: { run_id: pinnedRunId } } : null;
}

// merge-button-hide fix: pulls the numeric event id out of an answer POST body (every
// PendingActionButtons click posts `{event_id, reply}`) so the caller can key its optimistic
// "answered" confirmation to the exact question just replied to. A cancel/dispatch/prefs POST
// body has no event_id and yields null, so it never triggers that path.
export function answerEventId(body: unknown): number | null {
  if (!body || typeof body !== "object" || Array.isArray(body)) return null;
  const id = (body as { event_id?: unknown }).event_id;
  return typeof id === "number" ? id : null;
}
