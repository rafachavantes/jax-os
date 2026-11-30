import type Database from "better-sqlite3";
import {
  CONTRACT_STATUSES, CONTROL_CHARS_RE, DEFAULT_FORWARD_TYPES, EVENT_MATRIX, HOOK_TELEMETRY_RETENTION_MS, HOOK_TELEMETRY_TYPES_SQL, LAUNCH_RECORD_TYPE, LIMITS, PROJECT_LABEL, RUN_ID_RE, RUN_KINDS, RUNTIMES, STAGES, paneKey, parseIndexedReply,
  type AnswerRequest, type CapsuleStatus, type ContractStatus, type Delivery, type EventType, type Role, type Stage,
  type WorkflowEventInput, type WorkflowEventRow, type WorkflowQuestionAnswer, type WorkflowQuestionShape,
} from "../../lib/workflow";
import {
  buildExecutionRow, encodeExecutionCursor, executionFilterIdentity, executionPeriodCutoff,
  type ExecutionCursor, type ExecutionEventFact, type ExecutionFacts, type ExecutionFilters, type ExecutionRow,
} from "../../lib/executions";
import { childLogPath, lastStreamTextLine } from "../collectors/child-log";
import { redactSecrets } from "../collectors/redact";
import { projectPayload } from "../collectors/workflow-events";
import { isAgyCommand, isClaudeCommand, isCodexCommand } from "../collectors/workflow-tmux";
import { isAnswerWatcherAlive } from "../collectors/workflow-callbacks";
import type { CodexSnapshot, CodexThread } from "../collectors/workflow-codex";
import { codexTerminalBindings, type CodexTerminal, type CodexTerminalObservation } from "../collectors/codex-tmux";
import type { LedgerRow } from "../collectors/worktrees";
import { deriveCapsule, hasPendingQuestion, paneAgentFilter, type PaneRef } from "./derive";
import { finishMutation, insertMutation } from "./mutations";
import { readGeneralSettings } from "../settings";

export { hasPendingQuestion, type PaneRef } from "./derive";

export const FINALIZATION_ERROR = "answer finalization failed";
export const RECOVERY_ERROR = "answer injection abandoned after restart";
export const RUN_ALREADY_FINISHED = "run already finished";

export type AnswerClaim = {
  question_event_id: number;
  tool_use_id: string | null;
  kind: "structured" | "freeform";
  project: string;
  pane: string | null;
  tmux_incarnation: string | null;
  emitter: string;
  harnessSession: string | null;
  role: Role;
  mutation_id: number;
  question_shapes: WorkflowQuestionShape[] | null;
  answers: WorkflowQuestionAnswer[] | null;
  text: string | null;
};

export type ClaimAnswerResult =
  | { ok: true; claim: AnswerClaim }
  | { ok: false; reason: "not-pending" | "invalid-answer" | "invalid-target" };

// Workflow hub persistence (spec §3.2 tables, §4.2 semantics). Every SQL
// statement for workflow_events / workflow_sessions lives here; db is
// injected so tests run on ":memory:". Append-only events; no runs table.

type RawRow = Omit<WorkflowEventRow, "payload"> & { payload: string | null };
const COLS = "id, ts, run_id, project, role, type, source, emitter, payload, delivery, forwarded_at, pane, tmux_incarnation, harness_session";

function parseStoredPayload(raw: string | null): Record<string, unknown> {
  try {
    const value: unknown = raw ? JSON.parse(raw) : {};
    if (value && typeof value === "object" && !Array.isArray(value)) {
      return value as Record<string, unknown>;
    }
  } catch {
    // Corrupt stored payloads degrade to empty data, never crash a hub poll.
  }
  return {};
}

function rowOf(r: RawRow): WorkflowEventRow {
  return { ...r, payload: parseStoredPayload(r.payload) };
}

// AFK switch singleton (§4.5 step 3). No seed row — absent IS the off default.
export function getAfkEnabled(db: Database.Database): boolean {
  const row = db.prepare("SELECT enabled FROM workflow_afk WHERE id = 1").get() as { enabled: number } | undefined;
  return row ? row.enabled === 1 : false;
}

export function setAfk(db: Database.Database, enabled: boolean, now = new Date()): void {
  db.transaction(() => {
    const previous = getAfkEnabled(db); // read before the upsert, inside this same transaction (Finding 2)
    db.prepare(
      "INSERT INTO workflow_afk (id, enabled, updated_at) VALUES (1, ?, ?) " +
      "ON CONFLICT(id) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at",
    ).run(enabled ? 1 : 0, now.toISOString());
    // NOTE (plan-vs-reality): flat fields on the mutation entry, matching every other
    // insertMutation call site in this file (extractMutation JSON.stringifies the whole entry
    // AS mutations.payload — there is no separate nested `payload` key convention here).
    insertMutation(db, { ts: now.toISOString(), kind: "workflow-afk-toggle", enabled, previous });
  }).immediate();
}

// Forward-types allowlist singleton (§5 Decision 2/6). Same no-seed-row/read-fallback shape as
// getAfkEnabled: an absent row falls back to DEFAULT_FORWARD_TYPES (NOT NULL DEFAULT backfills
// every existing row on migration, so a present row always has a valid JSON string).
export function getForwardTypes(db: Database.Database): EventType[] {
  const row = db.prepare("SELECT forward_types FROM workflow_afk WHERE id = 1").get() as { forward_types: string } | undefined;
  if (!row) return [...DEFAULT_FORWARD_TYPES];
  return JSON.parse(row.forward_types) as EventType[];
}

export function setForwardTypes(db: Database.Database, types: EventType[], now = new Date()): void {
  db.transaction(() => {
    const previous = getForwardTypes(db); // read before the upsert, inside this same transaction
    db.prepare(
      "INSERT INTO workflow_afk (id, enabled, updated_at, forward_types) VALUES (1, 0, ?, ?) " +
      "ON CONFLICT(id) DO UPDATE SET forward_types = excluded.forward_types, updated_at = excluded.updated_at",
    ).run(now.toISOString(), JSON.stringify(types));
    insertMutation(db, { ts: now.toISOString(), kind: "workflow-forward-types", types, previous });
  }).immediate();
}

// ---- Phase 3: hide/pin preferences + auto-hide threshold (spec §10, Decisions 15/16/20) ----------

export type ProjectPrefs = { pinned: boolean; hiddenAt: string | null };

// EVERY row, no membership window (spec round 3 F1): a status-only project keeps its pin/hide even
// with no live pane and no event in 30 days. Keyed by project so buildModel joins it per card.
export function getProjectPrefs(db: Database.Database): Record<string, ProjectPrefs> {
  const rows = db.prepare("SELECT project, pinned, hidden_at AS hiddenAt FROM project_prefs").all() as
    { project: string; pinned: number; hiddenAt: string | null }[];
  const prefs: Record<string, ProjectPrefs> = Object.create(null); // same "__proto__" hazard as byProject
  for (const r of rows) prefs[r.project] = { pinned: r.pinned === 1, hiddenAt: r.hiddenAt };
  return prefs;
}

// Boolean-shaped patch (spec §10): `hidden: true` stamps hidden_at = now, `hidden: false` clears it;
// `pinned` never touches hidden_at (F6 — pinning must not reset the hidden baseline). One audited
// `mission-prefs` mutation carrying the previous row (AGENTS.md rule 8), inside one immediate
// transaction like setAfk.
export function setProjectPrefs(
  db: Database.Database,
  project: string,
  patch: { pinned?: boolean; hidden?: boolean },
  now = new Date(),
): ProjectPrefs {
  return db.transaction((): ProjectPrefs => {
    const row = db.prepare("SELECT pinned, hidden_at AS hiddenAt FROM project_prefs WHERE project = ?").get(project) as
      { pinned: number; hiddenAt: string | null } | undefined;
    const previous: ProjectPrefs = row ? { pinned: row.pinned === 1, hiddenAt: row.hiddenAt } : { pinned: false, hiddenAt: null };
    const next: ProjectPrefs = {
      pinned: patch.pinned ?? previous.pinned,
      hiddenAt: patch.hidden === undefined ? previous.hiddenAt : patch.hidden ? now.toISOString() : null,
    };
    db.prepare(
      "INSERT INTO project_prefs (project, pinned, hidden_at) VALUES (?, ?, ?) " +
      "ON CONFLICT(project) DO UPDATE SET pinned = excluded.pinned, hidden_at = excluded.hidden_at",
    ).run(project, next.pinned ? 1 : 0, next.hiddenAt);
    insertMutation(db, { ts: now.toISOString(), kind: "mission-prefs", project, ...patch, previous });
    return next;
  }).immediate();
}

export const ARCHIVE_AFTER_DAYS_DEFAULT = 14;
export const ARCHIVE_AFTER_DAYS_MIN = 1;
export const ARCHIVE_AFTER_DAYS_MAX = 30; // F7: never beyond Decision 6's 30-day retention window

// Same no-seed-row/read-fallback pattern as getAfkEnabled: an absent row IS the default 14.
export function getArchiveAfterDays(db: Database.Database): number {
  const row = db.prepare("SELECT archive_after_days AS days FROM workflow_afk WHERE id = 1").get() as { days: number } | undefined;
  return row ? row.days : ARCHIVE_AFTER_DAYS_DEFAULT;
}

export function setArchiveAfterDays(db: Database.Database, days: number, now = new Date()): void {
  if (!Number.isInteger(days) || days < ARCHIVE_AFTER_DAYS_MIN || days > ARCHIVE_AFTER_DAYS_MAX) {
    throw new Error(`archive_after_days must be an integer ${ARCHIVE_AFTER_DAYS_MIN}-${ARCHIVE_AFTER_DAYS_MAX}`);
  }
  db.transaction(() => {
    const previous = getArchiveAfterDays(db);
    // `enabled = 0` only seeds a brand-new row; ON CONFLICT leaves an existing `enabled` untouched.
    db.prepare(
      "INSERT INTO workflow_afk (id, enabled, updated_at, archive_after_days) VALUES (1, 0, ?, ?) " +
      "ON CONFLICT(id) DO UPDATE SET archive_after_days = excluded.archive_after_days, updated_at = excluded.updated_at",
    ).run(now.toISOString(), days);
    insertMutation(db, { ts: now.toISOString(), kind: "mission-archive-after-days", days, previous });
  }).immediate();
}

export type WorkflowSessionInput = { project: string; session: string; pane: string; role: "lead" | "adhoc"; tmux_incarnation: string };

// §3.2: this table is written on every mapped hook fire (Spec B's watchtower registry) but
// read by NONE of Spec A's own mechanics — every consumer here derives from workflow_events.pane
// directly. getSession is deleted, not kept unused.
export function upsertSession(db: Database.Database, input: WorkflowSessionInput, now = new Date()): void {
  db.prepare(
    `INSERT INTO workflow_sessions (session, pane, tmux_incarnation, project, role, registered_at)
     VALUES (?, ?, ?, ?, ?, ?)
     ON CONFLICT(pane, tmux_incarnation) DO UPDATE SET
       session = excluded.session, project = excluded.project, role = excluded.role, registered_at = excluded.registered_at`,
  ).run(input.session, input.pane, input.tmux_incarnation, input.project, input.role, now.toISOString());
}

// Insert-first (spec §4.2/§4.5). §3.3: a `question` with no pane can never be claimed or
// injected post-re-key — it is forced terminal `local` here, unconditionally, before any other
// delivery rule runs, with a workflow-question-expired audit row in the same transaction.
// immediate: this transaction reads before writing — a deferred one can hit
// SQLITE_BUSY_SNAPSHOT under WAL with a second writer (cold review 2026-08-19)
// Phase 3 (spec §4.3, Decision 6): the lazy telemetry prune runs at most once per minute per
// process. ponytail: a plain mutable module object, not a class — tests reset `lastMs` to force
// a prune; the ceiling is "one process", which is all jaxos.service ever is.
export const pruneState = { lastMs: 0 };
const PRUNE_INTERVAL_MS = 60_000;

// a forward-policy event is only ever queued while the webhook integration is
// on — fail closed when settings are unreadable, exactly like an explicit off.
function webhookIntegrationEnabled(): boolean {
  const settings = readGeneralSettings();
  return settings.ok && settings.data.integrations.webhook === true;
}

// First stored row of `type` for `project` whose payload fields equal `keys` (the idempotent-audit
// probe). Field names are code constants, never input. A missing key binds as NULL, and
// `json_extract(...) = NULL` is never true, so such an event simply never suppresses.
function firstByPayloadKeys(
  db: Database.Database, type: EventType, project: string, keys: Record<string, string | undefined>,
): RawRow | undefined {
  const where = Object.keys(keys).map((k) => `AND json_extract(payload, '$.${k}') = ?`).join(" ");
  return db
    .prepare(`SELECT ${COLS} FROM workflow_events WHERE type = ? AND project = ? ${where} ORDER BY id LIMIT 1`)
    .get(type, project, ...Object.values(keys).map((v) => v ?? null)) as RawRow | undefined;
}

export function insertEvent(db: Database.Database, ev: WorkflowEventInput, now = new Date()): WorkflowEventRow {
  const rule = EVENT_MATRIX[ev.type];
  const pane = ev.pane ?? null;
  const tmux_incarnation = ev.tmux_incarnation ?? null;
  // Two producers, ONE column (spec §5). The hooks send `harness_session` at the top level;
  // `jaxflow` sends the same identifier as `caller_session` inside the `run-started` payload
  // and is NOT modified. Normalizing here keeps one writer and one meaning for the column, and
  // lets rungs 4/5 use its index instead of a json_extract scan. Only `run-started` carries the
  // key — `run-finished` has no such field, and is paired to its session through run_id.
  let harness_session = ev.harness_session ?? null;
  if (!harness_session && ev.type === "run-started") {
    const caller = (ev.payload as { caller_session?: unknown }).caller_session;
    if (typeof caller === "string" && caller) harness_session = caller;
  }
  return db.transaction((): WorkflowEventRow => {
    // ONE DELETE inside this same transaction (Decision 6): only HOOK_TELEMETRY_TYPES rows, only
    // strictly older than the 30-day window — never any other kind. No scheduler, no new table.
    if (now.getTime() - pruneState.lastMs >= PRUNE_INTERVAL_MS) {
      db.prepare(`DELETE FROM workflow_events WHERE type IN (${HOOK_TELEMETRY_TYPES_SQL}) AND ts < ?`)
        .run(new Date(now.getTime() - HOOK_TELEMETRY_RETENTION_MS).toISOString());
      pruneState.lastMs = now.getTime();
    }
    // Terminal claim (spec §2.4/§2.6 cold review G1): a second run-finished for the
    // same run_id must never land — cancel/worker races on this same INSERT path,
    // and the loser must fail here, before any row is written, not after.
    if (ev.type === "run-finished") {
      const existing = db
        .prepare("SELECT 1 FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1")
        .get(ev.run_id);
      if (existing) throw new Error(RUN_ALREADY_FINISHED);
    }
    // Idempotent audit (spec §2.6). `jaxflow merge` POSTs this BEFORE it pushes, so
    // §5.3's recovery re-runs the identical command and re-POSTs. Unlike the terminal claim
    // above, this SUPPRESSES instead of throwing: a 409 would make the retry's post() raise,
    // refuse `hub-unreachable`, and strand a merge that is already committed.
    //
    // Key: (project, payload.target, payload.merge_sha). `target` is in the key because a git
    // commit does not encode the ref it was delivered to and the target is re-resolved from a
    // MUTABLE Deploy policy — two refs can point at the same merge commit, and that second
    // delivery deserves its own audit row.
    //
    // First row wins, and that is a SERVER contract, not a restatement of what the producer
    // happens to emit: a same-key event whose non-key fields differ is suppressed too, with the
    // first payload preserved. Returning the STORED row (not a fresh one) is what keeps the
    // route's `delivery` rule deciding forwarding, with no forwarding logic added here.
    //
    // No index: measured 2026-09-08 at 7 rows with a full scan. Spec §2.6 names ~1000
    // `merge-approved` rows as the threshold to revisit.
    if (ev.type === "merge-approved") {
      const { target, merge_sha } = ev.payload as { target?: string; merge_sha?: string };
      const existing = firstByPayloadKeys(db, "merge-approved", ev.project, { target, merge_sha });
      if (existing) return rowOf(existing);
    }
    // same idempotent-audit shape as merge-approved above, keyed on
    // (project, branch, sha) instead of (project, target, merge_sha) — a re-run of `pr open`
    // at the SAME sha (already-open reuse, decision 8) must never double-post; a fast-forward
    // refresh posts a NEW sha and therefore a NEW row on purpose.
    if (ev.type === "pr-opened") {
      const { branch, sha } = ev.payload as { branch?: string; sha?: string };
      const existing = firstByPayloadKeys(db, "pr-opened", ev.project, { branch, sha });
      if (existing) return rowOf(existing);
    }
    let payload = ev.payload;
    let source = ev.source;
    if (ev.type === "turn-stopped") {
      const d = deriveCapsule(db, ev);
      source = d.source;
      payload = { ...ev.payload, capsule_status: d.capsule_status, capsule_rule: d.capsule_rule };
      // Both rung-7 outcomes decided at ingress carry the counter: `deferred` because the
      // poller increments it, `abandoned` because §5's lifecycle table says a row settled
      // here has 0 — an absent counter would read as "written before phase 4".
      if (d.capsule_rule === "deferred" || d.capsule_rule === "abandoned") payload.capsule_attempts = 0;
    }
    const paneLessQuestion = ev.type === "question" && !pane;
    let delivery: Delivery;
    if (paneLessQuestion) {
      delivery = "local"; // step 1 (§4.5, Task A1)
    } else if (rule.policy === "local") {
      delivery = "local"; // step 2 (§4.5, Task A1)
    } else if (!getAfkEnabled(db)) {
      delivery = "local"; // step 3 (§4.5, Task B4) — uniform AFK gate, no type carve-out
    } else if (!getForwardTypes(db).includes(ev.type)) {
      delivery = "local"; // step 4 — a forward-policy type not opted in
    } else if (!webhookIntegrationEnabled()) {
      // an event created while the integration is off is never queued for future
      // delivery — enabling it later delivers only future events, never a backlog.
      delivery = "local"; // step 4.5
    } else if (rule.suppressWhileQuestionPending && pane && tmux_incarnation && hasPendingQuestion(db, { pane, tmuxIncarnation: tmux_incarnation })) {
      delivery = "suppressed"; // step 5
    } else {
      delivery = "pending"; // step 6
    }
    const ts = now.toISOString();
    const r = db
      .prepare(
        `INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(ts, ev.run_id, ev.project, ev.role, ev.type, source, ev.emitter, JSON.stringify(payload), delivery, pane, tmux_incarnation, harness_session);
    const id = Number(r.lastInsertRowid);
    if (paneLessQuestion) {
      // NOTE (plan-vs-reality): insertMutation/extractMutation stringify the whole entry AS the
      // mutations.payload column (see claimAnswer's call below) — there is no separate nested
      // `payload` key. Fields go flat on the entry, matching every other insertMutation call site.
      insertMutation(db, {
        ts, kind: "workflow-question-expired", ok: true, error: null,
        question_event_id: id, reason: "question asked with no live pane target; cannot be answered, must be re-asked",
      });
    }
    return { ...ev, payload, source, id, ts, delivery, forwarded_at: null, pane, tmux_incarnation, harness_session };
  }).immediate();
}

// Cursorless poll: the server-side pending filter IS the cursor (spec §4.2). turn-stopped is local
// telemetry — excluded here so a legacy pending stop row can never leak through
// the fallback poll or crowd out an eligible run notification; it is not marked delivered or deleted.
export function listPending(db: Database.Database, limit: number): WorkflowEventRow[] {
  return (
    db.prepare(`SELECT ${COLS} FROM workflow_events WHERE delivery = 'pending' AND type != 'turn-stopped' ORDER BY id LIMIT ?`).all(limit) as RawRow[]
  ).map(rowOf);
}

export function listDeferred(db: Database.Database, limit: number): { id: number; message_tail: string }[] {
  return db.prepare(
    `SELECT id, json_extract(payload, '$.message_tail') AS message_tail
     FROM workflow_events
     WHERE type = 'turn-stopped'
       AND json_extract(payload, '$.capsule_rule') = 'deferred'
       AND json_extract(payload, '$.message_tail') IS NOT NULL
     ORDER BY id LIMIT ?`,
  ).all(limit) as { id: number; message_tail: string }[];
}

// Ack (sync 200 or poll ack): only ever moves pending → delivered, and
// forwarded_at is only ever set here — the §3.2 invariant lives in this statement.
export function markDelivered(db: Database.Database, ids: number[], now = new Date()): number {
  if (ids.length === 0) return 0;
  const marks = ids.map(() => "?").join(",");
  return db
    .prepare(`UPDATE workflow_events SET delivery = 'delivered', forwarded_at = ? WHERE delivery = 'pending' AND id IN (${marks})`)
    .run(now.toISOString(), ...ids).changes;
}

/**
 * The rung-7 transitions, and the only writer of them. Returns false when the row was not a
 * deferred turn-stopped — a replayed or hostile request can never rewrite a settled verdict.
 * Every branch is ONE statement: an increment that must also decide abandonment cannot be
 * split, or a crash between the halves leaves a row that retries for ever. `indeterminate`
 * reaches the same `unknown`/`abandoned` state the `failed` branch reaches after five
 * retries, in one call — an honest "the model couldn't decide" answer is not a transport
 * failure and must not spend the retry budget (rung-7 indeterminate, 2026-09-22).
 * A merge-question row is never `deferred`, so this never touches it (the hook's `merge_ask` survives).
 */
export function classifyDeferred(
  db: Database.Database,
  id: number,
  outcome: { status: CapsuleStatus } | { failed: true } | { indeterminate: true },
): boolean {
  const sql = "status" in outcome
    ? `UPDATE workflow_events
       SET payload = json_set(payload, '$.capsule_status', ?, '$.capsule_rule', 'classified')
       WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`
    : "indeterminate" in outcome
    ? `UPDATE workflow_events
       SET payload = json_set(payload, '$.capsule_status', 'unknown', '$.capsule_rule', 'abandoned')
       WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`
    : `UPDATE workflow_events
       SET payload = json_set(payload,
             '$.capsule_attempts', COALESCE(json_extract(payload, '$.capsule_attempts'), 0) + 1,
             '$.capsule_rule',
             CASE WHEN COALESCE(json_extract(payload, '$.capsule_attempts'), 0) + 1 >= 5
                  THEN 'abandoned' ELSE 'deferred' END)
       WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`;
  const params = "status" in outcome ? [outcome.status, id] : [id];
  return db.prepare(sql).run(...params).changes === 1;
}

function questionShapes(questions: unknown): WorkflowQuestionShape[] | null {
  if (!Array.isArray(questions) || questions.length === 0) return null;
  return questions.map((q) => {
    const obj = q && typeof q === "object" && !Array.isArray(q) ? q as Record<string, unknown> : {};
    return { multiSelect: obj.multiSelect === true, option_count: Array.isArray(obj.options) ? obj.options.length : 0 };
  });
}

// NOTE (plan-vs-reality): migration 4 moves the race-guard UNIQUE constraint from
// tool_use_id (old PK) to source_event_id (new UNIQUE) — a concurrent double-claim now
// violates that column, not tool_use_id. Updated in lockstep with the rename below;
// not called out as a separate step in the plan.
function isToolUseIdConstraint(e: unknown): boolean {
  return e instanceof Error && e.message.includes("workflow_answer_claims.source_event_id");
}

export function claimAnswer(db: Database.Database, request: AnswerRequest, now = new Date()): ClaimAnswerResult {
  try {
    return db.transaction((): ClaimAnswerResult => {
      const row = db.prepare(
        "SELECT id, ts, project, role, payload, pane, tmux_incarnation, harness_session, emitter FROM workflow_events WHERE id = ? AND type = 'question'",
      ).get(request.question_event_id) as {
        id: number; ts: string; project: string; role: Role; payload: string | null;
        pane: string | null; tmux_incarnation: string | null; harness_session: string | null; emitter: string;
      } | undefined;
      if (!row) return { ok: false, reason: "not-pending" };
      if (!row.pane || !row.tmux_incarnation) return { ok: false, reason: "invalid-target" };
      const ref: PaneRef = { pane: row.pane, tmuxIncarnation: row.tmux_incarnation };
      // A structured answer is TYPED into the question's pane. Once a different conversation owns
      // that exact pane — in this project or any other (a /clear, a restarted agent, the pane
      // moving to another repo) — the keys would land in the wrong conversation. Refused here,
      // before any claim or input; the same rule marks the question unanswerable on the dashboard.
      // The tmux incarnation is still checked at injection (assertLivePane).
      if (!questionOwnsPane(db, { id: row.id, project: row.project, ref, harnessSession: row.harness_session })) {
        return { ok: false, reason: "invalid-target" };
      }
      const key = paneKey(ref.pane, ref.tmuxIncarnation);
      const payload = parseStoredPayload(row.payload); // corrupt/non-object -> {} -> no tool_use_id -> not-pending
      const tool_use_id = payload.tool_use_id;
      if (typeof tool_use_id !== "string" || !tool_use_id) return { ok: false, reason: "not-pending" };
      // Spec B §4.1 (migration 5): every per-pane guard keys on the generated pane_key column
      // (pane || ':' || tmux_incarnation), never on pane alone — a pane id is reused after a
      // tmux server restart, and a pane-only predicate would let a pre-restart event
      // resolve/close/inject-block a post-restart one (round 3 finding).
      const resolved = db.prepare(
        `SELECT 1 FROM workflow_events
         WHERE type = 'question-resolved' AND pane_key = ?
           AND json_extract(payload, '$.tool_use_id') = ?`,
      ).get(key, tool_use_id);
      const existing = db.prepare(
        "SELECT 1 FROM workflow_answer_claims WHERE source_event_id = ?",
      ).get(row.id);
      const laterStop = db.prepare(
        `SELECT 1 FROM workflow_events WHERE type = 'turn-stopped' AND pane_key = ? AND ${paneAgentFilter()} AND id > ?`,
      ).get(key, row.id);
      const injecting = db.prepare(
        `SELECT 1 FROM workflow_answer_claims c
         JOIN workflow_events q ON q.id = c.source_event_id
         WHERE q.pane_key = ? AND c.status = 'injecting'`,
      ).get(key);
      if (resolved || existing || laterStop || injecting) return { ok: false, reason: "not-pending" };
      const shapes = questionShapes(payload.questions);
      if (!shapes) return { ok: false, reason: "invalid-answer" };
      const parsed = parseIndexedReply(request.reply, shapes);
      if (!parsed.ok) return { ok: false, reason: "invalid-answer" };
      const mutation_id = insertMutation(db, {
        ts: now.toISOString(),
        kind: "workflow-answer",
        project: row.project,
        target: ref.pane,
        question_event_id: row.id,
        tool_use_id,
        answer_count: parsed.answers.length,
        outcome: "pending",
      });
      db.prepare(
        `INSERT INTO workflow_answer_claims
         (source_event_id, kind, tool_use_id, mutation_id, status, claimed_at)
         VALUES (?, 'structured', ?, ?, 'injecting', ?)`,
      ).run(row.id, tool_use_id, mutation_id, now.toISOString());
      return {
        ok: true,
        claim: {
          question_event_id: row.id,
          tool_use_id,
          kind: "structured",
          project: row.project,
          pane: ref.pane,
          tmux_incarnation: ref.tmuxIncarnation,
          emitter: row.emitter,
          harnessSession: null,
          role: row.role,
          mutation_id,
          question_shapes: shapes,
          answers: parsed.answers,
          text: null,
        },
      };
    }).immediate();
  } catch (e) {
    if (isToolUseIdConstraint(e)) return { ok: false, reason: "not-pending" };
    throw e;
  }
}

export type FreeformClaimResult =
  | { ok: true; claim: AnswerClaim }
  | { ok: false; reason: "not-answerable" | "not-idle" | "not-pending" | "pane-reassigned" | "reply must not start with /" | "length" | "newline" | "control characters" };

export function claimFreeformAnswer(db: Database.Database, request: AnswerRequest, now = new Date()): FreeformClaimResult {
  const text = request.reply;
  if (text.length > LIMITS.freeformReply) return { ok: false, reason: "length" };
  if (text.trimStart().startsWith("/")) return { ok: false, reason: "reply must not start with /" };
  if (text.includes("\n") || text.includes("\r")) return { ok: false, reason: "newline" };
  if (CONTROL_CHARS_RE.test(text)) return { ok: false, reason: "control characters" }; // shared guard, Finding 5
  try {
    return db.transaction((): FreeformClaimResult => {
      const row = db.prepare(
        "SELECT id, project, role, pane, tmux_incarnation, emitter, harness_session FROM workflow_events WHERE id = ? AND type = 'turn-stopped'",
      ).get(request.question_event_id) as {
        id: number; project: string; role: Role; pane: string | null; tmux_incarnation: string | null;
        emitter: string; harness_session: string | null;
      } | undefined;
      // D3: harness_session — not pane/tmux_incarnation — is the freeform claim's identity now.
      // It works identically for a tmux pane or a pane-less native session; a codex-stop row's
      // optional pane metadata (if any) is not consulted here at all.
      if (!row || !row.harness_session) return { ok: false, reason: "not-answerable" };
      // Antigravity freeform delivery types into the pane, so the source conversation must still
      // own that exact (pane, project) — a newer conversation in the same pane never receives it.
      if (row.emitter === "agy-stop") {
        if (!row.pane || !row.tmux_incarnation) return { ok: false, reason: "not-answerable" };
        if (!questionOwnsPane(db, {
          id: row.id, project: row.project,
          ref: { pane: row.pane, tmuxIncarnation: row.tmux_incarnation },
          harnessSession: row.harness_session,
        })) return { ok: false, reason: "pane-reassigned" };
      }
      const laterStart = db.prepare(
        `SELECT 1 FROM workflow_events WHERE type = 'turn-started' AND harness_session = ? AND id > ?`,
      ).get(row.harness_session, row.id);
      if (laterStart) return { ok: false, reason: "not-idle" };
      const existing = db.prepare("SELECT 1 FROM workflow_answer_claims WHERE source_event_id = ?").get(row.id);
      const injecting = db.prepare(
        `SELECT 1 FROM workflow_answer_claims c
         JOIN workflow_events q ON q.id = c.source_event_id
         WHERE q.harness_session = ? AND c.status = 'injecting'`,
      ).get(row.harness_session);
      if (existing || injecting) return { ok: false, reason: "not-pending" };
      const mutation_id = insertMutation(db, {
        ts: now.toISOString(), kind: "workflow-answer", project: row.project,
        target: row.pane ?? row.harness_session, // D6: a pane label when one exists, the session/thread UUID otherwise
        question_event_id: row.id, tool_use_id: null, answer_count: 1, outcome: "pending",
      });
      db.prepare(
        `INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, mutation_id, status, claimed_at)
         VALUES (?, 'freeform', NULL, ?, 'injecting', ?)`,
      ).run(row.id, mutation_id, now.toISOString());
      return {
        ok: true,
        claim: {
          question_event_id: row.id, tool_use_id: null, kind: "freeform", project: row.project,
          pane: row.pane, tmux_incarnation: row.tmux_incarnation, emitter: row.emitter, harnessSession: row.harness_session,
          role: row.role, mutation_id, question_shapes: null, answers: null, text,
        },
      };
    }).immediate();
  } catch (e) {
    if (isToolUseIdConstraint(e)) return { ok: false, reason: "not-pending" };
    throw e;
  }
}

function boundError(error: string | null): string | null {
  if (error === null) return null;
  return error.length > LIMITS.error ? error.slice(0, LIMITS.error) : error;
}

export function finishAnswer(
  db: Database.Database,
  claim: AnswerClaim,
  ok: boolean,
  error: string | null,
  now = new Date(),
): void {
  const bounded = boundError(error);
  db.transaction(() => {
    finishMutation(db, claim.mutation_id, ok, bounded, ok ? "done" : "failed");
    db.prepare(
      "UPDATE workflow_answer_claims SET status = ? WHERE source_event_id = ? AND status = 'injecting'",
    ).run(ok ? "done" : "failed", claim.question_event_id);
    const payload: Record<string, unknown> = {
      question_event_id: claim.question_event_id,
      tool_use_id: claim.tool_use_id,
      kind: claim.kind,
      mutation_id: claim.mutation_id,
      ok,
    };
    if (bounded) payload.error = bounded;
    db.prepare(
      `INSERT INTO workflow_events
       (ts, run_id, project, role, type, source, emitter, payload, delivery)
       VALUES (?, NULL, ?, ?, 'question-answered', 'deterministic', 'jaxos', ?, 'local')`,
    ).run(now.toISOString(), claim.project, claim.role, JSON.stringify(payload));
  }).immediate();
}

export function failAnswerFinalization(db: Database.Database, claim: AnswerClaim): boolean {
  return db.transaction(() => {
    const row = db.prepare(
      "SELECT status FROM workflow_answer_claims WHERE source_event_id = ? AND status = 'injecting'",
    ).get(claim.question_event_id);
    if (!row) return false;
    finishMutation(db, claim.mutation_id, false, FINALIZATION_ERROR, "failed");
    db.prepare(
      "UPDATE workflow_answer_claims SET status = 'failed' WHERE source_event_id = ? AND status = 'injecting'",
    ).run(claim.question_event_id);
    return true;
  }).immediate();
}

export type StalenessCandidate =
  | {
      transport: "tmux"; pane: string; tmuxIncarnation: string; project: string; role: Role;
      reason: "possibly-stuck" | "no-signal"; referenceEventId: number; payload: Record<string, unknown>;
    }
  | {
      transport: "codex"; threadId: string; project: string; role: Role;
      reason: "possibly-stuck" | "no-signal"; referenceEventId: number; payload: Record<string, unknown>;
    };

export type StalenessResult = {
  candidates: StalenessCandidate[];
  nullIncarnation: number;
  checked: number;
  codexSourceOk: boolean;
  tmuxSourceOk: boolean;
};

// Pure staleness math shared by the tmux and codex halves of evaluateStaleness; only the
// transport fields (pane/incarnation vs threadId) differ and are spread on by the caller.
type StaleBody = { reason: "possibly-stuck" | "no-signal"; referenceEventId: number; payload: Record<string, unknown> };

// Verdict on the newest turn-stopped row's capsule: "settled" = no alert and no no-signal
// fallback (done/needs_input/blocked, or a waiting capsule still inside its deadline); a body =
// possibly-stuck; null = capsule_status "unknown" (or anything else) falls through to no-signal.
function capsuleStale(ts: { id: number; ts: string; payload: string }, now: number): StaleBody | "settled" | null {
  const capsule = JSON.parse(ts.payload) as { capsule_status: string; capsule_minutes?: number };
  if (capsule.capsule_status === "done" || capsule.capsule_status === "needs_input" || capsule.capsule_status === "blocked") {
    return "settled"; // no synthetic alert, ever
  }
  if (capsule.capsule_status === "waiting" && typeof capsule.capsule_minutes === "number") {
    const declaredAtMs = Date.parse(ts.ts);
    const n = capsule.capsule_minutes;
    const deadlineMs = declaredAtMs + (n * 60 + Math.max(120, n * 60 * 0.2)) * 1000;
    if (!(now > deadlineMs)) return "settled"; // `!(>)`, not `<=`: a NaN deadline must settle, as the original `if (now > deadlineMs)` did
    return {
      reason: "possibly-stuck", referenceEventId: ts.id,
      payload: { reason: "possibly-stuck", capsule_minutes: n, declared_at: ts.ts, overdue_by_s: Math.round((now - deadlineMs) / 1000), reference_event_id: ts.id },
    };
  }
  return null;
}

// No-signal fallback: the newest agent-sourced row is older than 120 minutes.
function quietStale(last: { id: number; ts: string }, now: number): StaleBody | null {
  const quietForMs = now - Date.parse(last.ts);
  if (!(quietForMs > 120 * 60 * 1000)) return null;
  return {
    reason: "no-signal", referenceEventId: last.id,
    payload: { reason: "no-signal", since: last.ts, quiet_for_s: Math.round(quietForMs / 1000), reference_event_id: last.id },
  };
}

export function evaluateStaleness(
  db: Database.Database, now: number, livePaneIds: Set<string>, liveIncarnation: string | null,
  codex: CodexSnapshot | null = null, tmuxSourceOk = true,
): StalenessResult {
  const candidates: StalenessCandidate[] = [];
  let nullIncarnation = 0;
  let checked = 0;
  if (liveIncarnation !== null) {
    const panes = db.prepare(
      `SELECT DISTINCT pane FROM workflow_events WHERE pane IS NOT NULL AND ${paneAgentFilter()}`,
    ).all() as { pane: string }[];

    for (const { pane } of panes) {
      if (!livePaneIds.has(pane)) continue; // dead — Finding 19

      const latestAgent = db.prepare(
        `SELECT tmux_incarnation, project, role FROM workflow_events WHERE pane = ? AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(pane) as { tmux_incarnation: string | null; project: string; role: Role } | undefined;
      if (!latestAgent) continue;
      if (latestAgent.tmux_incarnation === null) { nullIncarnation += 1; continue; } // Finding 28 — no membership-only fallback
      if (latestAgent.tmux_incarnation !== liveIncarnation) continue; // Finding 3 — reissued pane, wrong incarnation

      // Findings 9/30 — checked counts every live, incarnation-confirmed pane, whether or not
      // it goes on to produce a candidate below (a healthy pane is still "checked").
      checked += 1;

      const { project, role } = latestAgent;
      const key = paneKey(pane, liveIncarnation);
      // Rule A (§4.4) + Spec B §4.1 (migration 5): both reference-state lookups are agent-sourced
      // AND keyed on this exact pane_key — a same-pane row from an EXPIRED incarnation must never
      // supersede or invalidate the live agent's own state (Finding 1; round 3 finding: this pair
      // used to be pane-only, which could pair a live incarnation with a stale turn-stopped).
      const ts = db.prepare(
        `SELECT id, ts, payload FROM workflow_events WHERE pane_key = ? AND type = 'turn-stopped' AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(key) as { id: number; ts: string; payload: string } | undefined;
      const tst = db.prepare(
        `SELECT id, ts FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(key) as { id: number; ts: string } | undefined;

      const supersededByLaterStart = tst && (!ts || tst.id > ts.id);
      if (!supersededByLaterStart && ts) {
        const verdict = capsuleStale(ts, now);
        if (verdict) {
          if (verdict !== "settled") {
            candidates.push({ transport: "tmux", pane, tmuxIncarnation: liveIncarnation, project, role, ...verdict });
          }
          continue;
        }
        // capsule_status === "unknown" — falls through to the no-signal fallback below
      }

      // No-signal fallback: last agent-sourced row for this pane_key.
      const last = db.prepare(
        `SELECT id, ts FROM workflow_events WHERE pane_key = ? AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(key) as { id: number; ts: string };
      const quiet = quietStale(last, now);
      if (quiet) candidates.push({ transport: "tmux", pane, tmuxIncarnation: liveIncarnation, project, role, ...quiet });
    }
  }

  // Native Codex staleness: exact-session identity against the live snapshot. An
  // unavailable source skips ONLY this source. An unloaded/systemError/unknown thread, or a failed
  // runtime query, can never become a "possibly stuck" alert; a working (active) thread is not idle.
  const codexSourceOk = codex?.ok === true;
  if (codexSourceOk) {
    const byId = new Map(codex.threads.map((t) => [t.threadId, t]));
    const sessions = db.prepare(
      `SELECT harness_session AS session, project, role, MAX(ts) AS lastTs
       FROM workflow_events
       WHERE emitter IN ('codex-stop','codex-permission','codex-userprompt') AND harness_session IS NOT NULL
       GROUP BY harness_session, project ORDER BY lastTs DESC`,
    ).all() as { session: string; project: string; role: Role; lastTs: string }[];
    for (const row of sessions) {
      const thread = byId.get(row.session);
      if (!thread || thread.status !== "idle") continue; // unloaded/busy/failed — never stuck
      const { pendingAttention, runInFlight } = codexCurrentCorrelation(db, row.project, row.session);
      if (pendingAttention || runInFlight) continue; // current-session evidence outranks the capsule
      const ts = db.prepare(
        "SELECT id, ts, payload FROM workflow_events WHERE harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop' ORDER BY id DESC LIMIT 1",
      ).get(row.session) as { id: number; ts: string; payload: string } | undefined;
      const tst = db.prepare(
        "SELECT id FROM workflow_events WHERE harness_session = ? AND type = 'turn-started' AND emitter = 'codex-userprompt' ORDER BY id DESC LIMIT 1",
      ).get(row.session) as { id: number } | undefined;
      const supersededByLaterStart = tst && (!ts || tst.id > ts.id);
      if (!supersededByLaterStart && ts) {
        const verdict = capsuleStale(ts, now);
        if (verdict) {
          if (verdict !== "settled") {
            candidates.push({ transport: "codex", threadId: row.session, project: row.project, role: row.role, ...verdict });
          }
          continue;
        }
      }
      const last = db.prepare(
        `SELECT id, ts FROM workflow_events
         WHERE harness_session = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
         ORDER BY id DESC LIMIT 1`,
      ).get(row.session) as { id: number; ts: string };
      const quiet = quietStale(last, now);
      if (quiet) candidates.push({ transport: "codex", threadId: row.session, project: row.project, role: row.role, ...quiet });
    }
  }
  return { candidates, nullIncarnation, checked, codexSourceOk, tmuxSourceOk };
}

export function maybeInsertStalenessAlert(db: Database.Database, c: StalenessCandidate, now: number): boolean {
  return db.transaction(() => {
    if (!getAfkEnabled(db)) return false; // condition 1

    if (c.transport === "codex") {
      // Native: exact thread identity — a different session's alert or reference can never
      // suppress or revalidate this one. (No pane-scoped pending-question suppression applies:
      // native Codex has no structured AskUserQuestion events.)
      if (c.reason === "no-signal") {
        const stillLast = db.prepare(
          `SELECT id FROM workflow_events
           WHERE harness_session = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
           ORDER BY id DESC LIMIT 1`,
        ).get(c.threadId) as { id: number } | undefined;
        if (!stillLast || stillLast.id !== c.referenceEventId) return false;
      } else {
        const stillTs = db.prepare(
          "SELECT id FROM workflow_events WHERE harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop' ORDER BY id DESC LIMIT 1",
        ).get(c.threadId) as { id: number } | undefined;
        if (!stillTs || stillTs.id !== c.referenceEventId) return false;
        const laterStart = db.prepare(
          "SELECT 1 FROM workflow_events WHERE harness_session = ? AND type = 'turn-started' AND emitter = 'codex-userprompt' AND id > ? LIMIT 1",
        ).get(c.threadId, c.referenceEventId);
        if (laterStart) return false;
      }
      const already = db.prepare(
        `SELECT payload FROM workflow_events WHERE harness_session = ? AND emitter = 'jaxos' AND type = 'attention-needed'
           AND json_extract(payload, '$.reason') = ?
         ORDER BY id DESC LIMIT 1`,
      ).get(c.threadId, c.reason) as { payload: string } | undefined;
      if (already) {
        const p = JSON.parse(already.payload) as { reference_event_id?: number };
        if (p.reference_event_id === c.referenceEventId) return false;
      }
      insertEvent(db, {
        run_id: null, type: "attention-needed", emitter: "jaxos", source: "deterministic",
        role: c.role, project: c.project, harness_session: c.threadId,
        payload: c.payload,
      });
      return true;
    }

    // tmux (legacy): pane_key-scoped conditions and dedup, unchanged.
    const ref: PaneRef = { pane: c.pane, tmuxIncarnation: c.tmuxIncarnation };
    if (hasPendingQuestion(db, ref)) return false; // condition 2 (§4.5's widened definition)
    const key = paneKey(ref.pane, ref.tmuxIncarnation);

    // condition 3 — revalidate referenceEventId inside this transaction (Finding 46), keyed on
    // pane_key per Spec B §4.1, migration 5 (round 3 finding: this used to be pane-only).
    if (c.reason === "no-signal") {
      const stillLast = db.prepare(
        `SELECT id FROM workflow_events WHERE pane_key = ? AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(key) as { id: number } | undefined;
      if (!stillLast || stillLast.id !== c.referenceEventId) return false;
    } else {
      // Rule A (§4.4): revalidation reads only agent-sourced rows too — same invariant as
      // evaluateStaleness above, and for the same reason (Finding 1).
      const stillTs = db.prepare(
        `SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'turn-stopped' AND ${paneAgentFilter()} ORDER BY id DESC LIMIT 1`,
      ).get(key) as { id: number } | undefined;
      if (!stillTs || stillTs.id !== c.referenceEventId) return false;
      const laterStart = db.prepare(
        `SELECT 1 FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND ${paneAgentFilter()} AND id > ? LIMIT 1`,
      ).get(key, c.referenceEventId);
      if (laterStart) return false;
    }

    // condition 4 — dedup against the single most recent jaxos-sourced attention-needed row for
    // this exact pane_key and reason (spec 4.4.3 condition 4; Spec B §4.1 adds the incarnation
    // scoping — an old incarnation's dedup row must never suppress a new one's).
    const already = db.prepare(
      `SELECT payload FROM workflow_events WHERE pane_key = ? AND emitter = 'jaxos' AND type = 'attention-needed'
         AND json_extract(payload, '$.reason') = ?
       ORDER BY id DESC LIMIT 1`,
    ).get(key, c.reason) as { payload: string } | undefined;
    if (already) {
      const p = JSON.parse(already.payload) as { reference_event_id?: number };
      if (p.reference_event_id === c.referenceEventId) return false;
    }

    insertEvent(db, {
      run_id: null, type: "attention-needed", emitter: "jaxos", source: "deterministic",
      role: c.role, project: c.project, pane: c.pane, tmux_incarnation: c.tmuxIncarnation,
      payload: c.payload,
    });
    return true;
  }).immediate();
}

export function abandonInjectingAnswers(db: Database.Database): number {
  return db.transaction(() => {
    const rows = db.prepare(
      "SELECT source_event_id, mutation_id FROM workflow_answer_claims WHERE status = 'injecting'",
    ).all() as { source_event_id: number; mutation_id: number }[];
    for (const row of rows) {
      finishMutation(db, row.mutation_id, false, RECOVERY_ERROR, "abandoned");
      db.prepare("UPDATE workflow_answer_claims SET status = 'abandoned' WHERE source_event_id = ?").run(row.source_event_id);
    }
    return rows.length;
  }).immediate();
}

// ── Mission Control v2 (Spec B) hub reads — §7.1b/§4.1/§4.4/§7.4 ──────────────────────────
//
// Every query below that needs one specific pane's identity binds the generated pane_key column
// (migration 5, Task 2) via paneKey(pane, tmuxIncarnation) — never pane alone, and never pane +
// tmux_incarnation as two separate ANDed predicates either, for consistency with every other
// per-pane query in this file (see Task 2's design note and spec §4.1).
//
// Every PANE-derived read filters with paneAgentFilter(): jaxos audit rows are never activity, and
// a Codex event's optional pane metadata is never authority for a Claude pane (spec §3) — so a
// stored pane-carrying codex row cannot open/close a Claude turn, change its capsule or ownership,
// or resolve its question. Project-level reads (countFreshEvents, getHubMembership, activeRunFor,
// newestEventTs) stay jaxos-only: a native Codex session must still keep its project visible.
// getProjectTimeline filters nothing, so synthetic rows render once a project is already a member
// on its own merits (§7.1b).

export type LiveSnapshot = {
  paneIds: Set<string>; incarnation: string | null; paneCommands: Map<string, string>;
  // Optional pane death fact from the same tmux snapshot; absent on legacy fixtures.
  paneDead?: Map<string, boolean>;
  // Optional native title observations from the same tmux snapshot; absent on legacy fixtures.
  codexTerminals?: CodexTerminalObservation[];
};

export type Capsule = { status: string; minutes: number | null; declaredAt: string; eventId: number; mergeAsk: number | null; question: string | null; answerable?: boolean; mergeBranch?: string; mergeTarget?: string };

export type PendingQuestion = {
  eventId: number;
  pane: string;
  tmuxIncarnation: string;
  payload: Record<string, unknown>;
};

// Session-runtime-label fix: the pane's own harness, for display — never the project-level
// `builder` field from status.md, which names the project's assigned BUILD runtime and can
// legitimately differ from whoever's sitting in this tmux pane (e.g. a Claude tech-lead pane
// on a project whose builder is codex). Prefix-based rather than a hardcoded "claude" literal:
// paneAgentFilter already restricts pane-carrying rows to claude-* emitters (spec §3), so this
// self-corrects if that invariant ever changes, and reads "unknown" for a session-registration-
// only pane with no event row at all (getProjectPanes' own sessionRows fallback).
export type PaneRuntime = "claude" | "codex" | "agy" | "unknown";

export function runtimeFromEmitter(emitter: string | undefined): PaneRuntime {
  if (emitter?.startsWith("claude-")) return "claude";
  if (emitter?.startsWith("codex-")) return "codex";
  if (emitter?.startsWith("agy-")) return "agy";
  return "unknown";
}

export type HubPane = {
  pane: string;
  tmuxIncarnation: string;
  session: string | null;
  role: "lead" | "adhoc" | null;
  live: boolean;
  working: boolean;
  capsule: Capsule | null;
  pendingQuestion: PendingQuestion | null;
  lastEventTs: string;
  subagentCount: number;
  runtime: PaneRuntime;
  // Session cards: the agent session (Claude `session_id`, stored as harness_session) this pane
  // currently hosts for THIS project — the newest agent row on the pane_key that recorded one. null
  // when nothing on the pane has recorded a session yet (a registration-only pane). The tmux
  // session/pane above is only WHERE the agent runs; this is WHO it is. Optional so fixtures that
  // predate session cards need no change.
  harnessSession?: string | null;
  // The recorded agent session of the rows behind `capsule` and `pendingQuestion` (null when the
  // row recorded none). A session card keeps a capsule/question only when it was raised by the
  // session the card is for — never one left behind on the pane by a previous session.
  capsuleSession?: string | null;
  questionSession?: string | null;
  // Whether `pendingQuestion` can still be answered: false once another conversation owns this
  // exact pane (any project). Computed with the answer route's own check (questionOwnsPane).
  // Absent when there is no pending question (and on fixtures predating it).
  questionAnswerable?: boolean;
};

// A native Codex session row — NEVER a fabricated pane or incarnation. Membership is
// derived from validated Codex agent events plus the live runtime snapshot; the runtime is the
// liveness source. `working`/`attention` are live-runtime facts; `pendingAttention`/`runInFlight`
// are the current-session correlation used when the runtime is idle. `sourceOk` records whether
// the runtime snapshot was available at all — a missing source is a warning, never an empty
// healthy hub.
export type HubCodexSession = {
  threadId: string;
  status: string;
  activeFlags: string[];
  sourceOk: boolean;
  working: boolean;
  attention: boolean;
  pendingAttention: boolean;
  runInFlight: boolean;
  capsule: Capsule | null;
  lastEventTs: string | null;
  subagentCount: number;
  // A PROVEN existing physical terminal (M3b correction). Absent means no terminal action; this is
  // a view of an observed pane, never a fabricated seat or a transport reclassification.
  terminal?: CodexTerminal;
};

export type HubCodexSource = "ok" | "failed" | "truncated" | "absent";
// tmux is a separate liveness source from Codex: a genuine listLivePanes failure is a visible
// source warning, never a quiet healthy zero-agents hub (C4).
export type HubTmuxSource = "ok" | "failed";

export type HubTimelineEvent = {
  id: number;
  ts: string;
  type: string;
  pane: string | null;
  role: string | null;
  emitter: string;
  payload: unknown;
};

export type HubActiveRun = {
  runId: string;
  startedAt: string | null;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  count: number;
  lastStep: string | null;
  // Provenance only for a run a session owns in ANOTHER project: the project the child
  // actually targets. Absent for a local run, so old fixtures/envelopes parse unchanged.
  destinationProject?: string;
  // The run's unlinked ownership could not be proven because the transport that could hold its
  // caller seat failed or the match is ambiguous (M1 review F2/F6). Derived per poll, never stored.
  ownershipUnknown?: boolean;
};

// A light per-run summary for the Sessions card — every in-flight run as its own line, unlike
// HubActiveRun (the single newest one, with `count`/`lastStep` for that one summary line only).
export type HubActiveRunSummary = {
  runId: string;
  role: Role;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  startedAt: string | null;
  destinationProject?: string;
  ownershipUnknown?: boolean;
};

export type HubLastRun = {
  runId: string;
  role: Role;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  finishedAt: string | null;
  outcome: string | null;
  contractStatus: ContractStatus;
  stage: Stage | null;
  diagnostic: string | null;
  headSha: string | null;
  // Round-3 F1: re-validated defensively (own inline 0..999 bound) since a stored row
  // can predate this feature or bypass ingress (raw insertEvent in tests) -- same
  // defensive posture contractStatus/stage already use.
  findings: { high: number; medium: number; low: number } | null;
  runtimeModel: string | null;
  profileName: string | null; // builder-only (Decision 17)
  reportRel: string | null;
  targetRel: string | null;
  // Phase 2 (spec Decision 9, round-3 F3): the build's own --verify/--build, read straight off
  // its run-started payload (already ingress-validated, LIMITS.verify/build), builder + kind
  // build only — the merge form's --checks prefill. Never a guess.
  verifyCommand: string | null;
  buildCommand: string | null;
  // Present only when the finished run belongs to a session in ANOTHER project: the project the
  // child actually targeted. The report/target rel fields were resolved against that destination.
  destinationProject?: string;
  // The result's unlinked ownership could not be proven (failed script/Codex source or ambiguous
  // match); rendered as an ownership-source warning, never as a confident ownerless result.
  ownershipUnknown?: boolean;
};

// The session card's stage/branch/Now inputs (spec §7.5): the newest owned run drives the first
// two, the newest FINISHED owned run's summary is Now — whatever its outcome (a cancelled run's
// summary says what happened). Not a status.md read: a session's own runs, never the last writer.
export type HubSessionStatus = {
  latestKind: (typeof RUN_KINDS)[number] | null;
  latestTarget: string | null;
  lastSummary: string | null;
};

// Session cards (one card per open agent session). Everything a card shows about its own work —
// activity, runs, last result — is selected by the recorded agent session id, never by recency or
// by the pane that happens to be live: hook rows carry it as harness_session, and a jaxflow run
// carries it as caller_session (normalized into the same column by insertEvent); a run-finished
// row reaches its session through run_id.
export type HubScopedActivity = {
  timeline: HubTimelineEvent[];
  activeRun: HubActiveRun | null;
  activeRuns: HubActiveRunSummary[];
  lastRun: HubLastRun | null;
  heartbeat: number[];
  lastAction: { tool: string; ts: string } | null;
  newestEventTs: string | null;
  // Session scopes only (null for unlinked, an unidentified seat, or a session owning no runs).
  status: HubSessionStatus | null;
};

// One open agent session of a project. `sessionId` is the agent session; null only for a live
// Claude pane that has not recorded one yet (it still is an open session, but owns no runs).
// `panes` are the live tmux panes hosting it (empty for a native Codex thread) — location only.
export type HubSessionSeat = {
  sessionId: string | null;
  transport: "tmux" | "codex";
  panes: PaneRef[];
  // Display name from the runtime registry (spec §9); null when the source has none.
  name: string | null;
  activity: HubScopedActivity;
};

// Present whenever a project has an open session (or unlinked work still in flight). `unlinked`
// holds every run whose session is not one of the open seats (dashboard dispatches, runs from a
// session that has since closed, legacy runs with no caller session); it is never folded into a
// session card.
export type HubSessionSplit = {
  seats: HubSessionSeat[];
  unlinked: HubScopedActivity;
  // The project's last finished run when its owner is not an open seat (spec §6, group footer):
  // project-wide today's hide rule, never the scoped one.
  unownedLastRun: HubLastRun | null;
  // True when an agent source that could hold a run's caller seat failed or was ambiguous, so the
  // unlinked presentation must say "ownership unknown" instead of a confident no-session finding.
  unlinkedOwnershipUnknown?: boolean;
};

export type HubProject = {
  panes: HubPane[];
  codexSessions: HubCodexSession[];
  codexUntracked: boolean;
  pendingQuestion: PendingQuestion | null;
  freshnessCount: number;
  newestEventTs: string | null;
  timeline: HubTimelineEvent[];
  activeRun?: HubActiveRun | null;
  activeRuns: HubActiveRunSummary[];
  lastRun?: HubLastRun | null;
  loopSummary?: LoopSummary | null;
  heartbeat: number[];
  lastAction: { tool: string; ts: string } | null;
  split?: HubSessionSplit;
};

export type HubEnvelopeData = {
  byProject: Record<string, HubProject>; historicalTruncated: boolean; codexSource: HubCodexSource; tmuxSource: HubTmuxSource;
  prefs: Record<string, ProjectPrefs>;
  settings: { archiveAfterDays: number };
};

const HUB_WINDOW_MS = 30 * 24 * 60 * 60 * 1000; // 30 days, §7.1b
const HISTORICAL_CAP = 50; // §7.1b

// working = an open turn AND the pane is live in the CURRENT tmux snapshot with a matching
// incarnation (Rule A, §4.1). A pane reused under a new incarnation, or absent from the
// snapshot, is never "working" — it resolves to idle.
//
// an old Claude open turn on a pane whose CURRENT process is positively Codex must
// not keep the project "working" indefinitely — that turn belongs to the previous occupant. A
// generic shell/unknown command is NOT proof of a runtime switch: uncertainty is flagged (the
// open turn keeps its working claim) rather than assigning a different session by cwd.
export function isWorking(db: Database.Database, ref: PaneRef, live: LiveSnapshot): boolean {
  if (!live.paneIds.has(ref.pane) || live.incarnation !== ref.tmuxIncarnation) return false;
  const started = db
    .prepare(
      `SELECT id, emitter FROM workflow_events
       WHERE pane_key = ? AND type = 'turn-started' AND ${paneAgentFilter()}
       ORDER BY id DESC LIMIT 1`,
    )
    .get(paneKey(ref.pane, ref.tmuxIncarnation)) as { id: number; emitter: string } | undefined;
  if (!started) return false;
  const stopped = db
    .prepare(
      `SELECT 1 FROM workflow_events
       WHERE pane_key = ? AND type = 'turn-stopped' AND ${paneAgentFilter()} AND id > ?
       LIMIT 1`,
    )
    .get(paneKey(ref.pane, ref.tmuxIncarnation), started.id);
  if (stopped) return false;
  const paneCmd = live.paneCommands.get(ref.pane) ?? "";
  if (started.emitter === "claude-userprompt" && (isCodexCommand(paneCmd) || isAgyCommand(paneCmd))) return false;
  // Antigravity: a positively claude/codex command proves the pane switched runtimes. A generic
  // shell (bash/zsh) is NOT proof — the open agy turn keeps its working claim.
  if (started.emitter === "agy-userprompt" && (isCodexCommand(paneCmd) || isClaudeCommand(paneCmd))) return false;
  return true;
}

// Events for `project` newer than its status.md mtime, excluding emitter='jaxos' (§4.4). The
// caller supplies the mtime — this module never touches the filesystem (house rule 2).
export function countFreshEvents(db: Database.Database, project: string, statusMtime: string): number {
  const row = db
    .prepare("SELECT COUNT(*) AS c FROM workflow_events WHERE project = ? AND emitter != 'jaxos' AND ts > ?")
    .get(project, statusMtime) as { c: number };
  return row.c;
}

// merge-ask spec §4: the last non-empty trimmed line that CONTAINS a "?" anywhere, searched
// from the end — not "ends with", which is rung 6's own narrower heuristic (a trailing_question
// row's last line ends in "?" by construction, so it trivially also "contains" one; a rung-7
// row's often doesn't, which is exactly why it fell through to Jev). Falls back to the last
// non-empty trimmed line verbatim when no line contains "?". Capped at LIMITS.capsuleExcerpt,
// the existing bound for this same kind of on-card excerpt.
function deriveQuestion(messageTail: string | undefined): string | null {
  if (!messageTail) return null;
  const lines = messageTail.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  if (lines.length === 0) return null;
  let line: string | undefined;
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].includes("?")) { line = lines[i]; break; }
  }
  line ??= lines[lines.length - 1];
  return line.length > LIMITS.capsuleExcerpt ? line.slice(0, LIMITS.capsuleExcerpt) : line;
}

// A successfully answered ask is closed: the card must stop offering its buttons before the next
// turn-started lands (a second click would only race the poll and get not-idle). A failed answer
// (ok:false) leaves the ask open.
function isAnswered(db: Database.Database, eventId: number): boolean {
  return db.prepare(
    `SELECT 1 FROM workflow_events WHERE type = 'question-answered'
       AND json_extract(payload, '$.ok') = 1 AND json_extract(payload, '$.question_event_id') = ? LIMIT 1`,
  ).get(eventId) !== undefined;
}

// Merge question contract: branch/target ride the capsule only for the hook's own merge_ask 1.
// merge_head_sha is audit evidence and is deliberately NOT exposed here.
function mergeFields(p: { merge_ask?: number; merge_branch?: string; merge_target?: string }): { mergeBranch?: string; mergeTarget?: string } {
  return p.merge_ask === 1 && typeof p.merge_branch === "string" && typeof p.merge_target === "string"
    ? { mergeBranch: p.merge_branch, mergeTarget: p.merge_target }
    : {};
}

// The Capsule both lastCapsule (claude pane) and lastCodexCapsule (native codex) read off the same
// payload keys; `answerable` is decided by the caller (D4).
function capsuleFrom(
  status: string,
  p: { capsule_minutes?: number; merge_ask?: number; message_tail?: string; merge_branch?: string; merge_target?: string },
  row: { id: number; ts: string },
  answerable: boolean,
): Capsule {
  return {
    status,
    minutes: typeof p.capsule_minutes === "number" ? p.capsule_minutes : null,
    declaredAt: row.ts,
    eventId: row.id, // Phase 2 Decision 2: the free-text answer's event_id
    mergeAsk: typeof p.merge_ask === "number" ? p.merge_ask : null,
    question: deriveQuestion(p.message_tail),
    answerable,
    ...mergeFields(p),
  };
}

// project-scoped (Finding 1): a pane_key persists across a project switch, so a pane_key-only
// query here would surface the OTHER project's latest turn-stopped capsule on this project's row
// once the pane moves on. `project` is always the project currently being enumerated by
// getProjectPanes, never "whatever this pane_key's current project is".
function lastCapsule(
  db: Database.Database, ref: PaneRef, project: string, isCurrentProject: boolean, live: LiveSnapshot,
  isAlive: typeof isAnswerWatcherAlive = isAnswerWatcherAlive,
): Capsule | null {
  const key = paneKey(ref.pane, ref.tmuxIncarnation);
  const row = db
    .prepare(
      `SELECT id, ts, emitter, harness_session, payload FROM workflow_events
       WHERE pane_key = ? AND project = ? AND type = 'turn-stopped' AND ${paneAgentFilter()}
       ORDER BY id DESC LIMIT 1`,
    )
    .get(key, project) as
      { id: number; ts: string; emitter: string; harness_session: string | null; payload: string | null } | undefined;
  if (!row || !row.payload || isAnswered(db, row.id)) return null;
  try {
    const p = JSON.parse(row.payload) as {
      capsule_status?: string; capsule_minutes?: number; capsule_rule?: string;
      merge_ask?: number; message_tail?: string; merge_branch?: string; merge_target?: string;
    };
    if (!p.capsule_status) return null;
    // Antigravity has no blocking .armed watcher: answerability is the source conversation still
    // owning the exact (pane, project) AND that pane being live, non-dead and running agy.
    const isAgy = row.emitter === "agy-stop";
    const agyAnswerable = isAgy && row.harness_session !== null
      && live.incarnation === ref.tmuxIncarnation
      && live.paneDead?.get(ref.pane) !== true
      && isAgyCommand(live.paneCommands.get(ref.pane) ?? "")
      && questionOwnsPane(db, { id: row.id, project, ref, harnessSession: row.harness_session });
    if ((p.capsule_status === "needs_input" || p.capsule_status === "blocked") &&
        (p.capsule_rule === "classified" || p.capsule_rule === "trailing_question" || p.capsule_rule === "merge-question")) {
      const progressedTurn = db.prepare(`
        SELECT 1 FROM workflow_events
        WHERE project = ? AND pane_key = ? AND type = 'turn-started'
          AND ${paneAgentFilter()} AND id > ? LIMIT 1
      `).get(project, key, row.id);
      if (progressedTurn) return null;

      // A pane capsule is Claude-only now (codex rows are excluded above), so the run pairing is
      // the Claude caller — a UUID-shaped Claude session must never pair with a codex-dispatched run.
      const caller = row.emitter === "claude-stop" ? "claude" : row.emitter === "agy-stop" ? "agy" : null;
      if (isCurrentProject && row.harness_session && caller) {
        const run = db.prepare(`
          SELECT r.ts, EXISTS (
            SELECT 1 FROM workflow_events f
            WHERE f.type = 'run-finished' AND f.run_id = r.run_id
          ) AS finished
          FROM workflow_events r
          WHERE r.project = ? AND r.harness_session = ?
            AND r.type = 'run-started' AND r.run_id IS NOT NULL AND r.id > ?
            AND json_extract(r.payload, '$.caller') = ?
          ORDER BY finished ASC, r.id DESC LIMIT 1
        `).get(project, row.harness_session, row.id, caller) as
          { ts: string; finished: number } | undefined;
        if (run) return run.finished ? null : {
          status: "waiting", minutes: null, declaredAt: run.ts, eventId: row.id, mergeAsk: null, question: null,
          answerable: isAgy ? agyAnswerable : true,
        };
      }
    }
    // D4: liveness, not a capsule_rule branch — every needs_input/blocked status gets it,
    // whichever rung set it. done/waiting (above) and codex-stop (lastCodexCapsule) never call it.
    const answerable = (p.capsule_status === "needs_input" || p.capsule_status === "blocked")
      ? isAgy ? agyAnswerable : row.harness_session !== null && isAlive(row.harness_session, row.id)
      : true;
    return capsuleFrom(p.capsule_status, p, row, answerable);
  } catch {
    return null;
  }
}

// Selects the pending question ROW itself — not "is any question pending, then take the newest
// question" (Finding 5 of the cold review: those are different questions when an older question
// is still pending and a newer one has already resolved; the two-query form returned the newer,
// non-pending one). Same predicates as hasPendingQuestion (pending/delivered delivery, no
// matching question-resolved, no answer claim, no later turn-stopped), applied in one query and
// scoped to pane_key throughout — so this function no longer calls hasPendingQuestion at all.
// project-scoped throughout, including both correlated subqueries (Finding 1) — same reasoning
// as lastCapsule above: a pane_key-only lookup would surface another project's pending question
// (or let another project's turn-stopped/question-resolved wrongly close out this project's own
// question) once the pane has moved on to it.
function pendingQuestionFor(db: Database.Database, ref: PaneRef, project: string): PendingQuestion | null {
  const row = db
    .prepare(
      `SELECT q.id, q.payload FROM workflow_events q
       WHERE q.pane_key = ? AND q.project = ? AND q.type = 'question' AND q.delivery IN ('pending', 'delivered')
         AND NOT EXISTS (
           SELECT 1 FROM workflow_events r
           WHERE r.type = 'question-resolved' AND r.pane_key = q.pane_key AND r.project = q.project
             AND json_extract(r.payload, '$.tool_use_id') = json_extract(q.payload, '$.tool_use_id'))
         AND NOT EXISTS (
           SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = q.id)
         AND NOT EXISTS (
           SELECT 1 FROM workflow_events t
           WHERE t.type = 'turn-stopped' AND t.pane_key = q.pane_key AND t.project = q.project AND t.id > q.id
             AND ${paneAgentFilter("t.")})
       ORDER BY q.id DESC LIMIT 1`,
    )
    .get(paneKey(ref.pane, ref.tmuxIncarnation), project) as { id: number; payload: string | null } | undefined;
  if (!row) return null;
  // malformed payload degrades to {} — surface the question with an empty body rather than dropping it
  const payload = parseStoredPayload(row.payload);
  return { eventId: row.id, pane: ref.pane, tmuxIncarnation: ref.tmuxIncarnation, payload };
}

// Resolves the CURRENT project for each live pane_key. The workflow_sessions upsert
// (ON CONFLICT(pane, tmux_incarnation) DO UPDATE SET ... project = excluded.project) keeps
// exactly one row per pane_key holding its latest project, which is what "current" means here —
// unlike a plain `SELECT DISTINCT project FROM workflow_events WHERE pane_key IN (...)`, which
// admits EVERY project that pane_key ever emitted an event for. The hook derives project from
// cwd per event (scripts/jaxflow_hook.py:317-327), so the same pane identity can legitimately
// switch projects without a tmux restart; once it does, the project it left behind must stop
// reading live (cold review Finding 2). Falls back to the latest agent-sourced event's project
// only when no session row exists yet — the hook posts the session registration BEFORE the event
// (scripts/jaxflow_hook.py:317-327), so a successful session POST followed by a failed event POST
// can leave a live pane with no session row at all (Finding 4, still handled here as the
// fallback path).
//
// Reconciled by recency (Finding 2 of the branch review): session registration is itself
// best-effort, so a pane can emit a successful project-B event while an earlier project-A session
// row is still sitting there un-updated. Whichever of the two is NEWER (session's registered_at
// vs. the latest agent event's ts) wins; the session row wins only the tie / no-event case, same
// as before.
function getCurrentProjectByPaneKey(db: Database.Database, live: LiveSnapshot): Map<string, string> {
  const map = new Map<string, string>();
  if (live.incarnation === null || live.paneIds.size === 0) return map;
  const incarnation = live.incarnation; // narrow once outside the closures below
  // ponytail: a plain per-key loop, not a window function — bounded by the handful of live panes,
  // same style as every other "latest row for this pane_key" query in this file (lastCapsule,
  // pendingQuestionFor).
  for (const pane of live.paneIds) {
    const key = paneKey(pane, incarnation);
    const project = currentProjectOfPaneKey(db, key);
    if (project !== null) map.set(key, project);
  }
  return map;
}

// The reconciled current project of ONE pane_key (spec §8.1 condition 3) — the same rule the hub
// uses to decide which project a pane is live for. Session registration and the latest agent event
// are both best-effort: whichever is newer wins, and the session row wins the tie / no-event case.
function currentProjectOfPaneKey(db: Database.Database, key: string): string | null {
  const session = db
    .prepare("SELECT project, registered_at AS registeredAt FROM workflow_sessions WHERE pane_key = ?")
    .get(key) as { project: string; registeredAt: string } | undefined;
  const eventRow = db
    .prepare(
      `SELECT project, ts FROM workflow_events
       WHERE pane_key = ? AND ${paneAgentFilter()}
       ORDER BY id DESC LIMIT 1`,
    )
    .get(key) as { project: string; ts: string } | undefined;
  // ISO-8601 timestamps (both from now.toISOString()) sort correctly under string comparison.
  if (session && eventRow) return eventRow.ts > session.registeredAt ? eventRow.project : session.project;
  return session?.project ?? eventRow?.project ?? null;
}

// Whether the conversation that asked a pane question still owns that exact pane (pane + tmux
// incarnation, i.e. pane_key) — across EVERY project, since the same pane can move to another
// repo and start a new conversation there (spec §8.1). Owned only when:
//  - the newest agent row on the pane_key, in any project, was recorded by the asking session
//    (a newer row from another session, or one that recorded none, means the pane has moved on —
//    fail closed: unprovable is not owned), and
//  - the pane's current project is still the question's project (a later re-registration to
//    another project makes that project current; spec condition 2 is implied by this).
// A question that recorded no session (rows older than session tracking) keeps the previous
// behaviour: answerable. Used by BOTH claimAnswer and the hub's answerability flag.
export function questionOwnsPane(
  db: Database.Database,
  q: { id: number; project: string; ref: PaneRef; harnessSession: string | null },
): boolean {
  if (q.harnessSession === null) return true;
  const key = paneKey(q.ref.pane, q.ref.tmuxIncarnation);
  const newest = db.prepare(
    `SELECT harness_session FROM workflow_events
     WHERE pane_key = ? AND ${paneAgentFilter()}
     ORDER BY id DESC LIMIT 1`,
  ).get(key) as { harness_session: string | null } | undefined;
  if (!newest || newest.harness_session !== q.harnessSession) return false;
  return currentProjectOfPaneKey(db, key) === q.project;
}

// Membership (§7.1b): every project with a live pane, OR an agent-sourced event in the last 30
// days. Live projects are NEVER capped. Non-live ("historical") projects cap at 50, newest
// activity first, with `historicalTruncated` reported rather than implied completeness.
export function getHubMembership(
  db: Database.Database,
  live: LiveSnapshot,
  now: number,
): { projects: string[]; historicalTruncated: boolean } {
  const liveProjects = new Set(getCurrentProjectByPaneKey(db, live).values());

  const windowStart = new Date(now - HUB_WINDOW_MS).toISOString();
  const historicalRows = db
    .prepare(
      `SELECT project, MAX(ts) AS newest FROM workflow_events
       WHERE emitter != 'jaxos' AND ts > ?
       GROUP BY project ORDER BY newest DESC`,
    )
    .all(windowStart) as { project: string; newest: string }[];

  const historical = historicalRows.filter((r) => !liveProjects.has(r.project));
  const historicalTruncated = historical.length > HISTORICAL_CAP;
  const projects = [...liveProjects, ...historical.slice(0, HISTORICAL_CAP).map((r) => r.project)];
  return { projects, historicalTruncated };
}

// Every (pane, tmux_incarnation) pair that has produced an agent-sourced event for `project`,
// newest activity first, joined against workflow_sessions for session/role and against the
// current live snapshot for liveness/working.
export function getProjectPanes(
  db: Database.Database, project: string, live: LiveSnapshot, nowMs: number = Date.now(),
  isAlive: typeof isAnswerWatcherAlive = isAnswerWatcherAlive,
): HubPane[] {
  // `emitter` rides along as a bare column next to MAX(ts): SQLite's documented min()/max()
  // extension resolves it from the SAME row as each group's max ts, so this is the pane's
  // LATEST emitter, not an arbitrary one from the group (verified against better-sqlite3).
  const rows = db
    .prepare(
      `SELECT pane, tmux_incarnation AS tmuxIncarnation, MAX(ts) AS lastEventTs, emitter
       FROM workflow_events
       WHERE project = ? AND pane IS NOT NULL AND tmux_incarnation IS NOT NULL AND ${paneAgentFilter()}
       GROUP BY pane, tmux_incarnation
       ORDER BY lastEventTs DESC`,
    )
    .all(project) as { pane: string; tmuxIncarnation: string; lastEventTs: string; emitter: string }[];

  // Finding 4 (cold review): a session can be registered with no event row yet — the hook posts
  // the session before the event, and the event POST can fail (scripts/jaxflow_hook.py:317-327).
  // Union session registrations for this project too, so that pane is still enumerated — but
  // ONLY while it is still the CURRENT live pane under the CURRENT live incarnation (Finding 6,
  // round-2 cold review): with no liveness/incarnation filter here, a session row for a pane that
  // registered once and then died would render as a dead pane forever, since nothing ever cleans
  // up workflow_sessions. tmux is already the source of truth for liveness — there is no TTL to
  // invent, just the same live-snapshot check every other liveness read in this file uses. A
  // session-only pane that passes the filter has no event `ts` to report; its fallback
  // lastEventTs is its own registered_at, the only timestamp this module has for it.
  const sessionRows = (
    db
      .prepare(
        `SELECT pane, tmux_incarnation AS tmuxIncarnation, registered_at AS registeredAt
         FROM workflow_sessions WHERE project = ?`,
      )
      .all(project) as { pane: string; tmuxIncarnation: string; registeredAt: string }[]
  ).filter((row) => row.tmuxIncarnation === live.incarnation && live.paneIds.has(row.pane));

  const byKey = new Map<string, { pane: string; tmuxIncarnation: string; lastEventTs: string; emitter?: string }>();
  for (const row of rows) byKey.set(paneKey(row.pane, row.tmuxIncarnation), row);
  for (const row of sessionRows) {
    const key = paneKey(row.pane, row.tmuxIncarnation);
    if (!byKey.has(key)) {
      // No event row at all yet — nothing to derive a runtime from (emitter stays undefined).
      byKey.set(key, { pane: row.pane, tmuxIncarnation: row.tmuxIncarnation, lastEventTs: row.registeredAt });
    }
  }
  const merged = [...byKey.values()].sort((a, b) => b.lastEventTs.localeCompare(a.lastEventTs));

  // A pane row belongs to THIS project's live state only if `project` is still the pane_key's
  // CURRENT project (cold review Finding 2) — a pane that switched to another project without a
  // tmux restart keeps this project's historical row (it genuinely happened), but that row must
  // read live:false/working:false here, not "live" for a project the pane already left.
  const currentProjectByPaneKey = getCurrentProjectByPaneKey(db, live);

  return merged.map((row) => {
    const ref: PaneRef = { pane: row.pane, tmuxIncarnation: row.tmuxIncarnation };
    const sessionRow = db
      .prepare("SELECT session, role FROM workflow_sessions WHERE pane_key = ?")
      .get(paneKey(ref.pane, ref.tmuxIncarnation)) as { session: string; role: "lead" | "adhoc" } | undefined;
    const isCurrentProject = currentProjectByPaneKey.get(paneKey(ref.pane, ref.tmuxIncarnation)) === project;
    const capsule = lastCapsule(db, ref, project, isCurrentProject, live, isAlive);
    const pendingQuestion = pendingQuestionFor(db, ref, project);
    const harnessSession = paneHarnessSession(db, ref, project);
    const key = paneKey(ref.pane, ref.tmuxIncarnation);
    return {
      pane: ref.pane,
      tmuxIncarnation: ref.tmuxIncarnation,
      session: sessionRow?.session ?? null,
      role: sessionRow?.role ?? null,
      live: isCurrentProject,
      working: isCurrentProject && isWorking(db, ref, live),
      capsule,
      pendingQuestion,
      runtime: runtimeFromEmitter(row.emitter),
      // Only the conversation the pane hosts NOW: a new conversation in the same pane (a /clear or
      // a restarted agent) must not inherit the previous one's unmatched subagent starts. A pane
      // with no recorded session keeps the pane-wide count (nothing to separate by).
      subagentCount: openSubagentCount(db, project, harnessSession ? { paneKey: key, harnessSession } : { paneKey: key }, nowMs),
      lastEventTs: row.lastEventTs,
      harnessSession,
      capsuleSession: capsule ? recordedSessionOf(db, capsule.eventId) : null,
      questionSession: pendingQuestion ? recordedSessionOf(db, pendingQuestion.eventId) : null,
      // The answer route's own rule (claimAnswer -> questionOwnsPane), so the dashboard never offers
      // an answer the server would refuse.
      ...(pendingQuestion ? {
        questionAnswerable: questionOwnsPane(db, { id: pendingQuestion.eventId, project, ref, harnessSession: recordedSessionOf(db, pendingQuestion.eventId) }),
      } : {}),
    };
  });
}

// The agent session a pane currently hosts for `project`: the newest agent row on this exact
// pane_key (tuple-safe across tmux restarts) that recorded one. Project-scoped like every other
// pane read here — a pane that moved to another project keeps this project's last session.
function paneHarnessSession(db: Database.Database, ref: PaneRef, project: string): string | null {
  const row = db.prepare(
    `SELECT harness_session FROM workflow_events
     WHERE pane_key = ? AND project = ? AND harness_session IS NOT NULL AND ${paneAgentFilter()}
     ORDER BY id DESC LIMIT 1`,
  ).get(paneKey(ref.pane, ref.tmuxIncarnation), project) as { harness_session: string } | undefined;
  return row?.harness_session ?? null;
}

function recordedSessionOf(db: Database.Database, eventId: number): string | null {
  const row = db.prepare("SELECT harness_session FROM workflow_events WHERE id = ?").get(eventId) as
    { harness_session: string | null } | undefined;
  return row?.harness_session ?? null;
}

// ---- Session cards: which runs/events a read covers ------------------------------------------
// Absent scope = the whole project (the project card, unchanged). `session` = one agent session.
// `unlinked` = every run whose agent session is not one of `openSessions` (or recorded none).
//
// A run caller identity (jaxflow's explicit payload `caller`) — the only parent-matching signal.
type RunCaller = "claude" | "codex";
// Internal only: one session proven open in another hub project, with the caller identities its
// observed harness can run. Never serialized; public surfaces only get destination/unknown facts.
export type BoundOwner = { session: string; callers: RunCaller[] };
export type RunScope =
  | { kind: "session"; session: string }
  | { kind: "unlinked"; openSessions: string[]; boundOwners?: BoundOwner[] };

// A run belongs to the agent session recorded on its LATEST run-started row (jaxflow's
// caller_session, normalized into harness_session by insertEvent) — the same "latest start wins"
// rule unfinishedRunStartedRows applies to duplicate starts. `sessionExpr` is that session for the
// row being filtered; it must be parameter-free (it is repeated for the unlinked form).
function runScopeClause(scope: RunScope | undefined, sessionExpr: string): { sql: string; params: string[] } {
  if (!scope) return { sql: "", params: [] };
  if (scope.kind === "session") return { sql: ` AND ${sessionExpr} = ?`, params: [scope.session] };
  if (scope.openSessions.length === 0) return { sql: "", params: [] };
  const marks = scope.openSessions.map(() => "?").join(", ");
  return { sql: ` AND (${sessionExpr} IS NULL OR ${sessionExpr} NOT IN (${marks}))`, params: [...scope.openSessions] };
}

// The unlinked-only exclusion: a run whose latest start was explicitly called by a session proven
// open in another project is that session's work, not this destination's ownerless work.
function boundRunPredicate(sessionExpr: string, payloadExpr: string, owners: readonly BoundOwner[]): { sql: string; params: string[] } {
  if (owners.length === 0) return { sql: "", params: [] };
  // COALESCE('') so a legacy row with NO caller never evaluates to NULL inside NOT(...) — it must
  // stay visible as genuinely unlinked, not silently disappear from the destination's projections.
  const parts = owners.map((o) =>
    `(COALESCE(${sessionExpr}, '') = ? AND COALESCE(json_extract(${payloadExpr}, '$.caller'), '') IN (${o.callers.map(() => "?").join(", ")}))`);
  return { sql: `(${parts.join(" OR ")})`, params: owners.flatMap((o) => [o.session, ...o.callers]) };
}

function notBoundClause(sessionExpr: string, payloadExpr: string, owners: readonly BoundOwner[]): { sql: string; params: string[] } {
  const p = boundRunPredicate(sessionExpr, payloadExpr, owners);
  return p.sql === "" ? p : { sql: ` AND NOT ${p.sql}`, params: p.params };
}

// run_ids owned by the scope (latest non-jaxos start per run_id). For an unlinked scope, runs
// proven to belong to an open session in another project are excluded here — with the caller
// payload read from the SAME latest start row (the bare columns beside MAX(id) come from it).
function ownedRunIdsSql(project: string, scope: RunScope): { sql: string; params: string[] } {
  const clause = runScopeClause(scope, "harness_session");
  const bound = scope.kind === "unlinked" ? notBoundClause("harness_session", "payload", scope.boundOwners ?? []) : { sql: "", params: [] };
  // One grouped pass: with MAX(id), SQLite's bare harness_session/payload are the latest start's.
  return {
    sql: `SELECT run_id FROM (SELECT run_id, harness_session, payload, MAX(id) FROM workflow_events
            WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL
            GROUP BY run_id) WHERE 1=1${clause.sql}${bound.sql}`,
    params: [project, ...clause.params, ...bound.params],
  };
}

// Events that belong to the scope, for the row aliased `alias`:
// - session: rows the agent recorded under its own id (hook rows), every row of a run it owns
//   (run-finished carries no session, only run_id), and Jax OS's own rows that point at one of
//   its events (an answer's question_event_id, a staleness alert's reference_event_id). A row with
//   a run_id belongs ONLY to its run's owner — its own harness_session never decides, or a
//   superseded duplicate start would leak onto the wrong card. Rows with no such link — a
//   merge/PR audit carries only a bare pane — are project history, never guessed onto a session.
// - unlinked: every row of a run owned by no open session.
function scopedEventClause(project: string, scope: RunScope | undefined, alias: string): { sql: string; params: string[] } {
  if (!scope) return { sql: "", params: [] };
  const runs = ownedRunIdsSql(project, scope);
  if (scope.kind === "unlinked") {
    return { sql: ` AND ${alias}run_id IS NOT NULL AND ${alias}run_id IN (${runs.sql})`, params: runs.params };
  }
  const sessionEvents = "SELECT id FROM workflow_events WHERE project = ? AND harness_session = ?";
  return {
    sql: ` AND ((${alias}harness_session = ? AND ${alias}run_id IS NULL)
      OR (${alias}run_id IS NOT NULL AND ${alias}run_id IN (${runs.sql}))
      OR (${alias}emitter = 'jaxos' AND ${alias}harness_session IS NULL AND (
        json_extract(${alias}payload, '$.question_event_id') IN (${sessionEvents})
        OR json_extract(${alias}payload, '$.reference_event_id') IN (${sessionEvents}))))`,
    params: [scope.session, ...runs.params, project, scope.session, project, scope.session],
  };
}

// Most recent 20 events for a project, newest first (§7.4 caps this at 20). Unlike every
// query above, this one does NOT filter emitter — synthetic jaxos rows render in the timeline
// once the project is a member on its own merits (§7.1b).
export function getProjectTimeline(db: Database.Database, project: string, scope?: RunScope): HubTimelineEvent[] {
  const own = scopedEventClause(project, scope, "e.");
  const rows = db
    .prepare(
      `SELECT e.id, e.ts, e.type, e.pane, e.role, e.emitter, e.payload
       FROM workflow_events e WHERE e.project = ? AND e.type NOT IN (${HOOK_TELEMETRY_TYPES_SQL}) AND e.type <> '${LAUNCH_RECORD_TYPE}'${own.sql} ORDER BY e.id DESC LIMIT 20`,
    )
    .all(project, ...own.params) as {
    id: number;
    ts: string;
    type: string;
    pane: string | null;
    role: string | null;
    emitter: string;
    payload: string | null;
  }[];
  return rows.map((r) => ({
    id: r.id,
    ts: r.ts,
    type: r.type,
    pane: r.pane,
    role: r.role,
    emitter: r.emitter,
    payload: r.payload
      ? projectPayload(r.type as EventType, parseStoredPayload(r.payload))
      : null,
  }));
}

// Phase 3 (spec §8): the child.log tail read is filesystem I/O — injected, never done by this
// module directly (AGENTS.md rule 2). Returns null on any failure or when no reader is injected.
export type ChildLogTailReader = (path: string) => string | null;
// Phase 3 (spec §11, round-1 plan review F2): the inverse-canonicalization read, injected the same
// way. The target may be relative (spec/plan) or absolute (report); the resolver owns normalization
// against the project's DISCOVERED location and canonical containment, so this DB layer never joins
// a filesystem root or imports files.ts. PROJECT-root relative result (e.g. ".local/docs/reports/x.md",
// never "jax-os/..."). Files URL grammar on main: `filesUrl.ts:14-20,31-44` pass `rel` through as-is;
// `files.ts:14,270` resolve `resolveWithin(ROOTS.repos, rel)` — so the Files page's own href is
// `repos:<project location>/<rel>`; ProjectCard's artifact links prepend the same location once.
export type RelToRepos = (project: string, target: string) => string | null;

// spec §6, Decision 5: pure zero-fill fold over one indexed query's rows — 60 one-minute buckets,
// oldest first, current (possibly partial) minute last. `rows` keys are "YYYY-MM-DDTHH:MM" —
// exactly `Date.prototype.toISOString().slice(0, 16)`'s shape, which is also what SQLite's
// strftime('%Y-%m-%dT%H:%M', ts) produces for an ISO `ts` column.
export function heartbeatFromRows(rows: { minute: string; n: number }[], nowMs: number): number[] {
  const buckets = new Map(rows.map((r) => [r.minute, r.n]));
  const out: number[] = [];
  for (let i = 59; i >= 0; i--) {
    const minute = new Date(nowMs - i * 60_000).toISOString().slice(0, 16);
    out.push(buckets.get(minute) ?? 0);
  }
  return out;
}

// cold review F1: the oldest bucket heartbeatFromRows emits is i=59 (nowMs - 59min), not -60min —
// align the SQL cutoff to that bucket's minute start, or an event in the dropped 60th-to-59th-minute
// gap is queried here and then silently discarded by the fold.
function heartbeatFor(db: Database.Database, project: string, nowMs: number, scope?: RunScope): number[] {
  const oldestBucketMinute = new Date(nowMs - 59 * 60_000).toISOString().slice(0, 16);
  const windowStart = `${oldestBucketMinute}:00.000Z`;
  const own = scopedEventClause(project, scope, "e.");
  const rows = db.prepare(
    `SELECT strftime('%Y-%m-%dT%H:%M', e.ts) AS minute, COUNT(*) AS n
     FROM workflow_events e WHERE e.project = ? AND e.ts >= ? AND e.emitter != 'jaxos'${own.sql}
     GROUP BY minute`,
  ).all(project, windowStart, ...own.params) as { minute: string; n: number }[];
  return heartbeatFromRows(rows, nowMs);
}

// spec §6, round 2 F6: the latest tool-used row, `null` when there is none or it is > 24h old
// (exactly 24h still counts — the boundary is inclusive: `ageMs > 24h` excludes, not `>=`).
const LAST_ACTION_WINDOW_MS = 24 * 60 * 60 * 1000;

function lastActionFor(db: Database.Database, project: string, nowMs: number, scope?: RunScope): { tool: string; ts: string } | null {
  // cold review F2: filter by the cutoff and order by ts before limiting, or a late-inserted older
  // row (higher id, older ts) hides a newer qualifying row that was inserted first.
  const cutoff = new Date(nowMs - LAST_ACTION_WINDOW_MS).toISOString();
  const own = scopedEventClause(project, scope, "e.");
  const row = db.prepare(
    `SELECT e.ts AS ts, json_extract(e.payload, '$.tool') AS tool FROM workflow_events e
     WHERE e.project = ? AND e.type = 'tool-used' AND e.ts >= ?${own.sql} ORDER BY e.ts DESC, e.id DESC LIMIT 1`,
  ).get(project, cutoff, ...own.params) as { ts: string; tool: string | null } | undefined;
  if (!row || !row.tool) return null;
  return { tool: row.tool, ts: row.ts };
}

// spec §7, Decision 7 / cold review F11: an unmatched subagent-started (no LATER subagent-stopped
// sharing its agent_id) counts, unless it is STRICTLY older than 30 minutes (exactly 30 still
// counts) — scoped by project PLUS pane_key (Claude) or harness_session (Codex), never pane_key
// alone, which persists across a project switch.
const SUBAGENT_ORPHAN_MS = 30 * 60_000;

function openSubagentCount(
  db: Database.Database,
  project: string,
  // Claude: the pane_key, narrowed to the pane's CURRENT agent session when one is recorded.
  // Codex: the thread (harness_session) alone.
  identity: { paneKey: string; harnessSession?: string } | { harnessSession: string },
  nowMs: number,
): number {
  const scope: { sql: string; params: string[] } = "paneKey" in identity
    ? identity.harnessSession
      ? { sql: "pane_key = ? AND harness_session = ?", params: [identity.paneKey, identity.harnessSession] }
      : { sql: "pane_key = ?", params: [identity.paneKey] }
    : { sql: "harness_session = ?", params: [identity.harnessSession] };
  const starts = db.prepare(
    `SELECT id, ts, json_extract(payload, '$.agent_id') AS agentId FROM workflow_events
     WHERE project = ? AND ${scope.sql} AND type = 'subagent-started'`,
  ).all(project, ...scope.params) as { id: number; ts: string; agentId: string | null }[];
  let count = 0;
  for (const s of starts) {
    if (!s.agentId) continue;
    const stopped = db.prepare(
      `SELECT 1 FROM workflow_events WHERE project = ? AND ${scope.sql} AND type = 'subagent-stopped'
       AND json_extract(payload, '$.agent_id') = ? AND id > ? LIMIT 1`,
    ).get(project, ...scope.params, s.agentId, s.id);
    if (stopped) continue;
    const ageMs = nowMs - Date.parse(s.ts);
    if (Number.isFinite(ageMs) && ageMs > SUBAGENT_ORPHAN_MS) continue; // strictly over 30 min: orphan
    count += 1;
  }
  return count;
}

// Every unfinished run-started row for the project (same WHERE both activeRunFor and
// activeRunsFor read): no run-finished row yet for that run_id, and no NEWER run-started row
// for that same run_id (duplicate starts keep only the latest). Newest start id first.
function unfinishedRunStartedRows(db: Database.Database, project: string, scope?: RunScope): RawRow[] {
  const own = runScopeClause(scope, "s.harness_session");
  const bound = scope?.kind === "unlinked" ? notBoundClause("s.harness_session", "s.payload", scope.boundOwners ?? []) : { sql: "", params: [] };
  return db.prepare(
    `SELECT s.* FROM workflow_events s
     WHERE s.id IN (SELECT MAX(id) FROM workflow_events
         WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL GROUP BY run_id)
       AND s.run_id NOT IN (SELECT run_id FROM workflow_events
         WHERE project = ? AND type = 'run-finished' AND run_id IS NOT NULL)${own.sql}${bound.sql}
     ORDER BY s.id DESC`,
  ).all(project, project, ...own.params, ...bound.params) as RawRow[];
}

// The kind/runtime/target/startedAt fields both activeRunFor and activeRunsFor project off a
// run-started row's own payload — factored out so the two never drift (activeRunsFor Task 1);
// boundedRunFields is shared with lastRunFor too.
function boundedRunFields(p: Record<string, unknown>): {
  kind: HubActiveRun["kind"]; runtime: HubActiveRun["runtime"]; target: string | null;
} {
  const kind = typeof p.kind === "string" &&
    (RUN_KINDS as readonly string[]).includes(p.kind)
    ? p.kind as HubActiveRun["kind"] : null;
  const runtime = typeof p.runtime === "string" &&
    (RUNTIMES as readonly string[]).includes(p.runtime)
    ? p.runtime as HubActiveRun["runtime"] : null;
  const rawTarget = typeof p.target === "string" && p.target.length > 0 &&
    p.target.length <= LIMITS.target && !/[\u0000-\u001f\u007f]/.test(p.target)
    ? p.target : null;
  const target = !kind || !rawTarget ? null
    : kind === "spec" || kind === "plan"
      ? rawTarget.split("/").at(-1) || null : rawTarget;
  return { kind, runtime, target };
}

function activeRunFields(row: WorkflowEventRow): {
  runId: string; startedAt: string | null; kind: HubActiveRun["kind"]; runtime: HubActiveRun["runtime"]; target: string | null;
} {
  const startedAt = Number.isFinite(Date.parse(row.ts)) ? row.ts : null;
  return { runId: row.run_id as string, startedAt, ...boundedRunFields(projectPayload("run-started", row.payload)) };
}

// The build's own child.log tail (spec §8, Decision 10/11): the CONTROL repo comes from THIS
// run's own run-started payload — never a worktree formula. Best-effort only: a missing repo, a
// non-build kind, or no injected reader all degrade to null.
function activeRunLastStep(readChildLogTail: ChildLogTailReader | null, row: WorkflowEventRow, kind: HubActiveRun["kind"]): string | null {
  const p = projectPayload("run-started", row.payload);
  const rawRepo = typeof p.repo === "string" && p.repo.length > 0 ? p.repo : null;
  if (!readChildLogTail || kind !== "build" || !rawRepo) return null;
  const logPath = childLogPath(rawRepo, row.run_id as string); // null on invalid repo/run_id (round 2 F1)
  const tail = logPath ? readChildLogTail(logPath) : null;
  return tail !== null ? lastStreamTextLine(redactSecrets(tail)) : null; // redact BEFORE parsing (§4.4)
}

function activeRunFor(db: Database.Database, project: string, readChildLogTail: ChildLogTailReader | null = null, scope?: RunScope): HubActiveRun | null {
  const rows = unfinishedRunStartedRows(db, project, scope);
  if (rows.length === 0) return null;
  const row = rowOf(rows[0]);
  const fields = activeRunFields(row);
  return { ...fields, count: rows.length, lastStep: activeRunLastStep(readChildLogTail, row, fields.kind) };
}

// Every in-flight run as its own line, not just the newest — the Sessions
// card needs to show several parallel headless runs (e.g. concurrent Codex reviews) at once.
// Same rows as activeRunFor (unfinished, latest start per run_id), no LIMIT, no child-log read.
export function activeRunsFor(db: Database.Database, project: string, scope?: RunScope): HubActiveRunSummary[] {
  return unfinishedRunStartedRows(db, project, scope).map((raw) => {
    const row = rowOf(raw);
    return { ...activeRunFields(row), role: row.role };
  });
}

// Mirrors activeRunFor's own query shape (§12.4): the most recent run-finished row for the
// project with no LATER run-started row — hidden the moment a newer run starts, even before
// that new run has its own run-finished row (D4). Joined against the matching run-started
// row (same run_id) for kind/runtime/target, the same trimming activeRunFor already applies.
export function lastRunFor(db: Database.Database, project: string, relToRepos: RelToRepos | null = null, scope?: RunScope): HubLastRun | null {
  // Scoped (session cards): the finished run must belong to the scope, and only a LATER start in
  // the same scope hides it — another session starting a run never clears this session's result.
  // "Start" is that run's LATEST non-jaxos start (the same owner rule ownedRunIdsSql uses), so a
  // superseded duplicate start never hides anything. The unscoped hide rule is unchanged.
  const fo = scope ? runScopeClause(scope, "ls.harness_session") : { sql: "", params: [] };
  const lo = scope ? runScopeClause(scope, "harness_session") : { sql: "", params: [] };
  // Unlinked scope only: a run proven to belong to an open session in another project is neither
  // the destination's result nor a start that hides one.
  const owners = scope?.kind === "unlinked" ? scope.boundOwners ?? [] : [];
  const bound = boundRunPredicate("harness_session", "payload", owners);
  const winEx = bound.sql ? ` AND NOT ${bound.sql}` : "";
  const rowEx = bound.sql
    ? ` AND (ls.run_id IS NULL OR NOT (ls.run_id IN (SELECT run_id FROM ls WHERE ${bound.sql})))`
    : "";
  const rows = db.prepare(
    `WITH ls AS MATERIALIZED (SELECT run_id, harness_session, payload, MAX(id) AS id FROM workflow_events
       WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL GROUP BY run_id)
     SELECT f.* FROM workflow_events f LEFT JOIN ls ON ls.run_id = f.run_id
     WHERE f.project = ? AND f.type = 'run-finished' AND f.run_id IS NOT NULL${fo.sql}
       AND f.id > (SELECT COALESCE(MAX(id), 0) FROM ls WHERE 1=1${lo.sql}${winEx})${rowEx}
     ORDER BY f.id DESC LIMIT 1`,
  ).all(project, project, ...fo.params, ...lo.params, ...bound.params, ...bound.params) as RawRow[];
  if (rows.length === 0) return null;
  return finishedRunProjection(db, project, rowOf(rows[0]), relToRepos);
}

// The bounded public projection of one run-finished row, resolved against `project` — the run's
// OWN destination. Shared by lastRunFor and the cross-project owner merge, so a bound
// foreign result can never be projected with the parent's root.
function finishedRunProjection(
  db: Database.Database, project: string, row: WorkflowEventRow, relToRepos: RelToRepos | null,
  ownerProject?: string,
): HubLastRun {
  const p = projectPayload("run-finished", row.payload);
  const role = row.role;

  const startedRow = db
    .prepare(
      `SELECT payload FROM workflow_events
       WHERE project = ? AND run_id = ? AND type = 'run-started' AND emitter != 'jaxos'
       ORDER BY id DESC LIMIT 1`,
    )
    .get(project, row.run_id) as { payload: string | null } | undefined;
  const sp = startedRow ? projectPayload("run-started", parseStoredPayload(startedRow.payload)) : {};

  const { kind, runtime, target } = boundedRunFields(sp);

  const contractStatus = (typeof p.contract_status === "string" &&
    (CONTRACT_STATUSES as readonly string[]).includes(p.contract_status)
    ? p.contract_status : "ok") as ContractStatus;
  const stage = typeof p.stage === "string" && (STAGES as readonly string[]).includes(p.stage)
    ? p.stage as Stage : null;
  const diagnostic = typeof p.diagnostic === "string" ? p.diagnostic : null;
  // A reviewer verdict counts only on an ok report (spec §7): never surface a label parsed
  // out of a missing/invalid/interrupted row, whatever the payload carries.
  const outcome = role === "reviewer"
    ? (contractStatus === "ok" && typeof p.verdict === "string" ? p.verdict : null)
    : (typeof p.result === "string" ? p.result : null);
  const headSha = role === "builder" && typeof p.head_sha === "string" ? p.head_sha : null;
  const finishedAt = Number.isFinite(Date.parse(row.ts)) ? row.ts : null;

  // Phase 2 (Decision 9): the recorded --verify/--build, builder + kind build only. Same inline
  // defensive bound lastRunFor's other fields already apply — a stored row can predate ingress.
  const command = (v: unknown, cap: number): string | null =>
    typeof v === "string" && v.length > 0 && v.length <= cap && !/[\x00-\x1f\x7f]/.test(v) ? v : null;
  const isBuild = role === "builder" && kind === "build";
  const verifyCommand = isBuild ? command(sp.verify, LIMITS.verify) : null;
  const buildCommand = isBuild ? command(sp.build, LIMITS.build) : null;

  // Round-3 F1 / round-1 plan review F4: same 0..999 inclusive-integer bound as the
  // ingress validator (FINDINGS_COUNT_MAX), applied defensively to whatever is actually
  // stored -- AND gated on role/contractStatus, mirroring the outcome/verdict gate just
  // above, so a legacy builder row or an invalid-reviewer row can never project findings
  // even when the stored payload happens to carry a well-shaped one (e.g. a raw
  // insertEvent bypassing ingress in a test).
  const rawFindings = p.findings;
  const boundedFindingsCount = (v: unknown): boolean => Number.isInteger(v) && (v as number) >= 0 && (v as number) <= 999;
  const findingsValid = role === "reviewer" && contractStatus === "ok"
    && typeof rawFindings === "object" && rawFindings !== null && !Array.isArray(rawFindings)
    && boundedFindingsCount((rawFindings as Record<string, unknown>).high)
    && boundedFindingsCount((rawFindings as Record<string, unknown>).medium)
    && boundedFindingsCount((rawFindings as Record<string, unknown>).low);
  const findings = findingsValid ? (rawFindings as { high: number; medium: number; low: number }) : null;

  // spec §11, Decision 17/18, cold review F2/F3: runtimeModel/profileName/targetRel read the RAW
  // run-started payload (`sp`); reportRel reads the RAW run-finished payload (`p`) — report_path
  // validates only there (workflow-events.ts), never on run-started. Both *Rel fields degrade to
  // null with no injected relToRepos, an unresolved path, or (targetRel) a non-spec/plan kind. F2:
  // relToRepos is PROJECT-root relative, always called with THIS run's own destination project —
  // never the parent's, and never `sp.repo`/`p.repo` (control-repo path, can be a worktree).
  const runtimeModel = typeof sp.model === "string" && sp.model.length > 0 ? sp.model : null;
  const profileName = role === "builder" && typeof sp.requested_profile === "string" && sp.requested_profile.length > 0
    ? sp.requested_profile : null;
  const rawReportPath = typeof p.report_path === "string" && p.report_path.length > 0 ? p.report_path : null;
  const reportRel = rawReportPath && relToRepos ? relToRepos(project, rawReportPath) : null;
  // F3: sp.target is a non-empty bounded string only, never required absolute (e.g. the fixture's
  // own ".local/docs/specs/x-spec.md"). Pass the RAW target through: the injected resolver owns
  // normalization against the project's discovered location, so a relative target never resolves
  // against the process cwd and this DB layer never touches the filesystem.
  const rawTargetForRel = typeof sp.target === "string" && sp.target.length > 0 ? sp.target : null;
  const targetRel = (kind === "spec" || kind === "plan") && rawTargetForRel && relToRepos
    ? relToRepos(project, rawTargetForRel) : null;

  return {
    runId: row.run_id as string, role, kind, runtime, target, finishedAt, outcome, contractStatus, stage, diagnostic, headSha, findings, runtimeModel, profileName, reportRel, targetRel, verifyCommand, buildCommand,
    ...(ownerProject !== undefined && ownerProject !== project ? { destinationProject: project } : {}),
  };
}

// Session cards: the recorded agent session of every builder run of the project (latest start
// per run_id, the same ownership rule as RunScope), for attributing retained worktrees.
export function getBuildRunSessions(db: Database.Database, project: string): { runId: string; session: string | null }[] {
  return db.prepare(
    `SELECT s.run_id AS runId, s.harness_session AS session FROM workflow_events s
     WHERE s.id IN (SELECT MAX(id) FROM workflow_events
         WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL GROUP BY run_id)
       AND s.role = 'builder'`,
  ).all(project) as { runId: string; session: string | null }[];
}

export function getWorktreeLedgerRows(db: Database.Database, project: string): LedgerRow[] {
  const rows = db.prepare(
    `SELECT s.id AS id, s.run_id AS runId, s.payload AS startedPayload, s.ts AS startedAt,
            f.payload AS finishedPayload, f.ts AS finishedAt
     FROM workflow_events s
     LEFT JOIN workflow_events f ON f.run_id = s.run_id AND f.type = 'run-finished'
     WHERE s.project = ? AND s.type = 'run-started' AND s.role = 'builder'
     ORDER BY s.id`,
  ).all(project) as { id: number; runId: string; startedPayload: string | null; startedAt: string; finishedPayload: string | null; finishedAt: string | null }[];
  return rows.map((r) => {
    const sp = parseStoredPayload(r.startedPayload);
    return { id: r.id, runId: r.runId, kind: "build" as const, branch: String(sp.target ?? ""), startedAt: r.startedAt,
      status: r.finishedPayload ? ("finished" as const) : ("running" as const), finishedAt: r.finishedAt };
  });
}

type LoopRunRow = { id: number; runId: string; ts: string; kind: string; phase: string; branch: string; builderRunId: string | null };

function normalizeLoopPhase(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]/g, "");
}

function loopRunRows(db: Database.Database, project: string): LoopRunRow[] {
  const rows = db.prepare(
    `SELECT id, run_id, ts, payload FROM workflow_events
     WHERE project = ? AND type = 'run-started' AND role IN ('builder', 'reviewer')
     ORDER BY ts, id`, // F5 (round 4): event timestamp, `id` only breaks an exact tie --
                        // insertion order alone can diverge from `ts` on a backfilled row.
  ).all(project) as { id: number; run_id: string; ts: string; payload: string | null }[];
  return rows
    .map((r) => {
      const p = parseStoredPayload(r.payload);
      return {
        id: r.id, runId: r.run_id, ts: r.ts, kind: String(p.kind ?? ""), phase: String(p.phase ?? ""),
        branch: String(p.target ?? ""), builderRunId: typeof p.builder_run_id === "string" ? p.builder_run_id : null,
      };
    })
    .filter((r) => ["spec", "plan", "diff", "build"].includes(r.kind));
}

function loopRunFinished(db: Database.Database, runId: string): { contractStatus: string; verdict: string | null } | null {
  const row = db.prepare(`SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1`).get(runId) as
    { payload: string | null } | undefined;
  if (!row) return null;
  const p = parseStoredPayload(row.payload);
  return { contractStatus: String(p.contract_status ?? ""), verdict: typeof p.verdict === "string" ? p.verdict : null };
}

export type LoopSummary = {
  specCount: number; planCount: number; buildCount: number; diffCount: number;
  rounds: number; approved: boolean; wallDays: number | null;
};

// Auto-derived from the latest run-started row's ANCHOR BUILD (L1/L6, round 3 F4) --
// never the latest row's own raw phase (a diff's longer suffix is never a useful anchor).
// F4 (round 4): formerly the CLI's `jaxflow loop`; this is now the only implementation --
// once a prefix is resolved, the WHOLE matching family is counted (every build whose own
// normalized phase contains it -- a `--resume` attempt included -- and, with no anchor
// build yet, every spec/plan row directly matching the seed's own phase), never just the
// one row the seed happened to point at.
export function getLoopSummary(db: Database.Database, project: string): LoopSummary | null {
  const rows = loopRunRows(db, project);
  if (rows.length === 0) return null;
  const seed = rows[rows.length - 1];
  const builds = rows.filter((r) => r.kind === "build");

  // The seed's own single anchor build (L1's per-row rule), before the full family (F4)
  // is pulled in below.
  const seedAnchor: LoopRunRow | null = seed.kind === "build" ? seed
    : seed.kind === "diff"
      ? (builds.find((b) => b.runId === seed.builderRunId)
         ?? [...builds].reverse().find((b) => b.branch === seed.branch) ?? null)
      // F4 (round 5): a trailing spec/plan review dispatched AFTER a build already
      // exists must still resolve to that build (same containment join the former CLI's
      // `jaxflow loop` used -- a spec/plan's own normalized phase is naturally a
      // substring of the real build's phase). Without this, seedAnchor stayed null and
      // the no-build fallback below dropped the whole existing build/diff/merge family.
      : [...builds].reverse().find((b) => normalizeLoopPhase(b.phase).includes(normalizeLoopPhase(seed.phase))) ?? null;

  let anchors: LoopRunRow[];
  let specs: LoopRunRow[];
  let plans: LoopRunRow[];
  if (seedAnchor) {
    const prefixNorm = normalizeLoopPhase(seedAnchor.phase);
    anchors = builds.filter((b) => normalizeLoopPhase(b.phase).includes(prefixNorm));
    const buildPhasesNorm = anchors.map((b) => normalizeLoopPhase(b.phase));
    specs = rows.filter((r) => r.kind === "spec" && buildPhasesNorm.some((bp) => bp.startsWith(normalizeLoopPhase(r.phase))));
    plans = rows.filter((r) => r.kind === "plan" && buildPhasesNorm.some((bp) => bp.startsWith(normalizeLoopPhase(r.phase))));
  } else {
    // L1 fallback: no build dispatched yet -- the seed (a spec/plan review) anchors
    // itself directly; every spec/plan row whose own normalized phase CONTAINS the
    // seed's joins the same family.
    const prefixNorm = normalizeLoopPhase(seed.phase);
    anchors = [];
    specs = rows.filter((r) => r.kind === "spec" && normalizeLoopPhase(r.phase).includes(prefixNorm));
    plans = rows.filter((r) => r.kind === "plan" && normalizeLoopPhase(r.phase).includes(prefixNorm));
  }

  const anchorRunIds = new Set(anchors.map((b) => b.runId));
  const anchorBranches = [...new Set(anchors.map((b) => b.branch))];
  const diffs = rows.filter((r) => r.kind === "diff" &&
    (r.builderRunId !== null ? anchorRunIds.has(r.builderRunId) : anchorBranches.includes(r.branch)));

  let rounds = 0;
  let approved = false;
  for (const d of diffs) {
    rounds += 1;
    const finished = loopRunFinished(db, d.runId);
    if (finished?.contractStatus === "ok" && (finished.verdict === "approve" || finished.verdict === "approve-with-changes")) {
      approved = true;
      break;
    }
  }

  let wallDays: number | null = null;
  if (anchors.length > 0) {
    const merges = db.prepare(
      `SELECT ts, payload FROM workflow_events WHERE project = ? AND type = 'merge-approved' ORDER BY ts`,
    ).all(project) as { ts: string; payload: string | null }[];
    // F4 (round 2, MEDIUM): windowed by TIMESTAMPS per branch, matching the former
    // CLI's `jaxflow loop` wall-time rule -- the window's end is a LATER build dispatched
    // on the same branch (any build, not only an anchor), if any.
    // F5 (round 4): that later build must be the EARLIEST-ts one, found by explicit
    // min-reduce -- an array `.find()` only happens to return the earliest match when
    // the array is itself ts-ordered, which insertion order alone does not guarantee.
    let mergeTs: string | null = null;
    for (const branch of anchorBranches) {
      const windowStart = anchors.filter((b) => b.branch === branch).reduce((a, b) => (a.ts < b.ts ? a : b)).ts;
      const laterBuildOnBranch = builds
        .filter((b) => b.branch === branch && b.ts > windowStart)
        .reduce<LoopRunRow | null>((min, b) => (min === null || b.ts < min.ts ? b : min), null);
      for (const m of merges) {
        if (String(parseStoredPayload(m.payload).branch ?? "") !== branch) continue;
        if (m.ts < windowStart) continue;
        if (laterBuildOnBranch && m.ts >= laterBuildOnBranch.ts) continue;
        if (mergeTs === null || m.ts < mergeTs) mergeTs = m.ts;
        break; // merges is ts-ordered ascending -- first in-window match is earliest
      }
    }
    if (mergeTs !== null) {
      const startRows = specs.length ? specs : plans.length ? plans : anchors;
      const startTs = startRows.reduce((a, b) => (a.ts < b.ts ? a : b)).ts;
      // F1 (diff review 79cbcce4, MEDIUM): a trailing spec/plan review dispatched AFTER
      // the merge (e.g. a re-review) must not push startTs past mergeTs -- that would
      // render as a negative wall time. null instead.
      if (startTs <= mergeTs) {
        wallDays = (Date.parse(mergeTs) - Date.parse(startTs)) / 86_400_000;
      }
    }
  }
  return { specCount: specs.length, planCount: plans.length, buildCount: anchors.length, diffCount: diffs.length, rounds, approved, wallDays };
}

// ---- Native Codex sessions -------------------------------------------------------

// Last codex-stop capsule for one exact session (harness_session), project-scoped. Unlike the
// pane variant, this never consults pane_key — the thread UUID is the identity.
function lastCodexCapsule(db: Database.Database, project: string, threadId: string): Capsule | null {
  const row = db
    .prepare(
      `SELECT id, ts, payload FROM workflow_events
       WHERE project = ? AND harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop'
       ORDER BY id DESC LIMIT 1`,
    )
    .get(project, threadId) as { id: number; ts: string; payload: string | null } | undefined;
  if (!row || !row.payload || isAnswered(db, row.id)) return null;
  try {
    const p = JSON.parse(row.payload) as { capsule_status?: string; capsule_minutes?: number; merge_ask?: number; message_tail?: string; merge_branch?: string; merge_target?: string };
    if (typeof p.capsule_status !== "string" || !p.capsule_status) return null;
    // D2: the same payload keys lastCapsule reads, and the same deriveQuestion helper — a
    // codex-stop row now reaches Jev (D1), so its classified merge_ask/message_tail are real
    // signal here too. No rung-6 pass exists on this path, only the poller's.
    // D4: no proactive Codex liveness check — a dead session just drops out of card.sessions
    // entirely (collectCodexSnapshot); nothing left here to disable.
    return capsuleFrom(p.capsule_status, p, row, true);
  } catch {
    return null;
  }
}

// Current-session correlation: a codex-permission attention with no later turn-started in THIS
// session, and a caller=codex run with no finish for THIS session. Legacy missing-caller runs are
// never proof (spec §3.3).
function codexCurrentCorrelation(
  db: Database.Database,
  project: string,
  threadId: string,
): { pendingAttention: boolean; runInFlight: boolean } {
  const pendingAttention = db
    .prepare(
      `SELECT 1 FROM workflow_events a
       WHERE a.project = ? AND a.harness_session = ? AND a.type = 'attention-needed' AND a.emitter = 'codex-permission'
         AND NOT EXISTS (
           SELECT 1 FROM workflow_events t
           WHERE t.project = ? AND t.harness_session = ? AND t.type = 'turn-started' AND t.id > a.id)
       LIMIT 1`,
    )
    .get(project, threadId, project, threadId);
  const runInFlight = db
    .prepare(
      `SELECT 1 FROM workflow_events s
       WHERE s.project = ? AND s.type = 'run-started' AND s.harness_session = ?
         AND json_extract(s.payload, '$.caller') = 'codex'
         AND NOT EXISTS (
           SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id)
       LIMIT 1`,
    )
    .get(project, threadId);
  return { pendingAttention: pendingAttention !== undefined, runInFlight: runInFlight !== undefined };
}

function codexSessionFrom(
  db: Database.Database,
  project: string,
  threadId: string,
  thread: CodexThread | null,
  lastEventTs: string,
  sourceOk: boolean,
): Omit<HubCodexSession, "subagentCount"> {
  const capsule = lastCodexCapsule(db, project, threadId);
  const { pendingAttention, runInFlight } = codexCurrentCorrelation(db, project, threadId);
  // A stored thread with no live runtime row is NOT active — a stale turn-started alone is not
  // liveness (spec §4). `working`/`attention` stay false; the row is visible as unavailable.
  const attention = thread?.status === "active" && thread.activeFlags.some(
    (f) => f === "waitingOnApproval" || f === "waitingOnUserInput",
  );
  const working = thread?.status === "active" && !attention;
  return {
    threadId, status: thread?.status ?? "unknown", activeFlags: thread?.activeFlags ?? [], sourceOk,
    working, attention, pendingAttention, runInFlight, capsule, lastEventTs,
  };
}

// Native session membership for one project: distinct validated Codex harness sessions from its
// own events, each joined against the live snapshot. sourceOk is false when the snapshot was not
// available — the caller surfaces that as a warning, never as an empty successful hub.
export function getCodexSessions(
  db: Database.Database,
  project: string,
  snapshot: CodexSnapshot | null,
  nowMs: number = Date.now(),
): { sessions: HubCodexSession[]; sourceOk: boolean; untracked: boolean } {
  const sourceOk = snapshot?.ok === true;
  const threads = snapshot?.ok ? snapshot.threads : [];
  const byId = new Map(threads.map((t) => [t.threadId, t]));
  const rows = db
    .prepare(
      `SELECT harness_session AS session, MAX(ts) AS lastTs
       FROM workflow_events
       WHERE project = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
         AND harness_session IS NOT NULL
       GROUP BY harness_session ORDER BY lastTs DESC`,
    )
    .all(project) as { session: string; lastTs: string }[];
  const sessions = rows.map((r) => ({
    ...codexSessionFrom(db, project, r.session, byId.get(r.session) ?? null, r.lastTs, sourceOk),
    subagentCount: openSubagentCount(db, project, { harnessSession: r.session }, nowMs),
  }));
  // Missing-telemetry warning only: a loaded thread whose CANONICAL owner is a KNOWN scanned
  // project but has produced no validated events here must never become fabricated work/history —
  // it is only evidence that telemetry may be missing. Warn even when another root in the SAME
  // project already has events (C3): ownership comes from the collector's Git resolution, never a
  // basename guess, and is not gated on an empty session list.
  const tracked = new Set(rows.map((r) => r.session));
  const untracked = threads.some((t) => t.owner === project && !tracked.has(t.threadId));
  return { sessions, sourceOk, untracked };
}


// A native Codex thread is open while the runtime snapshot has it loaded — the same rule the card
// uses to show it at all (mission.ts codexSessionState: anything else reads "unknown" and is
// dropped by liveSessions).
function codexSessionOpen(s: HubCodexSession): boolean {
  return s.sourceOk && s.status !== "notLoaded" && s.status !== "systemError" && s.status !== "unknown";
}

function paneOrder(a: HubPane, b: HubPane): number {
  const num = (pane: string) => Number.parseInt(pane.replace(/^%/, ""), 10);
  return (a.session ?? "").localeCompare(b.session ?? "")
    || (num(a.pane) - num(b.pane) || a.pane.localeCompare(b.pane))
    || a.tmuxIncarnation.localeCompare(b.tmuxIncarnation);
}

// One seat per OPEN agent session: live tmux panes grouped by the agent session they host (a live
// pane with no recorded session is its own seat), then every loaded native Codex thread. The order
// is a pure function of identity (tmux session name, pane id, thread id) — never of recency — so a
// session becoming the most recently active one never reorders or re-attributes anything.
export function sessionSeats(panes: HubPane[], codexSessions: HubCodexSession[]): Omit<HubSessionSeat, "activity" | "name">[] {
  const seats: Omit<HubSessionSeat, "activity" | "name">[] = [];
  const bySession = new Map<string, Omit<HubSessionSeat, "activity" | "name">>();
  for (const p of [...panes].filter((p) => p.live).sort(paneOrder)) {
    const ref: PaneRef = { pane: p.pane, tmuxIncarnation: p.tmuxIncarnation };
    const id = p.harnessSession ?? null;
    const existing = id !== null ? bySession.get(id) : undefined;
    if (existing) {
      existing.panes.push(ref);
      continue;
    }
    const seat = { sessionId: id, transport: "tmux" as const, panes: [ref] };
    if (id !== null) bySession.set(id, seat);
    seats.push(seat);
  }
  const codexOpen = codexSessions.filter(codexSessionOpen).sort((a, b) => a.threadId.localeCompare(b.threadId));
  for (const c of codexOpen) {
    if (bySession.has(c.threadId)) continue;
    const seat = { sessionId: c.threadId, transport: "codex" as const, panes: [] };
    bySession.set(c.threadId, seat);
    seats.push(seat);
  }
  return seats;
}

function scopedActivity(
  db: Database.Database, project: string, scope: RunScope, now: number,
  readChildLogTail: ChildLogTailReader | null, relToRepos: RelToRepos | null,
): HubScopedActivity {
  const own = scopedEventClause(project, scope, "e.");
  const newest = db.prepare(
    `SELECT MAX(e.ts) AS ts FROM workflow_events e WHERE e.project = ? AND e.emitter != 'jaxos'${own.sql}`,
  ).get(project, ...own.params) as { ts: string | null };
  return {
    timeline: getProjectTimeline(db, project, scope),
    activeRun: activeRunFor(db, project, readChildLogTail, scope),
    activeRuns: activeRunsFor(db, project, scope),
    lastRun: lastRunFor(db, project, relToRepos, scope),
    heartbeat: heartbeatFor(db, project, now, scope),
    lastAction: lastActionFor(db, project, now, scope),
    newestEventTs: newest.ts,
    status: scope.kind === "session" ? sessionStatus(db, project, scope.session) : null,
  };
}

function emptyActivity(now: number): HubScopedActivity {
  return {
    timeline: [], activeRun: null, activeRuns: [], lastRun: null,
    heartbeat: heartbeatFromRows([], now), lastAction: null, newestEventTs: null, status: null,
  };
}

// The session card's stage/branch/Now inputs — two small queries over the same owned-run set every
// scoped read uses, so a superseded duplicate start or another session's run never leaks in.
function sessionStatus(db: Database.Database, project: string, session: string): HubSessionStatus | null {
  const owned = ownedRunIdsSql(project, { kind: "session", session });
  const newestRun = db.prepare(
    `SELECT payload FROM workflow_events
     WHERE project = ? AND type = 'run-started' AND run_id IN (${owned.sql})
     ORDER BY id DESC LIMIT 1`,
  ).get(project, ...owned.params) as { payload: string | null } | undefined;
  if (!newestRun) return null; // a session that owns no runs has no stage/branch/Now to show
  const fields = boundedRunFields(projectPayload("run-started", parseStoredPayload(newestRun.payload)));
  const finished = db.prepare(
    `SELECT payload FROM workflow_events
     WHERE project = ? AND type = 'run-finished' AND run_id IN (${owned.sql})
     ORDER BY id DESC LIMIT 1`,
  ).get(project, ...owned.params) as { payload: string | null } | undefined;
  let lastSummary: string | null = null;
  if (finished) {
    const summary = parseStoredPayload(finished.payload).summary;
    if (typeof summary === "string" && summary.length > 0) {
      lastSummary = [...summary].slice(0, LIMITS.summary).join("");
    }
  }
  return { latestKind: fields.kind, latestTarget: fields.target, lastSummary };
}

// The project's last finished run when no open session owns it (closed session, dashboard
// dispatch, legacy owner-less run) — the group footer's "last run" line.
function unownedLastRunFor(
  db: Database.Database, project: string, relToRepos: RelToRepos | null, openSessions: string[],
  boundOwners: BoundOwner[] = [],
): HubLastRun | null {
  // openSessions: [] keeps today's unscoped hide rule; the unlinked shape is used only to carry
  // the bound-run exclusion (a proven foreign owner's result is never the footer's unowned one).
  const last = lastRunFor(db, project, relToRepos, boundOwners.length > 0 ? { kind: "unlinked", openSessions: [], boundOwners } : undefined);
  if (!last) return null;
  const owner = db.prepare(
    `SELECT harness_session FROM workflow_events
     WHERE project = ? AND run_id = ? AND type = 'run-started' AND emitter != 'jaxos'
     ORDER BY id DESC LIMIT 1`,
  ).get(project, last.runId) as { harness_session: string | null } | undefined;
  const session = owner?.harness_session ?? null;
  return session === null || !openSessions.includes(session) ? last : null;
}

// ---- Cross-project run ownership ---------------------------------------------------
//
// A jaxflow run is stored in its DESTINATION project; its explicit `caller`/`caller_session`
// payload identifies the parent conversation, which may sit in another project. Bindings are
// derived per poll from the current hub seats only — never persisted — and are keyed by
// (destination project, run id). Only a unique, harness-compatible foreign open seat with
// complete transport evidence can own a foreign run; anything else stays unlinked (with an
// ownership-unknown warning when a source that could hold the seat failed).

type HubSeat = Omit<HubSessionSeat, "activity" | "name">;

// The caller identities an open seat can plausibly run, from its own observed harness. A tmux
// pane's stored agent rows are Claude-only by construction (pane-carrying Codex rows are excluded
// from every pane read), so an unknown/conflicting pane never proves a match.
function seatCallers(seat: HubSeat, panes: HubPane[]): RunCaller[] {
  if (seat.sessionId === null) return [];
  if (seat.transport === "codex") return ["codex"];
  const keys = new Set(seat.panes.map((r) => paneKey(r.pane, r.tmuxIncarnation)));
  const runtimes = new Set(
    panes.filter((p) => keys.has(paneKey(p.pane, p.tmuxIncarnation))).map((p) => p.runtime).filter((r) => r !== "unknown"),
  );
  if (runtimes.size !== 1) return []; // no observed harness, or conflicting harnesses
  return [[...runtimes][0]] as RunCaller[];
}

type RunBindingIndex = {
  byOwner: Map<string, { project: string; runId: string }[]>;
  byDestination: Map<string, BoundOwner[]>;
  unknownByDestination: Map<string, boolean>;
  // Per-run uncertainty, keyed by destination project + run id: only the affected row carries the
  // warning, never every run of the destination (M1 review F6).
  unknownRuns: Set<string>;
};

const runBindingKey = (project: string, runId: string): string => `${project}\u0000${runId}`;

// Complete evidence: the transport that could host the caller seat succeeded. Claude needs tmux;
// Codex needs tmux plus a nonfailed, nontruncated native snapshot when that source is relevant
// (an intentionally absent Codex source is a known no-native-seat fact, not a failure).
function callerEvidenceComplete(caller: RunCaller, tmuxSourceOk: boolean, codexSource: HubCodexSource): boolean {
  if (!tmuxSourceOk) return false;
  return caller === "claude" || (codexSource !== "failed" && codexSource !== "truncated");
}

function callerOfRow(row: { payload: string | null }): RunCaller | null {
  const caller = parseStoredPayload(row.payload).caller;
  return caller === "claude" || caller === "codex" ? caller : null;
}

function buildRunBindings(
  db: Database.Database,
  projects: readonly string[],
  seatsByProject: ReadonlyMap<string, HubSeat[]>,
  panesByProject: ReadonlyMap<string, HubPane[]>,
  tmuxSourceOk: boolean,
  codexSource: HubCodexSource,
): RunBindingIndex {
  const seats = [...seatsByProject.entries()].flatMap(([project, list]) =>
    list.filter((seat) => seat.sessionId !== null).map((seat) => ({ project, seat, callers: seatCallers(seat, panesByProject.get(project) ?? []) })));
  const byOwner = new Map<string, { project: string; runId: string }[]>();
  const byDestination = new Map<string, BoundOwner[]>();
  const unknownByDestination = new Map<string, boolean>();
  const unknownRuns = new Set<string>();
  const markUnknown = (dest: string, runId: string | null): void => {
    unknownByDestination.set(dest, true);
    if (runId !== null) unknownRuns.add(runBindingKey(dest, runId));
  };

  for (const dest of projects) {
    const local = new Set((seatsByProject.get(dest) ?? []).flatMap((s) => (s.sessionId !== null ? [s.sessionId] : [])));
    // Active runs plus one finished candidate per open foreign owner/caller — bounded like the
    // existing projections, never a full-history scan.
    const active = unfinishedRunStartedRows(db, dest).map((row) => ({ row, runId: row.run_id as string, session: row.harness_session ?? null, caller: callerOfRow(row) }));
    const finished = seats.flatMap((owner) => owner.project === dest || owner.seat.sessionId === null ? [] : owner.callers.flatMap((caller) => {
      const result = sessionResultCandidate(db, dest, owner.seat.sessionId as string, [caller]);
      if (!result?.run_id) return [];
      const start = latestStartRowFor(db, dest, result.run_id as string);
      return start && start.harness_session === owner.seat.sessionId
        ? [{ row: start, runId: result.run_id as string, session: start.harness_session, caller: callerOfRow(start) }]
        : [];
    }));
    const rows = [...active, ...finished];

    for (const row of rows) {
      if (row.caller === null || row.session === null || local.has(row.session)) continue;
      if (!callerEvidenceComplete(row.caller, tmuxSourceOk, codexSource)) {
        markUnknown(dest, row.runId);
        continue;
      }
      const matches = seats.filter((s) => s.project !== dest && s.seat.sessionId === row.session && s.callers.includes(row.caller!));
      if (matches.length === 0) continue; // complete evidence, zero compatible seats: genuinely unlinked
      if (matches.length > 1) {
        markUnknown(dest, row.runId); // ambiguous: never choose one
        continue;
      }
      const owner = matches[0];
      const owners = byDestination.get(dest) ?? [];
      const existing = owners.find((o) => o.session === owner.seat.sessionId);
      if (existing) {
        for (const c of owner.callers) if (!existing.callers.includes(c)) existing.callers.push(c);
      } else {
        owners.push({ session: owner.seat.sessionId as string, callers: [...owner.callers] });
      }
      byDestination.set(dest, owners);
      if (row.runId !== null) {
        const refs = byOwner.get(owner.seat.sessionId as string) ?? [];
        refs.push({ project: dest, runId: row.runId });
        byOwner.set(owner.seat.sessionId as string, refs);
      }
    }

    // A finished-only unowned result never reaches the loop above when a source failed (no
    // foreign seat is observable). Bounded lookups over the two visible unlinked result paths are
    // enough to surface their ownership warning (M1 review F2).
    if (!tmuxSourceOk || codexSource === "failed" || codexSource === "truncated") {
      const owners = byDestination.get(dest) ?? [];
      const openSessions = [...local];
      const visibleResults = [
        unownedLastRunFor(db, dest, null, openSessions, owners),
        lastRunFor(db, dest, null, { kind: "unlinked", openSessions, boundOwners: owners }),
      ];
      for (const result of visibleResults) {
        if (result && resultOwnershipUnknown(db, dest, result.runId, local, owners, seats, tmuxSourceOk, codexSource)) {
          markUnknown(dest, result.runId);
        }
      }
    }
  }
  return { byOwner, byDestination, unknownByDestination, unknownRuns };
}

// Whether a visible finished result's ownership is unprovable: an explicit caller/session that is
// not a local open seat, a transport that could hide its caller failed, or the match is ambiguous.
function resultOwnershipUnknown(
  db: Database.Database, dest: string, runId: string, local: ReadonlySet<string>, owners: readonly BoundOwner[],
  seats: readonly { project: string; seat: HubSeat; callers: RunCaller[] }[], tmuxSourceOk: boolean, codexSource: HubCodexSource,
): boolean {
  const start = latestStartRowFor(db, dest, runId);
  if (!start) return false;
  const caller = callerOfRow(start);
  const session = start.harness_session ?? null;
  if (caller === null || session === null || local.has(session)) return false;
  if (owners.some((o) => o.session === session && o.callers.includes(caller))) return false; // already bound: owned, not unknown
  if (!callerEvidenceComplete(caller, tmuxSourceOk, codexSource)) return true;
  return seats.filter((s) => s.project !== dest && s.seat.sessionId === session && s.callers.includes(caller)).length > 1;
}

function latestStartRowFor(db: Database.Database, project: string, runId: string): RawRow | undefined {
  return db.prepare(
    `SELECT * FROM workflow_events
     WHERE project = ? AND run_id = ? AND type = 'run-started' AND emitter != 'jaxos'
     ORDER BY id DESC LIMIT 1`,
  ).get(project, runId) as RawRow | undefined;
}

function runHasFinished(db: Database.Database, project: string, runId: string): boolean {
  return db.prepare(
    "SELECT 1 FROM workflow_events WHERE project = ? AND run_id = ? AND type = 'run-finished' LIMIT 1",
  ).get(project, runId) !== undefined;
}

// The newest finished run of `session` at one destination, with the caller identity its own
// latest start recorded. `callers === null` is the LOCAL case: its own project already proves
// ownership, so a legacy run with no caller identity still counts.
function sessionResultCandidate(
  db: Database.Database, dest: string, session: string, callers: readonly RunCaller[] | null,
): RawRow | null {
  const callerClause = callers ? ` AND json_extract(s.payload, '$.caller') IN (${callers.map(() => "?").join(", ")})` : "";
  // Repeat the lifecycle predicate so SQLite can use the existing partial index.
  const row = db.prepare(
    `SELECT f.* FROM workflow_events f
     JOIN workflow_events s ON s.run_id = f.run_id AND s.type = 'run-started' AND s.emitter != 'jaxos'
       AND s.type IN ('run-started', 'run-finished')
     WHERE f.project = ? AND f.type = 'run-finished' AND f.run_id IS NOT NULL
       AND f.type IN ('run-started', 'run-finished')
       AND s.id = (SELECT MAX(id) FROM workflow_events
         WHERE project = ? AND run_id = f.run_id AND type = 'run-started' AND emitter != 'jaxos'
           AND type IN ('run-started', 'run-finished'))
       AND s.harness_session = ?${callerClause}
     ORDER BY f.id DESC LIMIT 1`,
  ).get(dest, dest, session, ...(callers ?? [])) as RawRow | undefined;
  return row ?? null;
}

// The newest latest-start id in ONE owner's combined set: the session's own runs in its project
// plus the runs bound to it elsewhere. Unbound starts of the same session never suppress a result
// (M1 review F7).
function ownerMaxStartId(
  db: Database.Database, ownerProject: string, refs: readonly { project: string; runId: string }[], session: string,
): number {
  const local = db.prepare(
    `SELECT MAX(id) AS id FROM workflow_events
     WHERE id IN (SELECT MAX(id) FROM workflow_events
       WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL
       GROUP BY run_id)
       AND harness_session = ?`,
  ).get(ownerProject, session) as { id: number | null };
  let max = local.id ?? 0;
  for (const ref of refs) {
    if (ref.project === ownerProject) continue;
    const start = latestStartRowFor(db, ref.project, ref.runId);
    if (start && (start.id as number) > max) max = start.id as number;
  }
  return max;
}

// One open seat's combined run view: its own project's active runs plus every bound foreign run.
// Only run facts merge — local timeline/heartbeat/action/status stay exactly project-scoped.
// Foreign candidates and the suppression max are limited to the owner's bound refs plus its local
// runs: a result at a destination where the session is locally open belongs to that local seat,
// and an unbound start never suppresses a bound result (M1 review F7).
function ownerCombinedRuns(
  db: Database.Database, ownerProject: string, session: string, callers: readonly RunCaller[],
  refs: readonly { project: string; runId: string }[], readChildLogTail: ChildLogTailReader | null,
  relToRepos: RelToRepos | null,
): Pick<HubScopedActivity, "activeRun" | "activeRuns" | "lastRun"> {
  const rows: { project: string; row: RawRow }[] = unfinishedRunStartedRows(db, ownerProject, { kind: "session", session })
    .map((row) => ({ project: ownerProject, row }));
  for (const ref of refs) {
    if (ref.project === ownerProject) continue;
    const start = latestStartRowFor(db, ref.project, ref.runId);
    if (start && !runHasFinished(db, ref.project, ref.runId)) rows.push({ project: ref.project, row: start });
  }
  rows.sort((a, b) => (b.row.id as number) - (a.row.id as number));

  const activeRuns: HubActiveRunSummary[] = rows.map(({ project, row }) => ({
    ...activeRunFields(rowOf(row)),
    role: row.role,
    ...(project !== ownerProject ? { destinationProject: project } : {}),
  }));
  let activeRun: HubActiveRun | null = null;
  if (rows.length > 0) {
    const newest = rows[0];
    const row = rowOf(newest.row);
    const fields = activeRunFields(row);
    activeRun = {
      ...fields, count: rows.length, lastStep: activeRunLastStep(readChildLogTail, row, fields.kind),
      ...(newest.project !== ownerProject ? { destinationProject: newest.project } : {}),
    };
  }

  const maxStartId = ownerMaxStartId(db, ownerProject, refs, session);
  // The owner's own project proves local ownership without a caller identity; a foreign
  // destination must be a validated bound ref AND prove the caller matched this seat's harness.
  const candidateDests: { project: string; callers: readonly RunCaller[] | null }[] = [
    { project: ownerProject, callers: null },
    ...[...new Set(refs.map((r) => r.project))].filter((d) => d !== ownerProject).map((d) => ({ project: d, callers })),
  ];
  let best: { project: string; row: RawRow } | null = null;
  for (const dest of candidateDests) {
    const candidate = sessionResultCandidate(db, dest.project, session, dest.callers);
    if (!candidate || (candidate.id as number) <= maxStartId) continue;
    if (best === null || (candidate.id as number) > (best.row.id as number)) best = { project: dest.project, row: candidate };
  }
  const lastRun = best ? finishedRunProjection(db, best.project, rowOf(best.row), relToRepos, ownerProject) : null;
  return { activeRun, activeRuns, lastRun };
}

// Session cards. With two or more open sessions the board always splits; with exactly one, only
// when there is unlinked work — buildMission decides that, since retained worktrees come from their
// own poll. With NO open session it is returned only while an unlinked run is still in flight:
// every remaining run is unlinked, and the board shows it on the unlinked-runs card instead of an
// idle project card. No open session and no in-flight unlinked run: null — the project card.
// A seat with no recorded session owns no activity or runs.
// Per-run ownership warning projection (M1 review F2/F6): only rows the binding pass could not
// prove carry it. The flag is derived per poll and never changes a result's outcome.
function markUnknownRun<T extends { runId: string; ownershipUnknown?: boolean }>(
  run: T, project: string, bindings: RunBindingIndex | null,
): T {
  return bindings?.unknownRuns.has(runBindingKey(project, run.runId)) ? { ...run, ownershipUnknown: true } : run;
}

function annotateUnlinked(activity: HubScopedActivity, project: string, bindings: RunBindingIndex | null): HubScopedActivity {
  if (!bindings || bindings.unknownRuns.size === 0) return activity;
  return {
    ...activity,
    activeRun: activity.activeRun ? markUnknownRun(activity.activeRun, project, bindings) : null,
    activeRuns: activity.activeRuns.map((run) => markUnknownRun(run, project, bindings)),
    lastRun: activity.lastRun ? markUnknownRun(activity.lastRun, project, bindings) : null,
  };
}

export function getSessionSplit(
  db: Database.Database, project: string, panes: HubPane[], codexSessions: HubCodexSession[], now: number,
  readChildLogTail: ChildLogTailReader | null = null, relToRepos: RelToRepos | null = null,
  sessionNames: ReadonlyMap<string, string> | null = null, bindings: RunBindingIndex | null = null,
): HubSessionSplit | null {
  const seats = sessionSeats(panes, codexSessions).map((seat) => ({
    ...seat,
    name: seat.sessionId ? sessionNames?.get(seat.sessionId) ?? null : null,
  }));
  const boundOwners = bindings?.byDestination.get(project) ?? [];
  const openSessions = seats.flatMap((seat) => (seat.sessionId !== null ? [seat.sessionId] : []));
  const unlinkedScope: RunScope = { kind: "unlinked", openSessions, boundOwners };
  if (seats.length === 0 && activeRunsFor(db, project, unlinkedScope).length === 0) return null;
  const unlinked: HubScopedActivity = annotateUnlinked(scopedActivity(db, project, unlinkedScope, now, readChildLogTail, relToRepos), project, bindings);
  const unowned = unownedLastRunFor(db, project, relToRepos, openSessions, boundOwners);
  const unownedLastRun = unowned ? markUnknownRun(unowned, project, bindings) : null;
  const ownershipUnknown = unlinked.activeRuns.length > 0 || unownedLastRun !== null ? bindings?.unknownByDestination.get(project) === true : false;
  if (seats.length === 0) {
    return { seats: [], unlinked, unownedLastRun, ...(ownershipUnknown ? { unlinkedOwnershipUnknown: true } : {}) };
  }
  return {
    seats: seats.map((seat) => {
      let activity = seat.sessionId !== null
        ? scopedActivity(db, project, { kind: "session", session: seat.sessionId }, now, readChildLogTail, relToRepos)
        : emptyActivity(now);
      const refs = seat.sessionId !== null ? bindings?.byOwner.get(seat.sessionId) : undefined;
      if (seat.sessionId !== null && refs && refs.length > 0) {
        activity = { ...activity, ...ownerCombinedRuns(db, project, seat.sessionId, seatCallers(seat, panes), refs, readChildLogTail, relToRepos) };
      }
      return { ...seat, activity };
    }),
    unlinked,
    unownedLastRun,
    ...(ownershipUnknown ? { unlinkedOwnershipUnknown: true } : {}),
  };
}

export function getHubData(
  db: Database.Database,
  live: LiveSnapshot,
  statusMtimes: Record<string, string | undefined>,
  codex: CodexSnapshot | null = null,
  now: number = Date.now(),
  tmuxSourceOk = true,
  readChildLogTail: ChildLogTailReader | null = null,
  relToRepos: RelToRepos | null = null,
  codexAbsent = false,
  sessionNames: ReadonlyMap<string, string> | null = null,
): HubEnvelopeData {
  const { projects, historicalTruncated } = getHubMembership(db, live, now);
  const codexSource: HubCodexSource =
    codexAbsent ? "absent" :
    codex === null ? "failed" : codex.ok ? (codex.truncated ? "truncated" : "ok") : "failed";
  // Object.create(null): `project` is externally sourced (derived from repo dir names) — a plain
  // {} would let a project literally named "__proto__" silently change the object's prototype
  // instead of becoming an enumerable entry, dropping it from the JSON envelope (Finding 6).
  const byProject: Record<string, HubProject> = Object.create(null);
  // Pass 1: every project's live panes and native sessions. Cross-project run ownership can only
  // be resolved once ALL open seats are known (spec: bindings are derived after assembly).
  const panesByProject = new Map<string, HubPane[]>();
  const codexByProject = new Map<string, { sessions: HubCodexSession[]; untracked: boolean }>();
  const terminals = codexTerminalBindings(codex, tmuxSourceOk ? live.codexTerminals ?? [] : []);
  for (const project of projects) {
    panesByProject.set(project, getProjectPanes(db, project, live, now));
    const codexProj = getCodexSessions(db, project, codex, now);
    const sessions = codexProj.sessions.map((session) => {
      const binding = terminals.get(session.threadId);
      return binding?.project === project ? { ...session, terminal: binding.terminal } : session;
    });
    codexByProject.set(project, { sessions, untracked: codexProj.untracked });
  }
  const bindings = buildRunBindings(
    db, projects,
    new Map(projects.map((project) => [project, sessionSeats(panesByProject.get(project) ?? [], codexByProject.get(project)?.sessions ?? [])])),
    panesByProject, tmuxSourceOk, codexSource,
  );
  for (const project of projects) {
    const panes = panesByProject.get(project) ?? [];
    const codexProj = codexByProject.get(project) ?? { sessions: [], untracked: false };
    const pendingQuestion = panes.find((p) => p.pendingQuestion)?.pendingQuestion ?? null;
    const codexSessions = codexProj.sessions;
    const codexUntracked = codexProj.untracked;
    // hasOwnProperty guard: `statusMtimes` is caller-built from external project dir names too
    // (same Finding 6 hazard) — a plain `statusMtimes["__proto__"]` read returns Object.prototype
    // itself (truthy, not a string) instead of undefined, which would crash countFreshEvents below.
    const mtime = Object.prototype.hasOwnProperty.call(statusMtimes, project) ? statusMtimes[project] : undefined;
    const freshnessCount = mtime ? countFreshEvents(db, project, mtime) : 0;
    const newestRow = db
      .prepare("SELECT MAX(ts) AS ts FROM workflow_events WHERE project = ? AND emitter != 'jaxos'")
      .get(project) as { ts: string | null };
    const lastRun = lastRunFor(db, project, relToRepos);
    byProject[project] = {
      panes,
      codexSessions,
      codexUntracked,
      pendingQuestion,
      freshnessCount,
      newestEventTs: newestRow.ts,
      timeline: getProjectTimeline(db, project),
      activeRun: activeRunFor(db, project, readChildLogTail),
      activeRuns: activeRunsFor(db, project),
      lastRun: lastRun ? markUnknownRun(lastRun, project, bindings) : null,
      loopSummary: getLoopSummary(db, project),
      heartbeat: heartbeatFor(db, project, now),
      lastAction: lastActionFor(db, project, now),
    };
    const split = getSessionSplit(db, project, panes, codexSessions, now, readChildLogTail, relToRepos, sessionNames, bindings);
    if (split) byProject[project].split = split;
  }
  // spec §10, round 3 F1: a STANDALONE scan, no membership filter — a pinned/hidden project with
  // zero workflow_events rows and no live pane still gets its row, independent of `byProject`.
  const prefs = getProjectPrefs(db);
  const settings = { archiveAfterDays: getArchiveAfterDays(db) };
  return { byProject, historicalTruncated, codexSource, tmuxSource: tmuxSourceOk ? "ok" : "failed", prefs, settings };
}

// ---- M3a execution history (migration 14) ---------------------------------------------------
// One indexed grouped route over the existing durable event ledger. Only the selected page's
// joined payloads are materialized; the history projection never reuses finishedRunProjection's
// payload-derived artifact paths (reportRel/targetRel) and never changes unfinishedRunStartedRows.

function ensureTsMsFunction(db: Database.Database): void {
  try {
    db.function("jaxos_ts_ms", { deterministic: true }, (value: unknown) =>
      typeof value === "string" && value.length <= 128 && Number.isFinite(Date.parse(value))
        ? Date.parse(value) : null);
  } catch {
    // already registered on this connection
  }
}

// Implementation bound for malformed legacy input, mirroring lib/executions.ts. Not a new
// date-format restriction: a real timestamp is far shorter than this.
const EXECUTION_TS_MAX = 128;

function executionEventBase(prefix: string): string {
  return `${prefix}run_id IS NOT NULL AND ${prefix}type IN ('run-started', 'run-finished')
    AND length(${prefix}project) BETWEEN 1 AND 64 AND ${prefix}project NOT GLOB '*[^ -~]*'
    AND length(${prefix}run_id) = 12 AND ${prefix}run_id NOT GLOB '*[^0-9a-f]*'`;
}

// Bounded scalar projection of a stored event. The payload itself never leaves this expression:
// only allowlisted kind/contract/result/verdict values are exposed to grouping, filtering and
// finish-conflict signatures, and the full payload is joined back only for selected page rows.
function executionScalarColumns(prefix: string): string {
  const payload = `${prefix}payload`;
  return `CASE WHEN ${prefix}type = 'run-started' THEN
      CASE WHEN json_valid(${payload}) THEN
        CASE WHEN json_extract(${payload}, '$.kind') IN ('build','spec','plan','diff','merge')
          THEN json_extract(${payload}, '$.kind') END END END AS kind,
    CASE WHEN ${prefix}type = 'run-finished' THEN
      CASE WHEN json_valid(${payload}) THEN
        CASE WHEN json_extract(${payload}, '$.contract_status') IN ('ok','missing','invalid','cancelled','interrupted')
          THEN json_extract(${payload}, '$.contract_status') ELSE 'invalid' END
      ELSE 'invalid' END END AS contract,
    CASE WHEN ${prefix}type = 'run-finished' THEN
      CASE WHEN json_valid(${payload}) THEN
        CASE WHEN json_extract(${payload}, '$.result') IN ('success','failure','blocked')
          THEN json_extract(${payload}, '$.result') END END END AS result,
    CASE WHEN ${prefix}type = 'run-finished' THEN
      CASE WHEN json_valid(${payload}) THEN
        CASE WHEN json_extract(${payload}, '$.verdict') IN ('approve','approve-with-changes','reject')
          THEN json_extract(${payload}, '$.verdict') END END END AS verdict`;
}

function executionEventCte(window: string, restriction: string): string {
  return `ev AS (
  SELECT id, project, run_id, type, role, emitter, ts, ${executionScalarColumns("")}
  FROM workflow_events
  WHERE ${window} AND ${executionEventBase("")}${restriction}
)`;
}

// One SQL projection of "latest admissible start/finish + first valid start + latest valid
// finish" per destination/run. `s`/`f`/`g` are IDs only; `fc` counts distinct bounded scalar
// finish signatures for the selected attempt; `r` mirrors lib/executions.ts's mapper.
const EXECUTION_GROUPED = `s AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos'
  GROUP BY project, run_id
), f AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-finished' AND role IN ('builder','reviewer')
  GROUP BY project, run_id
), fs AS (
  SELECT project, run_id, MIN(id) AS id FROM ev
  WHERE type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos'
    AND jaxos_ts_ms(ts) IS NOT NULL
  GROUP BY project, run_id
), ff AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-finished' AND role IN ('builder','reviewer') AND jaxos_ts_ms(ts) IS NOT NULL
  GROUP BY project, run_id
), g AS (
  SELECT project, run_id, MAX(id) AS latest_id FROM ev
  WHERE (type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos')
     OR (type = 'run-finished' AND role IN ('builder','reviewer'))
  GROUP BY project, run_id
), fc AS (
  SELECT ev.project, ev.run_id,
    COUNT(DISTINCT ev.role || '|' || ev.contract || '|' ||
      COALESCE(ev.result, '') || '|' || COALESCE(ev.verdict, '')) AS conflicts
  FROM ev LEFT JOIN s ON s.project = ev.project AND s.run_id = ev.run_id
  WHERE ev.type = 'run-finished' AND ev.role IN ('builder','reviewer')
    AND (s.id IS NULL OR ev.id > s.id)
  GROUP BY ev.project, ev.run_id
), q AS (
  SELECT g.project AS project, g.run_id AS run_id, g.latest_id AS latest_id,
    s.id AS start_id, f.id AS finish_id, fs.id AS first_start_id, ff.id AS last_finish_id,
    COALESCE(evs.role, evf.role) AS role,
    evs.kind AS kind,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN 1 ELSE 0 END AS terminal,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.contract ELSE NULL END AS contract,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.result ELSE NULL END AS result,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.verdict ELSE NULL END AS verdict,
    CASE WHEN s.id IS NOT NULL AND f.id IS NOT NULL AND evs.role != evf.role THEN 1 ELSE 0 END AS role_conflict
  FROM g
  LEFT JOIN s ON s.project = g.project AND s.run_id = g.run_id
  LEFT JOIN f ON f.project = g.project AND f.run_id = g.run_id
  LEFT JOIN ev evs ON evs.id = s.id
  LEFT JOIN ev evf ON evf.id = f.id
  LEFT JOIN fs ON fs.project = g.project AND fs.run_id = g.run_id
  LEFT JOIN ff ON ff.project = g.project AND ff.run_id = g.run_id
), r AS (
  SELECT q.*,
    CASE
      WHEN q.terminal = 0 THEN 'open'
      WHEN q.contract IN ('cancelled','interrupted') THEN q.contract
      WHEN q.role = 'builder' AND q.contract IN ('ok','missing','invalid') THEN COALESCE(q.result, 'unknown')
      WHEN q.role = 'reviewer' AND q.contract = 'ok' THEN COALESCE(q.verdict, 'unknown')
      ELSE 'unknown' END AS outcome,
    CASE
      WHEN q.kind = 'merge' THEN 1
      WHEN q.kind = 'build' AND COALESCE(q.role, '') != 'builder' THEN 1
      WHEN q.kind IN ('spec','plan','diff') AND COALESCE(q.role, '') != 'reviewer' THEN 1
      WHEN q.role_conflict = 1 THEN 1
      ELSE 0 END AS conflict
  FROM q
)`;

export type ExecutionPage = { rows: ExecutionRow[]; nextCursor: string | null };

type ExecutionQueryRow = {
  destination: string;
  runId: string;
  latestId: number;
  startId: number | null;
  startRole: string | null;
  startTs: string | null;
  startPayload: string | null;
  finishId: number | null;
  finishRole: string | null;
  finishTs: string | null;
  finishPayload: string | null;
  firstStartTs: string | null;
  lastFinishTs: string | null;
  finishConflict: number;
};

// Every payload leaving this DB layer passes the one projectPayload boundary.
function projectedStoredPayload(
  type: "run-started" | "run-finished", raw: string | null,
): Record<string, unknown> | null {
  return raw === null ? null : projectPayload(type, parseStoredPayload(raw));
}

function executionFacts(row: ExecutionQueryRow): ExecutionFacts {
  return {
    project: row.destination,
    runId: row.runId,
    latestEventId: row.latestId,
    start: row.startId === null ? null : {
      id: row.startId, role: row.startRole, ts: row.startTs ?? "",
      payload: projectedStoredPayload("run-started", row.startPayload),
    },
    finish: row.finishId === null ? null : {
      id: row.finishId, role: row.finishRole, ts: row.finishTs ?? "",
      payload: projectedStoredPayload("run-finished", row.finishPayload),
    },
    firstStartTs: row.firstStartTs,
    lastFinishTs: row.lastFinishTs,
    finishConflict: row.finishConflict === 1,
  };
}

// Validates the cursor against the current filter identity, the frozen fence and actual order
// before any row is read. A future fence, an impossible ordering or an identity mismatch refuses.
function executionCursorCutoff(
  db: Database.Database, filters: ExecutionFilters, cursor: ExecutionCursor | null, nowMs: number,
): { cutoffMs: number | null; fence: number } {
  const maxId = (db.prepare("SELECT COALESCE(MAX(id), 0) AS id FROM workflow_events").get() as { id: number }).id;
  const identity = executionFilterIdentity(filters);
  if (cursor === null) {
    const cutoff = executionPeriodCutoff(filters.period, nowMs);
    return { cutoffMs: cutoff === null ? null : Date.parse(cutoff), fence: maxId };
  }
  if (cursor.identity !== identity) throw new Error("invalid cursor");
  if (cursor.lastId > cursor.fence || cursor.fence > maxId) throw new Error("invalid cursor");
  const expectedCutoff = filters.period === "all" ? null : cursor.cutoff;
  if (filters.period !== "all" && expectedCutoff === null) throw new Error("invalid cursor");
  return { cutoffMs: expectedCutoff === null ? null : Date.parse(expectedCutoff), fence: cursor.fence };
}

// The exact statement queryExecutions runs. Exported so an independent check can EXPLAIN the
// actual query planner decision instead of a lookalike SQL string. The pre-limit CTEs carry IDs
// and bounded scalars only; full payloads are joined only for the selected page rows.
export function buildExecutionQuery(
  filters: ExecutionFilters, cursor: ExecutionCursor | null, fence: number, cutoffMs: number | null,
): { sql: string; params: unknown[] } {
  const where: string[] = ["(r.kind IS NULL OR r.kind != 'merge')"];
  const params: unknown[] = [fence];

  let restriction = "";
  if (filters.run !== null) {
    restriction = " AND project = ? AND run_id = ?";
    params.push(filters.run.project, filters.run.runId);
  } else if (filters.project !== null) {
    restriction = " AND project = ?";
    params.push(filters.project);
  }

  if (filters.kind === "build" || filters.kind === "review") {
    where.push("r.role = ?");
    params.push(filters.kind === "build" ? "builder" : "reviewer");
    where.push("r.conflict = 0");
  } else if (filters.kind !== "all") {
    where.push("r.kind = ?");
    params.push(filters.kind);
    where.push("r.conflict = 0");
  }
  if (filters.state === "open" || filters.state === "finished") {
    where.push("r.terminal = ?");
    params.push(filters.state === "open" ? 0 : 1);
  } else if (filters.state !== "all") {
    where.push("r.terminal = 1 AND r.outcome = ?");
    params.push(filters.state);
  }
  if (cutoffMs !== null) {
    where.push("jaxos_ts_ms(COALESCE(fsr.ts, ffr.ts)) >= ?");
    params.push(cutoffMs);
  }
  if (cursor !== null) {
    where.push(`(r.latest_id < ? OR (r.latest_id = ? AND (r.project > ? OR (r.project = ? AND r.run_id > ?))))`);
    params.push(cursor.lastId, cursor.lastId, cursor.project, cursor.project, cursor.runId);
  }

  const sql = `WITH
  ${executionEventCte("id <= ?", restriction)},
  ${EXECUTION_GROUPED},
  page AS (
    SELECT r.project AS destination, r.run_id AS runId, r.latest_id AS latestId,
      r.start_id AS startId, evs.role AS startRole, evs.ts AS startTs,
      r.finish_id AS finishId, evf.role AS finishRole, evf.ts AS finishTs,
      fsr.ts AS firstStartTs, ffr.ts AS lastFinishTs,
      CASE WHEN COALESCE(fc.conflicts, 0) > 1 THEN 1 ELSE 0 END AS finishConflict
    FROM r
    LEFT JOIN ev evs ON evs.id = r.start_id
    LEFT JOIN ev evf ON evf.id = r.finish_id
    LEFT JOIN ev fsr ON fsr.id = r.first_start_id
    LEFT JOIN ev ffr ON ffr.id = r.last_finish_id
    LEFT JOIN fc ON fc.project = r.project AND fc.run_id = r.run_id
    WHERE ${where.join(" AND ")}
    ORDER BY r.latest_id DESC, r.project ASC, r.run_id ASC
    LIMIT ?
  )
  SELECT page.destination, page.runId, page.latestId, page.startId, page.startRole, page.startTs,
    sr.payload AS startPayload, page.finishId, page.finishRole, page.finishTs,
    fr.payload AS finishPayload, page.firstStartTs, page.lastFinishTs, page.finishConflict
  FROM page
  LEFT JOIN workflow_events sr ON sr.id = page.startId
  LEFT JOIN workflow_events fr ON fr.id = page.finishId
  ORDER BY page.latestId DESC, page.destination ASC, page.runId ASC`;
  params.push(filters.limit + 1);
  return { sql, params };
}

export function queryExecutions(
  db: Database.Database,
  filters: ExecutionFilters,
  cursor: ExecutionCursor | null = null,
  nowMs = Date.now(),
): ExecutionPage {
  ensureTsMsFunction(db);
  const { cutoffMs, fence } = executionCursorCutoff(db, filters, cursor, nowMs);
  const { sql, params } = buildExecutionQuery(filters, cursor, fence, cutoffMs);
  const rows = db.prepare(sql).all(...params) as ExecutionQueryRow[];
  const pageRows = rows.slice(0, filters.limit);
  const mapped = pageRows.flatMap((row) => {
    const built = buildExecutionRow(executionFacts(row));
    return built === null ? [] : [built];
  });
  const last = pageRows.at(-1);
  const nextCursor = rows.length > filters.limit && last
    ? encodeExecutionCursor({
        v: 1,
        fence,
        lastId: last.latestId,
        project: last.destination,
        runId: last.runId,
        cutoff: filters.period === "all" || cutoffMs === null ? null : new Date(cutoffMs).toISOString(),
        identity: executionFilterIdentity(filters),
      })
    : null;
  return { rows: mapped, nextCursor };
}

export type ExecutionSelector = { destination: string; runId: string };

export type CurrentExecutionState = {
  destination: string;
  runId: string;
  row: ExecutionRow | null;
  startEventId: number | null;
  finishEventId: number | null;
  attemptStartedAt: string | null;
  // Server-only: the recorded tmux session of the current attempt, never exposed as a row field.
  attemptSession: string | null;
};

// Current start/finish facts for at most 20 requested runs, in ONE bounded statement. The
// inspection route re-resolves client selectors through this, never trusting client facts. The
// statement selects grouped IDs/scalars only and joins payloads for the selected attempts, so a
// legacy run with thousands of repeated-ID events still materializes one facts row.
export function getCurrentRunStates(
  db: Database.Database,
  selectors: readonly ExecutionSelector[],
): CurrentExecutionState[] {
  const bounded = selectors.slice(0, 20).filter((s) =>
    PROJECT_LABEL.test(s.destination) && RUN_ID_RE.test(s.runId));
  if (bounded.length === 0) return [];
  ensureTsMsFunction(db);
  const values = bounded.map(() => "(?, ?, ?)").join(", ");
  const params: unknown[] = [];
  bounded.forEach((selector, index) => params.push(index, selector.destination, selector.runId));

  const rows = db.prepare(
    `WITH
    sel(idx, project, run_id) AS (VALUES ${values}),
    ev AS (
      SELECT e.id, e.project, e.run_id, e.type, e.role, e.emitter, e.ts, ${executionScalarColumns("e.")}
      FROM workflow_events e
      JOIN sel ON e.project = sel.project AND e.run_id = sel.run_id
      WHERE ${executionEventBase("e.")}
    ),
    ${EXECUTION_GROUPED}
    SELECT sel.idx AS idx, sel.project AS destination, sel.run_id AS runId, r.latest_id AS latestId,
      r.start_id AS startId, evs.role AS startRole, evs.ts AS startTs, sr.payload AS startPayload,
      r.finish_id AS finishId, evf.role AS finishRole, evf.ts AS finishTs, fr.payload AS finishPayload,
      fsr.ts AS firstStartTs, ffr.ts AS lastFinishTs,
      CASE WHEN COALESCE(fc.conflicts, 0) > 1 THEN 1 ELSE 0 END AS finishConflict
    FROM sel
    LEFT JOIN r ON r.project = sel.project AND r.run_id = sel.run_id
    LEFT JOIN ev evs ON evs.id = r.start_id
    LEFT JOIN ev evf ON evf.id = r.finish_id
    LEFT JOIN workflow_events sr ON sr.id = r.start_id
    LEFT JOIN workflow_events fr ON fr.id = r.finish_id
    LEFT JOIN ev fsr ON fsr.id = r.first_start_id
    LEFT JOIN ev ffr ON ffr.id = r.last_finish_id
    LEFT JOIN fc ON fc.project = r.project AND fc.run_id = r.run_id
    ORDER BY sel.idx`,
  ).all(...params) as {
    idx: number; destination: string; runId: string; latestId: number | null;
    startId: number | null; startRole: string | null; startTs: string | null; startPayload: string | null;
    finishId: number | null; finishRole: string | null; finishTs: string | null; finishPayload: string | null;
    firstStartTs: string | null; lastFinishTs: string | null; finishConflict: number;
  }[];

  return rows.map((row) => {
    const startPayload = projectedStoredPayload("run-started", row.startPayload);
    const finishPayload = projectedStoredPayload("run-finished", row.finishPayload);
    const start: ExecutionEventFact | null = row.startId === null ? null : {
      id: row.startId, role: row.startRole, ts: row.startTs ?? "", payload: startPayload,
    };
    const finish: ExecutionEventFact | null = row.finishId === null ? null : {
      id: row.finishId, role: row.finishRole, ts: row.finishTs ?? "", payload: finishPayload,
    };
    const built = buildExecutionRow({
      project: row.destination,
      runId: row.runId,
      latestEventId: row.latestId ?? 0,
      start,
      finish,
      firstStartTs: row.firstStartTs,
      lastFinishTs: row.lastFinishTs,
      finishConflict: row.finishConflict === 1,
    });
    return {
      destination: row.destination,
      runId: row.runId,
      row: built,
      startEventId: start?.id ?? null,
      finishEventId: finish?.id ?? null,
      attemptStartedAt: built?.attemptStartedAt ?? null,
      attemptSession: start && typeof start.payload?.session === "string"
        && start.payload.session.length > 0 && start.payload.session.length <= LIMITS.session
        && !CONTROL_CHARS_RE.test(start.payload.session) ? start.payload.session : null,
    };
  });
}

// M5 Task 2: bounded last-known logical pane context. This is display provenance ONLY: it
// reads the newest agent event already stored for a validated (pane, server incarnation) key
// and never proves an OS process owns a run, nor infers a child executor. null means unknown.
export type LastKnownPaneContext = {
  project: string;
  role: string | null;
  session: string | null;
  observedAt: string;
};

export function lastKnownPaneContext(
  db: Database.Database,
  pane: string,
  tmuxIncarnation: string | null,
): LastKnownPaneContext | null {
  if (!pane || !tmuxIncarnation) return null;
  const row = db.prepare(
    `SELECT project, role, harness_session, ts FROM workflow_events
     WHERE pane_key = ? AND pane IS NOT NULL AND ${paneAgentFilter()}
     ORDER BY id DESC LIMIT 1`,
  ).get(paneKey(pane, tmuxIncarnation)) as
    | { project: string; role: string | null; harness_session: string | null; ts: string }
    | undefined;
  if (!row) return null;
  return { project: row.project, role: row.role, session: row.harness_session, observedAt: row.ts };
}
