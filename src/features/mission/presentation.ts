import type { DispatchFields, DispatchOption, DispatchRequestBody, LastLineResult, MissionCard, MissionLastRun, MissionPane, MissionState } from "./types";

// ---- Round 3, item 3: status pill duration + subagent suffix ------------------------------
export function statusPillSuffix(card: Pick<MissionCard, "activeRun" | "sessions" | "headline">, nowMs: number): { minutes: number | null; subagentCount: number } {
  let subagentCount = 0;
  // T2/F3: track the newest FINITE epoch directly — a session's lastEventTs can be an
  // unparseable string, and comparing against it via Date.parse (NaN) silently blocked every
  // later, valid timestamp from ever winning.
  let newestMs: number | null = null;
  const consider = (ts: string | null) => {
    if (!ts) return;
    const ms = Date.parse(ts);
    if (Number.isFinite(ms) && (newestMs === null || ms > newestMs)) newestMs = ms;
  };
  for (const s of card.sessions) {
    if (s.transport === "tmux") {
      for (const p of s.panes) {
        subagentCount += p.subagentCount;
        consider(p.lastEventTs);
      }
    } else {
      subagentCount += s.subagentCount;
      consider(s.lastEventTs);
    }
  }
  // T2: elapsed minutes only mean anything while a run is actually elapsing — idle/waiting/
  // unknown headlines never show it (subagentCount is unaffected).
  let minutes: number | null = null;
  if (card.headline === "working" || card.headline === "stuck" || card.headline === "needs-you") {
    const runMs = card.activeRun?.startedAt ? Date.parse(card.activeRun.startedAt) : NaN;
    const ms = Number.isFinite(runMs) ? runMs : newestMs;
    minutes = ms !== null && Number.isFinite(ms) ? Math.max(0, Math.floor((nowMs - ms) / 60000)) : null;
  }
  return { minutes, subagentCount };
}

// F2: the WORST pane state across a tmux session's panes, for the compact-face session line —
// deliberately a DIFFERENT order than STATE_RANK (headlineFor's own worst-of), because a source
// outage ("unknown") on one pane must never outrank a genuinely bad state on another.
const PANE_LINE_STATE_RANK: Record<MissionState, number> = {
  "needs-you": 5, stuck: 4, working: 3, waiting: 2, idle: 1, unknown: 0,
};

export function worstPaneState(panes: MissionPane[]): MissionState {
  return panes.reduce((worst, p) => (PANE_LINE_STATE_RANK[p.state] > PANE_LINE_STATE_RANK[worst] ? p.state : worst), "unknown" as MissionState);
}

// ---- Round 3, item 5: elapsed-minutes + the stuck/gate "last" line precedence -------------
export function elapsedMinutesSince(ts: string, nowMs: number): number | null {
  const ms = Date.parse(ts);
  if (!Number.isFinite(ms)) return null;
  return Math.max(0, Math.floor((nowMs - ms) / 60000));
}

// F7 (cold review 92a14d784fb3) fix: an unparseable `ts` used to get latched in as the running
// "newest" the first time it was seen (the old `newest === null` branch didn't check finiteness),
// which then blocked every later, valid timestamp from ever winning (`Date.parse(ts) >
// Date.parse(newest))` is `NaN > NaN` — always false). Track the running max as a NUMBER
// (`newestMs`), seeded at `-Infinity`, and skip any `ts` whose `Date.parse` isn't finite.
function newestSessionEventTs(card: Pick<MissionCard, "sessions">): string | null {
  let newest: string | null = null;
  let newestMs = -Infinity;
  for (const s of card.sessions) {
    const tss = s.transport === "tmux" ? s.panes.map((p) => p.lastEventTs) : [s.lastEventTs];
    for (const ts of tss) {
      if (!ts) continue;
      const ms = Date.parse(ts);
      if (Number.isFinite(ms) && ms > newestMs) {
        newestMs = ms;
        newest = ts;
      }
    }
  }
  return newest;
}
// Rung 1: the FIRST pane/session whose own `state === "stuck"` — only ITS declared-minutes
// capsule counts, never a non-stuck pane's capsule data even when one happens to carry it
// (F7 fix: the original loop scanned every pane's capsule fields regardless of state). The
// capsule is used only when its declaredAt both parses AND is not in the future
// (`Date.parse(declaredAt) <= nowMs`); a future value falls straight to rung 2, it is never
// clamped in place. Rung 2: the newest lastEventTs across the whole card. Rung 3: card.updated.
// Rung 4: null — never a "· há 0 min" fabricated from nothing.
export function stuckLine(card: Pick<MissionCard, "sessions" | "updated">, nowMs: number): LastLineResult {
  let firstStuckPane: { capsuleMinutes: number | null; capsuleDeclaredAt: string | null } | null = null;
  outer: for (const s of card.sessions) {
    const panes = s.transport === "tmux" ? s.panes : [s];
    for (const p of panes) {
      if (p.state === "stuck") {
        firstStuckPane = p;
        break outer;
      }
    }
  }
  if (firstStuckPane && firstStuckPane.capsuleMinutes !== null && firstStuckPane.capsuleDeclaredAt !== null) {
    const declaredMs = Date.parse(firstStuckPane.capsuleDeclaredAt);
    if (Number.isFinite(declaredMs) && declaredMs <= nowMs) {
      const elapsed = elapsedMinutesSince(firstStuckPane.capsuleDeclaredAt, nowMs);
      if (elapsed !== null) return { key: "stuckLine", declared: firstStuckPane.capsuleMinutes, elapsed };
    }
  }
  const sessionTs = newestSessionEventTs(card);
  if (sessionTs) {
    const elapsed = elapsedMinutesSince(sessionTs, nowMs);
    if (elapsed !== null) return { key: "stuckLineFallback", elapsed };
  }
  const elapsed = elapsedMinutesSince(card.updated, nowMs);
  return elapsed !== null ? { key: "stuckLineFallback", elapsed } : null;
}

// One rung: card.updated (the gate is set by status.md). Null when unparseable.
export function gateWaitingLine(card: Pick<MissionCard, "updated">, nowMs: number): LastLineResult {
  // The gate's age is status.md's own `updated` — the same timestamp the inbox gate row shows;
  // session activity is the tech lead working on the approval, not the wait itself.
  const elapsed = elapsedMinutesSince(card.updated, nowMs);
  return elapsed !== null ? { key: "gateWaitingLine", elapsed } : null;
}
// Files links are repos-root relative: prepend the project's discovered location, falling back to
// the basename identity for a direct child (which omits `path`).
export function artifactRel(card: Pick<MissionCard, "dir" | "path">, rel: string): string {
  return `${card.path ?? card.dir}/${rel}`;
}

// A foreign run's artifact base is ITS destination's discovered location, never the parent's
// root. A destination that was not discovered has no guessed fallback — its links are suppressed
// upstream (null rel), so this only ever receives a real base.
export function artifactRelForRun(
  card: Pick<MissionCard, "dir" | "path">,
  run: Pick<MissionLastRun, "destinationProject" | "destinationPath">,
  rel: string,
): string {
  if (run.destinationProject === undefined) return artifactRel(card, rel);
  return run.destinationPath !== undefined ? `${run.destinationPath}/${rel}` : rel;
}

// ---- Round 3, item 10: the heartbeat sparkline's SVG path (viewBox "0 0 200 26") ----------
export function heartbeatPath(minutes: number[]): string {
  const max = Math.max(1, ...minutes);
  const points = minutes.map((n, i) => {
    const x = (i * 200) / Math.max(1, minutes.length - 1);
    const y = 26 - (n / max) * 22 - 2;
    return `${x.toFixed(2)} ${y.toFixed(2)}`;
  });
  return points.length === 0 ? "" : `M${points[0]} ${points.slice(1).map((p) => `L${p}`).join(" ")}`;
}

// ---- Round 3, item 11: the last-run findings badge — highest non-zero severity wins -------
export function worstFinding(findings: { high: number; medium: number; low: number } | null): { severity: "high" | "medium" | "low"; count: number } | null {
  if (!findings) return null;
  if (findings.high > 0) return { severity: "high", count: findings.high };
  if (findings.medium > 0) return { severity: "medium", count: findings.medium };
  if (findings.low > 0) return { severity: "low", count: findings.low };
  return null;
}

// ---- Round 3, item 8: the dispatch form's 4-way option → request-body mapping -------------
export function dispatchBodyFor(option: DispatchOption, f: DispatchFields, projectDir: string): DispatchRequestBody {
  if (option === "build") {
    return { project: projectDir, command: "build", plan: f.plan, phase: f.phase, branch: f.branch, whitelist: f.whitelist, verify: f.verify, ...(f.build ? { build: f.build } : {}), profile: f.profile };
  }
  const kind = option === "reviewSpec" ? "spec" : option === "reviewPlan" ? "plan" : "diff";
  return { project: projectDir, command: "review", kind, target: f.target, ...(f.focus ? { focus: f.focus } : {}) };
}
