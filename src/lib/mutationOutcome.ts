export type MutationFailure = {
  ok: false;
  code: "audit-unavailable" | "mutation-rejected" | "mutation-unconfirmed" | "audit-finalization-failed";
  effect: "not-applied" | "unconfirmed" | "applied";
  audit: "unavailable" | "pending" | "recorded";
  error: string;
};

export const UNCONFIRMED: MutationFailure = {
  ok: false,
  code: "mutation-unconfirmed",
  effect: "unconfirmed",
  audit: "unavailable",
  error: "unavailable",
};

const FAILURE_CODES = new Set<string>([
  "audit-unavailable",
  "mutation-rejected",
  "mutation-unconfirmed",
  "audit-finalization-failed",
]);
const FAILURE_EFFECTS = new Set<string>(["not-applied", "unconfirmed", "applied"]);
const FAILURE_AUDITS = new Set<string>(["unavailable", "pending", "recorded"]);

export type WriteFailure = MutationFailure
  | { ok: false; code?: undefined; effect?: undefined; audit?: undefined; error: string };

export function parseWriteFailure(env: Record<string, unknown>): WriteFailure {
  const { ok, error, code, effect, audit } = env;
  if (ok !== false || typeof error !== "string") return UNCONFIRMED;
  if (code === undefined && effect === undefined && audit === undefined) return { ok: false, error };
  if (typeof code !== "string" || !FAILURE_CODES.has(code) ||
      typeof effect !== "string" || !FAILURE_EFFECTS.has(effect) ||
      typeof audit !== "string" || !FAILURE_AUDITS.has(audit)) return UNCONFIRMED;
  return {
    ok: false, error,
    code: code as MutationFailure["code"],
    effect: effect as MutationFailure["effect"],
    audit: audit as MutationFailure["audit"],
  };
}
