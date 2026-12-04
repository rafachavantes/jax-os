// the $JAXOS_HOME/settings.json schema, reader, and writer. All fields
// optional on disk (a partial file is not malformed); every object is CLOSED (an unknown
// key at any level is settings-malformed), and a nested object's missing child fields
// default independently of the rest of the file. See scripts/general_settings.py for the
// Python twin -- the two MUST parse the exact same fixture to the exact same shape.
import { randomBytes } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type Database from "better-sqlite3";
import { insertMutation } from "./db/mutations";
import { jaxosHome } from "./env";
import { isObj } from "./inputLimits";
import { effectiveSubscriptions, type GeneralSettings, type Locale, type SettingsResult, type SubscriptionIntegrations } from "@/types/settings";
export type { GeneralSettings, Locale, SettingsResult };

// Round 1 F1: thrown by writeGeneralSettings when the mutations audit store is
// unavailable -- a named error, checked BEFORE any write to settings.json, never a
// silently skipped audit row.
export class SettingsAuditUnavailableError extends Error {
  constructor() {
    super("settings-audit-unavailable");
    this.name = "SettingsAuditUnavailableError";
  }
}

// Round 2 F2: thrown when the audit insert itself fails AFTER settings.json has already
// been replaced -- no transaction spans the two, so the file change stands; this error is
// the caller's only signal that the mutation row never made it in.
export class SettingsAuditFailedError extends Error {
  constructor(cause: unknown) {
    super("settings-audit-failed");
    this.name = "SettingsAuditFailedError";
    this.cause = cause;
  }
}

export const MAX_SETTINGS_JSON_DEPTH = 64;

const ROOT_KEYS = ["ownerName", "locale", "reposRoot", "vaultPath", "monitoredUnits", "integrations"] as const;
const MONITORED_KEYS = ["user", "system"] as const;
const AGENT_KEYS = ["claude", "codex", "opencode", "agy"] as const;
// the old key is accepted on READ only and mapped into `agents`; it is never written back.
const LEGACY_SUBSCRIPTION_KEYS = ["claude", "codex", "opencodeGo"] as const;
const SUBSCRIPTION_KEYS = ["claude", "codex", "opencodeGo", "agy"] as const;
const BOOL_INTEGRATION_KEYS = ["linear", "ttyd", "webhook", "classifier", "github", "vault"] as const;
// Legacy: `hermesTokens` was removed; old files still carry it, so it is accepted on read and dropped.
const INTEGRATION_KEYS = [...BOOL_INTEGRATION_KEYS, "agents", "subscriptions", "hermesTokens"] as const;

type Obj = Record<string, unknown>;
const isStrArray = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === "string");
const closed = (o: Obj, allowed: readonly string[]) => Object.keys(o).every((k) => (allowed as readonly string[]).includes(k));

function defaultSettings(): GeneralSettings {
  return {
    ownerName: "", locale: "en-US", reposRoot: join(homedir(), "repos"), vaultPath: null,
    monitoredUnits: { user: [], system: [] },
    integrations: {
      linear: false, ttyd: false, webhook: false,
      agents: { claude: false, codex: false, opencode: false, agy: false },
      classifier: false, github: false, vault: false,
    },
  };
}

const MALFORMED: SettingsResult = { ok: false, error: "settings-malformed" };

// Go's encoding/json replaces unpaired UTF-16 surrogate escapes with U+FFFD; TS must
// match 1:1 on both disk reads and PUTs.
export function normalizeUnpairedSurrogates(s: string): string {
  return s.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, "\uFFFD");
}

// Object keys are defined with defineProperty so a literal "__proto__" key is never dropped.
export function normalizeUnpairedSurrogatesDeep(value: unknown): unknown {
  if (typeof value === "string") return normalizeUnpairedSurrogates(value);
  if (Array.isArray(value)) return value.map(normalizeUnpairedSurrogatesDeep);
  if (isObj(value)) {
    const out: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value)) {
      Object.defineProperty(out, normalizeUnpairedSurrogates(key), {
        value: normalizeUnpairedSurrogatesDeep(entry), enumerable: true, writable: true, configurable: true,
      });
    }
    return out;
  }
  return value;
}

type ScanResult = { status: "ok" | "duplicate" | "invalid-json"; topLevelObject: boolean };

// Single-pass structural inspection over already-syntax-valid JSON.
// The JSON string token starting at `start` (which points at the opening quote),
// decoded; used for duplicate-key comparison.
function decodeStringAt(text: string, start: number): { value: string; end: number } {
  let i = start + 1;
  while (i < text.length) {
    if (text[i] === "\\") { i += 2; continue; }
    if (text[i] === '"') break;
    i++;
  }
  return { value: JSON.parse(text.slice(start, i + 1)) as string, end: i + 1 };
}

function scanTokens(text: string): "ok" | "duplicate" | "invalid-json" {
  type Context = { kind: "object" | "array"; expectKey: boolean; keys: Set<string> };
  const stack: Context[] = [];
  let depth = 0;
  let duplicate = false;
  let i = 0;
  const markValueDone = () => {
    const top = stack[stack.length - 1];
    if (top?.kind === "object") top.expectKey = true;
  };
  while (i < text.length) {
    const ch = text[i];
    if (ch === '"') {
      const { value, end } = decodeStringAt(text, i);
      i = end;
      const top = stack[stack.length - 1];
      if (top?.kind === "object" && top.expectKey) {
        const normalized = normalizeUnpairedSurrogates(value);
        if (top.keys.has(normalized)) duplicate = true;
        top.keys.add(normalized);
        top.expectKey = false;
      } else {
        markValueDone();
      }
      continue;
    }
    if (ch === "{") {
      depth += 1;
      if (depth > MAX_SETTINGS_JSON_DEPTH) return "invalid-json";
      stack.push({ kind: "object", expectKey: true, keys: new Set() });
      i += 1;
      continue;
    }
    if (ch === "[") {
      depth += 1;
      if (depth > MAX_SETTINGS_JSON_DEPTH) return "invalid-json";
      stack.push({ kind: "array", expectKey: false, keys: new Set() });
      i += 1;
      continue;
    }
    if (ch === "}" || ch === "]") {
      depth -= 1;
      stack.pop();
      markValueDone();
      i += 1;
      continue;
    }
    if (ch === ",") {
      const top = stack[stack.length - 1];
      if (top?.kind === "object") top.expectKey = true;
      i += 1;
      continue;
    }
    if (ch === ":" || ch === " " || ch === "\t" || ch === "\n" || ch === "\r") { i += 1; continue; }
    // number / true / false / null literal: one complete scalar value.
    while (i < text.length && !/[,}\]\s:]/.test(text[i])) i += 1;
    markValueDone();
  }
  return duplicate ? "duplicate" : "ok";
}

export function scanSettingsJson(raw: string): ScanResult {
  if (raw.startsWith("\uFEFF")) return { status: "invalid-json", topLevelObject: false };
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return { status: "invalid-json", topLevelObject: false };
  }
  const structural = scanTokens(raw);
  if (structural === "invalid-json") return { status: "invalid-json", topLevelObject: false };
  const topLevelObject = isObj(value);
  if (!topLevelObject) return { status: "ok", topLevelObject: false };
  return { status: structural, topLevelObject: true };
}

function parseBools<K extends string>(v: unknown, keys: readonly K[]): Record<K, boolean> | null {
  if (!isObj(v) || !closed(v, keys)) return null;
  const out = {} as Record<K, boolean>;
  for (const k of keys) {
    const val = k in v ? v[k] : false;
    if (typeof val !== "boolean") return null;
    out[k] = val;
  }
  return out;
}

// `agents` present -> strict; else legacy `subscriptions` mapped; else all off.
function parseAgents(v: Obj): GeneralSettings["integrations"]["agents"] | null {
  if ("agents" in v) return parseBools(v.agents, AGENT_KEYS);
  if ("subscriptions" in v) {
    const s = parseBools(v.subscriptions, LEGACY_SUBSCRIPTION_KEYS);
    return s && { claude: s.claude, codex: s.codex, opencode: s.opencodeGo, agy: false };
  }
  return { claude: false, codex: false, opencode: false, agy: false };
}

function parseSubscriptionIntegrations(v: unknown): SubscriptionIntegrations | null {
  return parseBools(v, SUBSCRIPTION_KEYS);
}

function parseIntegrations(v: unknown): GeneralSettings["integrations"] | null {
  if (v === undefined) return defaultSettings().integrations;
  if (!isObj(v) || !closed(v, INTEGRATION_KEYS)) return null;
  const out: Record<string, unknown> = {};
  for (const k of BOOL_INTEGRATION_KEYS) {
    const val = k in v ? v[k] : false;
    if (typeof val !== "boolean") return null;
    out[k] = val;
  }
  const agents = parseAgents(v);
  if (agents === null) return null;
  out.agents = agents;
  // A subscriptions OBJECT alongside agents is the independent quota-meter switch and is
  // validated strictly. A non-object legacy value alongside agents is ignored (Go parity).
  if ("agents" in v && "subscriptions" in v && isObj(v.subscriptions)) {
    const subscriptions = parseSubscriptionIntegrations(v.subscriptions);
    if (subscriptions === null) return null;
    out.subscriptions = subscriptions;
  }
  return out as GeneralSettings["integrations"];
}

function parseMonitoredUnits(v: unknown): GeneralSettings["monitoredUnits"] | null {
  if (v === undefined) return { user: [], system: [] };
  if (!isObj(v) || !closed(v, MONITORED_KEYS)) return null;
  const user = "user" in v ? v.user : [];
  const system = "system" in v ? v.system : [];
  if (!isStrArray(user) || !isStrArray(system)) return null;
  return { user, system };
}

export function parseSettings(raw: unknown): SettingsResult {
  const def = defaultSettings();
  if (raw === undefined) return { ok: true, data: def };
  const normalized = normalizeUnpairedSurrogatesDeep(raw);
  if (!isObj(normalized) || !closed(normalized, ROOT_KEYS)) return MALFORMED;
  const record = normalized;
  const ownerName = "ownerName" in record ? record.ownerName : def.ownerName;
  if (typeof ownerName !== "string") return MALFORMED;
  const locale = "locale" in record ? record.locale : def.locale;
  if (locale !== "en-US" && locale !== "pt-BR") return MALFORMED;
  const reposRoot = "reposRoot" in record ? record.reposRoot : def.reposRoot;
  if (typeof reposRoot !== "string") return MALFORMED;
  let vaultPath: string | null;
  if (!("vaultPath" in record)) vaultPath = def.vaultPath;
  else if (record.vaultPath === null || typeof record.vaultPath === "string") vaultPath = record.vaultPath;
  else return MALFORMED;
  const monitoredUnits = parseMonitoredUnits(record.monitoredUnits);
  if (monitoredUnits === null) return MALFORMED;
  const integrations = parseIntegrations(record.integrations);
  if (integrations === null) return MALFORMED;
  return { ok: true, data: { ownerName, locale, reposRoot, vaultPath, monitoredUnits, integrations } };
}

function defaultPath(): string {
  return join(jaxosHome(), "settings.json");
}

// M5 Task 1: raw read for diagnostics. `readGeneralSettings` already collapses absence/malformed
// into one result; component diagnostics must additionally tell an ABSENT key (disabled by
// default) from an EXPLICIT `false` in a readable file, so the raw JSON is needed. Never exposed
// beyond this module's own `settingsKeyPresence` projection.
export type RawSettingsRead =
  | { ok: true; raw: unknown; file: "absent" | "present" }
  | { ok: false; error: "settings-unreadable" | "settings-malformed" };

const STRICT_UTF8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

export function readRawSettings(
  path: string = defaultPath(),
  readFile: (target: string) => Buffer = readFileSync,
): RawSettingsRead {
  let stat: ReturnType<typeof statSync>;
  try {
    stat = statSync(path);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return { ok: true, raw: undefined, file: "absent" };
    return { ok: false, error: "settings-unreadable" };
  }
  if (!stat.isFile()) return { ok: false, error: "settings-unreadable" };
  let buf: Buffer;
  try {
    buf = readFile(path);
  } catch {
    return { ok: false, error: "settings-unreadable" };
  }
  let text: string;
  try {
    // readFileSync(path, "utf8") would silently substitute U+FFFD for invalid bytes.
    text = STRICT_UTF8.decode(buf);
  } catch {
    return { ok: false, error: "settings-malformed" };
  }
  if (text.startsWith("\uFEFF")) return { ok: false, error: "settings-malformed" };
  const scan = scanSettingsJson(text);
  if (scan.status !== "ok") return { ok: false, error: "settings-malformed" };
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    return { ok: false, error: "settings-malformed" };
  }
  return { ok: true, raw: normalizeUnpairedSurrogatesDeep(json), file: "present" };
}

export type KeyPresence = {
  linear: boolean; ttyd: boolean; webhook: boolean;
  classifier: boolean; github: boolean; vault: boolean;
  agents: { claude: boolean; codex: boolean; opencode: boolean; agy: boolean };
};

// Key-presence only: no values, no writes. A key is "explicit" when the owner wrote it in a
// readable file; absence (including a wholly absent file) leaves every flag false. The legacy
// `subscriptions` names count as explicit for the same agent they map to.
export function settingsKeyPresence(raw: unknown): KeyPresence {
  const none = (): KeyPresence => ({
    linear: false, ttyd: false, webhook: false,
    classifier: false, github: false, vault: false,
    agents: { claude: false, codex: false, opencode: false, agy: false },
  });
  if (!isObj(raw) || !isObj(raw.integrations)) return none();
  const integrations = raw.integrations;
  const has = (k: string) => Object.hasOwn(integrations, k);
  const out = none();
  for (const k of BOOL_INTEGRATION_KEYS) if (has(k)) out[k] = true;
  if (has("agents") && isObj(integrations.agents)) {
    const agents = integrations.agents;
    for (const k of AGENT_KEYS) if (Object.hasOwn(agents, k)) out.agents[k] = true;
  } else if (has("subscriptions") && isObj(integrations.subscriptions)) {
    const subs = integrations.subscriptions;
    if (Object.hasOwn(subs, "claude")) out.agents.claude = true;
    if (Object.hasOwn(subs, "codex")) out.agents.codex = true;
    if (Object.hasOwn(subs, "opencodeGo")) out.agents.opencode = true;
  }
  return out;
}

export function readGeneralSettings(
  path: string = defaultPath(),
  readFile: (target: string) => Buffer = readFileSync,
): SettingsResult {
  const read = readRawSettings(path, readFile);
  if (!read.ok) return read;
  return parseSettings(read.raw);
}

type WriteFs = {
  mkdirSync: (path: string, options: { recursive: true }) => void;
  writeFileSync: (path: string, data: string, encoding: "utf8") => void;
  renameSync: (from: string, to: string) => void;
  readFileSync?: (path: string) => Buffer;
};
const systemWriteFs: WriteFs = { mkdirSync, writeFileSync, renameSync };

function writeSettingsFile(fs: WriteFs, path: string, data: GeneralSettings): void {
  fs.mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${randomBytes(6).toString("hex")}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf8");
  fs.renameSync(tmp, path);
}

// Atomic unique-tmp+rename, mirroring workflow-callbacks.ts's writeAnswerLine. `db` is
// dependency-injected (never `getDb()` internally) so this module never touches the real
// ~/.jax-os database from a test.
export function writeGeneralSettings(
  db: Database.Database,
  data: GeneralSettings,
  path: string = defaultPath(),
  fs: WriteFs = systemWriteFs,
): void {
  try {
    db.prepare("SELECT 1 FROM mutations LIMIT 1").get();
  } catch {
    throw new SettingsAuditUnavailableError();
  }
  writeSettingsFile(fs, path, data);
  try {
    insertMutation(db, { kind: "general-settings-write", ok: true, changed: Object.keys(data) });
  } catch (cause) {
    throw new SettingsAuditFailedError(cause);
  }
}

function mergeMonitoredUnits(
  base: GeneralSettings["monitoredUnits"],
  incoming: unknown,
): GeneralSettings["monitoredUnits"] | null {
  if (!isObj(incoming) || !closed(incoming, MONITORED_KEYS)) return null;
  const out = { ...base };
  for (const key of MONITORED_KEYS) {
    if (!(key in incoming)) continue;
    const value = incoming[key];
    if (!isStrArray(value)) return null;
    out[key] = value;
  }
  return out;
}

// Field-by-field integrations merge (plan Task 4 Step 7): bool flags, then agents
// key-by-key, then subscriptions provider-by-provider (seeded from the post-agent-merge
// effective switches when the saved profile is still inherited).
export function mergeIntegrationsPatch(
  base: GeneralSettings["integrations"],
  incoming: unknown,
): GeneralSettings["integrations"] | null {
  if (!isObj(incoming) || !closed(incoming, INTEGRATION_KEYS)) return null;
  const next = { ...base, agents: { ...base.agents } } as GeneralSettings["integrations"];
  const mutable = next as unknown as Record<string, unknown>;
  for (const key of BOOL_INTEGRATION_KEYS) {
    if (!(key in incoming)) continue;
    const value = incoming[key];
    if (typeof value !== "boolean") return null;
    mutable[key] = value;
  }
  if ("agents" in incoming) {
    const agents = incoming.agents;
    if (!isObj(agents) || !closed(agents, AGENT_KEYS)) return null;
    const merged = { ...next.agents };
    for (const key of AGENT_KEYS) {
      if (!(key in agents)) continue;
      const value = agents[key];
      if (typeof value !== "boolean") return null;
      merged[key] = value;
    }
    next.agents = merged;
  }
  if ("subscriptions" in incoming) {
    const subscriptions = incoming.subscriptions;
    if (!isObj(subscriptions) || !closed(subscriptions, SUBSCRIPTION_KEYS)) return null;
    const seed: SubscriptionIntegrations = next.subscriptions
      ? { ...next.subscriptions }
      : effectiveSubscriptions({ ...next, subscriptions: undefined });
    for (const key of SUBSCRIPTION_KEYS) {
      if (!(key in subscriptions)) continue;
      const value = subscriptions[key];
      if (typeof value !== "boolean") return null;
      seed[key] = value;
    }
    next.subscriptions = seed;
  }
  return next;
}

// The PUT's merge + malformed-file repair guard. Runs INSIDE updateGeneralSettings'
// BEGIN IMMEDIATE transaction, so the saved snapshot it merges onto cannot be raced.
export function applySettingsPut(current: SettingsResult, payload: Record<string, unknown>): SettingsResult {
  if (!current.ok && current.error === "settings-unreadable") return current;
  if (!current.ok && !ROOT_KEYS.every((key) => Object.hasOwn(payload, key))) return MALFORMED;
  const base = current.ok ? current.data : defaultSettings();
  const merged: Record<string, unknown> = { ...base };
  for (const key of ROOT_KEYS) {
    if (!Object.hasOwn(payload, key)) continue;
    if (key === "integrations") {
      const integrations = mergeIntegrationsPatch(base.integrations, payload.integrations);
      if (integrations === null) return MALFORMED;
      merged.integrations = integrations;
    } else if (key === "monitoredUnits") {
      const units = mergeMonitoredUnits(base.monitoredUnits, payload.monitoredUnits);
      if (units === null) return MALFORMED;
      merged.monitoredUnits = units;
    } else {
      merged[key] = payload[key];
    }
  }
  return parseSettings(merged);
}

// One serialized cross-process write: probe the audit store, read the saved snapshot,
// merge/validate via `apply`, atomically write settings.json and insert the audit row —
// all inside ONE SQLite BEGIN IMMEDIATE transaction (busy_timeout 5000ms). A throw from
// `apply` (validation) rolls back before the file is touched; an audit failure after the
// file replace is reported as SettingsAuditFailedError (the file change stands).
export function updateGeneralSettings(
  db: Database.Database,
  apply: (current: SettingsResult) => SettingsResult,
  path: string = defaultPath(),
  fs: WriteFs = systemWriteFs,
): GeneralSettings {
  let saved: GeneralSettings | null = null;
  let wroteFile = false;
  let fsError: unknown = null;
  const run = db.transaction(() => {
    try {
      db.prepare("SELECT 1 FROM mutations LIMIT 1").get();
    } catch {
      throw new SettingsAuditUnavailableError();
    }
    const current = readGeneralSettings(path, fs.readFileSync ?? readFileSync);
    const applied = apply(current);
    if (!applied.ok) throw new SettingsValidationError(applied.error);
    try {
      writeSettingsFile(fs, path, applied.data);
    } catch (err) {
      fsError = err;
      throw err;
    }
    wroteFile = true;
    try {
      insertMutation(db, { kind: "general-settings-write", ok: true, changed: Object.keys(applied.data) });
    } catch (cause) {
      throw new SettingsAuditFailedError(cause);
    }
    saved = applied.data;
  });
  try {
    run.immediate();
  } catch (err) {
    if (
      err instanceof SettingsValidationError
      || err instanceof SettingsAuditUnavailableError
      || err instanceof SettingsAuditFailedError
    ) {
      throw err;
    }
    if (fsError !== null && err === fsError) throw err;
    if (wroteFile) throw new SettingsAuditFailedError(err);
    throw new SettingsAuditUnavailableError();
  }
  if (saved === null) throw new Error("settings write did not complete");
  return saved;
}

export class SettingsValidationError extends Error {
  constructor(readonly code: "settings-malformed" | "settings-unreadable") {
    super(code);
    this.name = "SettingsValidationError";
  }
}

// seeds integrations.agents ONCE, from the CLIs found at server start. "First run" is
// settings.json absent (ENOENT only; any other stat error is not first run). `has` is injected so
// this module never touches PATH (collectors boundary). Throws what writeGeneralSettings throws.
export function seedAgentsIfFirstRun(
  db: Database.Database,
  has: (cli: string) => boolean,
  path: string = defaultPath(),
  fs: WriteFs = systemWriteFs,
): boolean {
  try {
    statSync(path);
    return false;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") return false;
  }
  // ponytail: parseSettings of a literal this module controls cannot be malformed.
  const seeded = parseSettings({ integrations: { agents: { claude: has("claude"), codex: has("codex"), opencode: has("opencode"), agy: has("agy") } } }) as { ok: true; data: GeneralSettings };
  writeGeneralSettings(db, seeded.data, path, fs);
  return true;
}
