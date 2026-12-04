import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import RawDatabase from "better-sqlite3";
import type Database from "better-sqlite3";

const holder = vi.hoisted(() => ({ db: null as unknown }));
vi.mock("../../../server/db", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../server/db")>();
  return { ...actual, getDb: () => holder.db };
});
// Native credential detection lives in the subscriptions collector — a separate module, so it
// gets its own mock block. The route's own settings/merge logic stays REAL (on-disk + SQLite).
vi.mock("../../../server/collectors/subscriptions", () => ({
  nativeCredentialsConfigured: () => ({ claude: false, codex: false, opencodeGo: false, agy: false }),
}));

import { openDb } from "../../../server/db";
import { SMALL_JSON_CAP } from "../../../server/inputLimits";
import { GET, PUT } from "./route";

const DEFAULTS = {
  ownerName: "", locale: "en-US", reposRoot: expect.stringContaining("repos"), vaultPath: null,
  monitoredUnits: { user: [], system: [] },
  integrations: {
    linear: false, ttyd: false, webhook: false,
    agents: { claude: false, codex: false, opencode: false, agy: false },
    classifier: false, github: false, vault: false,
  },
};

const WEBHOOK_ENV_KEYS = ["NOTIFICATION_WEBHOOK_URL", "NOTIFICATION_WEBHOOK_SECRET"] as const;
let savedWebhookEnv: Record<string, string | undefined>;
let savedJaxosHome: string | undefined;
let envHomeDir: string;

function settingsPath(): string {
  return join(envHomeDir, "settings.json");
}

function writeSettings(raw: string | unknown): void {
  writeFileSync(settingsPath(), typeof raw === "string" ? raw : JSON.stringify(raw));
}

function readSettings(): Record<string, unknown> {
  return JSON.parse(readFileSync(settingsPath(), "utf8")) as Record<string, unknown>;
}

function putRequest(body: string | Uint8Array, headers: Record<string, string> = {}) {
  return new Request("http://127.0.0.1/api/settings", {
    method: "PUT", body: body as BodyInit,
    headers: { "content-type": "application/json", ...headers },
  });
}

async function putJson(body: unknown, headers: Record<string, string> = {}) {
  return PUT(putRequest(JSON.stringify(body), headers));
}

function auditCount(): number {
  const db = holder.db as Database.Database;
  return (db.prepare("SELECT COUNT(*) AS n FROM mutations WHERE kind = 'general-settings-write'").get() as { n: number }).n;
}

beforeEach(() => {
  savedWebhookEnv = Object.fromEntries(WEBHOOK_ENV_KEYS.map((k) => [k, process.env[k]]));
  for (const k of WEBHOOK_ENV_KEYS) delete process.env[k];
  savedJaxosHome = process.env.JAXOS_HOME;
  envHomeDir = mkdtempSync(join(tmpdir(), "settings-route-jaxos-"));
  process.env.JAXOS_HOME = envHomeDir;
  holder.db = openDb(":memory:");
});
afterEach(() => {
  (holder.db as Database.Database).close();
  for (const k of WEBHOOK_ENV_KEYS) {
    if (savedWebhookEnv[k] === undefined) delete process.env[k];
    else process.env[k] = savedWebhookEnv[k];
  }
  if (savedJaxosHome === undefined) delete process.env.JAXOS_HOME;
  else process.env.JAXOS_HOME = savedJaxosHome;
  rmSync(envHomeDir, { recursive: true, force: true });
});

describe("GET /api/settings", () => {
  it("returns the reader's result plus the webhook configured/missing status", async () => {
    const json = await (await GET()).json();
    expect(json).toMatchObject({ ok: true, data: DEFAULTS, webhookConfigured: false, envFileState: "missing" });
    expect(json.credentialsConfigured).toEqual({ claude: false, codex: false, opencodeGo: false, agy: false });
  });

  it("webhookConfigured is true only when BOTH NOTIFICATION_WEBHOOK_URL and NOTIFICATION_WEBHOOK_SECRET are set", async () => {
    process.env.NOTIFICATION_WEBHOOK_URL = "https://example.com/hook";
    expect((await (await GET()).json()).webhookConfigured).toBe(false);
    process.env.NOTIFICATION_WEBHOOK_SECRET = "s3cr3t";
    expect((await (await GET()).json()).webhookConfigured).toBe(true);
  });

  it("returns a malformed/unreadable reader error verbatim, with no sibling fields", async () => {
    writeSettings("{");
    expect(await (await GET()).json()).toEqual({ ok: false, error: "settings-malformed" });
  });
});

describe("PUT /api/settings — unified Steps 1-6", () => {
  it("rejects cross-site before reading the body or settings", async () => {
    const res = await putJson({ ownerName: "x" }, { "sec-fetch-site": "cross-site" });
    expect(await res.json()).toEqual({ ok: false, error: "cross-site request blocked" });
  });

  it("rejects an oversized body", async () => {
    const res = await PUT(putRequest("x".repeat(SMALL_JSON_CAP + 1)));
    expect(await res.json()).toEqual({ ok: false, error: "request too large" });
  });

  it.each<[string, string | Uint8Array]>([
    ["invalid raw UTF-8 byte", Uint8Array.from([0x7b, 0x22, 0x61, 0x22, 0x3a, 0x22, 0xff, 0x22, 0x7d])],
    ["leading BOM", '\uFEFF{"ownerName":"x"}'],
    ["empty body", ""],
    ["whitespace only", "   "],
    ["malformed", "nope"],
    ["open brace", "{"],
    ["trailing tokens", "{}{}"],
    ["depth 65 top-level array", "[".repeat(65) + "]".repeat(65)],
    ["over-depth object with a duplicate key", '{"a":1,"a":2,"b":' + "[".repeat(64) + "]".repeat(64) + "}"],
  ])("%s -> invalid JSON", async (_name, body) => {
    expect(await (await PUT(putRequest(body))).json()).toEqual({ ok: false, error: "invalid JSON" });
  });

  it.each(["[]", "null", "42", '"str"'])("non-object top-level %s -> invalid payload", async (body) => {
    expect(await (await PUT(putRequest(body))).json()).toEqual({ ok: false, error: "invalid payload" });
  });

  it.each<[string, string]>([
    ["root", '{"ownerName":"a","ownerName":"b"}'],
    ["integrations", '{"integrations":{"ttyd":true,"ttyd":false}}'],
    ["subscriptions", '{"integrations":{"agents":{"claude":true,"codex":false,"opencode":false,"agy":false},"subscriptions":{"claude":true,"claude":false}}}'],
    ["escaped equivalent key", '{"integrations":{"agents":{"\\u0063laude":true,"claude":false}}}'],
    ["legacy array", '{"integrations":{"agents":{"claude":true,"codex":false,"opencode":false,"agy":false},"subscriptions":[{"a":1,"a":2}]}}'],
  ])("duplicate %s keys -> settings-malformed", async (_name, body) => {
    expect(await (await PUT(putRequest(body))).json()).toEqual({ ok: false, error: "settings-malformed" });
  });

  it("depth <= 64 passes syntax/depth and fails only the schema, never as invalid JSON", async () => {
    const body = '{"ownerName":' + "[".repeat(63) + "]".repeat(63) + "}";
    expect(await (await PUT(putRequest(body))).json()).toEqual({ ok: false, error: "settings-malformed" });
  });
});

describe("PUT /api/settings — merges, repair and subscriptions", () => {
  it("a partial body leaves unrelated settings untouched", async () => {
    const json = await (await putJson({ ownerName: "Owner" })).json();
    expect(json.ok).toBe(true);
    expect(json.data.ownerName).toBe("Owner");
    expect(json.data.integrations).toEqual(DEFAULTS.integrations);
    expect(json.data.monitoredUnits).toEqual(DEFAULTS.monitoredUnits);
    expect(auditCount()).toBe(1);
  });

  it("merges monitoredUnits key-by-key across two stale snapshots", async () => {
    await putJson({ monitoredUnits: { user: ["a.service"] } });
    await putJson({ monitoredUnits: { system: ["b.service"] } });
    expect((readSettings() as { monitoredUnits: unknown }).monitoredUnits).toEqual({ user: ["a.service"], system: ["b.service"] });
  });

  it("merges disjoint ttyd and subscriptions edits from the same stale UI snapshot", async () => {
    await putJson({ integrations: { ttyd: true } });
    await putJson({ integrations: { subscriptions: { claude: true } } });
    const saved = readSettings() as { integrations: { ttyd: boolean; subscriptions: { claude: boolean; codex: boolean; opencodeGo: boolean; agy: boolean } } };
    expect(saved.integrations.ttyd).toBe(true);
    expect(saved.integrations.subscriptions).toEqual({ claude: true, codex: false, opencodeGo: false, agy: false });
  });

  it("seeds an inherited profile from effective agent switches when one meter is toggled", async () => {
    await putJson({ integrations: { agents: { claude: true, codex: false, opencode: true, agy: false } } });
    await putJson({ integrations: { subscriptions: { claude: false } } });
    const saved = readSettings() as { integrations: { agents: unknown; subscriptions: unknown } };
    expect(saved.integrations.agents).toEqual({ claude: true, codex: false, opencode: true, agy: false });
    expect(saved.integrations.subscriptions).toEqual({ claude: false, codex: false, opencodeGo: true, agy: false });
  });

  it("rejects a non-object / unknown-key / non-boolean subscriptions on write", async () => {
    for (const bad of [null, [], 1, { nope: true }, { claude: "false" }]) {
      expect(await (await putJson({ integrations: { subscriptions: bad } })).json()).toEqual({ ok: false, error: "settings-malformed" });
    }
  });

  it("refuses a partial PUT against a malformed file, leaving it byte-identical with zero audit rows", async () => {
    const raw = '{"integrations":{"agents":{"claude":true,"codex":false,"opencode":false,"agy":false},"subscriptions":[{"a":1,"a":2}]}}';
    writeSettings(raw);
    expect(await (await putJson({ ownerName: "Ada" })).json()).toEqual({ ok: false, error: "settings-malformed" });
    expect(readFileSync(settingsPath(), "utf8")).toBe(raw);
    expect(auditCount()).toBe(0);
  });

  it("repairs a malformed file from a full 6-key payload", async () => {
    writeSettings("{");
    const full = {
      ownerName: "Ada", locale: "pt-BR", reposRoot: "/tmp/repos", vaultPath: null,
      monitoredUnits: { user: [], system: [] }, integrations: DEFAULTS.integrations,
    };
    const json = await (await putJson(full)).json();
    expect(json.ok).toBe(true);
    expect((readSettings() as { ownerName: string }).ownerName).toBe("Ada");
    expect(auditCount()).toBe(1);
  });

  it("normalizes an escaped lone surrogate to U+FFFD and reads it back", async () => {
    const json = await (await PUT(putRequest('{"ownerName":"\\ud800"}'))).json();
    expect(json.ok).toBe(true);
    expect(json.data.ownerName).toBe("\uFFFD");
    expect((readSettings() as { ownerName: string }).ownerName).toBe("\uFFFD");
  });

  it("reads a duplicate-free large-number legacy array cleanly", async () => {
    const raw = '{"integrations":{"agents":{"claude":true,"codex":false,"opencode":false,"agy":false},"subscriptions":[1e400]}}';
    writeSettings(raw);
    const json = await (await GET()).json();
    expect(json.ok).toBe(true);
    expect(json.data.integrations.agents).toEqual({ claude: true, codex: false, opencode: false, agy: false });
  });

  it("round-trips a full-object PUT and reports the siblings", async () => {
    process.env.NOTIFICATION_WEBHOOK_URL = "https://example.com/hook";
    process.env.NOTIFICATION_WEBHOOK_SECRET = "s3cr3t";
    const full = { ...DEFAULTS, ownerName: "Owner", locale: "pt-BR" as const, reposRoot: "/home/x/repos" };
    const json = await (await putJson(full)).json();
    expect(json.data).toEqual(full);
    expect(json.webhookConfigured).toBe(true);
  });

  it("an unavailable audit store becomes {ok:false}, never a 5xx, and leaves the file untouched", async () => {
    (holder.db as Database.Database).close();
    holder.db = new RawDatabase(":memory:");
    const res = await putJson({ ownerName: "Owner" });
    expect(await res.json()).toEqual({ ok: false, error: "settings-audit-unavailable" });
    expect(() => readFileSync(settingsPath(), "utf8")).toThrow();
  });
});
