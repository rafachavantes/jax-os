import { NextResponse } from "next/server";
import {
  SettingsAuditFailedError, SettingsAuditUnavailableError, SettingsValidationError,
  applySettingsPut, normalizeUnpairedSurrogatesDeep, readGeneralSettings, scanSettingsJson,
  updateGeneralSettings,
} from "../../../server/settings";
import { envFileStatus } from "../../../server/envFile";
import { nativeCredentialsConfigured } from "../../../server/collectors/subscriptions";
import { getDb } from "../../../server/db";
import { readBodyCapped, requireSameOrigin } from "../../../server/api";
import { SMALL_JSON_CAP } from "../../../server/inputLimits";

export const dynamic = "force-dynamic";

// Spec's Notifications row: read-only configured/missing status for both env vars that back the
// notification webhook — never persisted to settings.json, never editable here (Non-goals: no
// URL/secret field), and a sibling of `data` only on an ok:true response.
function webhookConfigured(): boolean {
  return Boolean(process.env.NOTIFICATION_WEBHOOK_URL) && Boolean(process.env.NOTIFICATION_WEBHOOK_SECRET);
}

function siblings() {
  return { webhookConfigured: webhookConfigured(), credentialsConfigured: nativeCredentialsConfigured(), envFileState: envFileStatus().state };
}

export async function GET() {
  const result = readGeneralSettings();
  if (!result.ok) return NextResponse.json(result);
  return NextResponse.json({ ...result, ...siblings() });
}

const invalidJson = () => NextResponse.json({ ok: false, error: "invalid JSON" });
const invalidPayload = () => NextResponse.json({ ok: false, error: "invalid payload" });
const malformed = () => NextResponse.json({ ok: false, error: "settings-malformed" });

const STRICT_UTF8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

// The unified 7-step PUT contract shared 1:1 with Go's handleSettingsPut: origin -> capped
// bytes -> UTF-8/BOM -> syntax+depth -> top-level object -> duplicate keys -> serialized
// read/merge/write/audit inside one SQLite BEGIN IMMEDIATE transaction.
export async function PUT(req: Request) {
  const csrf = requireSameOrigin(req);
  if (csrf) return csrf;

  const body = await readBodyCapped(req, SMALL_JSON_CAP);
  if (!body.ok) return NextResponse.json({ ok: false, error: body.error });

  let text: string;
  try {
    text = STRICT_UTF8.decode(body.value);
  } catch {
    return invalidJson();
  }
  if (text.startsWith("\uFEFF")) return invalidJson();

  const scan = scanSettingsJson(text);
  if (scan.status === "invalid-json") return invalidJson();
  if (!scan.topLevelObject) return invalidPayload();
  if (scan.status === "duplicate") return malformed();

  let payload: Record<string, unknown>;
  try {
    payload = normalizeUnpairedSurrogatesDeep(JSON.parse(text)) as Record<string, unknown>;
  } catch {
    return invalidJson();
  }

  try {
    const data = updateGeneralSettings(getDb(), (current) => applySettingsPut(current, payload));
    return NextResponse.json({ ok: true, data, ...siblings() });
  } catch (e) {
    if (e instanceof SettingsValidationError) return NextResponse.json({ ok: false, error: e.code });
    if (e instanceof SettingsAuditUnavailableError || e instanceof SettingsAuditFailedError) {
      return NextResponse.json({ ok: false, error: e.message });
    }
    return NextResponse.json({ ok: false, error: e instanceof Error ? e.message : String(e) });
  }
}
