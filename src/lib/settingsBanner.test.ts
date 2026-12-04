import { describe, expect, it } from "vitest";
import { agentsBannerKind, bannerLabelKey } from "./settingsBanner";

const ok = (claude: boolean, codex: boolean, opencode: boolean, agy = false) =>
  ({ ok: true, data: { integrations: { agents: { claude, codex, opencode, agy } } } }) as never;

describe("bannerLabelKey", () => {
  it("maps only the two settings error strings to their banner keys", () => {
    expect(bannerLabelKey({ ok: false, error: "settings-malformed" })).toBe("settings.malformed");
    expect(bannerLabelKey({ ok: false, error: "settings-unreadable" })).toBe("settings.unreadable");
  });
  it("returns null for a valid result and for an unrecognized error", () => {
    expect(bannerLabelKey({ ok: true })).toBeNull();
    expect(bannerLabelKey({ ok: false, error: "network-error" })).toBeNull();
  });
});

describe("agentsBannerKind", () => {
  it.each([
    ["all off", ok(false, false, false, false), "none"],
    ["opencode only", ok(false, false, true), "no-reviewer"],
    ["claude only", ok(true, false, false), null],
    ["codex only", ok(false, true, false), null],
    ["claude + opencode", ok(true, false, true), null],
    ["all on", ok(true, true, true), null],
    ["agy only", ok(false, false, false, true), "no-reviewer"],
    ["agy + opencode", ok(false, false, true, true), "no-reviewer"],
    ["claude + agy", ok(true, false, false, true), null],
  ])("%s -> %s", (_n, result, kind) => {
    expect(agentsBannerKind(result)).toBe(kind);
  });
  it("is null (no banner) while loading, on a settings error, and on a payload without agents", () => {
    expect(agentsBannerKind(undefined)).toBeNull();
    expect(agentsBannerKind({ ok: false, error: "settings-malformed" } as never)).toBeNull();
    expect(agentsBannerKind({ ok: true, data: {} } as never)).toBeNull();
  });
});
