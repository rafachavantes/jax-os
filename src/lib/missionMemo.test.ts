import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const root = fileURLToPath(new URL("..", import.meta.url));

function source(rel: string): string {
  return readFileSync(`${root}/${rel}`, "utf-8");
}

// The three buildMission call sites must stay memoized on query data plus a
// dataUpdatedAt-derived stamp — never a bare Date.now() evaluated per render.
describe("buildMission memoization guard", () => {
  it("src/app/page.tsx wraps buildMission/buildTicker/summarizeBuckets in useMemo with stable deps", () => {
    const text = source("app/page.tsx");
    expect(text).toContain("const dataStamp = Math.max(");
    expect(text).toMatch(/const mission: Mission = useMemo\(\s*\(\) => buildMission\(/);
    expect(text).toMatch(/\[projects\.data, hub\.data, prsEnvelope, dataStamp, worktrees\.data, githubEnabled\]/);
    expect(text).toMatch(/const prsEnvelope = useMemo\(/);
    expect(text).toMatch(/const ticker = useMemo\(/);
    expect(text).toMatch(/const summary = useMemo\(/);
  });

  it("src/components/Topbar.tsx memoizes buildMission + summarizeBuckets on dataUpdatedAt", () => {
    const text = source("components/Topbar.tsx");
    expect(text).toContain("const dataStamp = Math.max(projects.dataUpdatedAt, hub.dataUpdatedAt) || mountNow;");
    expect(text).toMatch(/const mission = useMemo\(\s*\(\) => buildMission\(/);
    expect(text).toMatch(/\[projects\.data, hub\.data, dataStamp\]/);
    expect(text).toMatch(/const summary = useMemo\(/);
  });

  it("src/app/tmux/page.tsx skips buildMission in detail view and guards the mobile lookup", () => {
    const text = source("app/tmux/page.tsx");
    expect(text).toMatch(/view === "detail" \? null : buildMission\(/);
    expect(text).toContain("const mobileTarget = mission ? findMobilePane(mission.model.cards, mobilePane) : null;");
    expect(text).toMatch(/\[projects\.data, hub\.data, dataStamp, view\]/);
  });
});
