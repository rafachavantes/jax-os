import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// Open-source copy guard: none of the owner-specific tooling names may leak into
// user-facing strings. Both locales are checked as raw JSON text so a future
// reformat can never hide a hit from a structural assertion.
const FORBIDDEN = ["obsidian-vault", "Obsidian", "jax-server", "BWS", "(Jev)", "Phase 3", "ttyd-ro"];

export function findForbiddenCopy(text: string): string[] {
  return FORBIDDEN.filter((token) => text.includes(token));
}

const messagesPath = (locale: string) => fileURLToPath(new URL(`../messages/${locale}.json`, import.meta.url));

describe("open-source UI copy", () => {
  it.each(["pt-BR", "en-US"])("%s carries no owner-specific string", (locale) => {
    expect(findForbiddenCopy(readFileSync(messagesPath(locale), "utf8"))).toEqual([]);
  });

  it("the guard itself catches every forbidden token (positive fixture)", () => {
    const fixture = JSON.stringify({
      subtitle: { files: "repos + obsidian-vault", server: "jax-server vitals" },
      legacy: ["Obsidian", "BWS", "(Jev)", "Phase 3", "systemctl --user status ttyd-ro"],
    });
    expect(findForbiddenCopy(fixture)).toEqual(FORBIDDEN);
  });
});
