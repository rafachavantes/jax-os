import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));

import { RuleDiffModal } from "./RuleDiffModal";

describe("RuleDiffModal", () => {
  it("renders a native dialog with the diff and a pending apply control", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "rules",
        disk: "disk",
        missing: false,
        status: null,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain("<dialog");
    expect(html).toContain("Claude Code");
    expect(html).toContain("diffDisk");
    expect(html).toContain("diffExpected");
    expect(html).toContain("apply");
  });

  it("marks a missing file explicitly", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "rules",
        disk: "",
        missing: true,
        status: null,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain("diffMissing");
  });

  it("renders the supplied error and pending text inside an accessible live region", () => {
    for (const [tone, text] of [
      ["pending", "applying"],
      ["error", "writeUnconfirmed"],
    ] as const) {
      const html = renderToStaticMarkup(
        createElement(RuleDiffModal, {
          appLabel: "Claude Code",
          expected: "rules",
          disk: "disk",
          missing: false,
          status: { tone, text },
          onApply: async () => {},
          onClose: () => {},
        }),
      );
      expect(html).toContain('role="status"');
      expect(html).toContain('aria-live="polite"');
      expect(html).toContain(text);
    }
  });

  it("renders no live status region while no settlement exists", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "rules",
        disk: "disk",
        missing: false,
        status: null,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).not.toContain('role="status"');
  });

  it("requires an in-dialog confirmation before applying (no browser confirm)", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "rules",
        disk: "disk",
        missing: false,
        status: null,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain("confirmApply");
    expect(html).toContain('type="checkbox"');
  });

  it("disables apply and explains when the preview snapshot went stale", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "rules",
        disk: "disk",
        missing: false,
        status: null,
        stale: true,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain("previewStale");
  });

  it("preserves responsive side-by-side grids, centered dialog sizing, backdrop and diff tones with DS tokens", () => {
    const html = renderToStaticMarkup(
      createElement(RuleDiffModal, {
        appLabel: "Claude Code",
        expected: "keep\nadded-line",
        disk: "keep\nremoved-line",
        missing: false,
        status: null,
        onApply: async () => {},
        onClose: () => {},
      }),
    );
    expect(html).toContain("max-w-[860px]");
    expect(html).toContain("m-auto");
    expect(html).toContain("min-[761px]:grid-cols-2");
    expect(html).toContain("diffRemove");
    expect(html).toContain("bg-danger-soft");
    expect(html).toContain("diffAdd");
    expect(html).toContain("bg-success-soft");
    const globals = readFileSync(new URL("../../app/globals.css", import.meta.url), "utf8");
    expect(globals).toContain("dialog::backdrop");
    expect(globals).toContain(":focus-visible");
    expect(globals).toContain("outline: 2px solid var(--focus-ring)");
  });
});
