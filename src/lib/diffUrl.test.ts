import { describe, expect, it } from "vitest";
import { diffApiFileUrl, diffApiSummaryUrl, diffUrl } from "./diffUrl";

describe("diffUrl", () => {
  it("builds a run-mode page URL and drops branch/base when run is present", () => {
    expect(
      diffUrl({
        project: "jax-os",
        run: "0123456789ab",
        branch: "feat/ignored",
        base: "main",
      }),
    ).toBe("/executions/diff?project=jax-os&run=0123456789ab");
  });

  it("builds a project-mode page URL with branch, base, and file cleanly encoded", () => {
    expect(
      diffUrl({
        project: "jax-os",
        branch: "feat/diff viewer",
        base: "origin/main",
        file: "src/features/diff/file [1].tsx",
      }),
    ).toBe(
      "/executions/diff?project=jax-os&branch=feat%2Fdiff+viewer&base=origin%2Fmain&file=src%2Ffeatures%2Fdiff%2Ffile+%5B1%5D.tsx",
    );
  });

  it("omits empty and undefined optional parameters", () => {
    expect(
      diffUrl({
        project: "jax-os",
        run: "",
        branch: "  ",
        base: undefined,
        file: "",
      }),
    ).toBe("/executions/diff?project=jax-os");
  });

  it("returns bare /executions/diff when project is empty", () => {
    expect(diffUrl({ project: "  " })).toBe("/executions/diff");
  });
});

describe("diffApiSummaryUrl and diffApiFileUrl", () => {
  it("builds summary API URL for run mode without leaking branch/base", () => {
    expect(
      diffApiSummaryUrl({
        project: "jax-os",
        run: "abcdef012345",
        branch: "feat/x",
        base: "main",
      }),
    ).toBe("/api/executions/diff?project=jax-os&run=abcdef012345");
  });

  it("builds summary API URL for project mode", () => {
    expect(
      diffApiSummaryUrl({
        project: "jax-os",
        branch: "feat/x",
        base: "main",
      }),
    ).toBe("/api/executions/diff?project=jax-os&branch=feat%2Fx&base=main");
  });

  it("builds file API URL with path and optional baseSha/headSha", () => {
    const baseSha = "a".repeat(40);
    const headSha = "b".repeat(40);
    expect(
      diffApiFileUrl({
        project: "jax-os",
        run: "abcdef012345",
        path: "internal/executions/diff.go",
        baseSha,
        headSha,
      }),
    ).toBe(
      `/api/executions/diff/file?project=jax-os&run=abcdef012345&path=internal%2Fexecutions%2Fdiff.go&baseSha=${baseSha}&headSha=${headSha}`,
    );
  });

  it("omits empty baseSha/headSha on file API URL and preserves leading/trailing spaces in path", () => {
    expect(
      diffApiFileUrl({
        project: "jax-os",
        branch: "feat/x",
        path: " spaced.txt ",
        baseSha: "",
        headSha: undefined,
      }),
    ).toBe("/api/executions/diff/file?project=jax-os&branch=feat%2Fx&path=+spaced.txt+");
  });
});
