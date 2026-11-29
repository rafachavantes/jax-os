import { describe, expect, it, vi } from "vitest";
import type Database from "better-sqlite3";
import { openDb } from "../db/index";
import { upsertNativeUsageItem } from "../db/native-usage";
import type { NativeUsageItem } from "./native-usage";
import {
  projectFromGoneCwd,
  resolveUsageProjects,
  type ProjectResolverDeps,
} from "./native-usage-projects";

const REPOS_ROOT = "/home/user/repos";

let nextId = 0;
function item(over: Partial<NativeUsageItem> = {}): NativeUsageItem {
  nextId += 1;
  return {
    harness: "claude",
    itemId: `item-${nextId}`,
    sessionId: "session-1",
    childId: null,
    parentId: null,
    isChild: false,
    provenance: "lead",
    agent: "Claude Code",
    model: null,
    modelConflict: false,
    identityConflict: false,
    ts: 1_760_000_000,
    updatedTs: 1_760_000_000,
    day: "2025-10-09",
    allInput: 1,
    allOutput: 1,
    details: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, reasoning: null },
    cost: null,
    projection: null,
    fileIdentity: null,
    turnId: null,
    rootTurnId: null,
    cwd: null,
    ...over,
  };
}

function store(db: Database.Database, over: Partial<NativeUsageItem> = {}): void {
  upsertNativeUsageItem(db, item(over));
}

function hub(db: Database.Database, session: string, project: string, times = 1): void {
  for (let i = 0; i < times; i += 1) {
    db.prepare(
      `INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, harness_session)
       VALUES ('2026-11-01T00:00:00.000Z', NULL, ?, 'lead', 'turn-started', 'deterministic', 'hook', '{}', 'local', ?)`,
    ).run(project, session);
  }
}

function projects(db: Database.Database): (string | null)[] {
  return (db.prepare("SELECT project FROM native_usage_items ORDER BY item_id").all() as { project: string | null }[])
    .map((row) => row.project);
}

function deps(over: Partial<ProjectResolverDeps> = {}): ProjectResolverDeps {
  return {
    reposRoot: REPOS_ROOT,
    dirExists: () => false,
    owner: async () => null,
    knownProjects: () => [],
    ...over,
  };
}

describe("projectFromGoneCwd", () => {
  it("matches an exact known segment or the longest known `-` prefix", () => {
    expect(projectFromGoneCwd("/home/user/repos/alpha-feat-x", REPOS_ROOT, ["alpha"])).toBe("alpha");
    expect(projectFromGoneCwd("/home/user/repos/alpha/src", REPOS_ROOT, ["alpha"])).toBe("alpha");
    expect(projectFromGoneCwd("/home/user/repos/jax-os-private-x", REPOS_ROOT, ["jax", "jax-os"])).toBe("jax-os");
  });

  it("rejects unknown segments, outside paths, relative paths and the root itself", () => {
    // Nested layouts: a group folder above the project, and a worktree folder inside it.
    expect(projectFromGoneCwd("/home/user/repos/group/alpha", REPOS_ROOT, ["alpha"])).toBe("alpha");
    expect(projectFromGoneCwd("/home/user/repos/group/alpha-feat-x/src", REPOS_ROOT, ["alpha", "alpha-v2"])).toBe("alpha");
    expect(projectFromGoneCwd("/home/user/repos/group/alpha-v2-feat-x", REPOS_ROOT, ["alpha", "alpha-v2"])).toBe("alpha-v2");
    expect(projectFromGoneCwd("/home/user/repos/alpha/.worktrees/beta-fix", REPOS_ROOT, ["alpha", "beta"])).toBe("alpha");
    expect(projectFromGoneCwd("/home/user/repos/group/other", REPOS_ROOT, ["alpha"])).toBeNull();
    expect(projectFromGoneCwd("/home/user/repos/jaxfoo", REPOS_ROOT, ["jax"])).toBeNull();
    expect(projectFromGoneCwd("/tmp/x", REPOS_ROOT, ["alpha"])).toBeNull();
    expect(projectFromGoneCwd("relative/path", REPOS_ROOT, ["alpha"])).toBeNull();
    expect(projectFromGoneCwd(REPOS_ROOT, REPOS_ROOT, ["alpha"])).toBeNull();
  });
});

describe("resolveUsageProjects", () => {
  it("rule 1: an existing cwd resolves through the owner and is probed once per cwd", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/home/user/repos/alpha" });
    store(db, { sessionId: "s2", cwd: "/home/user/repos/alpha" });
    const owner = vi.fn(async () => "alpha");
    const result = await resolveUsageProjects(db, deps({ dirExists: () => true, owner }));
    expect(result).toEqual({ resolved: 2, failed: 0 });
    expect(owner).toHaveBeenCalledTimes(1);
    expect(projects(db)).toEqual(["alpha", "alpha"]);
    db.close();
  });

  it("rule 1 with no owner falls through rule 2, then rule 3", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/home/user/repos/alpha-feat-x" });
    store(db, { sessionId: "s2", cwd: "/home/user/repos/unknown" });
    hub(db, "s1", "beta");
    hub(db, "s2", "beta");
    await resolveUsageProjects(db, deps({
      dirExists: () => true,
      owner: async () => null,
      knownProjects: () => ["alpha"],
    }));
    expect(projects(db)).toEqual(["alpha", "beta"]);
    db.close();
  });

  it("rule 2 alone resolves a removed worktree without probing git", async () => {
    const db = openDb(":memory:");
    store(db, { cwd: "/home/user/repos/alpha-feat-x" });
    const owner = vi.fn(async () => "alpha");
    const dirExists = vi.fn(() => false);
    const result = await resolveUsageProjects(db, deps({
      dirExists,
      owner,
      knownProjects: () => ["alpha"],
    }));
    expect(result).toEqual({ resolved: 1, failed: 0 });
    expect(projects(db)).toEqual(["alpha"]);
    expect(dirExists).toHaveBeenCalledWith("/home/user/repos/alpha-feat-x");
    expect(owner).not.toHaveBeenCalled();
    db.close();
  });

  it("skips rules 1-2 outside the repos root and resolves through the hub instead", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/tmp/x" });
    store(db, { sessionId: "s2", cwd: "/home/user" });
    hub(db, "s1", "beta");
    const dirExists = vi.fn(() => true);
    const owner = vi.fn(async () => "alpha");
    const knownProjects = vi.fn(() => ["home"]);
    await resolveUsageProjects(db, deps({ dirExists, owner, knownProjects }));
    expect(dirExists).not.toHaveBeenCalled();
    expect(owner).not.toHaveBeenCalled();
    expect(knownProjects).not.toHaveBeenCalled();
    expect(projects(db)).toEqual(["beta", null]);
    db.close();
  });

  it("rule 3 picks the most frequent project, breaks ties by name and ignores empty names", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: null });
    store(db, { sessionId: "s-tie", cwd: null });
    store(db, { sessionId: "s-empty", cwd: null });
    hub(db, "s1", "alpha", 3);
    hub(db, "s1", "beta", 1);
    hub(db, "s-tie", "beta", 1);
    hub(db, "s-tie", "alpha", 1);
    hub(db, "s-empty", "", 5);
    hub(db, "s-empty", "alpha", 1);
    const before = (db.prepare("SELECT COUNT(*) AS n FROM workflow_events").get() as { n: number }).n;
    await resolveUsageProjects(db, deps());
    expect(projects(db)).toEqual(["alpha", "alpha", "alpha"]);
    expect((db.prepare("SELECT COUNT(*) AS n FROM workflow_events").get() as { n: number }).n).toBe(before);
    db.close();
  });

  it("rule 3 falls back to the parent session of a child row", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "child-1", parentId: "parent-1", isChild: true, childId: "agent-1", cwd: null });
    hub(db, "parent-1", "alpha");
    await resolveUsageProjects(db, deps());
    expect(projects(db)).toEqual(["alpha"]);
    db.close();
  });

  it("leaves an unresolved row null and retries on a later call", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: null });
    expect(await resolveUsageProjects(db, deps())).toEqual({ resolved: 0, failed: 0 });
    expect(projects(db)).toEqual([null]);
    hub(db, "s1", "alpha");
    expect(await resolveUsageProjects(db, deps())).toEqual({ resolved: 1, failed: 0 });
    expect(projects(db)).toEqual(["alpha"]);
    db.close();
  });

  it("rule 1 beats the hub and rule 2 beats the hub", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/home/user/repos/alpha" });
    store(db, { sessionId: "s2", cwd: "/home/user/repos/alpha-feat-x" });
    hub(db, "s1", "beta");
    hub(db, "s2", "beta");
    await resolveUsageProjects(db, deps({
      dirExists: (path) => path === "/home/user/repos/alpha",
      owner: async () => "alpha",
      knownProjects: () => ["alpha"],
    }));
    expect(projects(db)).toEqual(["alpha", "alpha"]);
    db.close();
  });

  it("is idempotent and never rewrites a resolved row", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/home/user/repos/alpha" });
    expect(await resolveUsageProjects(db, deps({
      dirExists: () => true,
      owner: async () => "alpha",
    }))).toEqual({ resolved: 1, failed: 0 });
    const owner = vi.fn(async () => "beta");
    const dirExists = vi.fn(() => true);
    expect(await resolveUsageProjects(db, deps({ dirExists, owner }))).toEqual({ resolved: 0, failed: 0 });
    expect(owner).not.toHaveBeenCalled();
    expect(dirExists).not.toHaveBeenCalled();
    hub(db, "s1", "gamma");
    expect(await resolveUsageProjects(db, deps())).toEqual({ resolved: 0, failed: 0 });
    expect(projects(db)).toEqual(["alpha"]);
    db.close();
  });

  it("counts a throwing owner probe as failed and still resolves the other group", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", cwd: "/home/user/repos/a" });
    store(db, { sessionId: "s2", cwd: "/home/user/repos/b" });
    const owner = vi.fn(async (cwd: string) => {
      if (cwd.endsWith("/a")) throw new Error("probe failed");
      return "beta";
    });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const result = await resolveUsageProjects(db, deps({ dirExists: () => true, owner }));
    warn.mockRestore();
    expect(result).toEqual({ resolved: 1, failed: 1 });
    expect(projects(db)).toEqual([null, "beta"]);
    db.close();
  });

  it("scopes the parent fallback per group when sessions share a cwd", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s1", parentId: "p-alpha", cwd: null });
    store(db, { sessionId: "s1", parentId: "p-beta", cwd: null });
    hub(db, "p-alpha", "alpha");
    hub(db, "p-beta", "beta");
    await resolveUsageProjects(db, deps());
    expect(projects(db)).toEqual(["alpha", "beta"]);
    db.close();
  });

  it("keeps two sessions with different hub projects independent", async () => {
    const db = openDb(":memory:");
    store(db, { sessionId: "s-a", cwd: null });
    store(db, { sessionId: "s-b", cwd: null });
    hub(db, "s-a", "alpha");
    hub(db, "s-b", "beta");
    await resolveUsageProjects(db, deps());
    expect(projects(db)).toEqual(["alpha", "beta"]);
    db.close();
  });
});
