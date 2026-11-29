import { statSync } from "node:fs";
import { isAbsolute, relative, sep } from "node:path";
import type Database from "better-sqlite3";
import { getProjects } from "./projects";
import { resolveProjectOwner } from "./workflow-codex";
import { reposRoot } from "../reposRoot";
import {
  hubProjectForSession,
  listUnresolvedProjectGroups,
  setGroupProject,
} from "../db/native-usage";

export type ProjectResolverDeps = {
  reposRoot: string; // absolute, canonical string
  dirExists: (path: string) => boolean; // rule 1 gate
  owner: (cwd: string) => Promise<string | null>; // ownerProjectName(cwd, gitProbe)
  knownProjects: () => string[]; // repo directory names (Project.dir)
};

// Relative path inside the repos root, or null when the cwd is absent, relative, the
// root itself, or anywhere else. Rules 1 and 2 never leave this gate.
function relativeInsideRoot(cwd: string, reposRoot: string): string | null {
  if (!cwd || !isAbsolute(cwd)) return null;
  const rel = relative(reposRoot, cwd);
  if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) return null;
  return rel;
}

// Rule 2, pure: a removed worktree still names its owner through its path under the repos
// root. Segments are tried outermost first, so `<project>/.worktrees/<branch>` resolves to
// the project and `<group>/<project>-<branch>` still reaches the nested one. A segment
// matches an exact known name, or the longest known `<name>-` prefix.
export function projectFromGoneCwd(cwd: string, reposRoot: string, known: string[]): string | null {
  const rel = relativeInsideRoot(cwd, reposRoot);
  if (rel === null) return null;
  for (const segment of rel.split(sep)) {
    if (known.includes(segment)) return segment;
    let match: string | null = null;
    for (const name of known) {
      if (segment.startsWith(`${name}-`) && (match === null || name.length > match.length)) match = name;
    }
    if (match !== null) return match;
  }
  return null;
}

export async function resolveUsageProjects(
  db: Database.Database,
  deps: ProjectResolverDeps,
): Promise<{ resolved: number; failed: number }> {
  const groups = listUnresolvedProjectGroups(db);
  const ownerCache = new Map<string, string | null>();
  let known: string[] | null = null;
  const knownProjects = () => (known ??= deps.knownProjects());
  let resolved = 0;
  let failed = 0;
  for (const group of groups) {
    try {
      let project: string | null = null;
      const cwd = group.cwd;
      if (cwd !== null && relativeInsideRoot(cwd, deps.reposRoot) !== null) {
        if (deps.dirExists(cwd)) {
          let owner = ownerCache.get(cwd);
          if (owner === undefined) {
            owner = await deps.owner(cwd);
            ownerCache.set(cwd, owner);
          }
          project = owner;
        }
        if (project === null) project = projectFromGoneCwd(cwd, deps.reposRoot, knownProjects());
      }
      if (project === null) {
        project = hubProjectForSession(db, group.sessionId);
        if (project === null && group.parentId !== null) {
          project = hubProjectForSession(db, group.parentId);
        }
      }
      if (project !== null) {
        setGroupProject(db, group, project);
        resolved += 1;
      }
    } catch {
      failed += 1;
      // No paths in the log: the resolution step is best-effort and never fails a pass.
      console.warn("usage project resolution failed");
    }
  }
  return { resolved, failed };
}

export function defaultProjectResolverDeps(): ProjectResolverDeps {
  return {
    reposRoot: reposRoot(),
    dirExists: (path) => {
      try {
        return statSync(path).isDirectory();
      } catch {
        return false;
      }
    },
    owner: async (cwd) => resolveProjectOwner(cwd),
    knownProjects: () => getProjects().projects.map((p) => p.dir),
  };
}
