// PATH-presence probe for an agent CLI, moved out of workflow-codex.ts and generalized.
// Collectors boundary: all system access lives here. Requires an executable REGULAR file (a bare
// accessSync(X_OK) also accepts an executable directory named like the CLI).
import { accessSync, constants as fsConstants, statSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, join } from "node:path";

function executableFile(candidate: string): boolean {
  try {
    if (!statSync(candidate).isFile()) return false;
    accessSync(candidate, fsConstants.X_OK);
    return true;
  } catch {
    return false;
  }
}

export function isCliPresent(name: string, env: NodeJS.ProcessEnv = process.env): boolean {
  const onPath = (env.PATH ?? "").split(delimiter).some((dir) => dir !== "" && executableFile(join(dir, name)));
  if (onPath) return true;
  // The official installer puts opencode in ~/.opencode/bin and agy in ~/.local/bin, both of
  // which jaxos.service's PATH can lack; mirrors scripts/jaxflow_settings_io.py's own fallback.
  if (name === "opencode") return executableFile(join(env.HOME || homedir(), ".opencode", "bin", "opencode"));
  if (name === "agy") return executableFile(join(env.HOME || homedir(), ".local", "bin", "agy"));
  return false;
}

// Resolves the opencode binary: the official installer location first, else the first one on PATH.
// Falls back to the installer path so a missing binary reports "executable-missing" there.
export function resolveOpenCodeExecutable(env: Record<string, string | undefined> = process.env): string {
  const installed = join(env.HOME || homedir(), ".opencode", "bin", "opencode");
  if (executableFile(installed)) return installed;
  const onPath = (env.PATH ?? "").split(delimiter).filter(Boolean).map((dir) => join(dir, "opencode"));
  return onPath.find(executableFile) ?? installed;
}
