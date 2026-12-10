export type DiffTargetParams = {
  project: string;
  run?: string;
  branch?: string;
  base?: string;
};

export type DiffPageParams = DiffTargetParams & {
  file?: string;
};

export type DiffApiFileParams = DiffTargetParams & {
  path: string;
  baseSha?: string;
  headSha?: string;
};

function buildTargetSearchParams(params: DiffTargetParams): URLSearchParams {
  const sp = new URLSearchParams();
  const project = params.project.trim();
  if (project !== "") sp.set("project", project);

  const run = params.run?.trim() ?? "";
  if (run !== "") {
    sp.set("run", run);
    return sp;
  }

  const branch = params.branch?.trim() ?? "";
  if (branch !== "") sp.set("branch", branch);

  const base = params.base?.trim() ?? "";
  if (base !== "") sp.set("base", base);

  return sp;
}

export function diffUrl(params: DiffPageParams): string {
  const sp = buildTargetSearchParams(params);
  if (params.file !== undefined && params.file !== "") {
    sp.set("file", params.file);
  }
  const qs = sp.toString();
  return qs ? `/executions/diff?${qs}` : "/executions/diff";
}

export function diffApiSummaryUrl(params: DiffTargetParams): string {
  const qs = buildTargetSearchParams(params).toString();
  return qs ? `/api/executions/diff?${qs}` : "/api/executions/diff";
}

export function diffApiFileUrl(params: DiffApiFileParams): string {
  const sp = buildTargetSearchParams(params);
  sp.set("path", params.path);
  const baseSha = params.baseSha?.trim() ?? "";
  if (baseSha !== "") sp.set("baseSha", baseSha);
  const headSha = params.headSha?.trim() ?? "";
  if (headSha !== "") sp.set("headSha", headSha);
  return `/api/executions/diff/file?${sp.toString()}`;
}
