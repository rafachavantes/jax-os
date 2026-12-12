export interface OutputTargetParams {
  project?: string;
  run?: string;
}

function buildOutputSearchParams(params: OutputTargetParams): URLSearchParams {
  const sp = new URLSearchParams();
  // Preserve project verbatim without trimming (repo discovery allows leading/trailing ASCII spaces).
  if (params.project !== undefined && params.project !== "") {
    sp.set("project", params.project);
  }
  const run = params.run?.trim();
  if (run) {
    sp.set("run", run);
  }
  return sp;
}

export function outputUrl(params: OutputTargetParams): string {
  const qs = buildOutputSearchParams(params).toString();
  return qs ? `/executions/output?${qs}` : "/executions/output";
}

export function outputApiUrl(params: OutputTargetParams): string {
  const qs = buildOutputSearchParams(params).toString();
  return qs ? `/api/executions/output?${qs}` : "/api/executions/output";
}
