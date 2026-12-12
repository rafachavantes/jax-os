// Client-safe Output Inspector DTOs mirroring internal/executions/output.go JSON payloads.
import type { ExecutionOutcome } from "@/lib/executions";

export type OutputRunKind = "build" | "spec" | "plan" | "diff" | "merge";
export type OutputRole = "builder" | "reviewer";
export type OutputWorkerObservation =
  | "observed"
  | "awaiting-confirmation"
  | "no-worker-observed"
  | "unknown";
export type OutputState = "present" | "empty" | "missing";
export type OutputFormat = "structured" | "plain-text" | "empty";
export type OutputCoverageHint = "structured" | "stderr-only" | "plain-text";
export type OutputEventKind =
  | "tool"
  | "message"
  | "thinking"
  | "step"
  | "error"
  | "omitted"
  | "raw";

export interface OutputTokens {
  input?: number;
  output?: number;
  reasoning?: number;
  cacheRead?: number;
  cacheWrite?: number;
}

export interface OutputEvent {
  id: string;
  kind: OutputEventKind;
  timestampMs?: number;
  tool?: string;
  title?: string;
  status?: string;
  exitCode?: number;
  durationMs?: number;
  input?: string;
  output?: string;
  text?: string;
  reason?: string;
  tokens?: OutputTokens;
  costUsd?: number;
  truncated?: boolean;
  detailOmitted?: boolean;
}

export interface RunOutputSummary {
  toolCalls: number;
  toolErrors: number;
  messages: number;
  thinking: number;
  errors: number;
  steps: number;
  tokens: OutputTokens;
  totalCostUsd?: number;
}

export interface RunOutputResponse {
  project: string;
  runId: string;
  runKind: OutputRunKind;
  role: OutputRole;
  runtime?: string;
  model?: string;
  phase?: string;
  branch?: string;
  outcome: ExecutionOutcome;
  terminal: boolean;
  running: boolean;
  workerObservation?: OutputWorkerObservation;
  liveCaptureCapped: boolean;
  startedAt?: string;
  finishedAt?: string;
  durationMs?: number;
  lastOutputAt?: string;
  outputState: OutputState;
  format: OutputFormat;
  coverageHint: OutputCoverageHint;
  fileBytes: number;
  readBytes: number;
  tailTruncated: boolean;
  eventsTruncated: boolean;
  totalEventsParsed: number;
  jaxflowOmitted: boolean;
  nonInteractive: boolean;
  warnings?: string[];
  summary: RunOutputSummary;
  events: OutputEvent[];
}
