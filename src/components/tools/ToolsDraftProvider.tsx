"use client";
import { apiFetch } from "@/api/client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import {
  BOOTSTRAP_DRAFT,
  isSettingsDraftDirty,
  parseEditorRevision,
  saveIsStale,
  settingsWriteKind,
  type ConnectionChoice,
  type CredentialRef,
  type EditorRevision,
  type SettingsDraft,
  type SettingsWriteKind,
} from "@/lib/agent-settings";

export type CredentialDialogRequest = {
  providerId: string;
  current: CredentialRef | null;
  adapter?: string | null;
  invoker?: HTMLElement | null;
  expected?: EditorRevision;
};

export type ApplyPayload = {
  draft?: SettingsDraft;
  revision?: EditorRevision;
  connections?: ConnectionChoice[];
  settingsPresent?: boolean;
  buildersPresent?: boolean;
  includeSources?: boolean;
};

export type ToolsDraftState = {
  draft: SettingsDraft;
  baseline: SettingsDraft;
  revision: EditorRevision | null;
  connections: ConnectionChoice[];
  settingsPresent: boolean;
  buildersPresent: boolean;
  conflict: boolean;
  resetEpoch: number;
};

export type ToolsDraftApi = {
  dirty: boolean;
  conflict: boolean;
  draft: SettingsDraft;
  baseline: SettingsDraft;
  revision: EditorRevision | null;
  connections: ConnectionChoice[];
  settingsPresent: boolean;
  buildersPresent: boolean;
  busy: boolean;
  resetEpoch: number;
  setBusy: (busy: boolean) => void;
  setDraft: (draft: SettingsDraft) => void;
  discard: () => void;
  applyServer: (payload: ApplyPayload) => void;
  markSaved: (draft: SettingsDraft, revision: EditorRevision, buildersPresent?: boolean, savedBuilders?: boolean) => void;
  credential: CredentialDialogRequest | null;
  openCredential: (req: CredentialDialogRequest) => void;
  closeCredential: () => void;
};

const Ctx = createContext<ToolsDraftApi | null>(null);
const noop = () => {};

const FALLBACK: ToolsDraftApi = {
  dirty: false,
  conflict: false,
  draft: BOOTSTRAP_DRAFT,
  baseline: BOOTSTRAP_DRAFT,
  revision: null,
  connections: [],
  settingsPresent: false,
  buildersPresent: false,
  busy: false,
  resetEpoch: 0,
  setBusy: noop,
  setDraft: noop,
  discard: noop,
  applyServer: noop,
  markSaved: noop,
  credential: null,
  openCredential: noop,
  closeCredential: noop,
};

export function useToolsDraft(): ToolsDraftApi {
  return useContext(Ctx) ?? FALLBACK;
}

export async function postJson(url: string, body: unknown): Promise<unknown> {
  try {
    return await apiFetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => r.json());
  } catch {
    return null;
  }
}

export function writeKindText(
  t: (key: string, params?: Record<string, string>) => string,
  kind: SettingsWriteKind,
  error?: string,
): string {
  if (kind === "ok") return t("saved");
  if (kind === "activation-pending") return t("activationPending");
  if (kind === "applied-unrecorded") return t("writeAppliedUnrecorded");
  if (kind === "unconfirmed") return t("writeUnconfirmed");
  return t("writeRefused", { error: error ?? "unavailable" });
}

export function classifyWrite(res: unknown): { kind: SettingsWriteKind; error?: string; revision?: EditorRevision } {
  const kind = settingsWriteKind(res);
  const env = res && typeof res === "object" && !Array.isArray(res) ? (res as Record<string, unknown>) : null;
  const error = env && typeof env.error === "string" ? env.error : undefined;
  const data = env && env.data && typeof env.data === "object" ? (env.data as Record<string, unknown>) : null;
  const revision = parseEditorRevision(data?.editor_revision) ?? undefined;
  return { kind, error, revision };
}

export function applyToolsServerState(state: ToolsDraftState, payload: ApplyPayload): ToolsDraftState {
  const dirty = isSettingsDraftDirty(state.baseline, state.draft);
  let next: ToolsDraftState = { ...state };
  if (payload.connections) next.connections = payload.connections;
  if (payload.settingsPresent !== undefined) next.settingsPresent = payload.settingsPresent;
  if (payload.buildersPresent !== undefined) next.buildersPresent = payload.buildersPresent;
  if (payload.revision) {
    if (dirty && state.revision && saveIsStale(state.revision, payload.revision, payload.includeSources ?? true)) {
      return { ...next, conflict: true };
    }
    next.revision = payload.revision;
    next.conflict = false;
  }
  if (payload.draft && !dirty) {
    if (isSettingsDraftDirty(state.baseline, payload.draft)) next.resetEpoch = state.resetEpoch + 1;
    next.draft = payload.draft;
    next.baseline = payload.draft;
    next.conflict = false;
  }
  return next;
}

export function markToolsSavedState(
  state: ToolsDraftState,
  next: SettingsDraft,
  rev: EditorRevision,
  nextBuildersPresent?: boolean,
  savedBuilders = true,
): ToolsDraftState {
  const baseline: SettingsDraft = savedBuilders
    ? next
    : { ...state.baseline, reviewers: next.reviewers, reviewer_routing: next.reviewer_routing };
  return {
    ...state,
    draft: next,
    baseline,
    revision: rev,
    settingsPresent: true,
    buildersPresent: nextBuildersPresent !== undefined ? nextBuildersPresent : state.buildersPresent,
    conflict: false,
    resetEpoch: state.resetEpoch + 1,
  };
}

export function ToolsDraftProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<ToolsDraftState>(() => ({
    draft: BOOTSTRAP_DRAFT,
    baseline: BOOTSTRAP_DRAFT,
    revision: null,
    connections: [],
    settingsPresent: false,
    buildersPresent: false,
    conflict: false,
    resetEpoch: 0,
  }));
  const [busy, setBusy] = useState(false);
  const [credential, setCredential] = useState<CredentialDialogRequest | null>(null);
  const { draft, baseline, revision, connections, settingsPresent, buildersPresent, resetEpoch, conflict } = state;
  const dirty = isSettingsDraftDirty(baseline, draft);

  useEffect(() => {
    if (!dirty && !credential) return;
    const onUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", onUnload);
    return () => window.removeEventListener("beforeunload", onUnload);
  }, [dirty, credential]);

  const value: ToolsDraftApi = {
    dirty,
    conflict,
    draft,
    baseline,
    revision,
    connections,
    settingsPresent,
    buildersPresent,
    busy,
    resetEpoch,
    setBusy,
    setDraft: (next) => setState((current) => ({ ...current, draft: next })),
    discard: () => setState((current) => ({
      ...current,
      draft: current.baseline,
      conflict: false,
      resetEpoch: current.resetEpoch + 1,
    })),
    applyServer: (payload) => setState((current) => applyToolsServerState(current, payload)),
    markSaved: (next, rev, nextBuildersPresent, savedBuilders) =>
      setState((current) => markToolsSavedState(current, next, rev, nextBuildersPresent, savedBuilders)),
    credential,
    openCredential: setCredential,
    closeCredential: () => setCredential(null),
  };

  return (
    <Ctx.Provider value={value}>{children}</Ctx.Provider>
  );
}
