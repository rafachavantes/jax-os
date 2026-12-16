"use client";

import { createContext, useContext, useMemo, useState } from "react";
import { missionEnvelope, useMission } from "@/lib/useMission";
import { buildMissionBase } from "@/features/mission/buildModel";
import { summarizeBuckets } from "@/features/mission/actions";
import { boardCards } from "@/features/mission/identity";
import type { Envelope } from "@/types/api";
import type { MissionBucketSummary } from "@/features/mission/types";
import type { ProjectScan } from "@/types/mission";
import type { HubEnvelopeData } from "@/types/workflow";

export type MissionBoardValue = {
  base: ReturnType<typeof buildMissionBase>;
  summary: MissionBucketSummary;
  dataStamp: number;
  projectsEnvelope: Envelope<ProjectScan> | undefined;
  hubEnvelope: Envelope<HubEnvelopeData> | undefined;
  projectsIsError: boolean;
  projectsDataUpdatedAt: number;
  hubIsError: boolean;
  hubDataUpdatedAt: number;
};

const MissionBoardContext = createContext<MissionBoardValue | null>(null);

export function useMissionBoard(): MissionBoardValue {
  const value = useContext(MissionBoardContext);
  if (value === null) throw new Error("useMissionBoard must be used within MissionBoardProvider");
  return value;
}

export function MissionBoardProvider({ children }: { children: React.ReactNode }) {
  const projects = useMission<ProjectScan>("projects", 10_000);
  const hub = useMission<HubEnvelopeData>("hub", 10_000);
  const [mountNow] = useState(() => Date.now());
  const dataStamp = Math.max(projects.dataUpdatedAt ?? 0, hub.dataUpdatedAt ?? 0) || mountNow;
  const projectsEnvelope = useMemo(
    () => missionEnvelope(projects),
    [projects.data, projects.isError, projects.error, projects.errorUpdatedAt],
  );
  const hubEnvelope = useMemo(
    () => missionEnvelope(hub),
    [hub.data, hub.isError, hub.error, hub.errorUpdatedAt],
  );
  const base = useMemo(
    () => buildMissionBase(projectsEnvelope, hubEnvelope, dataStamp),
    [projectsEnvelope, hubEnvelope, dataStamp],
  );
  const summary = useMemo(
    () => summarizeBuckets(base.readiness, boardCards(base.model.cards)),
    [base],
  );
  const projectsIsError = Boolean(projects.isError);
  const hubIsError = Boolean(hub.isError);
  const projectsDataUpdatedAt = projects.dataUpdatedAt ?? 0;
  const hubDataUpdatedAt = hub.dataUpdatedAt ?? 0;
  const value = useMemo<MissionBoardValue>(() => ({
    base,
    summary,
    dataStamp,
    projectsEnvelope,
    hubEnvelope,
    projectsIsError,
    projectsDataUpdatedAt,
    hubIsError,
    hubDataUpdatedAt,
  }), [
    base, summary, dataStamp, projectsEnvelope, hubEnvelope,
    projectsIsError, projectsDataUpdatedAt, hubIsError, hubDataUpdatedAt,
  ]);
  return <MissionBoardContext.Provider value={value}>{children}</MissionBoardContext.Provider>;
}
