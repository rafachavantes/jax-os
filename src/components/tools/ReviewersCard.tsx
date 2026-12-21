"use client";

import { useTranslations } from "use-intl";
import {
  AGY_REVIEWER_EFFORTS,
  CLAUDE_REVIEWER_EFFORTS,
  CODEX_REVIEWER_EFFORTS,
  isValidReviewerSpec,
  type ReviewerRuntime,
  type ReviewerSpec,
} from "@/lib/agent-settings";
import type { Agents } from "@/lib/settingsQuery";
import { useToolsDraft } from "./ToolsDraftProvider";
import { toolStyles as css } from "./toolStyles";

const REVIEWER_RUNTIMES: readonly ReviewerRuntime[] = ["claude", "codex", "agy"];
const LEAD_LABELS: Record<ReviewerRuntime, string> = {
  claude: "Claude",
  codex: "Codex",
  agy: "Antigravity",
};
const EFFORTS: Record<ReviewerRuntime, readonly string[]> = {
  claude: CLAUDE_REVIEWER_EFFORTS,
  codex: CODEX_REVIEWER_EFFORTS,
  agy: AGY_REVIEWER_EFFORTS,
};

export function ReviewersCard({ agents }: { agents: Agents }) {
  const t = useTranslations("tools");
  const { draft, setDraft } = useToolsDraft();
  const leads = REVIEWER_RUNTIMES.filter((lead) => agents[lead]);
  const enabledReviewers = REVIEWER_RUNTIMES.filter((runtime) => agents[runtime]);
  const routing = draft.reviewer_routing;
  const visibleReviewers = REVIEWER_RUNTIMES.filter((runtime) => {
    const spec = draft.reviewers[runtime] as ReviewerSpec | undefined;
    if (!isValidReviewerSpec(runtime, spec as ReviewerSpec)) return true;
    if (!agents[runtime]) return false;
    return leads.some((lead) => routing[lead] === runtime);
  });

  return (
    <section className={`${css.card} ${css.reviewers}`} data-testid="reviewers-card">
      {enabledReviewers.length === 0 ? (
        <p className={`${css.hint} py-4`}>{t("reviewersNone")}</p>
      ) : (
        <div className={css.reviewersRoutingBlock} data-testid="reviewers-routing">
          <h3 className={css.reviewersSubheading}>{t("reviewersRoutingTitle")}</h3>
          {leads.map((lead) => {
            const selected = routing[lead] as ReviewerRuntime | undefined;
            const disabledSelected = !!selected && !agents[selected];
            return (
              <div key={lead} className={css.routingRow} data-testid={`routing-row-${lead}`}>
                <div>
                  <span className={css.routingLead}>{LEAD_LABELS[lead]}</span>
                  {disabledSelected ? (
                    <p className={`${css.legendWarning} text-warning`} data-testid={`routing-warning-${lead}`}>
                      {t("reviewerDisabledWarning", { reviewer: LEAD_LABELS[selected] })}
                    </p>
                  ) : selected && selected !== lead ? (
                    <p className={css.legend} data-testid={`routing-legend-${lead}`}>{t("reviewerCrossModel")}</p>
                  ) : selected === lead ? (
                    <p className={css.legend} data-testid={`routing-legend-${lead}`}>{t("reviewerSameRuntime")}</p>
                  ) : null}
                </div>
                <div role="group" aria-label={t("reviewerRoutingFor", { lead: LEAD_LABELS[lead] })} className={css.segmented}>
                  {enabledReviewers.map((runtime, index) => {
                    const active = selected === runtime;
                    return (
                      <button
                        key={runtime}
                        type="button"
                        aria-pressed={active}
                        className={`${css.segment}${index > 0 ? " border-l border-line" : ""} ${active ? css.segmentActive : css.segmentInactive}`}
                        onClick={() =>
                          setDraft({
                            ...draft,
                            reviewer_routing: { ...draft.reviewer_routing, [lead]: runtime },
                          })
                        }
                      >
                        {LEAD_LABELS[runtime]}
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      )}
      {visibleReviewers.length > 0 ? (
        <div className={css.reviewersModelsBlock} data-testid="reviewers-models">
          <h3 className={css.reviewersSubheading}>{t("reviewersModelsTitle")}</h3>
          {visibleReviewers.map((runtime) => {
            const spec = draft.reviewers[runtime];
            const servedLeads = leads.filter((lead) => routing[lead] === runtime);
            const routed = agents[runtime] && servedLeads.length > 0;
            const label = LEAD_LABELS[runtime];
            const efforts = EFFORTS[runtime];
            return (
              <div key={runtime} className={css.reviewerModelRow} data-testid={`reviewer-model-${runtime}`}>
                <div className={css.reviewerModelHeader}>
                  <h4>
                    {routed
                      ? t("reviewerReviews", {
                          reviewer: label,
                          leads: servedLeads.map((lead) => LEAD_LABELS[lead]).join(", "),
                        })
                      : label}
                  </h4>
                  {!routed ? <small>{t("reviewerNotRouted")}</small> : null}
                </div>
                <label className={css.field}>
                  {t("reviewerModel", { reviewer: label })}
                  <input
                    value={spec.model}
                    aria-label={t("reviewerModel", { reviewer: label })}
                    onChange={(event) =>
                      setDraft({
                        ...draft,
                        reviewers: {
                          ...draft.reviewers,
                          [runtime]: { ...spec, model: event.target.value },
                        },
                      })
                    }
                  />
                </label>
                <label className={css.field}>
                  {t("effort")}
                  <select
                    value={spec.effort}
                    aria-label={`${runtime} ${t("effort")}`}
                    onChange={(event) =>
                      setDraft({
                        ...draft,
                        reviewers: {
                          ...draft.reviewers,
                          [runtime]: { ...spec, effort: event.target.value },
                        },
                      })
                    }
                  >
                    {efforts.map((effort) => (
                      <option key={effort} value={effort}>{effort}</option>
                    ))}
                  </select>
                </label>
              </div>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}
