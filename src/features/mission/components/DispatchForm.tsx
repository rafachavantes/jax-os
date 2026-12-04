"use client";

import { useId, useState } from "react";
import { useTranslations } from "use-intl";
import { dispatchBodyFor, type MissionCard } from "@/lib/mission";
import { LIMITS, RUN_ID_RE, validOptionalFocus, validPhaseToken, validRefName, validSingleLineCommand } from "@/lib/workflow";
import { BTN_PRIMARY } from "./cardStyles";

function Hint({ show }: { show: boolean }) {
  const t = useTranslations("mission");
  return show ? <span className="text-[11px] text-danger">{t("actions.hintInvalid")}</span> : null;
}

// F2 (diff review 240482904e68): every dispatch/merge control relied on its placeholder alone —
// no label at all for the selects. `sr-only` reuses the codebase's existing visually-hidden-label
// pattern (Shell.tsx skip link, page <h1>s) so the compact placeholder-driven layout is unchanged.
function FieldLabel({ htmlFor, children }: { htmlFor: string; children: React.ReactNode }) {
  return <label htmlFor={htmlFor} className="sr-only">{children}</label>;
}

type DispatchFields = {
  command: "review" | "build"; kind: "spec" | "plan" | "diff"; target: string; focus: string;
  plan: string; phase: string; branch: string; whitelist: string; verify: string; build: string; profile: "default" | "fallback";
};
const EMPTY_DISPATCH: DispatchFields = { command: "review", kind: "diff", target: "", focus: "", plan: "", phase: "", branch: "", whitelist: "", verify: "", build: "", profile: "default" };

// round-2 F2: a spec/plan review target was only checked for non-empty, never against
// LIMITS.target (512, spec §7.4's own merge-target bound, reused here since no separate
// bound is declared for a review target). Exported so ProjectCard.test.tsx can assert this
// boolean directly — the field's OWN useState starts at "" with no card-derived prefill,
// so there is no non-empty-but-invalid value a static render can observe without simulating
// typing (Global Constraints ban that);
// a direct call is the only way to exercise the overlong-target branch at all.
export function dispatchValid(f: DispatchFields): boolean {
  if (f.command === "review") {
    return (f.kind === "diff" ? RUN_ID_RE.test(f.target) : f.target.trim().length > 0 && f.target.length <= LIMITS.target) && validOptionalFocus(f.focus || undefined);
  }
  return f.plan.trim().length > 0 && validPhaseToken(f.phase) && validRefName(f.branch)
    && validSingleLineCommand(f.whitelist, LIMITS.whitelist) && validSingleLineCommand(f.verify, LIMITS.verify)
    && (f.build === "" || validSingleLineCommand(f.build, LIMITS.build));
}

const DISPATCH_OPTIONS = ["reviewSpec", "reviewPlan", "reviewDiff", "build"] as const;
type DispatchOptionUi = (typeof DISPATCH_OPTIONS)[number];

export function DispatchForm({ card, busy, onAction }: { card: MissionCard; busy: boolean; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  const uid = useId();
  const [f, setF] = useState<DispatchFields>(EMPTY_DISPATCH);
  const [option, setOption] = useState<DispatchOptionUi>("reviewSpec");
  const set = <K extends keyof DispatchFields>(k: K, v: DispatchFields[K]) => setF((prev) => ({ ...prev, [k]: v }));
  // The local DispatchFields{command,kind} pair still drives dispatchValid unchanged; keep it
  // synced from the 4-way option so validation stays byte-identical to the pre-reflow form.
  const kind: DispatchFields["kind"] = option === "reviewPlan" ? "plan" : option === "reviewSpec" ? "spec" : "diff";
  const command: DispatchFields["command"] = option === "build" ? "build" : "review";
  const effectiveF: DispatchFields = { ...f, command, kind };
  const valid = dispatchValid(effectiveF);
  const targetValid = kind === "diff" ? RUN_ID_RE.test(f.target) : f.target.trim().length > 0 && f.target.length <= LIMITS.target;
  const focusValid = validOptionalFocus(f.focus || undefined);
  const phaseValid = validPhaseToken(f.phase);
  const branchValid = validRefName(f.branch);
  const whitelistValid = validSingleLineCommand(f.whitelist, LIMITS.whitelist);
  const verifyValid = validSingleLineCommand(f.verify, LIMITS.verify);
  const buildValid = f.build === "" || validSingleLineCommand(f.build, LIMITS.build);
  const hasExtraValue = f.focus !== "" || f.phase !== "" || f.branch !== "" || f.whitelist !== "" || f.verify !== "" || f.build !== "";
  function submit() {
    onAction("/api/workflow/dispatch", dispatchBodyFor(option, effectiveF, card.dir));
  }
  return (
    <section className="flex flex-col gap-2">
      <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("actions.dispatch")}</h3>
      {/* F3 (cold review 1a4d1da24d88): every primary control — command, target/plan, the
          build-only profile select, and the submit button — shares ONE flex-wrap row. Only
          the rarely-touched extras (focus, or phase/branch/whitelist/verify/build) live
          inside <details> below it. */}
      <div data-testid="dispatch-row" className="flex flex-wrap items-center gap-2">
        <FieldLabel htmlFor={`${uid}-option`}>{t("actions.dispatchCommand")}</FieldLabel>
        <select id={`${uid}-option`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" value={option} onChange={(e) => setOption(e.target.value as DispatchOptionUi)}>
          {DISPATCH_OPTIONS.map((o) => <option key={o} value={o}>{t(`actions.dispatchOption.${o}`)}</option>)}
        </select>
        <FieldLabel htmlFor={`${uid}-target`}>{option === "build" ? t("actions.dispatchPlan") : t("actions.dispatchTarget")}</FieldLabel>
        <input
          id={`${uid}-target`}
          className="min-w-0 flex-1 rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]"
          placeholder={option === "build" ? t("actions.dispatchPlan") : t("actions.dispatchTarget")}
          value={option === "build" ? f.plan : f.target}
          onChange={(e) => set(option === "build" ? "plan" : "target", e.target.value)}
        />
        {option === "build" ? (
          <>
            <FieldLabel htmlFor={`${uid}-profile`}>{t("actions.dispatchProfile")}</FieldLabel>
            <select id={`${uid}-profile`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" value={f.profile} onChange={(e) => set("profile", e.target.value as DispatchFields["profile"])}>
              <option value="default">{t("actions.dispatchProfileDefault")}</option>
              <option value="fallback">{t("actions.dispatchProfileFallback")}</option>
            </select>
          </>
        ) : null}
        <button type="button" className={BTN_PRIMARY} disabled={busy || !valid} onClick={submit}>{t("actions.dispatch")}</button>
      </div>
      {option === "build" ? null : <Hint show={f.target.length > 0 && !targetValid} />}
      <details open={hasExtraValue}>
        <summary className="cursor-pointer text-[11px] font-semibold text-body-ink">{t("actions.moreOptions")}</summary>
        <div className="flex flex-col gap-2 pt-2">
          {option !== "build" ? (
            <>
              <FieldLabel htmlFor={`${uid}-focus`}>{t("actions.dispatchFocus")}</FieldLabel>
              <input id={`${uid}-focus`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchFocus")} value={f.focus} onChange={(e) => set("focus", e.target.value)} />
              <Hint show={f.focus.length > 0 && !focusValid} />
            </>
          ) : (
            <>
              <FieldLabel htmlFor={`${uid}-phase`}>{t("actions.dispatchPhase")}</FieldLabel>
              <input id={`${uid}-phase`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchPhase")} value={f.phase} onChange={(e) => set("phase", e.target.value)} />
              <Hint show={f.phase.length > 0 && !phaseValid} />
              <FieldLabel htmlFor={`${uid}-branch`}>{t("actions.dispatchBranch")}</FieldLabel>
              <input id={`${uid}-branch`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchBranch")} value={f.branch} onChange={(e) => set("branch", e.target.value)} />
              <Hint show={f.branch.length > 0 && !branchValid} />
              <FieldLabel htmlFor={`${uid}-whitelist`}>{t("actions.dispatchWhitelist")}</FieldLabel>
              <input id={`${uid}-whitelist`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchWhitelist")} value={f.whitelist} onChange={(e) => set("whitelist", e.target.value)} />
              <Hint show={f.whitelist.length > 0 && !whitelistValid} />
              <FieldLabel htmlFor={`${uid}-verify`}>{t("actions.dispatchVerify")}</FieldLabel>
              <input id={`${uid}-verify`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchVerify")} value={f.verify} onChange={(e) => set("verify", e.target.value)} />
              <Hint show={f.verify.length > 0 && !verifyValid} />
              <FieldLabel htmlFor={`${uid}-build`}>{t("actions.dispatchBuild")}</FieldLabel>
              <input id={`${uid}-build`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchBuild")} value={f.build} onChange={(e) => set("build", e.target.value)} />
              <Hint show={f.build.length > 0 && !buildValid} />
            </>
          )}
        </div>
      </details>
    </section>
  );
}
