import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";
import {
  applyCockpitSnapshot, applySnapshot, beginSave, cancelOrganize, draftDrop, draftMove, draftWidth, enterOrganize,
  initialOrganizeState, reloadOrganize, saveConflicted, saveFailed, saveSucceeded,
} from "./cockpitPrefsQuery";
import type { CockpitSnapshot, LayoutEntry } from "./cockpitLayout";
import { missionQueryKey } from "./useMission";

const rev1: CockpitSnapshot = {
  revision: 1, prScope: "mine",
  layout: [{ project: "A", width: "half" }, { project: "B", width: "third" }],
};
const rev2: CockpitSnapshot = {
  revision: 2, prScope: "mine",
  layout: [{ project: "B", width: "full" }, { project: "A", width: "half" }, { project: "C", width: "third" }],
};
const rev3: CockpitSnapshot = { ...rev2, revision: 3 };
const cards = [{ dir: "A" }, { dir: "B" }, { dir: "C" }];

describe("Organize draft survives polling (plan Task 2)", () => {
  it("enter captures the current revision and the rendered order/widths", () => {
    const state = enterOrganize(rev1, cards);
    expect(state.baseRevision).toBe(1);
    expect(state.draft).toEqual([
      { project: "A", width: "half" },
      { project: "B", width: "third" },
      { project: "C", width: "third" },
    ]);
  });

  it("a newer server snapshot never overwrites a dirty draft", () => {
    const dirty = draftMove(enterOrganize(rev1, cards), "C", -1);
    expect(applySnapshot(dirty, rev2)).toBe(dirty);
    // Cancel restores the latest successfully fetched snapshot and establishes it as baseline.
    const cancelled = cancelOrganize(rev2);
    expect(cancelled.draft).toBeNull();
    expect(cancelled.baseline).toBe(rev2);
    // A subsequent poll at revision N+1 updates the clean baseline without resurrecting a draft.
    expect(applySnapshot(cancelled, { ...rev2, revision: 3 }).baseline).toEqual({ ...rev2, revision: 3 });
    expect(applySnapshot(cancelled, rev2).draft).toBeNull();
  });

  it("move/drop/width edits mark the draft dirty and only touch the draft", () => {
    let state = enterOrganize(rev1, cards);
    state = draftMove(state, "B", -1);
    expect(state.draft!.map((e) => e.project)).toEqual(["B", "A", "C"]);
    state = draftDrop(state, "C", "B");
    expect(state.draft!.map((e) => e.project)).toEqual(["C", "B", "A"]);
    state = draftWidth(state, "B", "full");
    expect(state.draft!.find((e) => e.project === "B")?.width).toBe("full");
    expect(state.status).toBe("dirty");
  });

  it("a stale save is a conflict that keeps the draft and offers the latest snapshot baseline", () => {
    const saving = beginSave(enterOrganize(rev1, cards));
    const conflicted = saveConflicted(saving, rev2);
    expect(conflicted.status).toBe("conflict");
    expect(conflicted.draft).not.toBeNull();
    expect(conflicted.baseline).toBe(rev2);
    // Reload replaces the draft from the latest server state (new revision/order/widths).
    const reloaded = reloadOrganize(rev2, cards);
    expect(reloaded.baseRevision).toBe(2);
    expect(reloaded.draft).toEqual([
      { project: "B", width: "full" },
      { project: "A", width: "half" },
      { project: "C", width: "third" },
    ]);
  });

  it("any other save failure keeps the draft and names the error", () => {
    const failed = saveFailed(beginSave(enterOrganize(rev1, cards)), "network");
    expect(failed.status).toBe("error");
    expect(failed.error).toBe("network");
    expect(failed.draft).toEqual(enterOrganize(rev1, cards).draft);
  });

  it("an actual success applies only the successful snapshot and clears the draft", () => {
    const done = saveSucceeded(rev2);
    expect(done).toEqual({ ...initialOrganizeState, baseline: rev2 });
  });

  it("an unrelated PR-scope change never touches a dirty layout draft", () => {
    const dirty = enterOrganize(rev1, cards);
    const scopeOnly: CockpitSnapshot = { ...rev1, prScope: "all" };
    expect(applySnapshot(dirty, scopeOnly)).toBe(dirty);
    // In view mode it updates the baseline and the selected scope comes from the server snapshot.
    expect(applySnapshot(cancelOrganize(rev1), scopeOnly).baseline?.prScope).toBe("all");
  });

  it("draft operations are inert outside Organize", () => {
    const entry: LayoutEntry = { project: "A", width: "third" };
    expect(draftDrop(initialOrganizeState, "A", "B")).toBe(initialOrganizeState);
    expect(draftWidth(initialOrganizeState, "A", "full")).toBe(initialOrganizeState);
    expect(initialOrganizeState.draft).toBeNull();
    expect(entry.width).toBe("third");
  });
});


describe("PR scope cache isolation (plan Task 2)", () => {
  it("Mine and All are different cache keys so one scope never flashes as another", () => {
    expect(missionQueryKey("prs", "scope=mine")).not.toEqual(missionQueryKey("prs", "scope=all"));
    expect(missionQueryKey("prs", "scope=mine")).toEqual(["mission", "prs", "scope=mine"]);
    expect(missionQueryKey("projects")).toEqual(["mission", "projects", null]);
  });
});

describe("confirmed cockpit snapshot publication", () => {
  it("re-reads after cancelling a held read before publishing", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const queryKey = ["mission", "cockpit-prefs"];
    client.setQueryData(queryKey, { ok: true, data: rev1 });
    const held = client.fetchQuery({
      queryKey,
      queryFn: ({ signal }) => new Promise<{ ok: true; data: CockpitSnapshot }>((resolve) => {
        signal.addEventListener("abort", () => {
          client.setQueryData(queryKey, { ok: true, data: rev3 });
          resolve({ ok: true, data: rev1 });
        }, { once: true });
      }),
    }).catch(() => undefined);

    await applyCockpitSnapshot(client, rev2);
    await held;
    expect(client.getQueryData<{ ok: true; data: CockpitSnapshot }>(queryKey)?.data).toEqual(rev3);
    client.clear();
  });
});

describe("a pending layout write freezes the draft (plan Task 3)", () => {
  it("width, move and drop return the same saving state — newer edits cannot be silently lost", () => {
    const saving = beginSave(enterOrganize(rev1, cards));
    expect(saving.status).toBe("saving");
    expect(draftWidth(saving, "A", "full")).toBe(saving);
    expect(draftMove(saving, "B", -1)).toBe(saving);
    expect(draftDrop(saving, "C", "B")).toBe(saving);
    // A duplicate beginSave is inert too.
    expect(beginSave(saving)).toBe(saving);
  });

  it("error/conflict keep the original draft and edits become available again; only success clears it", () => {
    const saving = beginSave(enterOrganize(rev1, cards));
    const failed = saveFailed(saving, "network");
    expect(failed.draft).toEqual(saving.draft);
    expect(draftWidth(failed, "A", "full").draft!.find((e) => e.project === "A")?.width).toBe("full");

    const conflicted = saveConflicted(saving, rev2);
    expect(conflicted.draft).toEqual(saving.draft);
    expect(draftMove(conflicted, "B", -1).draft!.map((e) => e.project)).toEqual(["B", "A", "C"]);

    expect(saveSucceeded(rev2).draft).toBeNull();
  });
});
