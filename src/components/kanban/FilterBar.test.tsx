import { Children, isValidElement, type ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key }));

import { FilterBar } from "./FilterBar";

type Props = { "aria-label"?: string; onChange?: (e: { target: { value: string } }) => void; children?: unknown };

function byLabel(tree: ReactElement, label: string): ReactElement<Props> {
  const el = Children.toArray((tree.props as Props).children as never).find(
    (c) => isValidElement<Props>(c) && c.props["aria-label"] === label,
  );
  if (!el) throw new Error(`no control labelled ${label}`);
  return el as ReactElement<Props>;
}

describe("FilterBar", () => {
  // KB-1: two changes fired before the parent re-renders must each send only
  // their own field, so the second never resets the first back to the stale
  // `filters` prop captured at render.
  it("two synchronous changes each emit only their own field", () => {
    const onFilters = vi.fn();
    const tree = FilterBar({
      issues: [], onFilters, sort: "priority", onSort: () => {}, view: "board", onView: () => {},
      filters: { query: "", project: null, priority: null, label: null, assignee: null },
    });
    byLabel(tree, "filterProject: filterAll").props.onChange!({ target: { value: "P1" } });
    byLabel(tree, "filterPriority: filterAll").props.onChange!({ target: { value: "2" } });
    expect(onFilters.mock.calls).toEqual([[{ project: "P1" }], [{ priority: 2 }]]);
  });
});
