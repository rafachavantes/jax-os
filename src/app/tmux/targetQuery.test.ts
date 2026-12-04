import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { targetQueryConfig, targetQueryKey } from "./page";

function clientWithStaleDefault(): QueryClient {
  return new QueryClient({
    defaultOptions: { queries: { staleTime: 5_000, retry: false, gcTime: Infinity } },
  });
}

describe("/tmux target query lifetime", () => {
  it("keys solely on selector + validation token (recording expected never forks the key)", () => {
    const first = targetQueryKey("tmux|alpha", 7);
    const second = targetQueryKey("tmux|alpha", 7);
    expect(first).toEqual(["tmux", "target", "tmux|alpha", 7]);
    expect(first).toEqual(second);
    expect(targetQueryKey("tmux|alpha", 8)).not.toEqual(first);
    expect(targetQueryConfig("tmux|alpha", 7)).toMatchObject({ staleTime: 0, refetchOnMount: "always", retry: false });
  });

  it("issues exactly one target request on an empty-cache focused mount", async () => {
    const client = clientWithStaleDefault();
    const queryFn = vi.fn().mockResolvedValue({ lifetime: { token: 1, selector: "s", expected: "" }, result: { ok: false } });
    const observer = new QueryObserver(client, {
      ...targetQueryConfig("tmux|alpha", 1),
      queryFn,
      retry: false,
    });
    const unsub = observer.subscribe(() => {});
    try {
      await vi.waitFor(() => expect(observer.getCurrentResult().status).toBe("success"));
      expect(queryFn).toHaveBeenCalledTimes(1);
    } finally {
      unsub();
    }
  });

  it("quick remount with a fresh cached result still validates again", async () => {
    const client = clientWithStaleDefault();
    const queryFn = vi.fn().mockResolvedValue({ lifetime: { token: 1, selector: "s", expected: "" }, result: { ok: false } });
    const options = { ...targetQueryConfig("tmux|alpha", 1), queryFn, retry: false };

    const first = new QueryObserver(client, options);
    const unsubFirst = first.subscribe(() => {});
    await vi.waitFor(() => expect(first.getCurrentResult().status).toBe("success"));
    expect(queryFn).toHaveBeenCalledTimes(1);
    unsubFirst();

    const second = new QueryObserver(client, options);
    const unsubSecond = second.subscribe(() => {});
    try {
      await vi.waitFor(() => expect(queryFn).toHaveBeenCalledTimes(2));
    } finally {
      unsubSecond();
    }
  });
});
