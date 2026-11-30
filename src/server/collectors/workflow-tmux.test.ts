import { describe, expect, it, vi } from "vitest";
import type { WorkflowQuestionAnswer, WorkflowQuestionShape } from "../../lib/workflow";
import { buildAnswerActions, capturePaneTail, injectAnswers, injectFreeformText, isAgyCommand, isClaudeCommand, isCodexCommand, listLivePanes, KEY_INTERVAL_MS, LIVE_PANES_FORMAT } from "./workflow-tmux";

const PANE = "%1";
const INCARNATION = "234790:1787586213";

const SHAPES: WorkflowQuestionShape[] = [
  { multiSelect: false, option_count: 2 },
  { multiSelect: true, option_count: 3 },
  { multiSelect: false, option_count: 2 },
];

const ANSWERS: WorkflowQuestionAnswer[] = [
  { question_number: 1, kind: "options", values: [2] },
  { question_number: 2, kind: "options", values: [1, 3] },
  { question_number: 3, kind: "text", value: "-ship; $(nope)" },
];

describe("buildAnswerActions", () => {
  it("pairs by question_number and emits one action per key", () => {
    expect(buildAnswerActions(SHAPES, [...ANSWERS].reverse())).toEqual([
      { kind: "key", key: "Down" }, { kind: "key", key: "Enter" },
      { kind: "key", key: "Space" }, { kind: "key", key: "Down" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Space" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Down" },
      { kind: "key", key: "Enter" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Down" },
      { kind: "literal", value: "-ship; $(nope)" }, { kind: "key", key: "Enter" },
      { kind: "key", key: "Enter" },
    ]);
  });

  it("submits one single-select question without a review Enter", () => {
    expect(buildAnswerActions(
      [{ multiSelect: false, option_count: 2 }],
      [{ question_number: 1, kind: "options", values: [2] }],
    )).toEqual([
      { kind: "key", key: "Down" }, { kind: "key", key: "Enter" },
    ]);
  });

  it("traverses Submit then review Enter for one multiselect question", () => {
    expect(buildAnswerActions(
      [{ multiSelect: true, option_count: 3 }],
      [{ question_number: 1, kind: "options", values: [1, 3] }],
    )).toEqual([
      { kind: "key", key: "Space" }, { kind: "key", key: "Down" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Space" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Down" },
      { kind: "key", key: "Enter" }, { kind: "key", key: "Enter" },
    ]);
  });

  it("types a multiselect Other answer then submits review", () => {
    expect(buildAnswerActions(
      [{ multiSelect: true, option_count: 3 }],
      [{ question_number: 1, kind: "text", value: "ship without deploy" }],
    )).toEqual([
      { kind: "key", key: "Down" }, { kind: "key", key: "Down" }, { kind: "key", key: "Down" },
      { kind: "literal", value: "ship without deploy" },
      { kind: "key", key: "Down" }, { kind: "key", key: "Enter" }, { kind: "key", key: "Enter" },
    ]);
  });
});

describe("injectAnswers", () => {
  it("revalidates the live pane+incarnation via listLivePanes, then sends one argv call and pause(200) per action", async () => {
    const calls: string[][] = [];
    const pauses: number[] = [];
    const run = vi.fn(async (_file: string, args: string[]) => {
      calls.push(args);
      if (args[0] === "list-panes") return `${PANE} 234790 1787586213 bash\n%2 234790 1787586213 bash\n`;
      return "";
    });
    const pause = vi.fn(async (ms: number) => { pauses.push(ms); });
    await injectAnswers(PANE, SHAPES, ANSWERS, INCARNATION, run, pause);
    expect(calls[0]).toEqual(["list-panes", "-a", "-F", LIVE_PANES_FORMAT]);
    const sends = calls.slice(1);
    expect(sends[0]).toEqual(["send-keys", "-t", PANE, "Down"]);
    expect(sends.at(-1)).toEqual(["send-keys", "-t", PANE, "Enter"]);
    expect(pauses).toEqual(Array(sends.length).fill(200));
  });

  it("fails before any send when the pane is not live at all", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      if (args[0] === "list-panes") return "%9 234790 1787586213 bash\n";
      throw new Error("should not send");
    });
    await expect(injectAnswers(PANE, SHAPES, ANSWERS, INCARNATION, run, async () => {})).rejects.toThrow(
      "pane target is not live",
    );
    expect(run).toHaveBeenCalledTimes(1);
    expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
  });

  it("fails before any send when the pane is live but the server incarnation changed (Finding 25)", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      if (args[0] === "list-panes") return `${PANE} 999999 1787599999 bash\n`;
      throw new Error("should not send");
    });
    await expect(injectAnswers(PANE, SHAPES, ANSWERS, INCARNATION, run, async () => {})).rejects.toThrow(
      "pane target is not live",
    );
    expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
  });

  it("rejects a pane string that fails PANE_RE before ever calling tmux (Finding 25 — validate before send)", async () => {
    const run = vi.fn(async () => { throw new Error("should not be called"); });
    await expect(injectAnswers("not-a-pane", SHAPES, ANSWERS, INCARNATION, run, async () => {})).rejects.toThrow(
      "pane target is not live",
    );
    expect(run).not.toHaveBeenCalled();
  });

  it("sanitizes execFile failures so answer text never leaves the collector", async () => {
    const sentinel = "-ship; $(nope)";
    const run = vi.fn(async (_file: string, args: string[]) => {
      if (args[0] === "list-panes") return `${PANE} 234790 1787586213 bash\n`;
      const err = Object.assign(new Error(`Command failed: tmux ${args.join(" ")} ${sentinel}`), {
        cmd: `tmux ${args.join(" ")} ${sentinel}`, stdout: sentinel, stderr: sentinel,
      });
      throw err;
    });
    await expect(injectAnswers(PANE, SHAPES, ANSWERS, INCARNATION, run, async () => {})).rejects.toSatisfy(
      (e: unknown) => e instanceof Error && e.message === "tmux answer injection failed" && !e.message.includes(sentinel),
    );
  });

  it("a NULL stored tmux_incarnation is treated identically to a mismatch — no pane-membership-only fallback (Finding 28)", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      if (args[0] === "list-panes") return `${PANE} 234790 1787586213 bash\n`;
      throw new Error("should not send");
    });
    await expect(injectAnswers(PANE, SHAPES, ANSWERS, null as unknown as string, run, async () => {})).rejects.toThrow(
      "pane target is not live",
    );
    expect(run).toHaveBeenCalledTimes(1);
    expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
  });
});

describe("runtime command association", () => {
  it("recognizes positive Codex commands and refuses generic shells", () => {
    expect(isCodexCommand("codex")).toBe(true);
    expect(isCodexCommand("/home/user/.local/bin/codex")).toBe(true);
    expect(isCodexCommand("codex2")).toBe(true);
    expect(isCodexCommand("bash")).toBe(false);
    expect(isCodexCommand("zsh")).toBe(false);
  });

  it("records the pane PID separately from the server incarnation and keeps the command (M5 F14)", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args).toEqual(["list-panes", "-a", "-F", LIVE_PANES_FORMAT]);
      return "%1 234790 1787586213 234800 codex\n%2 234790 1787586213 234801 bash\n";
    });
    const live = await listLivePanes(run);
    expect(live.incarnation).toBe("234790:1787586213");
    expect(live.panePids).toEqual(new Map([["%1", 234800], ["%2", 234801]]));
    expect(live.paneCommands.get("%1")).toBe("codex");
    expect(live.panePids?.get("%1")).not.toBe(234790);
  });

  it("reads the additive pane_dead fact while keeping legacy fixtures compatible", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args).toEqual(["list-panes", "-a", "-F", LIVE_PANES_FORMAT]);
      return "%1 234790 1787586213 234800 0 codex\n%2 234790 1787586213 234801 1 bash\n";
    });
    const live = await listLivePanes(run);
    expect(live.panePids).toEqual(new Map([["%1", 234800], ["%2", 234801]]));
    expect(live.paneDead).toEqual(new Map([["%1", false], ["%2", true]]));
    expect(live.paneCommands.get("%2")).toBe("bash");

    const legacy = vi.fn(async () => "%1 234790 1787586213 234800 codex\n");
    const old = await listLivePanes(legacy);
    expect(old.panePids).toEqual(new Map([["%1", 234800]]));
    expect(old.paneDead?.size).toBe(0);
    expect(old.paneCommands.get("%1")).toBe("codex");
  });

  it("captures native pane_dead with a blank command (F5)", async () => {
    const run = vi.fn(async () => "%1 234790 1787586213 234800 0\n%2 234790 1787586213 234801 1\n");
    const live = await listLivePanes(run);
    expect(live.panePids).toEqual(new Map([["%1", 234800], ["%2", 234801]]));
    expect(live.paneDead).toEqual(new Map([["%1", false], ["%2", true]]));
    expect(live.paneCommands.size).toBe(0);

    const spaced = vi.fn(async () => "%1 234790 1787586213 234800 0 \n");
    const withSuffix = await listLivePanes(spaced);
    expect(withSuffix.paneDead).toEqual(new Map([["%1", false]]));
    expect(withSuffix.paneCommands.size).toBe(0);
  });

  it("records the pane_current_command per pane in the live snapshot", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args).toEqual(["list-panes", "-a", "-F", LIVE_PANES_FORMAT]);
      return "%1 234790 1787586213 codex\n%2 234790 1787586213 bash\n";
    });
    const live = await listLivePanes(run);
    expect(live.paneCommands.get("%1")).toBe("codex");
    expect(live.paneCommands.get("%2")).toBe("bash");
    expect(live.paneCommands.has("%3")).toBe(false);
  });
});

describe("listLivePanes — native title observations", () => {
  const native = (over: Partial<Record<string, string>> = {}) => {
    const fields = {
      pane: "%1", pid: "234790", start: "1787586213", panePid: "234800", dead: "0",
      command: "codex", session: "jax-os-lead", title: "⠹ jax-os | jax-os | 01a1ea73-662c-7c31-9f94-cf156...", ...over,
    };
    return [fields.pane, fields.pid, fields.start, fields.panePid, fields.dead, fields.command, fields.session, fields.title].join("\t");
  };

  it("reads the fixed 8-field tab frame and keeps the raw title server-side", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args[0]).toBe("list-panes");
      expect(args[3]).toContain("\t#{pane_title}");
      return `${native()}\n`;
    });
    const live = await listLivePanes(run);
    expect(live.incarnation).toBe("234790:1787586213");
    expect(live.paneIds).toEqual(new Set(["%1"]));
    expect(live.paneDead).toEqual(new Map([["%1", false]]));
    expect(live.codexTerminals).toEqual([{
      pane: "%1", tmuxIncarnation: "234790:1787586213", session: "jax-os-lead", command: "codex",
      dead: false, eligible: true, title: "⠹ jax-os | jax-os | 01a1ea73-662c-7c31-9f94-cf156...",
    }]);
  });

  it("keeps literal pipes as title data and preserves duplicate pane rows", async () => {
    const run = vi.fn(async () => `${native({ title: "thread | name | jax-os | other" })}\n${native({ dead: "1" })}\n`);
    const live = await listLivePanes(run);
    expect(live.codexTerminals).toHaveLength(2);
    expect(live.codexTerminals?.[0].title).toBe("thread | name | jax-os | other");
    expect(live.codexTerminals?.[1]).toMatchObject({ pane: "%1", dead: true });
    expect(live.paneDead).toEqual(new Map([["%1", true]]));
  });

  it("discards an invalid/oversized title or session without erasing pane liveness", async () => {
    const run = vi.fn(async () => [
      native({ title: "ok\u0000title" }),
      native({ pane: "%2", title: "x".repeat(1025) }),
      native({ pane: "%3", session: "bad\u0007name" }),
      native({ pane: "%4", session: "n".repeat(257) }),
      native({ pane: "%5", title: "" }),
    ].join("\n") + "\n");
    const live = await listLivePanes(run);
    expect(live.paneIds).toEqual(new Set(["%1", "%2", "%3", "%4", "%5"]));
    expect(live.codexTerminals?.map((r) => r.eligible)).toEqual([false, false, false, false, false]);
    expect(live.codexTerminals?.map((r) => r.title)).toEqual(["", "", "", "", ""]);
    expect(live.codexTerminals?.[4].title).toBe("");
    expect(live.paneCommands.get("%1")).toBe("codex");
  });

  it("retains each row's own incarnation and rejects mixed/invalid framing", async () => {
    const run = vi.fn(async () => `${native()}\n${native({ pane: "%2", start: "1787599999" })}\n`);
    const live = await listLivePanes(run);
    expect(live.incarnation).toBe("234790:1787586213");
    expect(live.codexTerminals?.map((r) => r.tmuxIncarnation)).toEqual(["234790:1787586213", "234790:1787599999"]);

    const tabbed = vi.fn(async () => `${native({ title: "tab\tinside" })}\n`);
    await expect(listLivePanes(tabbed)).rejects.toThrow("tmux snapshot unreadable");
    const newline = vi.fn(async () => `${native({ title: "line\nbreak" })}\n`);
    await expect(listLivePanes(newline)).rejects.toThrow("tmux snapshot unreadable");
  });

  it("keeps a legacy injected fixture on its established branch with no native observations", async () => {
    const legacy = vi.fn(async () => "%1 234790 1787586213 234800 0 codex\n");
    const live = await listLivePanes(legacy);
    expect(live.codexTerminals).toBeUndefined();
    expect(live.paneCommands.get("%1")).toBe("codex");
  });
});

describe("listLivePanes", () => {
  it("returns pane-id membership plus the ONE server-wide incarnation string", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args).toEqual(["list-panes", "-a", "-F", LIVE_PANES_FORMAT]);
      return "%1 234790 1787586213 bash\n%2 234790 1787586213 bash\n"; // pid/start_time identical on every line
    });
    const live = await listLivePanes(run);
    expect(live).toEqual({ paneIds: new Set(["%1", "%2"]), incarnation: "234790:1787586213", paneCommands: new Map([["%1", "bash"], ["%2", "bash"]]), panePids: new Map(), paneDead: new Map() });
  });

  it("returns an empty set and null incarnation when tmux has no server (never throws)", async () => {
    const run = vi.fn(async () => { throw new Error("no server running on /tmp/tmux-1000/default"); });
    expect(await listLivePanes(run)).toEqual({ paneIds: new Set(), incarnation: null, paneCommands: new Map(), panePids: new Map(), paneDead: new Map(), codexTerminals: [] });
  });

  it("also reads an 'error connecting' failure as no-server (never throws)", async () => {
    const run = vi.fn(async () => { throw new Error("error connecting to /tmp/tmux-1000/default (No such file or directory)"); });
    expect(await listLivePanes(run)).toEqual({ paneIds: new Set(), incarnation: null, paneCommands: new Map(), panePids: new Map(), paneDead: new Map(), codexTerminals: [] });
  });

  it("a genuine tmux command failure (missing binary, permission, ...) throws instead of reading as an empty snapshot (branch review Finding 5)", async () => {
    const run = vi.fn(async () => { throw new Error("spawn tmux ENOENT"); });
    await expect(listLivePanes(run)).rejects.toThrow("spawn tmux ENOENT");
  });

  it("throws on corrupt/nonempty output instead of presenting it as zero panes (M5 Task 3)", async () => {
    const run = vi.fn(async () => "not-a-valid-line\n%1 234790 1787586213 bash\n");
    await expect(listLivePanes(run)).rejects.toThrow("tmux snapshot unreadable");
    const corruptOnly = vi.fn(async () => "%1 nope\n");
    await expect(listLivePanes(corruptOnly)).rejects.toThrow("tmux snapshot unreadable");
  });

  it("treats permission denied as a source failure, never as no-server", async () => {
    const run = vi.fn(async () => {
      throw Object.assign(new Error("error connecting to /tmp/tmux-1000/default (Permission denied)"), { code: "EPERM" });
    });
    await expect(listLivePanes(run)).rejects.toMatchObject({ code: "EPERM" });
  });

  it("a missing tmux executable is a source failure, never an empty server", async () => {
    const run = vi.fn(async () => { throw new Error("spawn tmux ENOENT"); });
    await expect(listLivePanes(run)).rejects.toThrow("spawn tmux ENOENT");
  });

  it("treats timeout as source failure, not parsed panes", async () => {
    const run = vi.fn(async () => {
      throw Object.assign(new Error("timeout"), {
        code: "ETIMEDOUT",
        stdout: "%1 234790 1787586213 bash\n",
      });
    });
    await expect(listLivePanes(run)).rejects.toMatchObject({ code: "ETIMEDOUT" });
  });

  it("treats output overflow as source failure, not partial parsed success", async () => {
    const run = vi.fn(async () => {
      throw Object.assign(new Error("overflow"), {
        code: "ERR_CHILD_PROCESS_STDIO_MAXBUFFER",
        stdout: "%1 234790 1787586213 bash\n",
      });
    });
    await expect(listLivePanes(run)).rejects.toMatchObject({ code: "ERR_CHILD_PROCESS_STDIO_MAXBUFFER" });
  });
});

describe("capturePaneTail (Sessions mosaic spec §7 Decision 10)", () => {
  it("requests exactly `lines` back from the bottom and returns exactly N trimmed lines for whatever run() returns", async () => {
    const run = vi.fn(async (_file: string, args: string[]) => {
      expect(args).toEqual(["capture-pane", "-p", "-t", "%1", "-S", "-7"]);
      return "line1  \nline2\nline3\n";
    });
    const lines = await capturePaneTail("%1", 8, run);
    expect(lines).toEqual(["line1", "line2", "line3"]);
  });

  it("truncates a line over 200 chars", async () => {
    const long = "x".repeat(250);
    const run = vi.fn(async () => `${long}\n`);
    const lines = await capturePaneTail("%1", 1, run);
    expect(lines).toEqual([long.slice(0, 200)]);
    expect(lines[0]).toHaveLength(200);
  });

  it("rejects — never resolves with an empty/partial string — on a non-zero exit (round-2 F2)", async () => {
    const run = vi.fn(async () => { throw new Error("tmux: no such pane"); });
    await expect(capturePaneTail("%9", 4, run)).rejects.toThrow("tmux: no such pane");
  });

  it("rejects on a timed-out run the same way (round-2 F2)", async () => {
    const run = vi.fn(async () => { throw Object.assign(new Error("timeout"), { code: "ETIMEDOUT" }); });
    await expect(capturePaneTail("%1", 4, run)).rejects.toMatchObject({ code: "ETIMEDOUT" });
  });
});

describe("Antigravity runtime command association and freeform injection", () => {
  const AGY_SHAPES: WorkflowQuestionShape[] = [{ multiSelect: false, option_count: 1 }];
  const AGY_ANSWERS: WorkflowQuestionAnswer[] = [{ question_number: 1, kind: "options", values: [1] }];

  it("isAgyCommand matches only agy; isClaudeCommand matches only the claude family", () => {
    expect(isAgyCommand("agy")).toBe(true);
    expect(isAgyCommand("/home/user/.local/bin/agy")).toBe(true);
    expect(isAgyCommand("claude")).toBe(false);
    expect(isAgyCommand("bash")).toBe(false);
    expect(isClaudeCommand("claude")).toBe(true);
    expect(isClaudeCommand("/home/user/.local/bin/claude")).toBe(true);
    expect(isClaudeCommand("claude-code")).toBe(true);
    expect(isClaudeCommand("agy")).toBe(false);
    expect(isClaudeCommand("bash")).toBe(false);
  });

  const liveRun = (cmd: string) => vi.fn(async (_file: string, args: string[]) =>
    args[0] === "list-panes" ? `${PANE} 234790 1787586213 ${cmd}\n` : "");

  it("injectAnswers with isAgyCommand succeeds on a live agy pane", async () => {
    const run = liveRun("agy");
    await expect(injectAnswers(PANE, AGY_SHAPES, AGY_ANSWERS, INCARNATION, run, async () => {}, isAgyCommand))
      .resolves.toBeUndefined();
    expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(true);
  });

  it("injectAnswers with isAgyCommand refuses a live claude/bash pane and a dead agy pane before sending", async () => {
    for (const cmd of ["claude", "bash"]) {
      const run = liveRun(cmd);
      await expect(injectAnswers(PANE, AGY_SHAPES, AGY_ANSWERS, INCARNATION, run, async () => {}, isAgyCommand))
        .rejects.toThrow("pane target is not live");
      expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
    }
    const dead = vi.fn(async (_file: string, args: string[]) =>
      args[0] === "list-panes" ? `${PANE} 234790 1787586213 999 1 agy\n` : "");
    await expect(injectAnswers(PANE, AGY_SHAPES, AGY_ANSWERS, INCARNATION, dead, async () => {}, isAgyCommand))
      .rejects.toThrow("pane target is not live");
    expect(dead.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
  });

  it("injectFreeformText normalizes newlines and sends literal text then Enter with one pause", async () => {
    const calls: string[][] = [];
    const pauses: number[] = [];
    const run = vi.fn(async (_file: string, args: string[]) => {
      calls.push(args);
      if (args[0] === "list-panes") return `${PANE} 234790 1787586213 agy\n`;
      return "";
    });
    const pause = vi.fn(async (ms: number) => { pauses.push(ms); });
    await injectFreeformText(PANE, "[Jax OS · Alex] line one\r\nline two\nline three", INCARNATION, isAgyCommand, run, pause);
    expect(calls[1]).toEqual(["send-keys", "-t", PANE, "-l", "--", "[Jax OS · Alex] line one line two line three"]);
    expect(calls[2]).toEqual(["send-keys", "-t", PANE, "Enter"]);
    expect(pauses).toEqual([KEY_INTERVAL_MS]);
  });

  it("injectFreeformText refuses dead, missing, wrong-incarnation and wrong-command panes before sending", async () => {
    const fixtures = [
      "%9 234790 1787586213 agy\n", // missing pane
      `${PANE} 999999 1787599999 agy\n`, // wrong incarnation
      `${PANE} 234790 1787586213 claude\n`, // wrong runtime
      `${PANE} 234790 1787586213 999 1 agy\n`, // dead
    ];
    for (const fixture of fixtures) {
      const run = vi.fn(async (_file: string, args: string[]) => args[0] === "list-panes" ? fixture : "");
      await expect(injectFreeformText(PANE, "ship it", INCARNATION, isAgyCommand, run, async () => {}))
        .rejects.toThrow("pane target is not live");
      expect(run.mock.calls.some(([, args]) => args[0] === "send-keys")).toBe(false);
    }
  });
});
