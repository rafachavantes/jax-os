"""jaxflow cli module -- P2 split of scripts/jaxflow.py (lean spec, Decision 18)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import general_settings
import jaxflow_run as jr
import jaxflow_env as jenv
import jaxflow_resume as jresume
import jaxflow_settings as jset
import jev_client
from jax_init import ALLOWLIST_ROOT_DEFAULT, Refusal, _contained
import jaxflow_common as jc
import jaxflow_merge as jm
import jaxflow_review as jv
import jaxflow_build as jb
import jaxflow_worker as jw
import jaxflow_workerkit as jwk


REVIEWER_DEFAULTS = {k: v for k, v in jset.REVIEWER_DEFAULTS.items() if k in ("claude", "codex")}


def _chain_block(run_id, *, db_path):
    """Returns the `chain:` block text for a `kind: diff` run, `None` for any other run
    kind. Root-first, one line per node, `[since <predecessor>]` on non-root lines. A
    DISPLAY path -- never raises. Known shapes (missing `repo`/`base_sha`/`head_sha`, a
    broken/cyclic chain) render their specific `chain: broken at <run_id> (<reason>)`;
    the outer guard (cr 99ec95af61a2 F3) catches everything else -- malformed ledger
    JSON, a non-string `since_review_run_id`/SHA -- as `chain: broken (malformed)`."""
    # ponytail: one guard instead of per-field validation; status/result must never raise.
    try:
        con = jc._open_ro(db_path)
        con.row_factory = sqlite3.Row
        try:
            started = con.execute(
                "SELECT role, payload FROM workflow_events WHERE run_id = ? "
                "AND type = 'run-started' LIMIT 1", (run_id,),
            ).fetchone()
            if not started:
                return None
            started_payload = json.loads(started["payload"])
            if started["role"] != "reviewer" or started_payload.get("kind") != "diff":
                return None
            raw_repo = started_payload.get("repo")
            if not isinstance(raw_repo, str) or not raw_repo:
                return f"chain: broken at {run_id} (no-repo)"
            repo = Path(raw_repo)
            chain, error = jc._walk_review_chain(
                lambda rid: jc._load_diff_review_node(con, repo, rid), run_id,
            )
        finally:
            con.close()
        if error is not None:
            kind, bad_run_id = error
            if kind == "cycle":
                return f"chain: cycle at {bad_run_id}"
            return f"chain: broken at {bad_run_id} ({kind})"
        lines = ["chain:"]
        for i, node in enumerate(chain):
            if not node["base_sha"] or not node["head_sha"]:
                return f"chain: broken at {node['run_id']} (missing-sha)"
            verdict = node["verdict"] or "running"
            suffix = f" [since {node['since_review_run_id']}]" if i > 0 else ""
            lines.append(f"  {node['run_id']} {node['base_sha'][:12]}..{node['head_sha'][:12]} {verdict}{suffix}")
        return "\n".join(lines)
    except Exception:
        return "chain: broken (malformed)"


def _valid_launch_selection(record):
    if type(record) is not dict or set(record) != set(jc._LAUNCH_KEYS):
        return None
    if record["profile_name"] not in ("default", "fallback"):
        return None
    revision = record["settings_revision"]
    if type(revision) is not str or not jset.REVISION_RE.fullmatch(revision):
        return None
    for key in ("model", "runtime_model"):
        if type(record[key]) is not str or not record[key]:
            return None
    effort = record["effort"]
    if effort is not None and (type(effort) is not str or not jset.EFFORT_RE.fullmatch(effort)):
        return None
    cred = record["credential"]
    if type(cred) is not dict or cred.get("kind") not in ("native", "env"):
        return None
    return record


def _checkpoint_hint(payload, run_id):
    if type(payload) is not dict or not jc._RUN_ID_RE.match(str(run_id)):
        return ""
    if payload.get("runtime") != "opencode-builder":
        return ""
    repo = payload.get("repo")
    if type(repo) is not str:
        return ""
    path = Path(repo) / ".local" / "runs" / run_id / "resume-checkpoint.json"
    return f"checkpoint: {jresume.checkpoint_status(path)}"


def _managed_history_lines(payload, run_id):
    if type(payload) is not dict or payload.get("runtime") != "opencode-builder":
        return ""
    lines = [
        f"preview model: {payload.get('model')}",
        f"preview effort: {payload.get('effort')}",
    ]
    repo = payload.get("repo")
    if type(repo) is str:
        record = _valid_launch_selection(
            jc._read_manifest_field(Path(repo), run_id, "launch_selection"),
        )
        if record is not None:
            effort = record["effort"]
            lines.append(f"resolved selection model: {record['model']}")
            lines.append(f"resolved selection effort: {effort if effort is not None else 'n/a'}")
    return "\n".join(lines)


def _hub_rejected_code(status, decoded):
    error = decoded.get("error") if isinstance(decoded, dict) else None
    detail = f"{status} {error}" if isinstance(error, str) else str(status)
    return jr._bound(f"hub-rejected: {detail}", 200)


MISSION_BASE_URL = f"{jenv.api_base_url()}/api/mission"


_get = jc._get  # moved to jaxflow_common so jaxflow_merge can reach it (the cli imports merge)


_DOCTOR_SKILL_DIRS = {
    "claude": Path.home() / ".claude" / "skills",
    "codex": Path.home() / ".codex" / "skills",
    "opencode": Path.home() / ".agents" / "skills",
    "agy": Path.home() / ".agents" / "skills",
}

_DOCTOR_HOOK_FILES = {
    "claude": Path.home() / ".claude" / "settings.json",
    "codex": Path.home() / ".codex" / "hooks.json",
    "agy": Path.home() / ".gemini" / "config" / "hooks.json",
}


def _doctor_wrapper(name, which, repo_root):
    found = which(name)
    if not found:
        return False, f"install bin/{name} on PATH: ln -s {repo_root}/bin/{name} ~/.local/bin/{name}"
    try:
        Path(found).resolve().relative_to(repo_root)
    except ValueError:
        return False, f"{name} on PATH resolves outside this checkout — re-symlink bin/{name}"
    return True, None


def _doctor_skill(harness, repo_root, skill_dirs):
    base = skill_dirs[harness]
    skills_root = (repo_root / "workflow" / "skills").resolve()
    if harness == "agy":
        missing = []
        for name in ("jaxflow", "jax-init"):
            candidate = base / name
            ok = False
            if candidate.exists():
                try:
                    ok = candidate.resolve() == (skills_root / name).resolve()
                except OSError:
                    ok = False
            if not ok:
                missing.append(name)
        if not missing:
            return True, None
        return False, f"missing or mislinked {', '.join(missing)} skill dir under {base} -> {skills_root}"
    for name in ("jaxflow", "jax-init"):
        candidate = base / name
        if candidate.exists():
            try:
                if candidate.resolve() == (skills_root / name).resolve():
                    return True, None
            except OSError:
                pass
    return False, f"no jaxflow/jax-init skill dir under {base} resolves into {skills_root} — dashboard-only installs may run none"


_JAXFLOW_HOOK_RE = re.compile(r"(\S*scripts/jaxflow_hook\.py)")


def _stop_commands(data):
    """Every Stop-hook command in either the Claude/Codex shape
    (`{"hooks": {"Stop": [{"hooks": [{"command": ...}]}]}}`) or Antigravity's named-group
    shape (`{"<group>": {"enabled": bool, "Stop": [{"command": ...}]}}`)."""
    commands = []
    hooks = data.get("hooks") if isinstance(data, dict) else None
    stop = hooks.get("Stop") if isinstance(hooks, dict) else None
    for entry in stop if isinstance(stop, list) else []:
        inner = entry.get("hooks") if isinstance(entry, dict) else None
        for h in inner if isinstance(inner, list) else []:
            if isinstance(h, dict) and isinstance(h.get("command"), str):
                commands.append(h["command"])
    for group in data.values() if isinstance(data, dict) else []:
        if not isinstance(group, dict) or group.get("enabled") is False:
            continue
        entries = group.get("Stop")
        for h in entries if isinstance(entries, list) else []:
            if isinstance(h, dict) and isinstance(h.get("command"), str):
                commands.append(h["command"])
    return commands


def _doctor_hook(harness, repo_root, hook_files):
    path = hook_files[harness]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, f"{path} missing or unreadable"
    for cmd in _stop_commands(data):
        if "jaxflow-hook" in cmd:
            return True, None
        m = _JAXFLOW_HOOK_RE.search(cmd)
        if m:
            try:
                Path(m.group(1)).resolve().relative_to(repo_root)
                return True, None
            except (OSError, ValueError):
                pass
    return False, f"no Stop hook in {path} resolves to jaxflow-hook or this checkout"


def cmd_doctor(*, env=None, which=None, repo_root=None, read_settings=None, get=None,
               skill_dirs=None, hook_files=None, env_status=None, home=None):
    """Read-only health check: one line per check, `ok`/`missing`
    plus a fix hint on `missing`; never writes, never calls gh/git, never reaches the network
    beyond one GET to the local jax-os API. Exit is non-zero iff a REQUIRED check is missing --
    an integration-gated check (cli:gh) and an enabled agent's cli:<a> are required only when that switch is on.
    `skill_dirs`/`hook_files`/`env_status` default to the real per-harness home locations and
    `jev_client.env_file_status` — tests always inject fixtures so no test ever reads the owner's
    real home directory or env file (plan review df958c45b481, F2)."""
    env = os.environ if env is None else env
    which = which or (lambda name, path=None: shutil.which(name, path=path or env.get("PATH")))
    repo_root = repo_root or jc.SCRIPT_PATH.resolve().parents[1]
    read_settings = read_settings or general_settings.read_settings
    get = get or _get
    skill_dirs = skill_dirs if skill_dirs is not None else _DOCTOR_SKILL_DIRS
    hook_files = hook_files if hook_files is not None else _DOCTOR_HOOK_FILES
    env_status = env_status or jev_client.env_file_status
    home = Path(home) if home is not None else Path.home()

    lines = []
    required_ok = True
    check_total = 0
    check_passed = 0

    def check(name, ok, required, hint=None):
        nonlocal required_ok, check_total, check_passed
        lines.append(f"{name} ok" if ok else f"{name} missing" + (f" — {hint}" if hint else ""))
        check_total += 1
        if ok:
            check_passed += 1
        if required and not ok:
            required_ok = False

    settings = read_settings()
    agents_cfg = settings["data"]["integrations"]["agents"] if settings.get("ok") else None

    def agent_on(name):
        return agents_cfg is None or agents_cfg[name]  # unreadable settings: check all, as before

    def has_cli(name):
        if which(name):
            return True
        if name == "opencode":
            installed = home / ".opencode" / "bin" / "opencode"  # the official installer's location
        elif name == "agy":
            installed = home / ".local" / "bin" / "agy"
        else:
            return False
        return installed.is_file() and os.access(installed, os.X_OK)

    for name in ("jaxflow", "jaxflow-hook", "jax-init"):
        ok, hint = _doctor_wrapper(name, which, repo_root)
        check(f"wrapper:{name}", ok, True, hint)

    for harness in ("claude", "codex", "opencode", "agy"):
        if not agent_on(harness):
            continue
        ok, hint = _doctor_skill(harness, repo_root, skill_dirs)
        check(f"skill:{harness}", ok, False, hint)

    for harness in ("claude", "codex", "agy"):
        if not agent_on(harness):
            continue
        ok, hint = _doctor_hook(harness, repo_root, hook_files)
        check(f"hook:{harness}", ok, False, hint)

    for name in ("tmux", "git", "rg"):
        check(f"cli:{name}", bool(which(name)), True, f"install {name}")
    check("cli:python3.11+", sys.version_info >= (3, 11), True,
          f"running under {sys.version_info.major}.{sys.version_info.minor}, need 3.11+")

    github_on = bool(settings.get("ok") and settings["data"]["integrations"]["github"])
    check("cli:gh", bool(which("gh")), github_on,
          "install gh or turn integrations.github off in /settings")

    for name in ("claude", "codex", "opencode", "agy"):
        if agent_on(name):
            check(f"cli:{name}", has_cli(name), agents_cfg is not None,
                  f"install {name} or turn it off in /settings -> General")

    if agents_cfg is not None:
        any_on = any(agents_cfg.values())
        check("agents:any", any_on, True,
              "jaxflow will not run: it needs at least one agent configured (turn one on in /settings -> General)")
        if any_on:
            check("agents:reviewer", agents_cfg["claude"] or agents_cfg["codex"], True,
                  "jaxflow review will not run: it needs Claude Code or Codex, builds still work "
                  "(turn one on in /settings -> General)")

    check("settings:readable", bool(settings.get("ok")), True,
          settings.get("error") or "settings.json unreadable")

    env_state = env_status()
    check("env:present", env_state["state"] != "missing", True,
          f"create $JAXOS_HOME/.env (state: {env_state['state']})")
    check("env:mode", env_state["state"] == "ok", True,
          f"chmod 0600 $JAXOS_HOME/.env (state: {env_state['state']})")

    try:
        get(f"{jenv.api_base_url()}/api/health")
        api_ok = True
    except Exception:
        api_ok = False
    check("api:reachable", api_ok, True, "start jaxos (systemctl --user start jaxos)")

    if env.get("CODEX_HOME"):
        lines.append("harness-home: custom CODEX_HOME set — doctor validates default locations only")

    lines.append(f"{check_passed}/{check_total} checks passed")
    return lines, (0 if required_ok else 1)


def _mission_post(url, payload, *, post=jc._post):
    """Spec §8 Atomicity/§7: the route is the single validator -- a non-2xx or {ok:false} body's
    own `error` string IS the refusal code, re-raised verbatim, no per-subcommand
    special-casing. Only a genuine transport failure (connection refused, timeout, DNS) or a
    body with no usable `error` string collapses to the generic `mission-hub-unreachable`."""
    try:
        status, decoded = post(url, payload)
    except Exception as exc:
        raise Refusal("mission-hub-unreachable") from exc
    if not (200 <= status < 300) or not isinstance(decoded, dict) or decoded.get("ok") is not True:
        error = decoded.get("error") if isinstance(decoded, dict) else None
        if isinstance(error, str) and error:
            raise Refusal(error)
        raise Refusal(f"mission-hub-rejected: {status}")
    return decoded.get("data")


def cmd_mission_start(args, *, post=jc._post):
    if not args.milestones:
        raise Refusal("malformed milestone")
    body = {"name": args.name, "goal": args.goal, "milestones": args.milestones}
    if getattr(args, "autonomous", False):
        body["autonomous"] = True
    data = _mission_post(MISSION_BASE_URL, body, post=post)
    mission_id = data.get("id") if isinstance(data, dict) else None
    return f"mission {mission_id}" if isinstance(mission_id, int) else "mission started"


def cmd_mission_status(args, *, post=jc._post):
    _mission_post(f"{MISSION_BASE_URL}/status", {"status_line": args.text}, post=post)


def cmd_mission_mark(args, *, post=jc._post):
    if args.state not in ("done", "in-progress"):
        raise Refusal("malformed state")
    _mission_post(f"{MISSION_BASE_URL}/milestone", {"milestone": args.milestone, "state": args.state}, post=post)


def cmd_mission_finish(outcome, *, post=jc._post):
    _mission_post(f"{MISSION_BASE_URL}/finish", {"outcome": outcome}, post=post)


def _format_mission_show(data):
    if data is None:
        return "no active mission"
    lines = [f"{data['name']}: {data['goal']}", f"id: {data.get('id', '?')}",
             f"mode: {'autonomous' if data.get('autonomous') is True else 'normal'}",
             f"status: {data['statusLine']}"]
    marks = {"done": "x", "in-progress": "~", "pending": " "}
    for m in data["milestones"]:
        lines.append(f"  [{marks[m['state']]}] {m['title']}")
    return "\n".join(lines)


def cmd_mission_show(*, get=_get):
    try:
        status, decoded = get(f"{MISSION_BASE_URL}/current")
    except Exception as exc:
        raise Refusal("mission-hub-unreachable") from exc
    if not (200 <= status < 300) or not isinstance(decoded, dict) or decoded.get("ok") is not True:
        raise Refusal("mission-hub-unreachable")
    return _format_mission_show(decoded.get("data"))


WAIT_POLL_INTERVAL_S = 1.0


def _read_capped_no_follow(path, cap):
    """Read a regular file without following a symlink at `path`; None on any failure."""
    try:
        fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = os.read(fd, cap + 1)
    finally:
        os.close(fd)
    return data if len(data) <= cap else None


def _callback_line_file(caller_session, run_id):
    """`<CALLBACKS_ROOT>/<caller_session>/<run_id>.line` only when every component is a
    real directory/file (never a symlink) and the resolved path stays inside the root."""
    if not (isinstance(caller_session, str) and jc.UUID_RE.fullmatch(caller_session)
            and isinstance(run_id, str) and jc._RUN_ID_RE.fullmatch(run_id)):
        return None
    root = jc.CALLBACKS_ROOT
    try:
        root_info = root.lstat()
        if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
            return None
        session_dir = root / caller_session
        session_info = session_dir.lstat()
        if stat.S_ISLNK(session_info.st_mode) or not stat.S_ISDIR(session_info.st_mode):
            return None
        line = session_dir / f"{run_id}.line"
        if line.is_symlink() or not jc._contained(line, root.resolve()):
            return None
        return line
    except (OSError, RuntimeError):
        return None


def _spooled_finished_payload(repo, run_id):
    """The pending-delivery spool's run-finished payload, or None. Symlink-safe and
    contained under `<repo>/.local/runs` (the same check `_safe_run_subpath` enforces)."""
    if not isinstance(repo, str) or not repo:
        return None
    try:
        run_dir = jc._safe_run_subpath(Path(repo), "runs", run_id)
    except (OSError, TypeError):
        return None
    if run_dir is None:
        return None
    spool = run_dir / "finished.json"
    if spool.is_symlink():
        return None
    raw = _read_capped_no_follow(spool, 64 * 1024)
    if raw is None:
        return None
    try:
        event = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    payload = event.get("payload") if isinstance(event, dict) else None
    if not isinstance(event, dict) or event.get("type") != "run-finished" or not isinstance(payload, dict):
        return None
    return payload


def _finished_line(kind, run_id, role, payload, *, ledger_pending=False, fallback=None):
    status = payload.get("contract_status")
    result = payload.get("result")
    verdict = payload.get("verdict")
    if status == "cancelled":
        outcome = "cancelled"
    elif result is not None or verdict is not None:
        outcome = result if role == "builder" else verdict
    else:
        outcome = "no verdict" if role == "reviewer" else "no result"
    return jwk.format_callback_line(
        kind, run_id, outcome, stage=payload.get("stage"), diagnostic=payload.get("diagnostic"),
        contract_status=status, report_path=payload.get("report_path"),
        ledger_pending=ledger_pending, fallback=fallback,
    )


def _wait_row(db_path, run_id, type_, columns):
    con = jc._open_ro(db_path)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            f"SELECT {columns} FROM workflow_events WHERE run_id = ? AND type = ? LIMIT 1",
            (run_id, type_),
        ).fetchone()
    finally:
        con.close()


def cmd_wait(run_id, *, db_path=None, timeout=14280):
    """`jaxflow wait <run_id>`: the authoritative `caller_session` comes from the run's
    own `run-started` ledger row, never the environment. Each poll checks, in order, the
    file-drop line, the ledger's `run-finished` row, and the pending-delivery spool, so a
    missed or undelivered callback never stalls until `timeout`."""
    if not (isinstance(run_id, str) and jc._RUN_ID_RE.fullmatch(run_id)):
        raise Refusal("run-id-invalid")
    db_path = db_path or jr.DB_PATH
    try:
        started = _wait_row(db_path, run_id, "run-started", "role, payload")
    except sqlite3.Error:
        raise Refusal("unknown-run") from None
    if not started:
        raise Refusal("unknown-run")
    started_payload = json.loads(started["payload"])
    caller_session = started_payload.get("caller_session")
    kind = started_payload.get("kind") or started["role"]
    repo = started_payload.get("repo")
    fallback = started_payload.get("fallback")
    deadline = time.monotonic() + timeout
    while True:
        line_file = _callback_line_file(caller_session, run_id)
        if line_file is not None:
            raw = _read_capped_no_follow(line_file, 4096)
            if raw is not None:
                try:
                    line_file.unlink()
                except OSError:
                    pass
                text = raw.decode("utf-8", errors="replace")
                return text.splitlines()[0] if text else ""
        try:
            finished = _wait_row(db_path, run_id, "run-finished", "payload")
        except sqlite3.Error:
            finished = None
        if finished:
            return _finished_line(
                kind, run_id, started["role"], json.loads(finished["payload"]), fallback=fallback)
        spooled = _spooled_finished_payload(repo, run_id)
        if spooled is not None:
            return _finished_line(
                kind, run_id, started["role"], spooled, ledger_pending=True, fallback=fallback)
        if time.monotonic() >= deadline:
            return (f"[JAXFLOW] {kind} {run_id} wait expired — run may still be going — "
                    f"use jaxflow status/result {run_id}")
        time.sleep(WAIT_POLL_INTERVAL_S)


def cmd_status(run_id, *, run=jr.run_command, db_path=None):
    db_path = db_path or jr.DB_PATH
    con = jc._open_ro(db_path)
    con.row_factory = sqlite3.Row
    try:
        started = con.execute(
            "SELECT role, payload FROM workflow_events WHERE run_id = ? AND type = 'run-started' LIMIT 1", (run_id,),
        ).fetchone()
        if not started:
            return "unknown"
        started_payload = json.loads(started["payload"])
        finished = con.execute(
            "SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", (run_id,),
        ).fetchone()
        if finished:
            payload = json.loads(finished["payload"])
            status = payload["contract_status"]
            stage = payload.get("stage")
            diagnostic = payload.get("diagnostic")
            # branches checked in order, first match wins.
            if status == "interrupted":
                # branch 1 -- checked BEFORE branch 2 on purpose: an interrupted
                # builder row also carries result: failure, which would otherwise
                # match branch 2 first and never say "interrupted" (spec §12.2).
                text = f"finished(interrupted) · {stage} — {diagnostic}"
            elif status == "cancelled":
                text = "finished(cancelled)"
            else:
                result = payload.get("result")
                verdict = payload.get("verdict")
                if result is not None or verdict is not None:
                    outcome = result if started["role"] == "builder" else verdict
                elif started["role"] == "reviewer":
                    outcome = "no verdict"
                else:
                    outcome = None
                if outcome is not None:
                    paren = outcome
                    if status in ("missing", "invalid"):
                        paren = f"{paren}, report {status}"
                    text = f"finished({paren})"
                    if stage is not None:
                        text = f"{text} · {stage} — {diagnostic}"
                else:
                    # branch 4 (legacy, §Backward compatibility): a builder row with
                    # neither result nor verdict.
                    reason = payload.get("reason")
                    if reason:
                        text = f"finished(failed: {reason}, exit {payload['exit_code']})"
                    else:
                        text = "finished(no result)"
        else:
            session = started_payload["session"]
            probe = run(["tmux", "has-session", "-t", session])
            text = "running" if probe.returncode == 0 else "dead"
    finally:
        con.close()
    history = _managed_history_lines(started_payload, run_id)
    if history:
        text = f"{text}\n{history}"
    hint = _checkpoint_hint(started_payload, run_id)
    if hint:
        text = f"{text}\n{hint}"
    chain = _chain_block(run_id, db_path=db_path)
    return f"{chain}\n{text}" if chain else text


def cmd_result(run_id, *, allowlist_root=ALLOWLIST_ROOT_DEFAULT, db_path=None):
    db_path = db_path or jr.DB_PATH
    con = jc._open_ro(db_path)
    con.row_factory = sqlite3.Row
    try:
        started = con.execute(
            "SELECT project, role, payload FROM workflow_events WHERE run_id = ? AND type = 'run-started' LIMIT 1", (run_id,),
        ).fetchone()
        finished = con.execute(
            "SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", (run_id,),
        ).fetchone()
    finally:
        con.close()
    if not started or not finished:
        raise Refusal("unknown-run")
    finished_payload = json.loads(finished["payload"])
    started_payload = json.loads(started["payload"])
    runtime = started_payload.get("runtime")
    if started["role"] == "reviewer" and runtime:
        fallback_line = jc._reviewer_runtime_line(runtime, jset.reviewer_fallback(started_payload.get("caller"), runtime))
        if fallback_line:
            print(fallback_line, flush=True)
    history = _managed_history_lines(started_payload, run_id)
    hint = _checkpoint_hint(started_payload, run_id)
    extras = "\n".join(part for part in (history, hint) if part)
    if finished_payload["contract_status"] == "cancelled":
        text = f"cancelled — {finished_payload['summary']}"
        return f"{extras}\n{text}" if extras else text
    if finished_payload["contract_status"] == "interrupted":
        outcome = finished_payload.get("result") if started["role"] == "builder" else "no verdict"
        text = (
            f"interrupted — {outcome} · {finished_payload['stage']} — "
            f"{finished_payload['diagnostic']}"
        )
        return f"{extras}\n{text}" if extras else text
    # final review 1f119d5d1420 F1: PRINTED immediately (flushed), not
    # folded into the return value -- a `missing` row's checks below still raise
    # `Refusal("report-missing")`, which would discard a local variable never
    # returned. Sourced ENTIRELY from the loaded row, never re-opens child.log.
    # `started_payload["repo"]` is always the CONTROL repo for both roles (unlike
    # `root` below, builder-specific and worktree-shaped).
    reason = finished_payload.get("reason")
    if reason is not None:
        log_path = jr.child_log_path(Path(started_payload["repo"]), run_id)
        lines = [f"exit_code: {finished_payload['exit_code']}\n"]
        outcome = finished_payload.get("result") or finished_payload.get("verdict")
        if outcome is not None:
            lines.append(f"outcome: {outcome}\n")
        if finished_payload.get("stage") is not None:
            lines.append(f"stage: {finished_payload['stage']}\n")
            lines.append(f"diagnostic: {finished_payload['diagnostic']}\n")
        lines.append(f"reason: {reason}\n")
        lines.append(f"tail:\n{finished_payload['tail']}\n")
        # the log slices Jev found most relevant to the failure, in place
        # of the tech lead having to open the raw child.log themselves. Absent whenever
        # Jev didn't run or failed (today's behaviour: nothing extra).
        log_context = finished_payload.get("log_context")
        if log_context:
            lines.append("log context:\n" + "\n---\n".join(log_context) + "\n")
        lines.append(f"child.log: {log_path}\n\n")
        print("".join(lines), end="", flush=True)
    # the review-round tally, printed the same way (immediately, before the
    # report body below) -- reviewer-only, only on a finished-ok row.
    tally = finished_payload.get("tally")
    if tally is not None:
        print(f"{tally}\n", flush=True)
    if started["role"] == "builder":
        root = jc._branch_worktree_path(allowlist_root, started["project"], started_payload["target"], resolve=False)
    else:
        root = Path(started_payload["repo"])
    expected = root / ".local" / "reports" / f"{run_id}.md"
    # Byte-for-byte string compare BEFORE any resolving or reading (fixes cold review F8)
    # -- a DB value like "<repo>/.local/reports/../reports/<run_id>.md" resolves to the
    # same file but is not the string this run's own dispatch would have written, so it
    # is refused here rather than accepted by a looser resolved-path comparison.
    if finished_payload["report_path"] != str(expected):
        raise Refusal("report-path-mismatch")
    resolved = expected.resolve()
    if not _contained(resolved, allowlist_root):
        raise Refusal("path-outside-allowlist")
    # Containment is checked FIRST -- existence is never reported for a path
    # outside the allowlist. A distinct code rather than widening `report-path-mismatch`:
    # a mismatch means the ledger disagrees with the dispatch convention, while this means
    # the file is gone and re-running is pointless. `git worktree remove` deleting the
    # worktree's gitignored `.local/` is the way that actually happens here.
    if not resolved.is_file():
        raise Refusal("report-missing")
    chain = _chain_block(run_id, db_path=db_path) if started["role"] == "reviewer" else None
    body = f"{resolved}\n{resolved.read_text(encoding='utf-8')}"
    if extras:
        body = f"{extras}\n{body}"
    return f"{chain}\n{body}" if chain else body


def cmd_cancel(run_id, *, run, post=jc._post, now, db_path=None, wait_s=15.0, poll_interval_s=1.0):
    db_path = db_path or jr.DB_PATH
    con = jc._open_ro(db_path)
    con.row_factory = sqlite3.Row
    try:
        started = con.execute(
            "SELECT project, role, payload FROM workflow_events WHERE run_id = ? AND type = 'run-started' LIMIT 1",
            (run_id,),
        ).fetchone()
        if not started:
            raise Refusal("unknown-run")
        finished = con.execute(
            "SELECT 1 FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", (run_id,),
        ).fetchone()
        if finished:
            raise Refusal("already-finished")
        payload = json.loads(started["payload"])
        if started["role"] == "builder":
            prior_repo, prior_branch = payload.get("repo"), payload.get("target")
            if prior_repo and prior_branch:
                latest = jc._latest_builder_attempt(con, started["project"], prior_repo, prior_branch)
                if latest is not None and latest != run_id:
                    raise Refusal("resume-ineligible")
    finally:
        con.close()
    run(["tmux", "kill-session", "-t", payload["session"]])
    # `tmux kill-session` delivers SIGHUP to the worker, whose own
    # signal path (§10.2, A1 Task 4) now finalizes with real evidence, HEAD, and a
    # checkpoint. Wait up to `wait_s`, polling the DB, before falling back to the
    # plain cancelled row this function used to post unconditionally.
    deadline_polls = max(1, int(wait_s / poll_interval_s))
    for _ in range(deadline_polls):
        con2 = jc._open_ro(db_path)
        con2.row_factory = sqlite3.Row
        try:
            row = con2.execute(
                "SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1",
                (run_id,),
            ).fetchone()
        finally:
            con2.close()
        if row:
            won_payload = json.loads(row["payload"])
            outcome = won_payload.get("result") if started["role"] == "builder" else "no verdict"
            return (
                # F2 (cold review c209417f6061): a normal success payload carries no
                # stage/diagnostic -- never index them.
                f"finalized by worker — {outcome} · {won_payload.get('stage') or '-'} — "
                f"{won_payload.get('diagnostic') or '-'}"
            )
        time.sleep(poll_interval_s)
    # No row landed within the deadline -- check for the worker's own spool (its
    # finalize succeeded, only its POST failed). ponytail: `payload["repo"]` isn't on
    # every started row (a doc review's is; a builder's `repo` field IS a control repo
    # per §Evidence's own worktree/control-repo row) -- reviewer rows always carry it.
    repo_str = payload.get("repo")
    if isinstance(repo_str, str):
        spool_path = jc._spool_path(Path(repo_str), run_id)
        if spool_path.exists():
            try:
                spooled_event = json.loads(spool_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                spooled_event = None
            if spooled_event is not None:
                try:
                    status, decoded = post(jr.EVENTS_URL, spooled_event)
                except Exception as exc:
                    raise Refusal("hub-unreachable") from exc
                delivered = status == 409 or (
                    200 <= status < 300 and isinstance(decoded, dict) and decoded.get("ok") is True
                )
                if not delivered:
                    # Diff review e55f14eba5be F1: the worker's real evidence exists and the
                    # hub just refused it -- never paper over it with a plain `cancelled` row
                    # (that row would win the terminal claim and make the reaper's later
                    # redelivery 409 and delete the spool). Keep the spool; the reaper retries.
                    raise Refusal(_hub_rejected_code(status, decoded))
                spool_path.unlink(missing_ok=True)
                spooled_payload = spooled_event["payload"]
                outcome = spooled_payload.get("result") if started["role"] == "builder" else "no verdict"
                return (
                    f"finalized from spool — {outcome} · {spooled_payload.get('stage') or '-'} — "
                    f"{spooled_payload.get('diagnostic') or '-'}"
                )
    cancel_payload = {
        "phase": payload["phase"], "exit_code": None, "contract_status": "cancelled",
        "report_path": None, "summary": f"cancelled by {payload['caller']} at {jc._iso8601(now())}",
    }
    if started["role"] == "builder":
        cancel_payload["head_sha"] = None
    body = {
        "run_id": run_id, "project": started["project"], "role": started["role"],
        "type": "run-finished", "source": "deterministic", "emitter": "wrapper", "payload": cancel_payload,
    }
    # Fixes cold review F2: `post` here is `_post`-shaped (returns the raw status, never
    # raises except on a transport error), so a `409` (the server's terminal claim, §2.4)
    # is told apart from every other failure instead of collapsing both into the same
    # generic exception the retired jr.post_event-based call could not distinguish.
    try:
        status, decoded = post(jr.EVENTS_URL, body)
    except Exception as exc:
        raise Refusal("hub-unreachable") from exc
    if status == 409:
        raise Refusal("already-finished")
    # Fixes branch review F5: a 2xx status is only a success when the decoded body also
    # claims ok -- the route deliberately returns 200 {ok: false} for a non-claim
    # insert failure, which must not be read as "cancelled".
    if not (200 <= status < 300) or not isinstance(decoded, dict) or decoded.get("ok") is not True:
        raise Refusal(_hub_rejected_code(status, decoded))
    return "cancelled"


def _nonblank(value):
    """argparse `type` for a command that must actually run something."""
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty or whitespace-only")
    return value


_FROM_HELP_DISPATCH = (
    "Caller identity. Required when caller detection is ambiguous (CLAUDECODE and "
    "CODEX_THREAD_ID both set, or neither set) -- jaxflow otherwise cannot tell which "
    "tech lead is calling. Also needs the matching session-id env var set "
    "(CLAUDE_CODE_SESSION_ID for claude, CODEX_THREAD_ID for codex); missing or empty "
    "refuses caller-session-missing."
)

_FROM_HELP_MERGE = (
    "Caller identity. Required when caller detection is ambiguous (CLAUDECODE and "
    "CODEX_THREAD_ID both set, or neither set) -- jaxflow otherwise cannot tell which "
    "tech lead is calling."
)


_RUN_ID_HELP = "Run id printed by 'jaxflow review' or 'jaxflow build'."


def _add_from(parser, help_text):
    """The `--from` caller-identity option shared by review, build, pr open, release and merge
    (the help text differs: dispatch verbs also need the session variable)."""
    parser.add_argument(
        "--from", dest="from_caller", choices=("claude", "codex", "agy", "jaxos"), help=help_text,
    )


def _add_review_parser(sub):
    review = sub.add_parser(
        "review",
        help="Dispatch a cold review of a spec, a plan, or a finished build's diff.",
        description="Dispatch a cold review in a background tmux session and print its "
                     "run_id. The reviewer uses the opposite runtime (the other reviewer runtime when that agent is off in /settings) with saved UI model "
                     "and effort defaults. Exactly one of --spec/--plan/--diff selects "
                     "what gets reviewed.",
    )
    target = review.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--spec",
        help="Path to the spec file to review. Exactly one of --spec/--plan/--diff is "
             "required.",
    )
    target.add_argument(
        "--plan",
        help="Path to the plan file to review. Exactly one of --spec/--plan/--diff is "
             "required.",
    )
    target.add_argument(
        "--diff",
        help="RUN ID of a finished 'jaxflow build' whose diff to review (from the build's "
             "recorded base to HEAD) -- NOT a path and NOT a branch name. Exactly one of --spec/--plan/--diff is required.",
    )
    review.add_argument(
        "--focus",
        help="Extra instructions appended to the reviewer's prompt (what to look at first).",
    )
    review.add_argument(
        "--model",
        help="Override the saved UI reviewer model for this call only.",
    )
    review.add_argument(
        "--effort",
        help="Override the saved UI reviewer effort for this call only.",
    )
    review.add_argument(
        "--phase",
        help="Run identifier token. Defaults to the target file's stem for --spec/--plan, "
             "or to the build run's own phase for --diff.",
    )
    _add_from(review, _FROM_HELP_DISPATCH)
    review.add_argument(
        "--no-callback", action="store_true",
        help="Do not send the '[JAXFLOW] ... finished' line back to the caller's tmux pane "
             "when the run completes.",
    )
    since_full = review.add_mutually_exclusive_group()
    since_full.add_argument(
        "--since", metavar="PRIOR_REVIEW_RUN_ID",
        help="Correction round: review only the delta since a prior terminal diff "
             "review's head_sha, instead of merge-base..HEAD. Also bypasses the "
             "terminal-verdict re-review guard. Mutually "
             "exclusive with --full.",
    )
    since_full.add_argument(
        "--full", metavar="REASON",
        help="Bypass the terminal-verdict re-review guard and run a full review "
             "anyway. Requires a non-blank reason, recorded verbatim in the manifest. "
             "Mutually exclusive with --since.",
    )
    review.add_argument(
        "--reverify", action="store_true",
        help="For --diff: force a full verify+build re-run, ignoring the reuse check.",
    )
    review.set_defaults(func=_cli_review)


def _add_build_parser(sub):
    build = sub.add_parser(
        "build",
        help="Reserve a worktree and dispatch a builder to implement a plan.",
        description="Reserve a fresh worktree for a NEW branch and dispatch the managed "
                     "opencode-builder in the background using profiles saved via /tools "
                     "Agents. Uses saved Default unless --fallback; --resume reuses the "
                     "recorded worktree and profile name. The plan -- and the "
                     "spec it declares -- are read from their ORIGINAL locations in the "
                     "validated read scope; no copies are made. Prints a run_id.",
    )
    build.add_argument(
        "--plan",
        help="Path to the ORIGINAL plan file the builder implements. Never copied: the "
             "builder reads it in place, along with its declared spec. Required unless "
             "--resume.",
    )
    build.add_argument(
        "--phase",
        help="Short label for this run. Recorded in the run ledger and validated against "
             "the builder report's own front matter. It names NEITHER the worktree (that "
             "comes from --branch) NOR the tmux session (jax-<project>-build-<run_id>). "
             "Required unless --resume.",
    )
    build.add_argument(
        "--branch",
        help="Name of the NEW branch to create for this build. Refuses branch-exists if "
             "the branch or its worktree path already exists. Required unless --resume.",
    )
    build.add_argument(
        "--whitelist",
        help="Comma-separated list of paths the builder may touch. Required unless --resume.",
    )
    build.add_argument(
        "--verify", type=_nonblank,
        help="ONE shell command string (a pipeline or && chain counts as one) that jaxflow "
             "itself re-runs after the builder exits, IN ADDITION to whatever the builder "
             "ran on its own; a failure marks the run's result as failure. This is the TEST "
             "command -- pass the build command to --build rather than chaining it here, or "
             "a failing test hides whether the tree still builds. Required unless --resume.",
    )
    build.add_argument(
        "--resume",
        help="Retry a failed/blocked managed builder by reusing its recorded worktree. "
             "Supplies plan/phase/whitelist/verify/build/base from the prior attempt; "
             "fresh-build flags are refused.",
    )
    build.add_argument(
        "--build", type=_nonblank,
        help="OPTIONAL second shell command string, the BUILD command, run after --verify "
             "and always run even when --verify failed. Both land in the builder handoff as "
             "commands.test/commands.build and get their own frame in the evidence file. "
             "Omit it and the handoff's commands.build is honestly `none`.",
    )
    build.add_argument(
        "--base",
        help="ref the new branch starts from (default: the repo's default branch). Use it "
             "to STACK work: a part-2 plan builds on part 1's branch with "
             "--base feat/thing-p1 --branch feat/thing-p2. Resolved to a commit SHA before "
             "anything is created; an unknown ref refuses base-invalid.",
    )
    build.add_argument(
        "--builder",
        help=argparse.SUPPRESS,
    )
    build.add_argument(
        "--model", help=argparse.SUPPRESS,
    )
    build.add_argument(
        "--effort",
        help=argparse.SUPPRESS,
    )
    build.add_argument(
        "--fallback", action="store_true",
        help="Use the saved fallback builder profile instead of default.",
    )
    _add_from(build, _FROM_HELP_DISPATCH)
    build.add_argument(
        "--no-callback", action="store_true",
        help="Do not send the '[JAXFLOW] build ... finished' line back to the caller's "
             "tmux pane when the run completes.",
    )
    build.set_defaults(func=_cli_build)


def _add_pr_parser(sub):
    pr = sub.add_parser(
        "pr",
        help="Open a GitHub PR for a PR-preset delivery.",
        description="Open (or resume) the GitHub PR a PR-preset delivery merges through: "
                     "push <branch> and open its PR into the Delivery target (or, for a "
                     "release/* head, the Production target). Run it once the diff review "
                     "passes; no owner approval is needed to open a PR -- the merge approval "
                     "is the only gate.",
    )
    pr_sub = pr.add_subparsers(dest="pr_command", required=True)
    popen_ = pr_sub.add_parser("open", help="Open or resume a PR for <branch>.")
    popen_.add_argument("branch", help="Branch to open a PR for. Must resolve to --sha.")
    popen_.add_argument("--sha", required=True,
                         help="Full 40-hex head SHA the PR must point at.")
    popen_.add_argument("--target", required=True,
                         help="Base branch. Asserted against the Delivery target (a "
                              "non-release/* head) or the Production target (a release/* "
                              "head) -- refuses target-mismatch otherwise.")
    popen_.add_argument("--title", required=True, type=_nonblank,
                         help="PR title, passed to gh pr create --title verbatim.")
    popen_.add_argument("--body-file", help="Optional path passed to gh pr create --body-file; without it gh gets --fill.")
    _add_from(popen_, _FROM_HELP_MERGE)
    popen_.set_defaults(func=_cli_pr_open)


def _add_release_parser(sub):
    release = sub.add_parser(
        "release",
        help="Cut and open the staging -> production promotion PR (dual-branch-pr only).",
        description="Snapshots the Delivery target, names release/<date>-staging-promotion, "
                     "and opens its PR into the Production target, reusing an open release PR. A SEPARATE "
                     "owner approval then runs jaxflow merge on the printed branch/sha.",
    )
    _add_from(release, _FROM_HELP_MERGE)
    release.set_defaults(func=_cli_release)


def _add_merge_parser(sub):
    merge = sub.add_parser(
        "merge",
        help="Merge a branch the owner has explicitly approved by SHA.",
        description="Merge an approved branch in the foreground. Run only after the owner's "
                     "explicit approval naming the branch, the full 40-hex head SHA, and "
                     "the destination (--target); there is no run_id and no status/result "
                     "for a merge. Local presets merge here and push the configured target. "
                     "In AGENTS.md's selected Deploy policy block, single-branch accepts "
                     "Merge method: `merge` (default) or Merge method: `squash`. Squash "
                     "creates one delivery commit without rewriting source commits. "
                     "Other local presets keep --no-ff and cannot set Merge method. A "
                     "PR preset (single-branch-pr, dual-branch-pr) merges the branch's GitHub PR instead (gh pr merge "
                     "with the project's `Merge method`/`Merge subject` conventions, default "
                     "--merge and the generated subject, always pinned with "
                     "--match-head-commit): the PR's head branch, head SHA and base "
                     "must match the approval, GitHub's own branch protection must allow the "
                     "merge, and --checks run on the approved SHA first, unless an up-to-date "
                     "diff review already proved the same command on this exact SHA "
                     "(--recheck forces the run). --target is asserted against the project "
                     "policy, and release/* promotions always keep the legacy --merge format.",
    )
    merge.add_argument(
        "branch",
        help="Name of the branch to merge. Must resolve to the SHA passed via --sha.",
    )
    merge.add_argument(
        "--sha", required=True,
        help="Full 40-hex head SHA the owner approved. Refuses sha-mismatch if it is not full "
             "40-hex or HEAD does not match it.",
    )
    merge.add_argument(
        "--phase", required=True,
        help="Becomes the merge commit's subject line. Refuses phase-invalid if empty, "
             "untrimmed, over 200 UTF-16 code units, or containing a tab, newline, BOM, "
             "or unpaired surrogate.",
    )
    # `required=True` only demands the FLAG. `--checks ""` reaches `/bin/bash -lc ""`,
    # which exits 0, so the merge would commit and audit with the verification gate
    # never having run anything (whole-branch review, F1). Refused at the CLI boundary
    # like every other argument shape here, before any git state is touched.
    merge.add_argument(
        "--checks", required=True, type=_nonblank,
        help="Shell command run after the merge, before push (PR presets: before the PR "
             "merge, on the approved SHA), unless an up-to-date diff review already proved the same command on this exact SHA. Still required and must not be blank -- an "
             "empty string would exit 0 without checking anything, and is refused here "
             "at the CLI boundary before any git state is touched.",
    )
    merge.add_argument(
        "--recheck", action="store_true",
        help="Force the --checks run even when an up-to-date diff review already proved the "
             "same command on this exact SHA. No effect when the delivery is "
             "already merged and only needs recording.",
    )
    merge.add_argument(
        "--target", required=True,
        help="Approved destination branch. Asserted against the Deploy policy target "
             "(PR presets: the Delivery target for a feature branch, the Production target "
             "for a release/* branch); cannot override it. Refuses target-invalid if "
             "empty, malformed, or not a literal branch name, and target-mismatch if it "
             "differs from policy.",
    )
    _add_from(merge, _FROM_HELP_MERGE)
    merge.set_defaults(func=_cli_merge)


def _add_run_query_parsers(sub):
    status = sub.add_parser(
        "status",
        help="Print a run's current state.",
        description="Print a run's current state: unknown, running, dead, or "
                     "finished(ok|failed|cancelled).",
    )
    status.add_argument("run_id", help=_RUN_ID_HELP)
    status.set_defaults(func=_cli_status)
    result = sub.add_parser(
        "result",
        help="Print a finished run's report.",
        description="Print a finished run's report path and content. A cancelled run "
                     "prints 'cancelled \u2014 <summary>' instead (no report). Refuses if the "
                     "run has not finished.",
    )
    result.add_argument("run_id", help=_RUN_ID_HELP)
    result.set_defaults(func=_cli_result)
    cancel = sub.add_parser(
        "cancel",
        help="Kill a running run.",
        description="Kill a run's tmux session and post a cancelled terminal row to the "
                     "ledger.",
    )
    cancel.add_argument("run_id", help=_RUN_ID_HELP)
    cancel.set_defaults(func=_cli_cancel)
    wait = sub.add_parser(
        "wait",
        help="Block until a run finishes and print its completion line.",
        description="Poll for a run's completion line, its ledger run-finished row, or its "
                     "pending-delivery spool, then print the [JAXFLOW] line and exit 0. On "
                     "timeout prints the status hint and exits 0.",
    )
    wait.add_argument("run_id", help=_RUN_ID_HELP)
    wait.add_argument("--timeout", type=int, default=14280,
                      help="Seconds to wait before printing the expiry hint (default 14280).")
    wait.set_defaults(func=_cli_wait)
    sub.add_parser("doctor", help="Read-only health check: what is and isn't wired up.").set_defaults(func=_cli_doctor)


def _add_mission_parser(sub):
    mission = sub.add_parser(
        "mission",
        help="Track the owner's own multi-phase objective (opt-in, cross-project).",
        description="Start, update, and finish the ONE active mission -- a name, goal, "
                     "milestone checklist, and free-text status line, entirely separate "
                     "from jaxflow's own per-run tracking. Never invoked automatically; "
                     "only /jaxflow-mission or the owner's own explicit request drives it. No "
                     "--from, no git-repo requirement, no caller-identity check -- same "
                     "carve-out status/result/cancel already have.",
    )
    mission_sub = mission.add_subparsers(dest="mission_command", required=True)
    mstart = mission_sub.add_parser("start", help="Start the one active mission.")
    mstart.add_argument("--name", required=True)
    mstart.add_argument("--goal", required=True)
    mstart.add_argument("--milestone", dest="milestones", action="append", default=[],
                         help="Repeatable; at least one is required.")
    mstart.add_argument("--autonomous", action="store_true", help="Opt in to the autonomous mission mode (the jaxflow-mission skill runs its dialogue first).")
    mstatus = mission_sub.add_parser("status", help="Update the active mission's free-text status line.")
    mstatus.add_argument("text")
    mmark = mission_sub.add_parser("mark", help="Set one milestone's state.")
    mmark.add_argument("milestone", help="1-based index or exact milestone title.")
    mmark.add_argument("state", help="done or in-progress.")
    mission_sub.add_parser("done", help="Finish the active mission as done.")
    mission_sub.add_parser("cancel", help="Finish the active mission as cancelled.")
    mission_sub.add_parser("show", help="Print the active mission, or 'no active mission'.")
    mission.set_defaults(func=_cli_mission)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="jaxflow",
        description="Single dispatch path for jaxflow reviews, builds, and merges. Never "
                     "call the reviewer/builder runtime (codex, claude, opencode) directly.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for add in (_add_review_parser, _add_build_parser, _add_pr_parser, _add_release_parser,
                _add_merge_parser, _add_run_query_parsers, _add_mission_parser):
        add(sub)
    return parser.parse_args(argv)


def _cli_review(args, deps):
    dispatch = jv.dispatch_diff_review if args.diff else jv.dispatch_review
    run_id = dispatch(args, run=deps.run, post=deps.post, env=deps.env, now=deps.now,
                      allowlist_root=deps.allowlist_root)
    print(run_id)
    return jc.OK


def _cli_build(args, deps):
    run_id = jb.dispatch_build(args, run=deps.run, post=deps.post, env=deps.env, now=deps.now,
                            allowlist_root=deps.allowlist_root)
    print(run_id)
    return jc.OK


def _cli_pr_open(args, deps):
    result = jm.cmd_pr_open(args, run=deps.run, post=deps.post, env=deps.env, now=deps.now,
                         allowlist_root=deps.allowlist_root)
    print(f"{result['url']}")
    return jc.OK


def _cli_release(args, deps):
    result = jm.cmd_release(args, run=deps.run, post=deps.post, env=deps.env, now=deps.now,
                         allowlist_root=deps.allowlist_root)
    print(f"{result['url']}")
    print(f"snapshot: {result['snapshot_sha']}")
    print(f"next: jaxflow merge {result['branch']} --sha {result['snapshot_sha']} "
          f"--phase \"<title>\" --checks \"<cmd>\" --target <Production target>")
    return jc.OK


def _cli_merge(args, deps):
    return jm.cmd_merge(args, run=deps.run, post=deps.post, env=deps.env, now=deps.now,
                     allowlist_root=deps.allowlist_root)


def _cli_status(args, deps):
    print(cmd_status(args.run_id, run=deps.run))
    return jc.OK


def _cli_wait(args, deps):
    print(cmd_wait(args.run_id, timeout=args.timeout))
    return jc.OK


def _cli_result(args, deps):
    sys.stdout.write(cmd_result(args.run_id, allowlist_root=deps.allowlist_root))
    return jc.OK


def _cli_cancel(args, deps):
    # cmd_cancel does NOT take main()'s own `post` (that one is `_post_event`-shaped
    # for dispatch/worker); it uses its own `_post`-shaped default so it can see the
    # raw HTTP status (fixes cold review F2).
    print(cmd_cancel(args.run_id, run=deps.run, now=deps.now))
    return jc.OK


def _cli_doctor(args, deps):
    lines, code = cmd_doctor()
    for line in lines:
        print(line)
    return code


def _cli_mission(args, deps):
    # Mission uses the module's own `_get`/`_post` (HTTP-status shaped), never main()'s `post`.
    if args.mission_command == "show":
        print(cmd_mission_show(get=_get))
    elif args.mission_command == "start":
        print(cmd_mission_start(args, post=jc._post))
    elif args.mission_command == "status":
        cmd_mission_status(args, post=jc._post)
    elif args.mission_command == "mark":
        cmd_mission_mark(args, post=jc._post)
    elif args.mission_command == "done":
        cmd_mission_finish("done", post=jc._post)
    elif args.mission_command == "cancel":
        cmd_mission_finish("cancelled", post=jc._post)
    return jc.OK


def main(argv=None, *, run=jr.run_command, post=jc._post_event, env=None, now=None,
          allowlist_root=ALLOWLIST_ROOT_DEFAULT, popen=subprocess.Popen):
    argv = sys.argv[1:] if argv is None else list(argv)
    env = os.environ if env is None else env
    now = (lambda: datetime.now().astimezone()) if now is None else now
    if argv and argv[0] == "--run-worker":
        if len(argv) != 2 or not Path(argv[1]).is_absolute():
            print("run-worker requires one absolute manifest path", file=sys.stderr)
            return jc.REFUSED
        return jw.run_worker(argv[1], run=run, post=post, popen=popen, env=env, allowlist_root=allowlist_root)
    args = parse_args(argv)
    deps = SimpleNamespace(run=run, post=post, env=env, now=now, allowlist_root=allowlist_root)
    try:
        return args.func(args, deps)
    except Refusal as exc:
        print(exc.code, file=sys.stderr)
        hint = getattr(exc, "hint", None)
        if hint:
            print(hint, file=sys.stderr)
        return jc.REFUSED
