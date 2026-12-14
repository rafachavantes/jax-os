# Workflow baseline measurements

Repeatable synthetic workloads for the hub reader, the HTTP hub/worktree/PR routes and
the workflow-event writer/delivery path. These measurements are diagnostics only: they
do not define CI timing thresholds. Deterministic fixture checks run in the normal Go
suite; the full workloads run only with `JAXOS_BASELINE=1`.

## Clean-checkout commands

Run each command serially, without the race detector, so timing is not distorted by
instrumentation:

```sh
JAXOS_BASELINE=1 GOMAXPROCS=1 go test -count=1 -p 1 -parallel 1 -timeout 30m -v -run '^TestBaselineReader$' ./internal/db
JAXOS_BASELINE=1 GOMAXPROCS=1 go test -count=1 -p 1 -parallel 1 -timeout 30m -v -run '^TestBaselineHTTP$' ./internal/httpapi
JAXOS_BASELINE=1 GOMAXPROCS=1 go test -count=1 -p 1 -parallel 1 -timeout 30m -v -run '^TestBaselineDelivery$' ./internal/httpapi
```

The deterministic checks are:

```sh
go test ./internal/db -run '^TestFixtureHubFacts$'
go test ./internal/httpapi -run '^TestFixtureHTTP$'
go test -race ./internal/httpapi -run '^TestFixtureDelivery$'
```

The opt-in tests emit one JSON object per measured trial on a `BASELINE ` log line.
Expected sample counts in a complete run are 120 reader samples (6 conditions × 20),
180 HTTP samples (9 conditions × 20) and 100 delivery samples (5 conditions × 20).

## Common trial protocol

- Use reader fixture version `2` and version `1` for HTTP and delivery. Compare
  samples only within the same workload and version.
- Fixed business time: `2026-12-03 10:00:00 UTC`. Elapsed durations use the monotonic
  wall clock.
- Each condition runs one discarded warm-up followed by 20 measured trials, serially in
  stable order. Each trial uses its own subtest so temporary files, SQLite handles and
  loopback servers have a bounded lifetime.
- `runTrial` returns `(sample, fixtureErr)`. Only fixture failures call `t.Fatal`.
  Measured failures stay in the sample with `success=false` and a `failure_category`.
  A failed warm-up fails that condition and stops its measured trials. A broken fixture
  (setup, seed, row-count, deterministic fact or EXPLAIN failure) fails the test.
- Setup, cleanup, assertions, JSON encoding of the sample and `EXPLAIN QUERY PLAN`
  passes are outside the timed section. A condition must report 20 measured samples; a
  missing output or zero-sample condition fails.
- Samples contain only synthetic identifiers and numeric facts. They never include
  secrets, URLs, raw error strings, response bodies, SQL arguments or local paths.
- Overlapping intervals are recorded as separate fields; component durations are never
  added together when intervals can overlap.

## Reader and SQL (`TestBaselineReader`)

File: `internal/db/workflows_baseline_test.go`.

### Fixture

- A fresh file-backed SQLite WAL handle per trial (`openTestHandle(t)` under
  `t.TempDir()`); WAL is asserted explicitly.
- Five seeded event rows are inserted first so the question event has fixed ID `3`:
  1. project `proj`, Claude `turn-started`, pane `%1`, incarnation `10:20`, session
     `11111111-2222-3333-4444-555555555551`, at `now-3m`;
  2. Claude `turn-stopped` on the same pane, `capsule_status=needs_input`,
     `capsule_rule=classified`, `message_tail=Ship it?`, at `now-2m`;
  3. Claude pending `question` on the same pane, `tool_use_id=tu-baseline`, delivery
     pending, at `now-1m`;
  4. active builder `run-started` by `wrapper`, role `builder`, run ID
     `111111111111`, kind `build`, runtime `claude`, target `feat/example`, session
     `11111111-2222-3333-4444-555555555552`, at `now-30s`;
  5. Codex `turn-started` by `codex-userprompt`, thread
     `11111111-2222-3333-4444-555555555553`, at `now-20s`.
- Live tmux snapshot: pane `%1` (command `claude`, `10:20`) and pane `%2` (command
  `codex`, `10:20`).
- Codex snapshot: OK, loaded thread `11111111-2222-3333-4444-555555555553`, owner
  `proj`, source `cli`, status `active`; a direct terminal binding for that thread points
  at pane `%2`, incarnation `10:20`, session `agent`.
- History conditions add completed `wrapper` `run-started` + `run-finished` pairs with
  distinct 12-character lowercase hexadecimal run IDs, inserted in one transaction at
  day −45 (outside the 30-day membership window). Timestamps increase with IDs
  within the history batch. History IDs follow the five current facts to keep
  their IDs stable across workloads. Payloads are the valid lifecycle
  shapes from `internal/workflow/ingress_test.go`.
- Conditions:
  - `history-0`: no history events.
  - `unrelated-5000` / `unrelated-50000`: 5,000 / 50,000 events in project `archive`.
  - `same-project-5000` / `same-project-50000`: 5,000 / 50,000 events in `proj`.
  - `unrelated-5000-sessions`: 5,000 unrelated events plus eight active Claude
    `turn-started` events on distinct live panes `%10`–`%17`, incarnation `10:20`, and
    distinct session IDs `44444444-4444-4444-4444-000000000001`–`000000000008`.

### Checks

- Exact event row count: `5 + history events + (8 in the sessions condition)`.
- Owner projects are exactly `["proj"]`; pane identities, liveness, runtime, harness
  session, capsule status/answerability, pending question ID `3` and `answerable=true`,
  project pending question ID, active run ID/kind/runtime/role/count, Codex thread
  status/source and terminal pane/incarnation/session are asserted on every trial as
  one expected-versus-actual fact projection with nil guards. Shared pane/session
  identity generation is used by seeding, the live snapshot and the sessions
  assertions.
- The sessions condition asserts nine panes, ten session seats (nine tmux plus one Codex)
  and the eight additional distinct session owners/panes.
- `TestFixtureHubFacts` also inserts one completed run pair and re-asserts the same
  visible facts (only the legitimate last-run/timeline facts may change).

### Timing and plans

- A copied `DbReader` receives the existing `onQuery` hook; the hook only increments an
  integer counter, without formatting SQL.
- `duration_us` is `GetHubData` alone; `encode_us` is `json.Marshal(data)` alone.
  `query_count`, `response_bytes` and the stable fact summary are recorded per sample.
- In a separate untimed pass after timing, `EXPLAIN QUERY PLAN` is run on the same
  fixture with the exact membership query, current-owner session query and
  current-owner event query and their bindings. Each plan row records `label`, `detail`,
  `uses_index` and `scan`; existing indexes are unchanged.
- Cache state is `cold` (a fresh file database per trial). The OS page cache is
  uncontrolled. `client_count` is 1.

## HTTP and cache behavior (`TestBaselineHTTP`)

File: `internal/httpapi/baseline_test.go`.

### Fixture

- Named file-backed test environment: temporary `JaxosHome`/`UserHome`, empty
  environment lookup, and a `db.OpenFile` handle under `t.TempDir()` injected into
  `Options.DB` before `New`; `env.handle` points at the same file while the original
  in-memory handle is cleaned up. The common fixture checks the handle path matches the
  temporary DB path and that the file is non-empty.
- One project `proj` created with `writeProjectStatus`; temporary settings set
  `reposRoot` and enable only `github` and `agents.codex`.
- One stored Codex `turn-started` (`codex-userprompt`) for thread
  `11111111-2222-3333-4444-555555555555`; injected live tmux snapshot has one eligible
  `codex` pane `%1` on `10:20` titled `work | proj | <thread>`; the injected Codex
  snapshot reports that thread active with owner `proj` and source `cli`.
- Deterministic `hostFakeRunner` rejects unknown commands and serves one worktree entry
  for the project path on `refs/heads/main`, Git remote `git@github.com:o/r.git`,
  GitHub viewer `viewer`, and `onePrJSON` for `gh pr list`.
- Every stub (tmux panes, Codex snapshot, worktree, Git remote, GitHub viewer,
  PR list) records concurrency-safe call counts and total stub durations.
- Each HTTP fixture serves `env.srv.Handler()` over `httptest.NewServer` on loopback.
  Every loopback HTTP client uses compression disabled, keep-alives disabled and a
  5-second timeout, so warm priming and each timed request open a new connection.
  Timing covers request start through full body read; bodies are closed and decoded
  outside timing.
- A single route table defines each route's path, label, collector names and held
  collector.

### Routes and conditions

Routes are `/api/mission/hub` (collectors `tmux-panes`, `codex-snapshot`),
`/api/mission/worktrees` (`git-worktree`) and `/api/mission/prs` (`git-remote`,
`gh-viewer`, `gh-pr-list`). Nine conditions are `hub|worktrees|prs` × three modes:

- `cold`: one fresh server and one client; one timed GET. Each route collector runs
  exactly once.
- `warm`: one fresh server; prime the identical URL with one untimed GET, then sample
  the collector counters after priming; then send one timed GET on the same server and
  client with a fresh connection (keep-alives disabled). The timed request adds zero
  expensive collector calls.
- `overlap-cold`: one cold server and two clients; the expensive collector is held on a
  channel after the first GET enters, then the second GET is issued on the same server;
  after it enters, the collector is released. Both responses must be correct and the
  collector must have run once (coalesced). Each client latency is recorded and
  `duration_us` is their maximum. This includes the controlled wait. Use
  `collector_calls` to verify that the requests shared the same work.

### Checks

- Every successful response is asserted `200`, `{"ok":true}` and the expected project,
  worktree or PR/binding (Codex terminal `%1`/`10:20` on the hub) with one decode of
  the body.
- Cold requests invoke each route collector exactly once; warm timed requests add zero
  collector calls; overlapping cold requests share exactly one call per collector.
- `TestFixtureHTTP` drives `runHTTPTrial` for all three routes and all three modes,
  asserting `client_count` 1 for cold/warm and 2 for overlap-cold, one collector set
  for cold, zero expensive collectors for warm, one shared set for overlap, the
  one-or-two-slot response arrays, and the `duration_us` max-of-latencies rule.
- `TestFixtureHTTP` also covers deterministic failures: canceling an overlap trial
  before the second client sends releases the held collector before server shutdown
  and yields a classified sample within a bound; forcing one route to fail returns a
  classified sample with status, body-byte count and latency arrays instead of
  aborting the run.
- `TestFixtureHTTP` additionally verifies the hub's live and data caches independently:
  a warm request reuses the data cache; invalidating only `hubDataCache` after inserting
  a new stored active run refreshes the projection while reusing the live collector
  cache; invalidating only `hubLiveCache` then serves from the data cache without new
  collector calls.
- Before/after collector snapshots use the same snapshot path in every mode; the fixed
  1500 µs delta is checked through the counter calculation without an elapsed-time
  threshold (sub-microsecond stub durations may round to zero).
- Bounded channel waits, LIFO cleanup and joined clients replace sleep-based
  assertions; cancellation releases the collector before waiting for server shutdown
  even when the second request never enters.
- Results are labeled `provider:"stubbed"` because all host/GitHub providers are local
  fakes, not real services.

### Trial fields

`condition`, `route`, `mode`, `trial`, `fixture_version`, `duration_us` (single client
latency for cold/warm; maximum of both client latencies for overlap-cold),
`client_latency_us`, `statuses`, `body_bytes` (arrays carry one actual value for
cold/warm and two for overlap-cold), `success`,
`failure_category`, `cache_state`, `client_count` (1 for cold/warm, 2 for
overlap-cold), `provider`, `collector_calls` and `collector_us` (per-collector deltas;
sub-microsecond durations may round to zero). Measured failures stay samples with
their recorded status, body bytes and latency arrays plus `failure_category`
(`client_error`, `timeout`, `http_status`, `decode_error`, `not_ok`); an invalid
fixture fails the trial.

## Writer and delivery (`TestBaselineDelivery`)

Files: `internal/db/handle.go`, `internal/db/metrics_write.go`,
`internal/httpapi/baseline_delivery_test.go`.

### Production observation point

`DbWriter.TraceWrite func(context.Context, string)` is an optional hook next to the
existing `BeforeBeginImmediate` test hook. The nil path does no extra work and all
error, unlock and cancellation behavior is unchanged. Notifications are emitted in this
order:

- `before-lock`, then `after-lock` around `mu.Lock`;
- `before-begin` just before `BEGIN IMMEDIATE`;
- `committed` immediately after a successful `COMMIT`;
- `rolled-back` after the deferred `ROLLBACK` on a failed attempt;
- `backup-locked` inside `BackupDatabaseDaily` after acquiring the backup mutex inside
  its deferred-unlock scope.

Tests attach a typed context key to the operation (including an HTTP wrapper around the
POST handler) and record ordered instants per operation under a separate mutex. The
mutex is never held while waiting; waits use one-shot channels with bounded timeouts.

### Fixture

- Fresh file-backed WAL database per trial. Seeded native usage items use the existing
  native usage schema and batch insertion/project-attribution paths.
- Opt-in trials seed 5,000 valid native usage items for synthetic project `proj` and
  session `baseline-session`, spread across the last 60 UTC dates, unique item IDs
  `item-00000`–`item-04999`, unit input (`all_input=1`, detail input `1`) and zero output,
  each with day-aligned timestamps.
- The CI fixture (`TestFixtureDelivery`) seeds two items on distinct days: one two days
  before the fixed time (older than yesterday) and one on the fixed day. It verifies:
  - no `native_usage_rollup_state` row and no `.bak` file before maintenance;
  - `RefreshUsageRollups` produces both old and recent `native_usage_days` rows
    (`project=proj`, 1 item, input 1, output 0) and sets `full_refresh_day` to
    `2026-12-03`;
  - `BackupDatabaseDaily` produces a nonempty `0600` readable `.bak` containing the
    seeded items, with no `.jaxos-bak-*` staging directory left behind.
- Trace hooks are installed only after seeding and settings/AFK writes and remain
  immutable during the trial.

### Conditions and checks

All timings are reported after a fresh read-only SQLite connection (uncancelled
`context.Background()`) verifies the persisted row(s) after the trial's server is closed
and workers settle. Normal POSTs verify `{"ok":true}`, the returned ID matches the
persisted row, and the stored delivery state is as expected. The HTTP client timeout is
5 seconds; timed-out POSTs are never retried.

Delivery classification is one final outcome derived from a typed response (status,
valid body, `ok`, ID and `forwarded`), the settled event row read from storage, and the
write trace:

- `acknowledged` is true only for a matching HTTP 2xx response with a valid `ok:true`
  body whose ID equals the persisted matching row's ID. It stays true when forwarding
  fails or the write trace order is invalid, and is false for a missing or wrong ID, a
  lost response or no persisted row.
- `persisted` and `final_delivery` depend solely on storage (matching project, event
  type and expected run ID; stored delivery), even when the client failed.
- `success` requires the HTTP response, matching body ID, persisted event identity,
  expected delivery and valid write order to all match (and `forwarded` when a forward
  is expected).

Failure categories distinguish `unconfirmed` (no matching response before the controlled
client return), `timeout` (HTTP deadline elapsed), `missing_id`, `id_mismatch`,
`not_persisted`, `foreign_event`, `invalid_order`, `failed_forward`,
`persistence_mismatch`, `persistence_read_error`, `http_status`, `decode_error` and
`not_ok`. A failed forward is the real `ok:true, forwarded:false` response with a
matching ID and persisted `pending` row.

The replay checks four more failure categories after classifying the POST.

- `ordering_mismatch` means the trace failed to prove overlap with maintenance.
  `invalid_order` covers the sequence of writes and forwarding.
- `forward_count` means the receiver or transport observed a count other than one.
- `signature` means the receiver could not verify the webhook signature.
- `get_failed` means the concurrent cold hub read failed.

Channel waits have a deadline. Server shutdown waits for handlers to finish
before reading the database. The Go test timeout bounds a deadlocked handler.

`TestFixtureDelivery` asserts these exact `(acknowledged, persisted, final_delivery,
class)` tuples:

| Case | acknowledged | persisted | final_delivery | class |
| --- | --- | --- | --- | --- |
| Matching local row with missing response ID | false | true | local | `missing_id` |
| Matching local row with wrong response ID | false | true | local | `id_mismatch` |
| Response lost after local commit before the client deadline | false | true | local | `unconfirmed` |
| Client deadline after local commit | false | true | local | `timeout` |
| No persisted local row | false | false | empty | `not_persisted` |
| Foreign event only | false | false | empty | `foreign_event` |
| Local row with invalid write order | true | true | local | `invalid_order` |
| Local row persisted but forward failed | true | true | pending | `failed_forward` |

1. `idle`: reviewer `run-started` POST (`kind=diff`, including the required
   `builder_run_id=aaaaaaaaaaaa`, fresh 12-hex run ID per trial) with local delivery.
   Exactly one row persists with `delivery=local`, `forwarded_at` null and one write
   trace `before-lock, after-lock, before-begin, committed`.
2. `full-refresh`: `RefreshUsageRollups` acquires the writer lock; the test records
   `after-lock`, signals ready, launches the POST, waits for the POST's `before-lock`
   hook, records the artificial setup hold, and releases maintenance. Ordering must be
   maintenance after-lock < POST before-lock < maintenance commit < POST after-lock.
3. `backup`: same handshake while `BackupDatabaseDaily` holds the writer mutex at the
   `backup-locked` notification. The backup completes and the POST persists locally.
4. `cold-hub-get`: a cold `/api/mission/hub` GET has its injected tmux collector held
   until the POST reaches the writer (`before-begin`). The test records request overlap,
   GET latency and successful GET, then releases the collector. Overlapping HTTP
   requests are recorded as overlap only; they are not evidence of SQL contention.
5. `webhook-forward`: `enableWorkflowSettings` (AFK + webhook + classifier),
   `questionJSON` and a signed loopback HTTP receiver (`X-Hub-Signature-256` checked)
   behind an instrumented local `Options.WorkflowWebhookClient` transport. The receiver
   is held by a channel in the fixture and delayed by 250 ms in opt-in trials. Verified
   order: insert transaction commits, exactly one forward occurs, then a separate
   delivered-mark transaction commits. Final row is `delivery=delivered` with
   `forwarded_at` set; no second forward.
- Lost acknowledgement is tested deterministically in `TestFixtureDelivery` with a
  response wrapper that withholds the committed response until the client cancels. The
  sample reports `acknowledged=false`, `persisted=true`, `final_delivery=local` and
  class `unconfirmed`, and exactly one row exists (no retry).
- Rollback tracing is covered in `TestFixtureDelivery`: a failing `WriteTx` records
  `before-lock, after-lock, before-begin, rolled-back`. Held receiver, collector and
  maintenance holds are released before server cleanup, including when an assertion
  fails while a request is held.

### Trial fields

`condition`, `trial`, `fixture_version`, `duration_us` (POST client latency),
`success`, `failure_category`, `cache_state`, `client_count`, plus optional intervals
(absent when not measured): `setup_hold_us` (artificial maintenance hold),
`wait_us` (before-lock to after-lock of the first write), `tx_us` (before-begin through
commit/rollback of the first write), `second_write_us` (delivered-mark write),
`forward_us` (instrumented transport interval), `get_us`, `get_ok`, `overlap_us`; and
distinct outcomes `acknowledged`, `timed_out`, `unconfirmed`, `persisted`,
`final_delivery`, `forwarded`, `forward_count`, `writes`, `event_rows`, `status`,
`body_bytes`, `ack_id`. Nonexistent intervals are absent (omitted), never zero-filled.
`unconfirmed` is true whenever `acknowledged` is false; `timed_out` is true only for an
elapsed HTTP deadline. Cache state is `cold` (fresh file DB, no application cache); the
OS cache is uncontrolled. `client_count` is 1, or 2 for `cold-hub-get`.

## Reporting

Record in each run summary:

- OS and kernel, CPU/hardware, available cores (`GOMAXPROCS=1` for the documented
  commands), Go version, runtime SQLite version, base SHA and tested SHA, fixture
  version and cache states.
- Application caches are controllable and state-encoded (`cold`, `warm`,
  `overlap-cold`); the OS page cache is uncontrolled and must be reported as such.
- Sample count, successes, failures by category, timeouts and missed acknowledgements
  separately from latency percentiles.
- Exclude `overlap-cold` from latency budgets because the controlled hold affects
  the timings. Report collector counts to check coalescing.
- Nearest-rank percentiles over sorted successful trials: rank `ceil(p * n)`, starting at
  rank 1. At `n = 20`, p50 is rank 10 and p95 is rank 19. Report the maximum separately.
  Report no percentiles when `n = 0`.
- Comparisons are diagnostics only:
  - cold hub p95 against 500 ms;
  - cold worktrees p95 against 500 ms;
  - warm PR p95 against 50 ms;
  - flag every POST at or beyond the 5 s deadline and every delivery miss.
- Keep raw samples and matched summaries in private local reports, not in this tracked
  document.

Reference environment at document authoring: Linux 7.0 x86_64, AMD EPYC-Genoa,
12 available cores, Go 1.26.12, SQLite 3.54.1 (modernc.org/sqlite v1.64.0). Base
revision: `7b94880a167a7e441940daf657bb645a9797fadf`. Tested revision: record
`git rev-parse HEAD` with every measurement run. Fixture version: 1 (corrected
pre-release protocol; use only this version as the control).

## Phase 4 browser replay protocol

1. Use a controlled fixture (synthetic project, hub events, usage data and local
   stubs) observed by one visible browser client with an isolated profile, then repeat
   with two independent visible clients with separate isolated profiles on the same
   fixture. Never point either client at a live user home, running database or real
   services.
2. Observe the Home view for five idle minutes. At 300 s start a build, at 330 s issue a
   question, at 360 s reply, at 390 s exit a pane without emitting an event, at 420 s
   disconnect, and at 450 s reconnect. Observe through 510 s.
3. Record for each observation:
   - actual event time and the time the correct DOM state appeared (card identities,
     counts, pending question targets and reply state);
   - browser network traces (requests, bytes, timing, route chunks) and per-minute
     deltas of SQL counters (queries/rows or read counters from the fixture database);
   - per-minute child process counts and server/browser CPU time, scoped strictly to
     the fixture processes.
4. Report each individual observation and its maximum. Do not infer visual latency from
   HTTP measurements alone.
5. Repeat the replay before and after the refresh change.

## Coverage matrix and gaps

| Behavior | Existing regression coverage | Gap / follow-up |
| --- | --- | --- |
| Empty default | `internal/httpapi/workflow_hub_test.go` `TestMissionHubSourceIsolation` (empty repos root, object map); `internal/db/workflows_hub_test.go` `TestHubMembershipHistoricalCap`; `src/lib/mission.test.ts` visibility show-by-criteria empty default; `src/components/mission/ProjectsColumn.test.tsx` hidden/auto-hidden defaults | No browser baseline of an actually empty account yet; phase 4 replay uses a populated fixture. |
| Pin | `internal/db/repos_test.go` `TestProjectPrefs`; `internal/httpapi/mission_prefs_test.go` `TestMissionPrefs`; `internal/httpapi/workflow_hub_test.go` `TestHubDataIsFreshAfterPreferenceWrite`; `src/lib/mission.test.ts` pinned precedence; `src/components/mission/ProjectsColumn.test.tsx`, `SessionCards.test.tsx` pin/project-scope/lone-session pin | No browser visual check; covered by model/component tests. |
| Archive | `internal/host/projects_test.go` frontmatter `archived` parse; `src/lib/mission.test.ts` archived-but-fresh visible / archived-and-stale excluded, pinned overrides archived/hidden | No Go HTTP fixture with an archived status.md routed through `/api/mission/hub`; model-only. |
| Hide | `internal/db/repos_test.go` `TestProjectPrefs`; `internal/httpapi/mission_prefs_test.go` `TestMissionPrefs`; `src/lib/mission.test.ts` visibility precedence; `src/components/mission/SessionCards.test.tsx` hide/resurface; `ProjectsColumn.test.tsx` hidden/auto-hidden counts and recovery | No browser persistence check across reload; phase 4 replay exercises a visible client. |
| Live tmux | `internal/db/workflows_hub_test.go` `TestHubNativeAgyCountSelection`, `TestHubPanesCapsuleQuestionAndTimelineFiltering`, `TestHubDropsOldCardWhenCodexTakesOverPane`, `TestPendingQuestionProjectsLocalOnlyFields`; `internal/httpapi/workflow_hub_test.go` `TestTmuxTargetCardAndTmux`, `TestTmuxTakeControlExactAndLegacy`, `TestHubCacheCoalescesLiveSources`, `TestHubLiveSourcesAreNotCachedForACanceledCaller`; `internal/host/tmux_test.go`; `src/components/sessions/Mosaic.test.tsx`, `ProjectCard.test.tsx`; new `TestBaselineReader`/`TestBaselineHTTP` (stubbed tmux) | HTTP baseline injects live panes; real tmux collection is not timed. No e2e browser assertion. |
| Bound Codex | `internal/db/workflows_hub_test.go` `TestHubDropsOldCardWhenCodexTakesOverPane`, `TestSessionSplitCrossProjectBinding`; `internal/httpapi/workflow_hub_test.go` `TestMissionHubCodexFailedAndTruncated`, `TestCodexRawTmuxTitlesAcrossHubTargetAndTakeControl`; `internal/workflow/codex_tmux_test.go` binding tests; `src/lib/mission.test.ts` native Codex sessions; `src/components/mission/SessionCards.test.tsx`, `ProjectCard.test.tsx` | No real Codex app-server in tests; snapshots are injected/stubbed. |
| Active runs | `internal/db/workflows_hub_test.go` `TestLoopSummaryRoundsAndApproved`, `TestSessionSplitCrossProjectBinding`; new `TestBaselineReader` active-run facts; `internal/httpapi/workflow_hub_test.go` `TestExecutionsRoute`; `src/lib/mission.test.ts` activeRun/activeRuns presentation; `src/lib/missionSessions.test.ts` unlinked/cross-project runs; `src/components/mission/ProjectCard.test.tsx`, `CancelPinning.test.tsx` | Measurement fixtures use synthetic events; dispatch worker lifecycle is outside the baseline workloads. |
| Absent/refused socket vs RPC error | `internal/workflow/codex_ws_test.go` `TestCollectCodexSnapshotQuietWhenDaemonStopped` (absent/refused socket is quiet) and `TestCollectCodexSnapshotFailsOnRealErrorsAndEmptySocketPath` (real handshake/RPC error fails); `internal/httpapi/workflow_hub_test.go` `TestMissionHubSourceIsolation`, `TestMissionHubCodexFailedAndTruncated`; `src/components/mission/ProjectsColumn.test.tsx`, `SessionCards.test.tsx` source warning vs failure | No real daemon/socket in the timed fixtures; loopback fakes only. Phase 4 does not require a live agent socket. |
| Loading | `src/lib/mission.test.ts` loading is not idle; `src/lib/missionSessions.test.ts` readiness; `src/components/mission/HomeCockpit.test.tsx` loading/failure/refetch transitions; `ProjectsColumn.test.tsx` skeleton readiness | No browser loading-latency baseline yet; phase 4 records DOM timestamps. |
| Optional PR delay | `src/components/mission/HomeCockpit.test.tsx` local cards/attention while PR query unresolved; `ProjectsColumn.test.tsx` pending PR readiness; `src/lib/mission.test.ts` readiness; `internal/httpapi/integrations_misc_test.go` `TestMissionPrsCache`, `TestMissionPrsDisabledQuiet`, `TestMissionPrsPerProjectIsolation`; `internal/integrations/github_test.go` parse/cache/isolation tests | HTTP baseline stubs return instantly, so provider PR delay is not timed; UI tests cover unresolved PR readiness only. |
| Recovery | `src/components/mission/HomeCockpit.test.tsx` initial failure exit skeleton and refetch-retry recovery; `ProjectsColumn.test.tsx` hidden/auto-hidden recovery; `src/app/tmux/page.test.tsx` access lifecycle hide/show/reconnect; `internal/httpapi/workflow_hub_test.go` source isolation; `internal/httpapi/host_test.go` `TestHostRoutesErrorContracts` | No timed browser reconnect measurement yet; phase 4 replay includes disconnect/reconnect at 420/450 s. |
| Gzip | `internal/httpapi/gzip_test.go` negotiation, compression, identity/304 Vary, bypasses, flush and handler wiring | HTTP baseline disables compression to measure raw application bytes; compressed transfer size and browser decode time are not in the baseline workloads. |
| Route splitting | `src/spa/App.test.tsx` route wiring, 404, lazy route error boundary; `internal/httpapi/spa_test.go` SPA index/assets/traversal/API isolation tests | No chunk-size or network-waterfall measurement in HTTP baseline; phase 4 browser traces capture route chunks and bytes. |

Frontend coverage runs through `pnpm exec tsc --noEmit` and `pnpm test` (Vitest); there
is no e2e/visual automation and no unattended visual sign-off. The uncovered items above
are candidates for resolution before phase closure: an archived HTTP fixture, a timed
PR-provider delay option, compressed-transfer/browser-decode collection and route-chunk
measurements in the phase 4 network traces.
