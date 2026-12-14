package httpapi

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

const (
	baselineDeliveryFixtureVersion = 1
	baselineDeliveryTrials         = 20
	baselineDeliveryItems          = 5000
	baselineWebhookSecret          = "s3cret"
)

type traceContextKey struct{}

type traceEvent struct {
	Name string
	At   time.Time
}

type writeTrace struct {
	mu          sync.Mutex
	events      []traceEvent
	holdOn      string
	holdReady   chan struct{}
	holdRelease chan struct{}
	holdOnce    sync.Once
	releaseOnce sync.Once
	waitOn      string
	waitSeen    chan struct{}
	waitOnce    sync.Once
}

func newWriteTrace() *writeTrace {
	return &writeTrace{
		holdReady:   make(chan struct{}),
		holdRelease: make(chan struct{}),
		waitSeen:    make(chan struct{}),
	}
}

func (r *writeTrace) record(name string) {
	now := time.Now()
	r.mu.Lock()
	r.events = append(r.events, traceEvent{Name: name, At: now})
	hold := r.holdOn != "" && r.holdOn == name
	wait := r.waitOn != "" && r.waitOn == name
	r.mu.Unlock()
	if wait {
		r.waitOnce.Do(func() { close(r.waitSeen) })
	}
	if hold {
		r.holdOnce.Do(func() { close(r.holdReady) })
		<-r.holdRelease
	}
}

func (r *writeTrace) release() {
	r.releaseOnce.Do(func() { close(r.holdRelease) })
}

func (r *writeTrace) snapshot() []traceEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]traceEvent, len(r.events))
	copy(out, r.events)
	return out
}

func (r *writeTrace) eventAt(name string) (time.Time, bool) {
	return eventAt(r.snapshot(), name)
}

func withTrace(ctx context.Context, rec *writeTrace) context.Context {
	return context.WithValue(ctx, traceContextKey{}, rec)
}

func dispatchWriteTrace(ctx context.Context, name string) {
	rec, _ := ctx.Value(traceContextKey{}).(*writeTrace)
	if rec != nil {
		rec.record(name)
	}
}

func splitWrites(events []traceEvent) [][]traceEvent {
	var txs [][]traceEvent
	for _, ev := range events {
		if ev.Name == "before-lock" || len(txs) == 0 {
			txs = append(txs, nil)
		}
		txs[len(txs)-1] = append(txs[len(txs)-1], ev)
	}
	return txs
}

func verifyWriteTraceOrder(events []traceEvent) error {
	if len(events) != 4 {
		return fmt.Errorf("unexpected write trace length")
	}
	last := events[3].Name
	if last != "committed" && last != "rolled-back" {
		return fmt.Errorf("unexpected write trace completion")
	}
	if events[0].Name != "before-lock" || events[1].Name != "after-lock" || events[2].Name != "before-begin" {
		return fmt.Errorf("unexpected write trace order")
	}
	return nil
}

func eventAt(events []traceEvent, name string) (time.Time, bool) {
	for _, ev := range events {
		if ev.Name == name {
			return ev.At, true
		}
	}
	return time.Time{}, false
}

func lastWriteCompletion(events []traceEvent) (time.Time, bool) {
	for i := len(events) - 1; i >= 0; i-- {
		if events[i].Name == "committed" || events[i].Name == "rolled-back" {
			return events[i].At, true
		}
	}
	return time.Time{}, false
}

func txTiming(events []traceEvent) (int64, int64, bool) {
	beforeLock, ok1 := eventAt(events, "before-lock")
	afterLock, ok2 := eventAt(events, "after-lock")
	beforeBegin, ok3 := eventAt(events, "before-begin")
	done, ok4 := lastWriteCompletion(events)
	if !ok1 || !ok2 || !ok3 || !ok4 {
		return 0, 0, false
	}
	return afterLock.Sub(beforeLock).Microseconds(), done.Sub(beforeBegin).Microseconds(), true
}

func writeDuration(events []traceEvent) (int64, bool) {
	beforeLock, ok1 := eventAt(events, "before-lock")
	done, ok2 := lastWriteCompletion(events)
	if !ok1 || !ok2 {
		return 0, false
	}
	return done.Sub(beforeLock).Microseconds(), true
}

type deliverySample struct {
	Condition       string `json:"condition"`
	Trial           int    `json:"trial"`
	FixtureVersion  int    `json:"fixture_version"`
	DurationUS      int64  `json:"duration_us"`
	Success         bool   `json:"success"`
	FailureCategory string `json:"failure_category,omitempty"`
	CacheState      string `json:"cache_state"`
	ClientCount     int    `json:"client_count"`

	SetupHoldUS   *int64 `json:"setup_hold_us,omitempty"`
	WaitUS        *int64 `json:"wait_us,omitempty"`
	TxUS          *int64 `json:"tx_us,omitempty"`
	SecondWriteUS *int64 `json:"second_write_us,omitempty"`
	ForwardUS     *int64 `json:"forward_us,omitempty"`
	GetUS         *int64 `json:"get_us,omitempty"`
	GetOK         *bool  `json:"get_ok,omitempty"`
	OverlapUS     *int64 `json:"overlap_us,omitempty"`

	Ack           bool   `json:"acknowledged"`
	TimedOut      bool   `json:"timed_out"`
	Unconfirmed   bool   `json:"unconfirmed,omitempty"`
	Persisted     bool   `json:"persisted"`
	FinalDelivery string `json:"final_delivery,omitempty"`
	Forwarded     bool   `json:"forwarded"`
	ForwardCount  int    `json:"forward_count,omitempty"`
	Writes        int    `json:"writes,omitempty"`
	EventRows     int    `json:"event_rows,omitempty"`
	Status        int    `json:"status,omitempty"`
	BodyBytes     int    `json:"body_bytes,omitempty"`
	AckID         *int64 `json:"ack_id,omitempty"`
}

type timedCall struct {
	res        httpResult
	start, end time.Time
}

func performTimedRequest(ctx context.Context, client *http.Client, method, target, body string, headers map[string]string) timedCall {
	start := time.Now()
	res := timedRequest(ctx, client, method, target, body, headers)
	return timedCall{res: res, start: start, end: time.Now()}
}

func deliveryHeaders(serverURL string) map[string]string {
	return map[string]string{
		"Content-Type":   "application/json",
		"Sec-Fetch-Site": "same-origin",
		"Origin":         serverURL,
	}
}

func deliveryHandler(env *testEnv, trace *writeTrace) http.Handler {
	base := env.srv.Handler()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if trace != nil && r.Method == http.MethodPost && r.URL.Path == "/api/workflow/events" {
			r = r.WithContext(withTrace(r.Context(), trace))
		}
		base.ServeHTTP(w, r)
	})
}

func newDeliveryServer(t *testing.T, handler http.Handler) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	if !strings.HasPrefix(server.URL, "http://127.0.0.1:") {
		t.Fatalf("test server is not loopback: %s", server.URL)
	}
	return server
}

func newDeliveryClient(t *testing.T) *http.Client {
	t.Helper()
	client := newLoopbackClient()
	t.Cleanup(client.CloseIdleConnections)
	return client
}

func newDeliveryEnv(t *testing.T, mutate func(*Options), items int) (*testEnv, string) {
	t.Helper()
	env, dbPath := newFileTestEnv(t, mutate)
	if items > 0 {
		if err := seedUsageItems(env, items); err != nil {
			t.Fatal(err)
		}
	}
	return env, dbPath
}

func writeBaselineProject(t *testing.T, env *testEnv) {
	t.Helper()
	root := filepath.Join(env.userHome, "repos")
	writeProjectStatus(t, root, "proj")
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q}`, root))
}

func reviewerStartBody(trial int) string {
	return fmt.Sprintf(`{"project":"proj","run_id":"%012x","role":"reviewer","type":"run-started","source":"deterministic","emitter":"wrapper","payload":{"phase":"p1","runtime":"claude","kind":"diff","target":"feat/example","caller":"codex","caller_session":"s","model":"m","effort":"high","session":"sess","repo":"repo","builder_run_id":"aaaaaaaaaaaa"}}`, trial+1)
}

func seedUsageItems(env *testEnv, count int) error {
	if count <= 0 {
		return fmt.Errorf("invalid usage item count")
	}
	items := make([]db.NativeUsageItem, 0, count)
	appendItem := func(index int, day time.Time) {
		day = time.Date(day.Year(), day.Month(), day.Day(), 0, 0, 0, 0, time.UTC)
		input := int64(1)
		output := int64(0)
		items = append(items, db.NativeUsageItem{
			Harness: "claude", ItemID: fmt.Sprintf("item-%05d", index), SessionID: "baseline-session",
			Provenance: "lead", Agent: "Claude Code",
			Ts: day.Unix(), UpdatedTs: day.Unix(), Day: day.Format("2006-01-02"),
			AllInput: 1, AllOutput: 0,
			Details: db.NativeItemDetails{Input: &input, Output: &output},
		})
	}
	if count == 2 {
		appendItem(0, env.now.AddDate(0, 0, -2))
		appendItem(1, env.now)
	} else {
		for i := 0; i < count; i++ {
			appendItem(i, env.now.AddDate(0, 0, -(i%60)))
		}
	}
	result, err := db.ApplyFileBatch(context.Background(), env.handle.Writer(), db.FileBatch{
		Checkpoint: db.NativeFileCheckpoint{Source: "claude", Identity: "baseline-seed"},
		Items:      items,
		Now:        env.now.Unix(),
	})
	if err != nil {
		return fmt.Errorf("seed usage items: %w", err)
	}
	if result.Inserted != int64(count) {
		return fmt.Errorf("seeded %d items, want %d", result.Inserted, count)
	}
	changed, err := db.UpdateUsageProjectGroup(context.Background(), env.handle.Writer(), db.UnresolvedGroup{
		Harness: "claude", SessionID: "baseline-session",
	}, "proj")
	if err != nil {
		return fmt.Errorf("assign usage project: %w", err)
	}
	if changed != int64(count) {
		return fmt.Errorf("assigned project to %d items, want %d", changed, count)
	}
	return nil
}

func readOnlyDSN(path string) string {
	return (&url.URL{Scheme: "file", Path: path, RawQuery: "mode=ro"}).String()
}

func openReadOnly(dbPath string) (*sql.DB, error) {
	conn, err := sql.Open("sqlite", readOnlyDSN(dbPath))
	if err != nil {
		return nil, err
	}
	conn.SetMaxOpenConns(1)
	return conn, nil
}

type storedEventRow struct {
	ID          int64
	RunID       sql.NullString
	Project     string
	Type        string
	Delivery    string
	ForwardedAt sql.NullString
}

func readFreshWorkflowEvents(dbPath string) ([]storedEventRow, error) {
	conn, err := openReadOnly(dbPath)
	if err != nil {
		return nil, err
	}
	defer func() { _ = conn.Close() }()
	rows, err := conn.QueryContext(context.Background(),
		"SELECT id, run_id, project, type, delivery, forwarded_at FROM workflow_events ORDER BY id")
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	out := make([]storedEventRow, 0)
	for rows.Next() {
		var row storedEventRow
		if err := rows.Scan(&row.ID, &row.RunID, &row.Project, &row.Type, &row.Delivery, &row.ForwardedAt); err != nil {
			return nil, err
		}
		out = append(out, row)
	}
	return out, rows.Err()
}

func isTimeoutError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func isOKResponse(res httpResult) bool {
	if res.err != nil || res.status != http.StatusOK {
		return false
	}
	var body map[string]any
	if err := json.Unmarshal(res.body, &body); err != nil {
		return false
	}
	return body["ok"] == true
}

func intervalOverlapMicros(aStart, aEnd, bStart, bEnd time.Time) int64 {
	start := aStart
	if bStart.After(start) {
		start = bStart
	}
	end := aEnd
	if bEnd.Before(end) {
		end = bEnd
	}
	if !end.After(start) {
		return 0
	}
	return end.Sub(start).Microseconds()
}

type postBody struct {
	ok        bool
	forwarded bool
	hasID     bool
	id        int64
	delivery  string
}

type postResponse struct {
	latency     time.Duration
	status      int
	bytes       int
	err         error
	timedOut    bool
	validStatus bool
	decodeErr   bool
	body        postBody
}

func parsePostResponse(res httpResult) postResponse {
	out := postResponse{latency: res.latency, status: res.status, bytes: len(res.body), err: res.err}
	if res.err != nil {
		out.timedOut = isTimeoutError(res.err)
		return out
	}
	if res.status < 200 || res.status >= 300 {
		return out
	}
	out.validStatus = true
	var body struct {
		OK        *bool `json:"ok"`
		Forwarded *bool `json:"forwarded"`
		Data      *struct {
			ID       *float64 `json:"id"`
			Delivery *string  `json:"delivery"`
		} `json:"data"`
	}
	if err := json.Unmarshal(res.body, &body); err != nil {
		out.decodeErr = true
		return out
	}
	out.body.ok = body.OK != nil && *body.OK
	if body.Forwarded != nil {
		out.body.forwarded = *body.Forwarded
	}
	if body.Data != nil {
		if body.Data.ID != nil {
			out.body.hasID = true
			out.body.id = int64(*body.Data.ID)
		}
		if body.Data.Delivery != nil {
			out.body.delivery = *body.Data.Delivery
		}
	}
	return out
}

type deliveryOutcome struct {
	category      string
	success       bool
	ack           bool
	unconfirmed   bool
	timedOut      bool
	persisted     bool
	finalDelivery string
	forwarded     bool
	ackID         *int64
	eventRows     int
	writes        int
}

func classifyDelivery(
	response postResponse,
	rows []storedEventRow,
	readErr error,
	txs [][]traceEvent,
	expectWrites int,
	expectRunID, expectType, expectDelivery string,
	expectForward bool,
) deliveryOutcome {
	out := deliveryOutcome{
		timedOut:  response.timedOut,
		forwarded: response.body.forwarded,
		eventRows: len(rows),
		writes:    len(txs),
	}
	if response.validStatus && !response.decodeErr && response.body.ok && response.body.hasID {
		id := response.body.id
		out.ackID = &id
	}
	var row storedEventRow
	matched := 0
	if readErr == nil {
		for _, candidate := range rows {
			if candidate.Project != "proj" || candidate.Type != expectType {
				continue
			}
			if expectRunID != "" && (!candidate.RunID.Valid || candidate.RunID.String != expectRunID) {
				continue
			}
			matched++
			row = candidate
		}
	}
	persisted := readErr == nil && matched == 1 && len(rows) == 1
	if persisted {
		out.persisted = true
		out.finalDelivery = row.Delivery
		out.ack = response.validStatus && !response.decodeErr && response.body.ok && response.body.hasID && response.body.id == row.ID
	}
	traceErr := len(txs) != expectWrites
	for _, tx := range txs {
		if err := verifyWriteTraceOrder(tx); err != nil {
			traceErr = true
		}
	}
	switch {
	case readErr != nil:
		out.category = "persistence_read_error"
	case len(rows) == 0:
		out.category = "not_persisted"
	case matched == 0:
		out.category = "foreign_event"
	case !persisted:
		out.category = "persistence_mismatch"
	case response.err != nil:
		if response.timedOut {
			out.category = "timeout"
		} else {
			out.category = "unconfirmed"
		}
	case !response.validStatus:
		out.category = "http_status"
	case response.decodeErr:
		out.category = "decode_error"
	case !response.body.ok:
		out.category = "not_ok"
	case !response.body.hasID:
		out.category = "missing_id"
	case response.body.id != row.ID:
		out.category = "id_mismatch"
	case expectForward && !response.body.forwarded:
		out.category = "failed_forward"
	case response.body.delivery != "" && response.body.delivery != row.Delivery:
		out.category = "persistence_mismatch"
	case row.Delivery != expectDelivery:
		out.category = "persistence_mismatch"
	case expectDelivery == "delivered" && !row.ForwardedAt.Valid:
		out.category = "persistence_mismatch"
	case expectDelivery != "delivered" && row.ForwardedAt.Valid:
		out.category = "persistence_mismatch"
	case traceErr:
		out.category = "invalid_order"
	}
	out.unconfirmed = !out.ack
	out.success = out.category == "" && out.ack && persisted && out.finalDelivery == expectDelivery && (!expectForward || out.forwarded)
	return out
}

func settleDelivery(sample *deliverySample, res httpResult, dbPath, expectRunID, expectType, expectDelivery string, trace *writeTrace, expectWrites int, expectForward bool) {
	response := parsePostResponse(res)
	sample.DurationUS = response.latency.Microseconds()
	sample.Status = response.status
	sample.BodyBytes = response.bytes
	rows, readErr := readFreshWorkflowEvents(dbPath)
	txs := splitWrites(trace.snapshot())
	if len(txs) > 0 {
		if waitUS, txUS, ok := txTiming(txs[0]); ok {
			sample.WaitUS = &waitUS
			sample.TxUS = &txUS
		}
	}
	if len(txs) > 1 {
		if secondUS, ok := writeDuration(txs[1]); ok {
			sample.SecondWriteUS = &secondUS
		}
	}
	outcome := classifyDelivery(response, rows, readErr, txs, expectWrites, expectRunID, expectType, expectDelivery, expectForward)
	sample.FailureCategory = outcome.category
	sample.Success = outcome.success
	sample.Ack = outcome.ack
	sample.TimedOut = outcome.timedOut
	sample.Unconfirmed = outcome.unconfirmed
	sample.Persisted = outcome.persisted
	sample.FinalDelivery = outcome.finalDelivery
	sample.Forwarded = outcome.forwarded
	sample.AckID = outcome.ackID
	sample.EventRows = outcome.eventRows
	sample.Writes = outcome.writes
}

func failDelivery(sample *deliverySample, category string) {
	sample.Success = false
	if sample.FailureCategory == "" {
		sample.FailureCategory = category
	}
}

func traceWithOrder(names ...string) *writeTrace {
	trace := newWriteTrace()
	for _, name := range names {
		trace.record(name)
	}
	return trace
}

func validDeliveryTrace() *writeTrace {
	return traceWithOrder("before-lock", "after-lock", "before-begin", "committed")
}

func jsonHTTPResult(status int, body string) httpResult {
	return httpResult{latency: 25 * time.Microsecond, status: status, body: []byte(body)}
}

func insertStoredEvent(t *testing.T, env *testEnv, project, runID, eventType string) int64 {
	t.Helper()
	event := core.IngressEvent{
		Project: project, Role: "reviewer", Type: eventType,
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{},
	}
	if runID != "" {
		value := runID
		event.RunID = &value
	}
	row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), event, false, false, env.now)
	if err != nil {
		t.Fatal(err)
	}
	return row.ID
}

type webhookReceiver struct {
	server       *httptest.Server
	delay        time.Duration
	entered      chan struct{}
	release      chan struct{}
	enterOnce    sync.Once
	releaseOnce  sync.Once
	forwards     atomic.Int64
	mu           sync.Mutex
	signatureErr error
}

func newWebhookReceiver(t *testing.T, delay time.Duration, hold bool) *webhookReceiver {
	t.Helper()
	receiver := &webhookReceiver{delay: delay}
	if hold {
		receiver.entered = make(chan struct{})
		receiver.release = make(chan struct{})
	}
	receiver.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if r.Header.Get("X-Hub-Signature-256") != workflow.SignBody(body, baselineWebhookSecret) {
			receiver.mu.Lock()
			receiver.signatureErr = errors.New("bad webhook signature")
			receiver.mu.Unlock()
		}
		receiver.forwards.Add(1)
		if receiver.entered != nil {
			receiver.enterOnce.Do(func() { close(receiver.entered) })
			<-receiver.release
		}
		if receiver.delay > 0 {
			time.Sleep(receiver.delay)
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	t.Cleanup(receiver.server.Close)
	if hold {
		t.Cleanup(receiver.unlock)
	}
	if !strings.HasPrefix(receiver.server.URL, "http://127.0.0.1:") {
		t.Fatalf("webhook receiver is not loopback: %s", receiver.server.URL)
	}
	return receiver
}

func (r *webhookReceiver) unlock() {
	r.releaseOnce.Do(func() {
		if r.release != nil {
			close(r.release)
		}
	})
}

func (r *webhookReceiver) releaseNow() { r.unlock() }

func (r *webhookReceiver) signatureError() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.signatureErr
}

type forwardTransport struct {
	base   http.RoundTripper
	mu     sync.Mutex
	starts []time.Time
	ends   []time.Time
}

func newForwardTransport() *forwardTransport {
	return &forwardTransport{base: &http.Transport{Proxy: nil, DisableCompression: true}}
}

func (t *forwardTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	start := time.Now()
	t.mu.Lock()
	t.starts = append(t.starts, start)
	t.mu.Unlock()
	resp, err := t.base.RoundTrip(req)
	end := time.Now()
	t.mu.Lock()
	t.ends = append(t.ends, end)
	t.mu.Unlock()
	return resp, err
}

func (t *forwardTransport) snapshot() (int, time.Time, time.Time) {
	t.mu.Lock()
	defer t.mu.Unlock()
	count := len(t.starts)
	var firstStart, firstEnd time.Time
	if count > 0 {
		firstStart = t.starts[0]
	}
	if len(t.ends) > 0 {
		firstEnd = t.ends[0]
	}
	return count, firstStart, firstEnd
}

func webhookOptions(targetURL string, transport *forwardTransport) func(*Options) {
	return func(opts *Options) {
		opts.WorkflowWebhookClient = &http.Client{Transport: transport}
		opts.LookupEnv = func(key string) (string, bool) {
			switch key {
			case "NOTIFICATION_WEBHOOK_URL":
				return targetURL, true
			case "NOTIFICATION_WEBHOOK_SECRET":
				return baselineWebhookSecret, true
			}
			return "", false
		}
	}
}

func verifyMaintenanceOrder(condition string, maintRec, postRec *writeTrace, releaseTime time.Time) error {
	maintEvents := maintRec.snapshot()
	postEvents := postRec.snapshot()
	postBeforeLock, ok1 := eventAt(postEvents, "before-lock")
	postAfterLock, ok2 := eventAt(postEvents, "after-lock")
	if !ok1 || !ok2 {
		return fmt.Errorf("missing post lock events")
	}
	if releaseTime.Before(postBeforeLock) {
		return fmt.Errorf("maintenance released before post reached writer")
	}
	switch condition {
	case "full-refresh":
		if err := verifyWriteTraceOrder(maintEvents); err != nil {
			return err
		}
		maintLocked, _ := eventAt(maintEvents, "after-lock")
		maintCommitted, ok := eventAt(maintEvents, "committed")
		if !ok {
			return fmt.Errorf("missing maintenance commit")
		}
		if !maintLocked.Before(postBeforeLock) || !postBeforeLock.Before(maintCommitted) || !maintCommitted.Before(postAfterLock) {
			return fmt.Errorf("maintenance ordering mismatch")
		}
	case "backup":
		if len(maintEvents) != 1 || maintEvents[0].Name != "backup-locked" {
			return fmt.Errorf("unexpected backup trace")
		}
		if !maintEvents[0].At.Before(postBeforeLock) {
			return fmt.Errorf("backup did not hold before post")
		}
		if postAfterLock.Before(releaseTime) {
			return fmt.Errorf("post acquired lock before maintenance release")
		}
	}
	return nil
}

func runReviewerStartTrial(t *testing.T, condition string, trial int) (deliverySample, error) {
	t.Helper()
	sample := deliverySample{
		Condition: condition, Trial: trial, FixtureVersion: baselineDeliveryFixtureVersion,
		CacheState: "cold", ClientCount: 1,
	}
	env, dbPath := newDeliveryEnv(t, nil, baselineDeliveryItems)
	writeBaselineProject(t, env)

	postRec := newWriteTrace()
	var maintRec *writeTrace
	var maintenanceDone chan error
	var holdEvent string
	var startMaint func(context.Context) error
	env.handle.Writer().TraceWrite = dispatchWriteTrace
	if condition != "idle" {
		maintRec = newWriteTrace()
		switch condition {
		case "full-refresh":
			holdEvent = "after-lock"
			startMaint = func(ctx context.Context) error {
				return db.RefreshUsageRollups(ctx, env.handle.Writer(), env.now.Unix())
			}
		case "backup":
			holdEvent = "backup-locked"
			startMaint = func(ctx context.Context) error {
				return db.BackupDatabaseDaily(ctx, env.handle.Writer(), dbPath, env.now)
			}
		default:
			return sample, fmt.Errorf("unknown reviewer-start condition")
		}
		maintRec.holdOn = holdEvent
		defer maintRec.release()
		postRec.waitOn = "before-lock"
		maintenanceDone = make(chan error, 1)
		go func() {
			maintenanceDone <- startMaint(withTrace(context.Background(), maintRec))
		}()
		if _, ok := waitFor(maintRec.holdReady, baselineWaitTimeout); !ok {
			maintRec.release()
			if err, ok := waitFor(maintenanceDone, baselineWaitTimeout); ok && err != nil {
				return sample, fmt.Errorf("maintenance did not reach lock: %w", err)
			}
			return sample, fmt.Errorf("maintenance did not reach lock")
		}
	}
	server := newDeliveryServer(t, deliveryHandler(env, postRec))
	client := newDeliveryClient(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var res httpResult
	releaseTime := time.Time{}
	if maintRec == nil {
		call := performTimedRequest(ctx, client, http.MethodPost, server.URL+"/api/workflow/events", reviewerStartBody(trial), deliveryHeaders(server.URL))
		res = call.res
	} else {
		postCh := make(chan timedCall, 1)
		go func() {
			postCh <- performTimedRequest(withTrace(ctx, postRec), client, http.MethodPost,
				server.URL+"/api/workflow/events", reviewerStartBody(trial), deliveryHeaders(server.URL))
		}()
		if _, ok := waitFor(postRec.waitSeen, baselineWaitTimeout); !ok {
			cancel()
			maintRec.release()
			_, _ = waitFor(postCh, baselineWaitTimeout)
			_, _ = waitFor(maintenanceDone, baselineWaitTimeout)
			return sample, fmt.Errorf("post did not reach writer")
		}
		holdAt, ok := maintRec.eventAt(holdEvent)
		if !ok {
			cancel()
			maintRec.release()
			_, _ = waitFor(postCh, baselineWaitTimeout)
			_, _ = waitFor(maintenanceDone, baselineWaitTimeout)
			return sample, fmt.Errorf("missing maintenance hold timestamp")
		}
		releaseTime = time.Now()
		holdUS := releaseTime.Sub(holdAt).Microseconds()
		sample.SetupHoldUS = &holdUS
		maintRec.release()
		call, ok := waitFor(postCh, baselineWaitTimeout)
		if !ok {
			cancel()
			_, _ = waitFor(maintenanceDone, baselineWaitTimeout)
			return sample, fmt.Errorf("post did not settle")
		}
		res = call.res
		if err, ok := waitFor(maintenanceDone, baselineWaitTimeout); !ok {
			return sample, fmt.Errorf("maintenance did not settle")
		} else if err != nil {
			return sample, fmt.Errorf("maintenance failed")
		}
	}
	server.Close()
	if maintRec != nil {
		if err := verifyMaintenanceOrder(condition, maintRec, postRec, releaseTime); err != nil {
			failDelivery(&sample, "ordering_mismatch")
		}
	}
	runID := fmt.Sprintf("%012x", trial+1)
	settleDelivery(&sample, res, dbPath, runID, "run-started", "local", postRec, 1, false)
	return sample, nil
}

func runColdHubGetTrial(t *testing.T, trial int) (deliverySample, error) {
	t.Helper()
	sample := deliverySample{
		Condition: "cold-hub-get", Trial: trial, FixtureVersion: baselineDeliveryFixtureVersion,
		CacheState: "cold", ClientCount: 2,
	}
	hold := newCollectorHold("tmux-panes")
	unlock := hold.unlock()
	defer unlock()
	env, dbPath := newDeliveryEnv(t, func(opts *Options) {
		opts.WorkflowTmuxPanes = func(ctx context.Context) ([]host.LivePane, error) {
			hold.hit(ctx, "tmux-panes")
			return []host.LivePane{}, nil
		}
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowCodexPresent = func() bool { return false }
	}, baselineDeliveryItems)
	writeBaselineProject(t, env)
	postRec := newWriteTrace()
	postRec.waitOn = "before-begin"
	env.handle.Writer().TraceWrite = dispatchWriteTrace
	server := newDeliveryServer(t, deliveryHandler(env, postRec))
	postClient := newDeliveryClient(t)
	getClient := newDeliveryClient(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	getCh := make(chan timedCall, 1)
	go func() {
		getCh <- performTimedRequest(ctx, getClient, http.MethodGet, server.URL+"/api/mission/hub", "", nil)
	}()
	if _, ok := waitFor(hold.entered, baselineWaitTimeout); !ok {
		cancel()
		unlock()
		_, _ = waitFor(getCh, baselineWaitTimeout)
		return sample, fmt.Errorf("cold hub collector did not start")
	}
	postCh := make(chan timedCall, 1)
	go func() {
		postCh <- performTimedRequest(withTrace(ctx, postRec), postClient, http.MethodPost,
			server.URL+"/api/workflow/events", reviewerStartBody(trial), deliveryHeaders(server.URL))
	}()
	if _, ok := waitFor(postRec.waitSeen, baselineWaitTimeout); !ok {
		cancel()
		unlock()
		_, _ = waitFor(postCh, baselineWaitTimeout)
		_, _ = waitFor(getCh, baselineWaitTimeout)
		return sample, fmt.Errorf("post did not reach writer")
	}
	unlock()
	getCall, okGet := waitFor(getCh, baselineWaitTimeout)
	postCall, okPost := waitFor(postCh, baselineWaitTimeout)
	if !okGet || !okPost {
		cancel()
		return sample, fmt.Errorf("overlapping requests did not settle")
	}
	server.Close()
	getOK := isOKResponse(getCall.res)
	sample.GetOK = &getOK
	getUS := getCall.res.latency.Microseconds()
	sample.GetUS = &getUS
	overlap := intervalOverlapMicros(getCall.start, getCall.end, postCall.start, postCall.end)
	sample.OverlapUS = &overlap
	runID := fmt.Sprintf("%012x", trial+1)
	settleDelivery(&sample, postCall.res, dbPath, runID, "run-started", "local", postRec, 1, false)
	if !getOK {
		failDelivery(&sample, "get_failed")
	}
	return sample, nil
}

func runWebhookTrial(t *testing.T, trial int) (deliverySample, error) {
	t.Helper()
	sample := deliverySample{
		Condition: "webhook-forward", Trial: trial, FixtureVersion: baselineDeliveryFixtureVersion,
		CacheState: "cold", ClientCount: 1,
	}
	receiver := newWebhookReceiver(t, 250*time.Millisecond, false)
	transport := newForwardTransport()
	env, dbPath := newDeliveryEnv(t, webhookOptions(receiver.server.URL, transport), baselineDeliveryItems)
	enableWorkflowSettings(t, env)
	postRec := newWriteTrace()
	env.handle.Writer().TraceWrite = dispatchWriteTrace
	server := newDeliveryServer(t, deliveryHandler(env, postRec))
	client := newDeliveryClient(t)
	body := questionJSON(fmt.Sprintf("tu-%012x", trial+1), "%1")
	call := performTimedRequest(context.Background(), client, http.MethodPost, server.URL+"/api/workflow/events", body, deliveryHeaders(server.URL))
	server.Close()
	settleDelivery(&sample, call.res, dbPath, "", "question", "delivered", postRec, 2, true)
	count, forwardStart, forwardEnd := transport.snapshot()
	sample.ForwardCount = count
	if count > 0 && !forwardStart.IsZero() && !forwardEnd.IsZero() {
		forwardUS := forwardEnd.Sub(forwardStart).Microseconds()
		sample.ForwardUS = &forwardUS
	}
	if count != 1 {
		failDelivery(&sample, "forward_count")
	}
	if receiver.forwards.Load() != 1 {
		failDelivery(&sample, "forward_count")
	}
	if receiver.signatureError() != nil {
		failDelivery(&sample, "signature")
	}
	if count == 1 {
		txs := splitWrites(postRec.snapshot())
		if len(txs) != 2 {
			failDelivery(&sample, "invalid_order")
		} else if insertCommitted, ok1 := eventAt(txs[0], "committed"); !ok1 {
			failDelivery(&sample, "invalid_order")
		} else if markBeforeLock, ok2 := eventAt(txs[1], "before-lock"); !ok2 || !insertCommitted.Before(forwardStart) || !forwardEnd.Before(markBeforeLock) {
			failDelivery(&sample, "invalid_order")
		}
	}
	return sample, nil
}

func runDeliveryTrial(t *testing.T, condition string, trial int) (deliverySample, error) {
	switch condition {
	case "idle", "full-refresh", "backup":
		return runReviewerStartTrial(t, condition, trial)
	case "cold-hub-get":
		return runColdHubGetTrial(t, trial)
	case "webhook-forward":
		return runWebhookTrial(t, trial)
	}
	return deliverySample{}, fmt.Errorf("unknown delivery condition")
}

func openFixtureReadOnly(t *testing.T, dbPath string) *sql.DB {
	t.Helper()
	conn, err := openReadOnly(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return conn
}

func TestFixtureDelivery(t *testing.T) {
	t.Run("rollups and backup", func(t *testing.T) {
		env, dbPath := newDeliveryEnv(t, nil, 2)
		if _, err := os.Stat(dbPath + ".bak"); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("backup must start absent: %v", err)
		}
		readDB := openFixtureReadOnly(t, dbPath)
		var stateCount int
		if err := readDB.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM native_usage_rollup_state").Scan(&stateCount); err != nil {
			t.Fatal(err)
		}
		if stateCount != 0 {
			t.Fatalf("refresh marker present before refresh: %d", stateCount)
		}
		if err := db.RefreshUsageRollups(context.Background(), env.handle.Writer(), env.now.Unix()); err != nil {
			t.Fatal(err)
		}
		oldDay := env.now.AddDate(0, 0, -2).Format("2006-01-02")
		recentDay := env.now.Format("2006-01-02")
		rows, err := readDB.QueryContext(context.Background(),
			"SELECT day, project, items, all_input, all_output FROM native_usage_days ORDER BY day")
		if err != nil {
			t.Fatal(err)
		}
		type rollupRow struct {
			day, project   string
			items, in, out int64
		}
		got := make(map[string]rollupRow)
		for rows.Next() {
			var row rollupRow
			if err := rows.Scan(&row.day, &row.project, &row.items, &row.in, &row.out); err != nil {
				t.Fatal(err)
			}
			got[row.day] = row
		}
		if err := rows.Err(); err != nil {
			t.Fatal(err)
		}
		_ = rows.Close()
		if len(got) != 2 {
			t.Fatalf("rollup days = %v", got)
		}
		for _, day := range []string{oldDay, recentDay} {
			row, ok := got[day]
			if !ok || row.project != "proj" || row.items != 1 || row.in != 1 || row.out != 0 {
				t.Fatalf("rollup %s = %+v", day, row)
			}
		}
		var fullRefreshDay sql.NullString
		if err := readDB.QueryRowContext(context.Background(),
			"SELECT full_refresh_day FROM native_usage_rollup_state WHERE id = 1").Scan(&fullRefreshDay); err != nil {
			t.Fatal(err)
		}
		if !fullRefreshDay.Valid || fullRefreshDay.String != recentDay {
			t.Fatalf("full refresh day = %+v, want %s", fullRefreshDay, recentDay)
		}

		rec := newWriteTrace()
		env.handle.Writer().TraceWrite = dispatchWriteTrace
		if err := db.BackupDatabaseDaily(withTrace(context.Background(), rec), env.handle.Writer(), dbPath, env.now); err != nil {
			t.Fatal(err)
		}
		events := rec.snapshot()
		if len(events) != 1 || events[0].Name != "backup-locked" {
			t.Fatalf("backup trace = %+v", events)
		}
		bakPath := dbPath + ".bak"
		info, err := os.Stat(bakPath)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0o600 || info.Size() == 0 {
			t.Fatalf("backup mode=%o size=%d", info.Mode().Perm(), info.Size())
		}
		backupDB := openFixtureReadOnly(t, bakPath)
		var items int
		if err := backupDB.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM native_usage_items").Scan(&items); err != nil {
			t.Fatal(err)
		}
		if items != 2 {
			t.Fatalf("backup items = %d, want 2", items)
		}
		matches, err := filepath.Glob(filepath.Join(filepath.Dir(dbPath), ".jaxos-bak-*"))
		if err != nil || len(matches) != 0 {
			t.Fatalf("staging dirs left behind: %v, %v", matches, err)
		}
	})

	t.Run("local insert and rollback trace", func(t *testing.T) {
		env, dbPath := newDeliveryEnv(t, nil, 2)
		rec := newWriteTrace()
		env.handle.Writer().TraceWrite = dispatchWriteTrace
		server := newDeliveryServer(t, deliveryHandler(env, rec))
		client := newDeliveryClient(t)
		runID := fmt.Sprintf("%012x", 1)
		call := performTimedRequest(context.Background(), client, http.MethodPost,
			server.URL+"/api/workflow/events", reviewerStartBody(0), deliveryHeaders(server.URL))
		server.Close()
		sample := deliverySample{
			Condition: "fixture-local", FixtureVersion: baselineDeliveryFixtureVersion,
			CacheState: "cold", ClientCount: 1,
		}
		settleDelivery(&sample, call.res, dbPath, runID, "run-started", "local", rec, 1, false)
		if !sample.Success || !sample.Ack || !sample.Persisted || sample.EventRows != 1 || sample.FinalDelivery != "local" || sample.Forwarded {
			t.Fatalf("local delivery sample = %+v", sample)
		}
		txs := splitWrites(rec.snapshot())
		if len(txs) != 1 || verifyWriteTraceOrder(txs[0]) != nil {
			t.Fatalf("local write trace = %+v", txs)
		}
		names := make([]string, len(txs[0]))
		for i, ev := range txs[0] {
			names[i] = ev.Name
		}
		if strings.Join(names, ",") != "before-lock,after-lock,before-begin,committed" {
			t.Fatalf("local write trace order = %v", names)
		}

		rollbackRec := newWriteTrace()
		if err := env.handle.Writer().WriteTx(withTrace(context.Background(), rollbackRec), func(*db.Tx) error {
			return errors.New("rollback")
		}); err == nil {
			t.Fatal("expected rollback error")
		}
		rollbackEvents := rollbackRec.snapshot()
		rollbackNames := make([]string, len(rollbackEvents))
		for i, ev := range rollbackEvents {
			rollbackNames[i] = ev.Name
		}
		if strings.Join(rollbackNames, ",") != "before-lock,after-lock,before-begin,rolled-back" {
			t.Fatalf("rollback trace order = %v", rollbackNames)
		}
		rows, err := readFreshWorkflowEvents(dbPath)
		if err != nil || len(rows) != 1 {
			t.Fatalf("rows after rollback = %d, %v", len(rows), err)
		}
	})

	t.Run("lost acknowledgement", func(t *testing.T) {
		env, dbPath := newDeliveryEnv(t, nil, 2)
		rec := newWriteTrace()
		env.handle.Writer().TraceWrite = dispatchWriteTrace
		reached := make(chan struct{})
		base := deliveryHandler(env, rec)
		server := newDeliveryServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost && r.URL.Path == "/api/workflow/events" {
				rw := &withholdingResponseWriter{ResponseWriter: w, request: r, reached: reached}
				base.ServeHTTP(rw, r)
				return
			}
			base.ServeHTTP(w, r)
		}))
		client := newDeliveryClient(t)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		callCh := make(chan timedCall, 1)
		runID := fmt.Sprintf("%012x", 1)
		go func() {
			callCh <- performTimedRequest(ctx, client, http.MethodPost,
				server.URL+"/api/workflow/events", reviewerStartBody(0), deliveryHeaders(server.URL))
		}()
		if _, ok := waitFor(reached, baselineWaitTimeout); !ok {
			t.Fatal("handler never committed a response")
		}
		cancel()
		call, ok := waitFor(callCh, baselineWaitTimeout)
		if !ok {
			t.Fatal("post did not settle")
		}
		if call.res.err == nil {
			t.Fatal("expected cancelled client response")
		}
		server.Close()
		sample := deliverySample{
			Condition: "fixture-lost-ack", FixtureVersion: baselineDeliveryFixtureVersion,
			CacheState: "cold", ClientCount: 1,
		}
		settleDelivery(&sample, call.res, dbPath, runID, "run-started", "local", rec, 1, false)
		if sample.Success || sample.Ack || !sample.Unconfirmed || !sample.Persisted || sample.EventRows != 1 || sample.FinalDelivery != "local" || sample.FailureCategory != "unconfirmed" {
			t.Fatalf("lost ack sample = %+v", sample)
		}
		rows, err := readFreshWorkflowEvents(dbPath)
		if err != nil || len(rows) != 1 || rows[0].Delivery != "local" || rows[0].ForwardedAt.Valid {
			t.Fatalf("persisted rows after lost ack = %+v, %v", rows, err)
		}
	})

	t.Run("forward held receiver", func(t *testing.T) {
		receiver := newWebhookReceiver(t, 0, true)
		defer receiver.unlock()
		transport := newForwardTransport()
		env, dbPath := newDeliveryEnv(t, webhookOptions(receiver.server.URL, transport), 2)
		enableWorkflowSettings(t, env)
		rec := newWriteTrace()
		env.handle.Writer().TraceWrite = dispatchWriteTrace
		server := newDeliveryServer(t, deliveryHandler(env, rec))
		client := newDeliveryClient(t)
		callCh := make(chan timedCall, 1)
		body := questionJSON("tu-fixture", "%1")
		go func() {
			callCh <- performTimedRequest(context.Background(), client, http.MethodPost,
				server.URL+"/api/workflow/events", body, deliveryHeaders(server.URL))
		}()
		if _, ok := waitFor(receiver.entered, baselineWaitTimeout); !ok {
			t.Fatal("receiver was never called")
		}
		txsWhileHeld := splitWrites(rec.snapshot())
		if len(txsWhileHeld) != 1 || verifyWriteTraceOrder(txsWhileHeld[0]) != nil {
			t.Fatalf("insert trace while forwarding held = %+v", txsWhileHeld)
		}
		insertCommitted, ok := eventAt(txsWhileHeld[0], "committed")
		if !ok {
			t.Fatal("insert did not commit before forwarding")
		}
		count, forwardStart, forwardEnd := transport.snapshot()
		if count != 1 || forwardStart.IsZero() || !forwardEnd.IsZero() {
			t.Fatalf("in-flight forward = count %d start %v end %v", count, forwardStart, forwardEnd)
		}
		if !insertCommitted.Before(forwardStart) {
			t.Fatal("insert did not commit before forwarding")
		}
		pendingRows, err := readFreshWorkflowEvents(dbPath)
		if err != nil || len(pendingRows) != 1 || pendingRows[0].Delivery != "pending" || pendingRows[0].ForwardedAt.Valid {
			t.Fatalf("pending rows while forwarding = %+v, %v", pendingRows, err)
		}
		receiver.releaseNow()
		call, ok := waitFor(callCh, baselineWaitTimeout)
		if !ok {
			t.Fatal("post did not settle")
		}
		server.Close()
		sample := deliverySample{
			Condition: "fixture-forward", FixtureVersion: baselineDeliveryFixtureVersion,
			CacheState: "cold", ClientCount: 1,
		}
		settleDelivery(&sample, call.res, dbPath, "", "question", "delivered", rec, 2, true)
		count, _, forwardEnd = transport.snapshot()
		sample.ForwardCount = count
		if count != 1 || receiver.forwards.Load() != 1 || !sample.Success || sample.EventRows != 1 || sample.FinalDelivery != "delivered" {
			t.Fatalf("forward sample = %+v travel=%d receiver=%d", sample, count, receiver.forwards.Load())
		}
		if receiver.signatureError() != nil {
			t.Fatal(receiver.signatureError())
		}
		txs := splitWrites(rec.snapshot())
		if len(txs) != 2 || verifyWriteTraceOrder(txs[0]) != nil || verifyWriteTraceOrder(txs[1]) != nil {
			t.Fatalf("forward writes = %+v", txs)
		}
		markBeforeLock, ok := eventAt(txs[1], "before-lock")
		if !ok || !forwardEnd.Before(markBeforeLock) {
			t.Fatalf("delivered mark did not follow forwarding: end=%v mark=%v", forwardEnd, markBeforeLock)
		}
		finalRows, err := readFreshWorkflowEvents(dbPath)
		if err != nil || len(finalRows) != 1 || finalRows[0].Delivery != "delivered" || !finalRows[0].ForwardedAt.Valid {
			t.Fatalf("final rows = %+v, %v", finalRows, err)
		}
	})

	t.Run("outcome classification", func(t *testing.T) {
		const runID = "aaaaaaaaaaaa"
		type expectation struct {
			ack           bool
			persisted     bool
			finalDelivery string
			category      string
		}
		newSample := func(name string) deliverySample {
			return deliverySample{
				Condition: name, FixtureVersion: baselineDeliveryFixtureVersion,
				CacheState: "cold", ClientCount: 1,
			}
		}
		cases := []struct {
			name string
			run  func(t *testing.T) deliverySample
			want expectation
		}{
			{
				name: "matching local row missing response id",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					insertStoredEvent(t, env, "proj", runID, "run-started")
					sample := newSample("missing-response-id")
					res := jsonHTTPResult(http.StatusOK, `{"ok":true,"forwarded":false,"data":{"delivery":"local"}}`)
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, true, "local", "missing_id"},
			},
			{
				name: "matching local row wrong response id",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					id := insertStoredEvent(t, env, "proj", runID, "run-started")
					sample := newSample("wrong-response-id")
					res := jsonHTTPResult(http.StatusOK, fmt.Sprintf(`{"ok":true,"forwarded":false,"data":{"id":%d,"delivery":"local"}}`, id+1))
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, true, "local", "id_mismatch"},
			},
			{
				name: "response lost after local commit before deadline",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					insertStoredEvent(t, env, "proj", runID, "run-started")
					sample := newSample("lost-response")
					res := httpResult{latency: 25 * time.Microsecond, err: errors.New("response lost before deadline")}
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, true, "local", "unconfirmed"},
			},
			{
				name: "client deadline after local commit",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					insertStoredEvent(t, env, "proj", runID, "run-started")
					sample := newSample("client-deadline")
					res := httpResult{latency: 5 * time.Second, err: context.DeadlineExceeded}
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, true, "local", "timeout"},
			},
			{
				name: "no persisted local row",
				run: func(t *testing.T) deliverySample {
					_, dbPath := newDeliveryEnv(t, nil, 0)
					sample := newSample("no-persisted-row")
					res := jsonHTTPResult(http.StatusOK, `{"ok":true,"forwarded":false,"data":{"id":1,"delivery":"local"}}`)
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, false, "", "not_persisted"},
			},
			{
				name: "foreign event only",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					id := insertStoredEvent(t, env, "foreign", runID, "run-started")
					sample := newSample("foreign-event")
					res := jsonHTTPResult(http.StatusOK, fmt.Sprintf(`{"ok":true,"forwarded":false,"data":{"id":%d,"delivery":"local"}}`, id))
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", validDeliveryTrace(), 1, false)
					return sample
				},
				want: expectation{false, false, "", "foreign_event"},
			},
			{
				name: "local row with invalid write order",
				run: func(t *testing.T) deliverySample {
					env, dbPath := newDeliveryEnv(t, nil, 0)
					id := insertStoredEvent(t, env, "proj", runID, "run-started")
					sample := newSample("invalid-order")
					res := jsonHTTPResult(http.StatusOK, fmt.Sprintf(`{"ok":true,"forwarded":false,"data":{"id":%d,"delivery":"local"}}`, id))
					trace := traceWithOrder("before-lock", "after-lock", "committed", "before-begin")
					settleDelivery(&sample, res, dbPath, runID, "run-started", "local", trace, 1, false)
					return sample
				},
				want: expectation{true, true, "local", "invalid_order"},
			},
			{
				name: "local row persisted with failed forward",
				run: func(t *testing.T) deliverySample {
					failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						w.WriteHeader(http.StatusInternalServerError)
					}))
					t.Cleanup(failing.Close)
					env, dbPath := newDeliveryEnv(t, webhookOptions(failing.URL, newForwardTransport()), 0)
					enableWorkflowSettings(t, env)
					rec := newWriteTrace()
					env.handle.Writer().TraceWrite = dispatchWriteTrace
					server := newDeliveryServer(t, deliveryHandler(env, rec))
					client := newDeliveryClient(t)
					call := performTimedRequest(context.Background(), client, http.MethodPost,
						server.URL+"/api/workflow/events", questionJSON("tu-failed", "%1"), deliveryHeaders(server.URL))
					server.Close()
					sample := newSample("failed-forward")
					settleDelivery(&sample, call.res, dbPath, "", "question", "delivered", rec, 1, true)
					return sample
				},
				want: expectation{true, true, "pending", "failed_forward"},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				sample := tc.run(t)
				got := expectation{sample.Ack, sample.Persisted, sample.FinalDelivery, sample.FailureCategory}
				if got != tc.want {
					t.Fatalf("outcome = %+v, want %+v (sample %+v)", got, tc.want, sample)
				}
				if sample.Success {
					t.Fatalf("failure case reported success: %+v", sample)
				}
				switch tc.want.category {
				case "timeout":
					if !sample.TimedOut {
						t.Fatalf("timeout did not set timed_out: %+v", sample)
					}
				case "unconfirmed":
					if sample.TimedOut {
						t.Fatalf("unconfirmed marked timed_out: %+v", sample)
					}
				}
			})
		}
	})
}

type withholdingResponseWriter struct {
	http.ResponseWriter
	request *http.Request
	reached chan struct{}
	once    sync.Once
}

func (w *withholdingResponseWriter) markReached() {
	w.once.Do(func() { close(w.reached) })
}

func (w *withholdingResponseWriter) WriteHeader(int) {
	w.markReached()
	<-w.request.Context().Done()
}

func (w *withholdingResponseWriter) Write(p []byte) (int, error) {
	w.markReached()
	<-w.request.Context().Done()
	return 0, w.request.Context().Err()
}

func TestBaselineDelivery(t *testing.T) {
	if os.Getenv("JAXOS_BASELINE") != "1" {
		t.Skip("set JAXOS_BASELINE=1 to run baseline delivery workloads")
	}
	conditions := []string{"idle", "full-refresh", "backup", "cold-hub-get", "webhook-forward"}
	for _, condition := range conditions {
		t.Run(condition, func(t *testing.T) {
			runBaselineTrials(t, baselineDeliveryTrials, func(t *testing.T, trial int) (deliverySample, error) {
				return runDeliveryTrial(t, condition, trial)
			})
		})
	}
}
