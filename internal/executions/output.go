package executions

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

// OutputQuery identifies one run whose child.log should be inspected.
type OutputQuery struct {
	Project string
	RunID   string
}

// OutputDeps carries per-request dependencies for GetRunOutput.
type OutputDeps struct {
	ReposRoot      string
	DBReader       *db.DbReader
	Now            func() time.Time
	Realpath       func(string) (string, error)
	Budget         *InspectionBudget
	Tmux           func(context.Context) (string, error)
	Proc           ProcReader
	LauncherPath   string
	MaxScanBytes   int64
	CaptureHeadCap int64
	// GetRunStates is an optional test seam; defaults to
	// db.GetCurrentRunStates(ctx, DBReader, selectors).
	GetRunStates func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error)
}

// RunOutputResponse is the response payload for GET /api/executions/output.
type RunOutputResponse struct {
	Project           string           `json:"project"`
	RunID             string           `json:"runId"`
	RunKind           string           `json:"runKind"`
	Role              string           `json:"role"`
	Runtime           string           `json:"runtime,omitempty"`
	Model             string           `json:"model,omitempty"`
	Phase             string           `json:"phase,omitempty"`
	Branch            string           `json:"branch,omitempty"`
	Outcome           string           `json:"outcome"`
	Terminal          bool             `json:"terminal"`
	Running           bool             `json:"running"`
	WorkerObservation string           `json:"workerObservation,omitempty"`
	LiveCaptureCapped bool             `json:"liveCaptureCapped"`
	StartedAt         string           `json:"startedAt,omitempty"`
	FinishedAt        string           `json:"finishedAt,omitempty"`
	DurationMs        *int64           `json:"durationMs,omitempty"`
	LastOutputAt      string           `json:"lastOutputAt,omitempty"`
	OutputState       string           `json:"outputState"`
	Format            string           `json:"format"`
	CoverageHint      string           `json:"coverageHint"`
	FileBytes         int64            `json:"fileBytes"`
	ReadBytes         int64            `json:"readBytes"`
	TailTruncated     bool             `json:"tailTruncated"`
	EventsTruncated   bool             `json:"eventsTruncated"`
	TotalEventsParsed int              `json:"totalEventsParsed"`
	JaxflowOmitted    bool             `json:"jaxflowOmitted"`
	NonInteractive    bool             `json:"nonInteractive"`
	Warnings          []string         `json:"warnings,omitempty"`
	Summary           RunOutputSummary `json:"summary"`
	Events            []OutputEvent    `json:"events"`
}

// outputAfterStatHook is a test-only seam invoked right after the single
// file.Stat() snapshot in readChildLogBounded; nil in production.
var outputAfterStatHook func(string)

type childLogResult struct {
	OutputState       string
	Format            string
	FileBytes         int64
	ReadBytes         int64
	TailTruncated     bool
	LastOutputAt      string
	LiveCaptureCapped bool
	JaxflowOmitted    bool
	EventsTruncated   bool
	TotalEventsParsed int
	Summary           RunOutputSummary
	Events            []OutputEvent
}

func derefString(v *string) string {
	if v == nil {
		return ""
	}
	return *v
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func firstNonNilString(a, b *string) *string {
	if a != nil {
		return a
	}
	return b
}

func readManifestForOutput(controlRepo, project, runID string, canonicalize func(string) (string, error)) (*manifest, error) {
	raw, err := readBoundedFileInsideAllowMissing(controlRepo, []string{".local", "runs", runID, "manifest.json"}, diffMetaMaxBytes)
	if err != nil {
		switch {
		case errors.Is(err, os.ErrNotExist):
			return nil, errors.New("run-not-found")
		case errors.Is(err, errOutsideRoot), errors.Is(err, unix.ELOOP):
			return nil, errors.New("outside-allowlist")
		case errors.Is(err, errNotRegularFile), errors.Is(err, errNotDirectory), errors.Is(err, errFileTooLarge):
			return nil, errors.New("invalid-manifest")
		default:
			return nil, errors.New("output-read-failed")
		}
	}
	parsed := parseManifest(string(raw))
	if parsed == nil || parsed.RunID != runID || parsed.Project != project {
		return nil, errors.New("invalid-manifest")
	}
	canonRepo, err := canonicalize(parsed.Repo)
	if err != nil || canonRepo != controlRepo {
		return nil, errors.New("invalid-manifest")
	}
	return parsed, nil
}

func childLogSegments(runID string) []string {
	return []string{".local", "runs", runID, "child.log"}
}

func resolveChildLogPath(controlRepo, runID string) (string, string, error) {
	if controlRepo == "" {
		return "", "", errors.New("outside-allowlist")
	}
	cur := controlRepo
	segs := childLogSegments(runID)
	for i, seg := range segs {
		if seg == "" || seg == "." || seg == ".." || filepath.IsAbs(seg) {
			return "", "", errors.New("outside-allowlist")
		}
		cur = filepath.Join(cur, seg)
		if !containedPath(controlRepo, cur) {
			return "", "", errors.New("outside-allowlist")
		}
		fi, err := os.Lstat(cur)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return "", "missing", nil
			}
			return "", "", errors.New("output-read-failed")
		}
		if fi.Mode()&os.ModeSymlink != 0 {
			return "", "", errors.New("outside-allowlist")
		}
		if i < len(segs)-1 {
			if !fi.IsDir() {
				return "", "", errors.New("outside-allowlist")
			}
			continue
		}
		if !fi.Mode().IsRegular() {
			return "", "", errors.New("outside-allowlist")
		}
	}
	return cur, "", nil
}

func readChildLogBounded(controlRepo, runID string, running, terminal bool, maxScanBytes, captureHeadCap int64) (childLogResult, error) {
	if maxScanBytes <= 0 {
		maxScanBytes = outputMaxScanBytes
	}
	if captureHeadCap <= 0 {
		captureHeadCap = outputCaptureHeadCap
	}
	path, missing, err := resolveChildLogPath(controlRepo, runID)
	if err != nil {
		return childLogResult{}, err
	}
	if missing == "missing" {
		return childLogResult{OutputState: "missing", Format: "empty", Events: []OutputEvent{}}, nil
	}
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		switch {
		case errors.Is(err, unix.ELOOP):
			return childLogResult{}, errors.New("outside-allowlist")
		case errors.Is(err, unix.ENOENT):
			return childLogResult{OutputState: "missing", Format: "empty", Events: []OutputEvent{}}, nil
		default:
			return childLogResult{}, errors.New("output-read-failed")
		}
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	fi, err := file.Stat()
	if err != nil {
		return childLogResult{}, errors.New("output-read-failed")
	}
	if !fi.Mode().IsRegular() {
		return childLogResult{}, errors.New("outside-allowlist")
	}
	snapshotSize := fi.Size()
	snapshotMtime := fi.ModTime().UTC().Format(time.RFC3339)
	if outputAfterStatHook != nil {
		outputAfterStatHook(path)
	}
	if snapshotSize > maxScanBytes {
		return childLogResult{}, errors.New("output-read-failed")
	}
	if snapshotSize <= 0 {
		return childLogResult{
			OutputState: "empty", Format: "empty", FileBytes: 0, ReadBytes: 0,
			LastOutputAt: "", Events: []OutputEvent{},
		}, nil
	}
	return streamChildLog(io.LimitReader(file, snapshotSize), snapshotSize, snapshotMtime, running, terminal, captureHeadCap)
}

func trailingOverlap(s string) string {
	if len(s) <= outputOverflowOverlapBytes {
		return s
	}
	return s[len(s)-outputOverflowOverlapBytes:]
}

func streamChildLog(r io.Reader, snapshotSize int64, snapshotMtime string, running, terminal bool, captureHeadCap int64) (childLogResult, error) {
	parser := newOutputStreamParser(running)
	approxTailStart := int64(0)
	if snapshotSize > outputReadMaxBytes {
		approxTailStart = snapshotSize - outputReadMaxBytes
	}
	tailStartSet := approxTailStart == 0
	var tailStartOffset int64
	var totalRead int64
	var lastNewlineOffset int64 = -1
	var lineStartOffset int64
	var lineIndex int64
	lineBuf := make([]byte, 0, outputReadMaxBytes)
	inOverflow := false
	overflowOverlap := ""
	lastLineWasOverflow := false
	var lastOverflowLineIndex int64
	var lastOverflowSpanStart int64
	chunk := make([]byte, outputScanChunkBytes)

	feedSegment := func(seg []byte) {
		if !inOverflow {
			if int64(len(lineBuf))+int64(len(seg)) <= outputReadMaxBytes {
				lineBuf = append(lineBuf, seg...)
				return
			}
			lastOverflowLineIndex = lineIndex
			if parser.rawActive && parser.rawBucket == lineIndex/outputRawBucketLines {
				lastOverflowSpanStart = parser.rawSpanStart
			} else {
				lastOverflowSpanStart = lineIndex
			}
			lastLineWasOverflow = true
			parser.flushRaw()
			parser.pem.inPrivateKeyUncertain = true
			parser.pendingAssign = false
			inOverflow = true
			advancePEMOverflowChunk(string(lineBuf), 0, &parser.pem)
			overflowOverlap = trailingOverlap(string(lineBuf))
			lineBuf = lineBuf[:0]
			combined := overflowOverlap + string(seg)
			advancePEMOverflowChunk(combined, len(overflowOverlap), &parser.pem)
			overflowOverlap = trailingOverlap(combined)
			return
		}
		if len(seg) > 0 {
			combined := overflowOverlap + string(seg)
			advancePEMOverflowChunk(combined, len(overflowOverlap), &parser.pem)
			overflowOverlap = trailingOverlap(combined)
		}
	}

	for {
		n, readErr := r.Read(chunk)
		if n > 0 {
			data := chunk[:n]
			chunkStart := totalRead
			base := chunkStart
			for len(data) > 0 {
				idx := bytes.IndexByte(data, '\n')
				if idx < 0 {
					feedSegment(data)
					break
				}
				feedSegment(data[:idx])
				newlineOffset := base + int64(idx)
				if inOverflow {
					if endsWithOmissionMarker(overflowOverlap, running) {
						parser.jaxflowOmitted = true
					}
					inOverflow = false
					overflowOverlap = ""
					parser.rawActive = false
					parser.rawEmittedWithheld = false
					parser.pendingAssign = false
				} else {
					lastLineWasOverflow = false
					emit := tailStartSet && lineStartOffset >= tailStartOffset
					parser.processLine(string(lineBuf), lineStartOffset, lineIndex, emit)
					lineBuf = lineBuf[:0]
				}
				lineEndOffset := newlineOffset + 1
				lastNewlineOffset = newlineOffset
				lineIndex++
				lineStartOffset = lineEndOffset
				if !tailStartSet && lineEndOffset >= approxTailStart {
					tailStartSet = true
					tailStartOffset = lineEndOffset
				}
				data = data[idx+1:]
				base = lineEndOffset
			}
			totalRead += int64(n)
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) {
				return childLogResult{}, errors.New("output-read-failed")
			}
			break
		}
	}

	if totalRead == 0 {
		return childLogResult{
			OutputState: "empty", Format: "empty", FileBytes: 0, ReadBytes: 0,
			LastOutputAt: "", Events: []OutputEvent{},
		}, nil
	}
	if totalRead < snapshotSize {
		return childLogResult{}, errors.New("output-read-failed")
	}
	effectiveEnd := snapshotSize
	if !terminal {
		effectiveEnd = lastNewlineOffset + 1
	}
	if terminal && inOverflow && endsWithOmissionMarker(overflowOverlap, running) {
		parser.jaxflowOmitted = true
	}
	if terminal && !inOverflow && len(lineBuf) > 0 {
		lastLineWasOverflow = false
		emit := tailStartSet && lineStartOffset >= tailStartOffset
		parser.processLine(string(lineBuf), lineStartOffset, lineIndex, emit)
	}
	oversizedBucket := lineIndex / outputRawBucketLines
	oversizedSpanStart := lineIndex
	if lastLineWasOverflow {
		oversizedBucket = lastOverflowLineIndex / outputRawBucketLines
		oversizedSpanStart = lastOverflowSpanStart
	} else if parser.rawActive && parser.rawBucket == oversizedBucket {
		oversizedSpanStart = parser.rawSpanStart
	}
	parser.flushRaw()
	liveCaptureCapped := running && snapshotSize >= captureHeadCap
	if !terminal && effectiveEnd == 0 {
		return childLogResult{
			OutputState: "empty", Format: "empty", FileBytes: snapshotSize, ReadBytes: 0,
			TailTruncated: false, LastOutputAt: snapshotMtime, LiveCaptureCapped: liveCaptureCapped,
			JaxflowOmitted: parser.jaxflowOmitted, Events: []OutputEvent{},
		}, nil
	}
	if approxTailStart > 0 && effectiveEnd > 0 &&
		(effectiveEnd <= approxTailStart || !tailStartSet || tailStartOffset >= effectiveEnd) {
		return childLogResult{
			OutputState:       "present",
			Format:            "plain-text",
			FileBytes:         snapshotSize,
			ReadBytes:         0,
			TailTruncated:     true,
			LastOutputAt:      snapshotMtime,
			LiveCaptureCapped: liveCaptureCapped,
			JaxflowOmitted:    parser.jaxflowOmitted,
			TotalEventsParsed: 1,
			Events: []OutputEvent{{
				ID:   "raw-" + strconv.FormatInt(oversizedBucket, 10) + "-" + strconv.FormatInt(oversizedSpanStart, 10),
				Kind: "raw",
				Text: "[REDACTED: single line exceeds 2 MiB display window]",
			}},
		}, nil
	}
	return childLogResult{
		OutputState:       "present",
		Format:            parser.format("present"),
		FileBytes:         snapshotSize,
		ReadBytes:         effectiveEnd - tailStartOffset,
		TailTruncated:     tailStartOffset > 0,
		LastOutputAt:      snapshotMtime,
		LiveCaptureCapped: liveCaptureCapped,
		JaxflowOmitted:    parser.jaxflowOmitted,
		EventsTruncated:   parser.eventsTruncated,
		TotalEventsParsed: parser.totalEventsParsed,
		Summary:           parser.summary,
		Events:            parser.events(),
	}, nil
}

// GetRunOutput returns the redacted, structured, bounded output for one run.
func GetRunOutput(ctx context.Context, q OutputQuery, deps OutputDeps) (RunOutputResponse, error) {
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	maxScanBytes := deps.MaxScanBytes
	if maxScanBytes <= 0 {
		maxScanBytes = outputMaxScanBytes
	}
	captureHeadCap := deps.CaptureHeadCap
	if captureHeadCap <= 0 {
		captureHeadCap = outputCaptureHeadCap
	}

	if !projectLabelRe.MatchString(q.Project) || !core.RunIDRe.MatchString(q.RunID) {
		return RunOutputResponse{}, errors.New("invalid-params")
	}

	controlRepo, _, err := resolveControlRepo(q.Project, DiffDeps{
		ReposRoot: deps.ReposRoot,
		Now:       deps.Now,
		Realpath:  canonicalize,
		Budget:    deps.Budget,
	})
	if err != nil {
		return RunOutputResponse{}, err
	}

	parsedManifest, err := readManifestForOutput(controlRepo, q.Project, q.RunID, canonicalize)
	if err != nil {
		return RunOutputResponse{}, err
	}

	getRunStates := deps.GetRunStates
	if getRunStates == nil && deps.DBReader != nil {
		reader := deps.DBReader
		getRunStates = func(ctx context.Context, sels []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
			return db.GetCurrentRunStates(ctx, reader, sels)
		}
	}
	selectors := []db.ExecutionSelector{{Destination: q.Project, RunID: q.RunID}}

	warnings := make([]string, 0)
	var state db.CurrentExecutionState
	hasRow := false
	if getRunStates != nil {
		states, dbErr := getRunStates(ctx, selectors)
		if dbErr != nil {
			warnings = append(warnings, "status-unavailable")
		} else if len(states) == 1 && states[0].Row != nil {
			state = states[0]
			hasRow = true
		}
	}

	outcome := "unknown"
	terminal := false
	running := false
	workerObservation := ""
	var finishedAt string
	var durationMs *int64
	startedAt := derefString(parsedManifest.DispatchStart)
	runtimeName := derefString(parsedManifest.Runtime)
	modelName := derefString(parsedManifest.Model)
	phaseName := derefString(parsedManifest.Phase)

	if hasRow {
		row := state.Row
		outcome = row.Outcome
		terminal = row.Terminal
		startedAt = firstNonEmpty(derefString(row.AttemptStartedAt), derefString(row.FirstDispatchedAt), derefString(parsedManifest.DispatchStart))
		if row.FinishedAt != nil {
			finishedAt = *row.FinishedAt
		}
		durationMs = row.DurationMs
		runtimeName = firstNonEmpty(derefString(row.Runtime), derefString(parsedManifest.Runtime))
		modelName = firstNonEmpty(derefString(row.Model), derefString(parsedManifest.Model))
		phaseName = firstNonEmpty(derefString(row.Phase), derefString(parsedManifest.Phase))
	}

	if hasRow && !state.Row.Terminal {
		manifestPath := filepath.Join(controlRepo, ".local", "runs", q.RunID, "manifest.json")
		repo := controlRepo
		target := WorkerTarget{
			Destination:  q.Project,
			RunID:        q.RunID,
			StartEventID: state.StartEventID,
			StartTs:      firstNonNilString(state.AttemptStartedAt, parsedManifest.DispatchStart),
			Session:      firstNonNilString(state.AttemptSession, parsedManifest.Session),
			ManifestPath: &manifestPath,
			Repo:         &repo,
		}
		workerDeps := WorkerDeps{
			Tmux:         deps.Tmux,
			Proc:         deps.Proc,
			Realpath:     canonicalize,
			Now:          deps.Now,
			Budget:       deps.Budget,
			LauncherPath: deps.LauncherPath,
			Cache:        map[string]lastGoodEntry{},
		}
		obs := InspectWorkers(ctx, []WorkerTarget{target}, workerDeps)[WorkerKey(target)]
		switch obs.Status {
		case "no-worker-observed":
			recheckTerminal := false
			if getRunStates != nil {
				rechecked, recheckErr := getRunStates(ctx, selectors)
				if recheckErr == nil && len(rechecked) == 1 && rechecked[0].Row != nil && rechecked[0].Row.Terminal {
					state = rechecked[0]
					row := state.Row
					outcome = row.Outcome
					terminal = true
					startedAt = firstNonEmpty(derefString(row.AttemptStartedAt), derefString(row.FirstDispatchedAt), derefString(parsedManifest.DispatchStart))
					finishedAt = derefString(row.FinishedAt)
					durationMs = row.DurationMs
					runtimeName = firstNonEmpty(derefString(row.Runtime), derefString(parsedManifest.Runtime))
					modelName = firstNonEmpty(derefString(row.Model), derefString(parsedManifest.Model))
					phaseName = firstNonEmpty(derefString(row.Phase), derefString(parsedManifest.Phase))
					recheckTerminal = true
				}
			}
			if !recheckTerminal {
				workerObservation = "no-worker-observed"
				running = false
				warnings = append(warnings, "worker-not-observed")
			}
		case "observed", "awaiting-confirmation":
			workerObservation = obs.Status
			running = true
		default:
			workerObservation = "unknown"
			running = false
			warnings = append(warnings, "worker-status-unconfirmed")
		}
	}

	childLog, err := readChildLogBounded(controlRepo, q.RunID, running, terminal, maxScanBytes, captureHeadCap)
	if err != nil {
		return RunOutputResponse{}, err
	}

	resp := RunOutputResponse{
		Project:           q.Project,
		RunID:             q.RunID,
		RunKind:           parsedManifest.Kind,
		Role:              parsedManifest.Role,
		Runtime:           runtimeName,
		Model:             modelName,
		Phase:             phaseName,
		Branch:            derefString(parsedManifest.Branch),
		Outcome:           outcome,
		Terminal:          terminal,
		Running:           running,
		WorkerObservation: workerObservation,
		LiveCaptureCapped: childLog.LiveCaptureCapped,
		StartedAt:         startedAt,
		FinishedAt:        finishedAt,
		DurationMs:        durationMs,
		LastOutputAt:      childLog.LastOutputAt,
		OutputState:       childLog.OutputState,
		Format:            childLog.Format,
		CoverageHint:      coverageHintFor(runtimeName, parsedManifest.Role),
		FileBytes:         childLog.FileBytes,
		ReadBytes:         childLog.ReadBytes,
		TailTruncated:     childLog.TailTruncated,
		EventsTruncated:   childLog.EventsTruncated,
		TotalEventsParsed: childLog.TotalEventsParsed,
		JaxflowOmitted:    childLog.JaxflowOmitted,
		NonInteractive:    true,
		Warnings:          warnings,
		Summary:           childLog.Summary,
		Events:            childLog.Events,
	}
	if resp.Events == nil {
		resp.Events = []OutputEvent{}
	}
	applyBodyBudget(resp.Events, outputTotalBodyBudgetBytes)
	if err := enforceOutputWireCeiling(&resp); err != nil {
		return RunOutputResponse{}, err
	}
	return resp, nil
}

func encodedOutputSize(resp RunOutputResponse) (int, error) {
	encoded, err := json.Marshal(core.OkEnvelope(resp))
	if err != nil {
		return 0, errors.New("output-read-failed")
	}
	return len(encoded), nil
}

func stripEventDetail(ev *OutputEvent) {
	ev.Input = ""
	ev.Output = ""
	ev.Text = ""
	ev.Truncated = false
	ev.DetailOmitted = true
}

func enforceOutputWireCeiling(resp *RunOutputResponse) error {
	size, err := encodedOutputSize(*resp)
	if err != nil {
		return err
	}
	if size <= outputMaxResponseJSONBytes {
		return nil
	}

	// Stage 1: strip oldest-first body detail using exact O(N) per-event encoded deltas.
	// Stripping a tiny body can increase encoded size (adding "detailOmitted":true),
	// so the prefix size curve is not strictly monotonic; scanning all prefixes in O(N)
	// finds the exact smallest oldest-first prefix that fits within the ceiling.
	strippable := make([]int, 0, len(resp.Events))
	deltas := make([]int, 0, len(resp.Events))
	for i := range resp.Events {
		ev := resp.Events[i]
		if ev.Input == "" && ev.Output == "" && ev.Text == "" {
			continue
		}
		origBytes, err := json.Marshal(ev)
		if err != nil {
			return errors.New("output-read-failed")
		}
		stripped := ev
		stripEventDetail(&stripped)
		strippedBytes, err := json.Marshal(stripped)
		if err != nil {
			return errors.New("output-read-failed")
		}
		strippable = append(strippable, i)
		deltas = append(deltas, len(strippedBytes)-len(origBytes))
	}
	if len(strippable) > 0 {
		runningSize := size
		bestPrefix := -1
		for j, d := range deltas {
			runningSize += d
			if runningSize <= outputMaxResponseJSONBytes {
				bestPrefix = j + 1
				break
			}
		}
		if bestPrefix > 0 {
			for j := 0; j < bestPrefix; j++ {
				stripEventDetail(&resp.Events[strippable[j]])
			}
			size, err = encodedOutputSize(*resp)
			if err != nil {
				return err
			}
			if size <= outputMaxResponseJSONBytes {
				return nil
			}
		}
		// No oldest-first prefix fit: strip every event whose detail reduces encoded size
		// before falling through to Stage 2 eviction.
		for j, idx := range strippable {
			if deltas[j] < 0 {
				stripEventDetail(&resp.Events[idx])
			}
		}
		size, err = encodedOutputSize(*resp)
		if err != nil {
			return err
		}
		if size <= outputMaxResponseJSONBytes {
			return nil
		}
	}

	// Stage 2: evict oldest events in O(log N) marshals (strictly monotonic).
	if len(resp.Events) > 0 {
		origEvents := resp.Events
		var probeErr error
		evictCount := sort.Search(len(origEvents)+1, func(k int) bool {
			if k == 0 {
				return false
			}
			if probeErr != nil {
				return true
			}
			probe := *resp
			probe.Events = origEvents[k:]
			probe.EventsTruncated = true
			n, err := encodedOutputSize(probe)
			if err != nil {
				probeErr = err
				return true
			}
			return n <= outputMaxResponseJSONBytes
		})
		if probeErr != nil {
			return probeErr
		}
		if evictCount > len(origEvents) {
			evictCount = len(origEvents)
		}
		resp.Events = origEvents[evictCount:]
		resp.EventsTruncated = true
	}

	finalSize, err := encodedOutputSize(*resp)
	if err != nil || finalSize > outputMaxResponseJSONBytes {
		return errors.New("output-read-failed")
	}
	return nil
}
