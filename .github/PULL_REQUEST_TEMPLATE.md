## Checklist

- [ ] Local checks pass: `pnpm exec tsc --noEmit`, `pnpm test`, `pnpm build:web:embed`, `gofmt -l cmd internal workflow`, `go vet ./...`, `go test -race ./...`, `go test -tags embedweb -race ./cmd/jaxos`, `golangci-lint run`, `CGO_ENABLED=0 go build -tags embedweb ./cmd/jaxos`, `govulncheck ./...`
- [ ] Docs updated if this changes behavior
- [ ] No `Co-Authored-By` trailer in any commit of this branch
