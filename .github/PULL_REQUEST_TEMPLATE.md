## Checklist

- [ ] Local checks pass: `pnpm exec tsc --noEmit`, `pnpm test`, `pnpm build:web:embed`, `go test -race ./...`, `go test -tags embedweb -race ./cmd/jaxos`, `CGO_ENABLED=0 go build -tags embedweb ./cmd/jaxos`
- [ ] Docs updated if this changes behavior
- [ ] No `Co-Authored-By` trailer in any commit of this branch
