#!/bin/sh
set -eu

fail() {
  printf 'verify: FAILED: %s\n' "$*" >&2
  exit 1
}

printf '%s\n' "verify: gofmt -l cmd internal workflow"
unformatted=$(gofmt -l cmd internal workflow) || fail "gofmt failed"
if [ -n "$unformatted" ]; then
  printf '%s\n' "$unformatted" >&2
  fail "unformatted Go files listed above"
fi

printf '%s\n' "verify: golangci-lint version"
version=$(golangci-lint version --short) || fail "golangci-lint version check failed; required version 2.15.0"
if [ "$version" != "2.15.0" ]; then
  fail "golangci-lint version $version does not match required version 2.15.0"
fi

printf '%s\n' "verify: golangci-lint run ./..."
golangci-lint run ./... || fail "golangci-lint run failed"

printf '%s\n' "verify: go vet ./..."
go vet ./... || fail "go vet failed"

printf '%s\n' "verify: go test -race ./..."
go test -race ./... || fail "go test -race failed"

printf '%s\n' "verify: pnpm exec tsc --noEmit"
pnpm exec tsc --noEmit || fail "typecheck failed"

printf '%s\n' "verify: pnpm test"
pnpm test || fail "frontend tests failed"

printf '%s\n' "verify: OK"
