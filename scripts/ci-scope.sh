#!/usr/bin/env bash
set -euo pipefail

null_mode=0
if [ "$#" -gt 1 ]; then
  echo "usage: ci-scope.sh [--null]" >&2
  exit 2
elif [ "$#" -eq 1 ]; then
  if [ "$1" = "--null" ]; then
    null_mode=1
  else
    echo "usage: ci-scope.sh [--null]" >&2
    exit 2
  fi
fi

docs=false
frontend=false
go=false
count=0

mark_full() {
  docs=true
  frontend=true
  go=true
}

classify_path() {
  local path="$1"

  # Path safety check: empty, absolute, . or .. segment, or backslash -> full CI
  case "$path" in
    ""|/*|.|./*|*/.|*/./*|..|../*|*/..|*/../*|*\\*)
      mark_full
      return
      ;;
  esac

  # Compiler-discovered file extension precedence (before directory-only rules)
  case "$path" in
    */go.mod|*/go.sum)
      mark_full
      return
      ;;
    *.go)
      case "$path" in
        internal/webassets/*)
          mark_full
          return
          ;;
        cmd/*|internal/*|workflow/*)
          ;;
        *)
          mark_full
          return
          ;;
      esac
      ;;
    *.ts|*.tsx|*.mts|*.cts)
      case "$path" in
        src/*)
          ;;
        *)
          mark_full
          return
          ;;
      esac
      ;;
    *.json)
      case "$path" in
        src/*|messages/*)
          ;;
        *)
          mark_full
          return
          ;;
      esac
      ;;
  esac

  # Directory / allowlist lane classification
  case "$path" in
    src/ci-scope.test.ts|internal/webassets/*)
      mark_full
      ;;
    README.md|INSTALL.md|CONTRIBUTING.md|SECURITY.md|CODE_OF_CONDUCT.md|CHANGELOG.md|LICENSE|.env.example|docs/*.md|docs/screenshots/*.png|docs/screenshots/*.jpg|docs/screenshots/*.jpeg|docs/screenshots/*.webp|.github/ISSUE_TEMPLATE/*.md|.github/PULL_REQUEST_TEMPLATE.md)
      docs=true
      ;;
    src/*|messages/*|public/*)
      frontend=true
      ;;
    cmd/*|internal/*|scripts/install.sh)
      go=true
      ;;
    workflow/*)
      go=true
      docs=true
      ;;
    *)
      mark_full
      ;;
  esac
}

if [ "$null_mode" -eq 1 ]; then
  path=""
  while IFS= read -r -d '' path; do
    count=$((count + 1))
    classify_path "$path"
  done
  # Non-empty unterminated trailing record in --null mode -> fail-closed full CI
  if [ -n "$path" ]; then
    count=$((count + 1))
    mark_full
  fi
else
  while IFS= read -r path || [ -n "$path" ]; do
    count=$((count + 1))
    classify_path "$path"
  done
fi

if [ "$count" -eq 0 ]; then
  mark_full
fi

printf 'docs=%s\nfrontend=%s\ngo=%s\n' "$docs" "$frontend" "$go"
