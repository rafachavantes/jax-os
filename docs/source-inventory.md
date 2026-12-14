# Source inventory

`scripts/source-inventory.mjs` turns a Git revision into a deterministic census of the
tracked source files: one JSON row per counted file with its path and physical line
count.

```sh
node scripts/source-inventory.mjs <revision>
```

The output is a single JSON array in Git tree order. Each row is
`{"path": "...", "physicalLines": 0}`. Files above any size threshold are still
reported; size is an observation, never an error. The command never reads the working
tree, so uncommitted edits cannot change the result.

## Counted scope

A tracked entry is counted when all of these hold:

- Git mode is `100644` or `100755` (regular files; symlinks, trees, and submodules are
  skipped).
- The path is not under `node_modules/`, `vendor/`, `dist/`, `build/`, `coverage/`,
  `.next/`, or `web/dist/` at the repository root.
- The path ends in `.go`, `.ts`, `.tsx`, `.mjs`, `.sh`, `.css`, `.html`, or `.sql`, or
  the blob is executable (mode `100755`).

Tests, HTML fixtures, pages, and migrations are counted. Generated provenance is not
inferred from comments: a tracked blob is counted by type, not by assumption.

## Physical line counting

- An empty blob has zero lines.
- Every LF byte counts as one line.
- A nonempty blob whose last byte is not LF counts one additional line.
- CRLF counts once, on the LF byte; CR does not add a line.
- Blank and comment-only lines count like any other line.

## Failure behavior

The command exits nonzero with empty stdout when the revision cannot be resolved, the
arguments are invalid, a tree entry cannot be decoded as UTF-8, Git reports a missing or
unexpected object, or a Git call exceeds its 64 MiB output limit. File contents are
never printed on failure.

## Tests

```sh
node --test scripts/source-inventory.test.mjs
```

The end-to-end test builds a private temporary Git repository with an isolated HOME, no
system Git configuration, a local author identity, and an empty hooks directory. It
commits a fixture, edits one file in the working tree, and asserts exact paths and
physical line counts from the commit. Further cases cover invalid arguments, an
unresolved revision, non-UTF-8 tree entry paths, and files with identical content.

## Example

```sh
$ node scripts/source-inventory.mjs HEAD
[{"path":".githooks/commit-msg","physicalLines":12},{"path":"a.css","physicalLines":1},{"path":"a.tsx","physicalLines":301}]
```

## Investigation procedure

1. Pick two revisions: the baseline and the revision being reviewed. Run the inventory
   on both and keep the two results separate; never merge deltas from different bases.
2. Compare the revision deltas (`git diff --name-status <baseline>..<revision>`) with
   the inventory. Treat a changed file as a possible invalidator of historical findings
   and re-read it from the pinned tree before reusing an old claim.
3. For each symbol named by a candidate decision, search the whole pinned tree, not
   only counted source files: `git grep -n -F -e '<symbol>' <revision> -- .`. Include
   tests, package scripts, CI workflows, installers, hooks, and embed directives.
4. Compare competing implementations by their contract: input scope, time source, read
   order, transaction boundaries, and error policy. An exact clone is a candidate; a
   near match needs a recorded example of different behavior.
5. Protect the counterexample first. If a caller depends on a different gate, scope, or
   failure mode, keep the implementations separate and record why.
6. Separate measured evidence from estimates. Name the consumer tests, the expected
   reduction, and one experiment per unresolved candidate. Never delete code during an
   inventory pass.
