# Results

Evidence, one question per file. **Purpose:** say what was measured, how, and
what it means; nothing else. Current state lives in `HANDOFF.md`, open work in
`CHECKLIST.md`, published numbers in `BENCHMARKS.md` - do not duplicate them here.

Naming: `<TOPIC>-<YYYY-MM-DD>.md` (`GDN-CHUNK-PORT-2026-12-13.md`,
`DEPTH-VS-STOCK-2026-12-13.md`). A file keeps the numbers it measured, the
command that produced them, and the verdict; if a later measurement overturns
it, append a dated `## Correction` block rather than editing the original.

No index or "current iteration" section: that went stale every week. Find files
by date or by the topic name in `CHECKLIST.md`/`HANDOFF.md` that links them.
Superseded files are **deleted**; git history keeps them (recover with
`git log --diff-filter=D --name-only` then `git show <sha>^:<path>`).
