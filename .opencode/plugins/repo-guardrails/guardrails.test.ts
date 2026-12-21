import test from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import {
  addChecklistItem,
  checklistRead,
  parseChecklistData,
  removeChecklistItem,
  renderChecklist,
  serializeChecklistData,
  slugify,
  updateChecklistItem,
} from "./checklist.ts"
import { findCommitRefMentions, validateCommitMessage } from "./commit-gate.ts"
import { inspectShellCommand } from "./shell-guard.ts"
import { issueViewArgs, prViewArgs, searchArgs, validateRepo } from "./github.ts"

const source = () => readFileSync(new URL("../../../bench/checklist.json", import.meta.url), "utf8")

test("bench/checklist.json validates and renders deterministically", () => {
  const data = parseChecklistData(source())
  assert.equal(data.schema, 1)
  assert.ok(data.items.length >= 10)
  const first = renderChecklist(data)
  const second = renderChecklist(parseChecklistData(serializeChecklistData(data)))
  assert.equal(first, second)
  assert.match(first, /GENERATED from bench\/checklist\.json/)
  assert.match(first, /Scratchpad of open work only|## Active/)
  assert.match(first, /- \[ \] \*\*.*\*\*\n  - \*\*Priority:\*\* `high`|`urgent`/)
  assert.match(first, /<details><summary>|Scratchpad of open work only/)
  assert.ok(checklistRead(data, { status: "ongoing" }).items.every((item) => item.status === "ongoing"))
  assert.ok(checklistRead(data, { priority: "high" }).items.length >= 1)
  assert.match(first, /\*\*atomized\*\*/)
})

test("checklist add/update/remove uses stable ids and round-trips", () => {
  const original = parseChecklistData(source())
  const serialized = serializeChecklistData(original)

  const added = addChecklistItem(original, {
    title: "Deterministic test item",
    status: "backlog",
    priority: "low",
    area: "test",
    notes: ["line one", "line two"],
    refs: ["bench/results/example.md"],
  })
  const item = added.items.at(-1)!
  assert.equal(item.id, "deterministic-test-item")
  assert.deepEqual(item.notes, ["line one", "line two"])
  assert.match(renderChecklist(added), /deterministic-test-item/)

  const duplicate = addChecklistItem(added, {
    title: "Deterministic test item",
    status: "backlog",
    priority: "low",
  })
  assert.equal(duplicate.items.at(-1)!.id, "deterministic-test-item-2")

  const updated = updateChecklistItem(added, {
    id: item.id,
    title: "Updated item",
    status: "blocked",
    priority: "high",
    notes: "single note",
  })
  const changed = updated.items.find((i) => i.id === item.id)!
  assert.equal(changed.title, "Updated item")
  assert.equal(changed.status, "blocked")
  assert.equal(changed.priority, "high")
  assert.deepEqual(changed.notes, ["single note"])

  const removed = removeChecklistItem(updated, item.id)
  assert.equal(serializeChecklistData(removed), serialized)
  assert.equal(serializeChecklistData(original), serialized)
})

test("checklist validation rejects invalid schema/fields/ids", () => {
  assert.throws(() => parseChecklistData("not json"))
  assert.throws(() => parseChecklistData(JSON.stringify({ schema: 2, items: [] })))
  assert.throws(() =>
    parseChecklistData(
      JSON.stringify({
        schema: 1,
        items: [{ id: "Bad ID", status: "ongoing", priority: "high", area: "x", title: "x" }],
      }),
    ),
  )
  assert.throws(() =>
    parseChecklistData(
      JSON.stringify({
        schema: 1,
        items: [
          { id: "a", status: "ongoing", priority: "high", area: "x", title: "a" },
          { id: "a", status: "ongoing", priority: "high", area: "x", title: "b" },
        ],
      }),
    ),
  )
  assert.throws(() =>
    parseChecklistData(
      JSON.stringify({
        schema: 1,
        items: [{ id: "a", status: "weird", priority: "high", area: "x", title: "a" }],
      }),
    ),
  )
  assert.equal(slugify("Q4_0 mul_mat_q: ubatch sensitivity"), "q4-0-mul-mat-q-ubatch-sensitivity")
})

test("commit gate rejects PR and issue references but allows normal messages", () => {
  for (const bad of [
    "fix: handle decode (#123)",
    "docs: mention PR #34900",
    "fix issue 42",
    "see https://github.com/ggml-org/llama.cpp/pull/32741",
    "issue #9",
  ]) {
    assert.ok(findCommitRefMentions(bad).length > 0, bad)
    assert.throws(() => validateCommitMessage(bad), /repo-guardrails/, bad)
  }
  for (const good of [
    "fix: keep Q4_0 matvec path unchanged",
    "docs: bump Qwen4 gfx1152 v1.2 notes",
    "patches: refresh split includes on upstream master",
  ]) {
    assert.deepEqual(findCommitRefMentions(good), [])
    assert.doesNotThrow(() => validateCommitMessage(good), good)
  }
  assert.throws(() => validateCommitMessage("  \n"), /must not be empty/)
})

test("shell guard blocks raw gh and raw git commit invocations", () => {
  for (const bad of [
    "gh pr view 34900",
    "env FOO=1 gh issue list",
    "command gh --version",
    "bash -c 'gh pr view 1'",
    "xargs -n1 gh search issues",
    "$(gh pr view 1)",
    "git commit -m 'msg'",
    "git -C /tmp/repo -c core.autocrlf=false commit -m msg",
    "sudo -u root git commit --amend",
  ]) {
    assert.ok(inspectShellCommand(bad), bad)
  }
  for (const good of [
    "git status --short",
    "git add -A -- CHECKLIST.md",
    "echo 'gh pr view 1'",
    "git log --oneline -3",
    "rg '#123' CHECKLIST.md",
  ]) {
    assert.equal(inspectShellCommand(good), null, good)
  }
})

test("github helpers build fixed read-only gh argument arrays", () => {
  assert.deepEqual(prViewArgs(34900, "ggml-org/llama.cpp").slice(0, 3), ["pr", "view", "34900"])
  assert.deepEqual(issueViewArgs(34897).slice(0, 3), ["issue", "view", "34897"])
  const search = searchArgs({ query: "flash attention", kind: "prs", repo: "ggml-org/llama.cpp", limit: 5 })
  assert.equal(search[0], "search")
  assert.equal(search[1], "prs")
  assert.ok(search.includes("--repo"))
  assert.equal(search.at(-1), "flash attention")
  assert.throws(() => validateRepo("not-a-repo"))
  assert.throws(() => validateRepo("a/b/c"))
  assert.throws(() => prViewArgs(0))
  assert.throws(() => searchArgs({ query: " ", kind: "issues" }))
})
