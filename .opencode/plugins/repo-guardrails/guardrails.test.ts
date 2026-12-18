import test from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import {
  addChecklistItem,
  formatChecklistRead,
  parseChecklist,
  removeChecklistItem,
  updateChecklistItem,
} from "./checklist.ts"
import { findCommitRefMentions, validateCommitMessage } from "./commit-gate.ts"
import { inspectShellCommand } from "./shell-guard.ts"
import { issueViewArgs, prViewArgs, searchArgs, validateRepo } from "./github.ts"

test("checklist parser and add/remove roundtrip preserve CHECKLIST.md", () => {
  const source = readFileSync(new URL("../../../CHECKLIST.md", import.meta.url), "utf8")
  const parsed = parseChecklist(source)
  assert.ok(parsed.sections.length >= 5)
  assert.ok(parsed.items.length >= 10)
  assert.ok(parsed.items.every((item) => item.section.length > 0 && item.title.length > 0))

  const read = formatChecklistRead(source)
  assert.equal(read.items[0].id, 1)
  assert.equal(read.items[0].section, parsed.items[0].section)

  const section = parsed.sections.find((s) => s.title.includes("Benchmarks"))!.title
  const before = parsed.items.length
  const added = addChecklistItem(source, {
    section,
    title: "Roundtrip test",
    details: ["line one", "line two"],
  })
  const afterAdd = parseChecklist(added)
  assert.equal(afterAdd.items.length, before + 1)
  const newItem = afterAdd.items.find((item) => item.title === "**Roundtrip test**")!
  assert.equal(newItem.section, section)
  assert.deepEqual(newItem.notes, ["      line one", "      line two"])

  const updated = updateChecklistItem(added, {
    id: newItem.id,
    title: "Updated test",
    checked: true,
    details: "single note",
  })
  const afterUpdate = parseChecklist(updated)
  const updatedItem = afterUpdate.items.find((item) => item.id === newItem.id)!
  assert.equal(updatedItem.title, "**Updated test**")
  assert.equal(updatedItem.checked, true)
  assert.deepEqual(updatedItem.notes, ["      single note"])

  const restored = removeChecklistItem(updated, { id: newItem.id })
  assert.equal(restored, source)
})

test("checklist update can move an item between sections", () => {
  const source = readFileSync(new URL("../../../CHECKLIST.md", import.meta.url), "utf8")
  const parsed = parseChecklist(source)
  const target = parsed.sections.find((s) => s.title.includes("Benchmarks"))!.title
  const item = parsed.items[0]
  const moved = updateChecklistItem(source, { id: item.id, section: target })
  const after = parseChecklist(moved)
  assert.equal(after.items.length, parsed.items.length)
  const movedItem = after.items.find((i) => i.title === item.title)
  assert.ok(movedItem)
  assert.equal(movedItem.section, target)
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
