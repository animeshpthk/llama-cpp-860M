import { Plugin } from "@opencode/plugin"
import { spawnSync } from "node:child_process"
import { readFile, rename, writeFile } from "node:fs/promises"
import { join } from "node:path"
import {
  addChecklistItem,
  formatChecklistRead,
  removeChecklistItem,
  updateChecklistItem,
} from "./checklist.ts"
import { validateCommitMessage } from "./commit-gate.ts"
import { inspectShellCommand } from "./shell-guard.ts"
import { issueViewArgs, prViewArgs, searchArgs } from "./github.ts"

function runProcess(
  command: string,
  args: string[],
  cwd: string,
  options: { input?: string; timeout?: number } = {},
) {
  const result = spawnSync(command, args, {
    cwd,
    encoding: "utf8",
    input: options.input,
    timeout: options.timeout ?? 120_000,
    maxBuffer: 16 * 1024 * 1024,
  })
  if (result.error) {
    throw new Error(`${command} failed to start: ${result.error.message}`)
  }
  return result
}

function outputOf(result: ReturnType<typeof runProcess>): string {
  return [result.stdout, result.stderr].filter(Boolean).join("\n").trim()
}

async function readChecklist(path: string): Promise<string> {
  try {
    return await readFile(path, "utf8")
  } catch (error) {
    throw new Error(`Could not read ${path}: ${(error as Error).message}`)
  }
}

async function writeChecklist(path: string, text: string): Promise<void> {
  const tmp = `${path}.tmp-${process.pid}-${Date.now()}`
  await writeFile(tmp, text, "utf8")
  await rename(tmp, path)
}

function jsonResult(value: unknown) {
  return { content: JSON.stringify(value, null, 2) }
}

export default Plugin.define({
  id: "local.repo-guardrails",
  async setup(ctx) {
    const root = ctx.location.directory
    const checklistPath = join(root, "CHECKLIST.md")

    // ------------------------------------------------------------------ guards
    await ctx.shell.hook("create.before", (event) => {
      const blocked = inspectShellCommand(event.command)
      if (blocked) throw new Error(blocked.message)
    })

    await ctx.permission.hook("evaluate", (event) => {
      if (event.action !== "shell") return
      for (const resource of event.resources) {
        const blocked = inspectShellCommand(resource)
        if (blocked) {
          event.effect = "deny"
          event.message = blocked.message
          return
        }
      }
    })

    await ctx.tool.hook("execute.before", (event) => {
      if (event.tool !== "shell" && event.tool !== "bash") return
      const input = event.input as { command?: unknown; cmd?: unknown } | undefined
      const command = typeof input?.command === "string" ? input.command : typeof input?.cmd === "string" ? input.cmd : null
      if (!command) return
      const blocked = inspectShellCommand(command)
      if (blocked) throw new Error(blocked.message)
    })

    // ------------------------------------------------------------------ tools
    await ctx.tool.transform((editor) => {
      editor.add({
        name: "checklist_read",
        description:
          "Read this repo's CHECKLIST.md as structured sections/items with stable 1-based item ids, checked state, title, notes and line spans.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            section: {
              type: "string",
              description: "Optional section title (or unique substring) filter.",
            },
          },
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = (raw ?? {}) as { section?: string }
          const parsed = formatChecklistRead(await readChecklist(checklistPath))
          if (input.section === undefined) return jsonResult(parsed)
          const want = input.section.trim().toLowerCase()
          return jsonResult({
            sections: parsed.sections,
            items: parsed.items.filter((item) => item.section.toLowerCase().includes(want)),
          })
        },
      })

      editor.add({
        name: "checklist_add",
        description:
          "Add a `- [ ]` item to a section of CHECKLIST.md. Formatting keeps the repo's bold title + 6-space continuation style. Use for open work only; delete items when done.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            section: { type: "string", description: "Existing section heading title or unique substring." },
            title: { type: "string", description: "Item title; wrapped in **...** if not already Markdown." },
            details: {
              anyOf: [
                { type: "string" },
                { type: "array", items: { type: "string" } },
              ],
              description: "Optional continuation text (lines are indented 6 spaces).",
            },
            checked: { type: "boolean", description: "Start checked (default false)." },
          },
          required: ["section", "title"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as {
            section: string
            title: string
            details?: string | string[]
            checked?: boolean
          }
          const before = await readChecklist(checklistPath)
          const after = addChecklistItem(before, input)
          await writeChecklist(checklistPath, after)
          return jsonResult({ ok: true, ...formatChecklistRead(after) })
        },
      })

      editor.add({
        name: "checklist_update",
        description:
          "Update a CHECKLIST.md item by id: title, details (replace continuation lines), checked, and/or move to another section. Re-read first because ids are positional.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            id: { type: "integer", minimum: 1, description: "1-based item id from checklist_read." },
            title: { type: "string" },
            details: {
              anyOf: [
                { type: "string" },
                { type: "array", items: { type: "string" } },
              ],
            },
            checked: { type: "boolean" },
            section: { type: "string", description: "Move the item to this section." },
          },
          required: ["id"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as {
            id: number
            title?: string
            details?: string | string[]
            checked?: boolean
            section?: string
          }
          const before = await readChecklist(checklistPath)
          const after = updateChecklistItem(before, input)
          await writeChecklist(checklistPath, after)
          return jsonResult({ ok: true, ...formatChecklistRead(after) })
        },
      })

      editor.add({
        name: "checklist_remove",
        description:
          "Remove a done/dropped item from CHECKLIST.md by id. The file is a scratchpad of open work only, so delete items instead of archiving here.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            id: { type: "integer", minimum: 1, description: "1-based item id from checklist_read." },
          },
          required: ["id"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as { id: number }
          const before = await readChecklist(checklistPath)
          const after = removeChecklistItem(before, input)
          await writeChecklist(checklistPath, after)
          return jsonResult({ ok: true, ...formatChecklistRead(after) })
        },
      })

      editor.add({
        name: "commit",
        description:
          "Create a git commit with a gated message. Rejects PR/issue references (#123, 'PR 123', 'issue 123', PR/issue URLs) before touching git. Optionally stages `files` first with git add -A; omit files to commit the current index.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            message: { type: "string", description: "Commit message; no PR/issue numbers allowed." },
            files: {
              type: "array",
              items: { type: "string" },
              description: "Optional paths to stage with git add -A -- <files> before committing.",
            },
            amend: { type: "boolean", description: "Pass --amend (message is still gated)." },
          },
          required: ["message"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as { message: string; files?: string[]; amend?: boolean }
          validateCommitMessage(input.message)

          const files = input.files ?? []
          if (!Array.isArray(files) || files.some((f) => typeof f !== "string" || f.trim() === "")) {
            throw new Error("files must be an array of non-empty paths")
          }

          const top = runProcess("git", ["rev-parse", "--show-toplevel"], root, { timeout: 15_000 })
          if (top.status !== 0) {
            throw new Error(`Not a git repository: ${outputOf(top)}`)
          }
          const repoRoot = top.stdout.trim()

          if (files.length > 0) {
            const added = runProcess("git", ["add", "-A", "--", ...files], repoRoot)
            if (added.status !== 0) {
              throw new Error(`git add failed (exit ${added.status}):\n${outputOf(added)}`)
            }
          }

          const args = ["commit"]
          if (input.amend) args.push("--amend")
          args.push("-F", "-")
          const message = input.message.endsWith("\n") ? input.message : `${input.message}\n`
          const committed = runProcess("git", args, repoRoot, { input: message })
          if (committed.status !== 0) {
            throw new Error(`git commit failed (exit ${committed.status}):\n${outputOf(committed)}`)
          }

          const head = runProcess("git", ["rev-parse", "--short", "HEAD"], repoRoot, { timeout: 15_000 })
          return {
            content: [`Committed ${head.stdout.trim()}`, outputOf(committed)].filter(Boolean).join("\n"),
          }
        },
      })

      editor.add({
        name: "github_pr_view",
        description:
          "Read a GitHub pull request (read-only) via fixed gh arguments. Pass repo (OWNER/REPO, e.g. ggml-org/llama.cpp) or omit for the current checkout's default repo.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            number: { type: "integer", minimum: 1 },
            repo: { type: "string", description: "OWNER/REPO; omit for current repository." },
          },
          required: ["number"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as { number: number; repo?: string }
          const result = runProcess("gh", prViewArgs(input.number, input.repo), root, { timeout: 45_000 })
          if (result.status !== 0) throw new Error(`gh pr view failed (exit ${result.status}): ${outputOf(result)}`)
          try {
            return jsonResult(JSON.parse(result.stdout))
          } catch {
            return { content: result.stdout.trim() }
          }
        },
      })

      editor.add({
        name: "github_issue_view",
        description:
          "Read a GitHub issue (read-only) via fixed gh arguments. Pass repo (OWNER/REPO) or omit for the current checkout's default repo.",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            number: { type: "integer", minimum: 1 },
            repo: { type: "string", description: "OWNER/REPO; omit for current repository." },
          },
          required: ["number"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as { number: number; repo?: string }
          const result = runProcess("gh", issueViewArgs(input.number, input.repo), root, { timeout: 45_000 })
          if (result.status !== 0) throw new Error(`gh issue view failed (exit ${result.status}): ${outputOf(result)}`)
          try {
            return jsonResult(JSON.parse(result.stdout))
          } catch {
            return { content: result.stdout.trim() }
          }
        },
      })

      editor.add({
        name: "github_search",
        description:
          "Read-only GitHub search for PRs or issues (prior-art checks) via fixed gh arguments. Pass repo or omit for all GitHub; limit 1..50 (default 10).",
        options: { codemode: true },
        input: {
          type: "object",
          properties: {
            query: { type: "string", description: "Search query / GitHub search qualifiers." },
            kind: { type: "string", enum: ["prs", "issues"] },
            repo: { type: "string", description: "Optional OWNER/REPO scope." },
            limit: { type: "integer", minimum: 1, maximum: 50 },
          },
          required: ["query", "kind"],
          additionalProperties: false,
        },
        execute: async (raw) => {
          const input = raw as { query: string; kind: "prs" | "issues"; repo?: string; limit?: number }
          const result = runProcess("gh", searchArgs(input), root, { timeout: 45_000 })
          if (result.status !== 0) throw new Error(`gh search failed (exit ${result.status}): ${outputOf(result)}`)
          try {
            return jsonResult(JSON.parse(result.stdout))
          } catch {
            return { content: result.stdout.trim() }
          }
        },
      })
    })
  },
})
