import { Plugin } from "@opencode/plugin/tui"

const PREP_PROMPT = `Prepare this repository for OpenCode session compaction.

Do not start new experiments, benchmarks, builds, or production changes. This is a
documentation/state checkpoint pass following AGENTS.md and the ownership rules in
bench/HANDOFF.md:

1. Inspect \`git status\` and the current conversation/work state. Persist anything
   that would otherwise be lost before compaction:
   - Update \`bench/HANDOFF.md\` as tight live state only (repo/build state, current
     work, next move, Trees, and traps). Keep exactly one compaction block as the
     current-state summary; do not add a second block or move historical narrative
     into HANDOFF.
   - Append durable chronological facts/results to \`bench/docs/HISTORY.md\`, and
     record evidence under \`bench/results/\` when a result or verdict exists.
     Keep each document's ownership as defined in AGENTS.md.
   - Update open work in \`bench/checklist.json\` with the repo-guardrails checklist
     tools when status changed; delete completed or dropped items. Never edit
     generated \`CHECKLIST.md\` by hand.
   - If README/BENCHMARKS/STACK or the patch series changed, run
     \`uv run bench/tools/check_docs.py\` and fix any doc drift.
2. Preserve unrelated user work. Do not delete files or discard changes just
   because they are untracked; note any genuinely stale scratch in HANDOFF if it
   remains live/confusing.
3. Check \`git diff --check\` and the relevant generated-doc check. If the
   compaction-prep docs/checklist changed and belong on main, commit them with the
   repo-guardrails \`commit\` tool (never raw git commit; no upstream PR/issue
   numbers in commit messages) and push \`origin main\` when the repo is on main and
   checks pass. If nothing needs changing, say so explicitly.
4. Report a concise summary of what changed/committed/pushed and stop. Leave the
   repo ready for compaction; do not run GPU measurements.`

type Outcome = "succeeded" | "failed" | "interrupted"

export default Plugin.define({
  id: "local.compaction.tui",
  setup(context) {
    const pending = new Map<string, (outcome: Outcome) => void>()

    const finish = (sessionID: string, outcome: Outcome) => {
      const resolve = pending.get(sessionID)
      if (!resolve) return
      pending.delete(sessionID)
      resolve(outcome)
    }

    const stopSucceeded = context.data.on("session.execution.succeeded", (event) => {
      finish(event.data.sessionID, "succeeded")
    })
    const stopFailed = context.data.on("session.execution.failed", (event) => {
      finish(event.data.sessionID, "failed")
    })
    const stopInterrupted = context.data.on("session.execution.interrupted", (event) => {
      finish(event.data.sessionID, "interrupted")
    })

    const waitIdle = (sessionID: string) => {
      if (context.data.session.status(sessionID) !== "running") return Promise.resolve()
      return new Promise<void>((resolve) => {
        const stop = context.data.on("session.idle", (event) => {
          if (event.data.sessionID !== sessionID) return
          stop()
          resolve()
        })
      })
    }

    context.keymap.layer(() => ({
      mode: "global",
      priority: 100,
      commands: [
        {
          id: "session.compact",
          title: "Compact session",
          description: "Prepare repo state, then compact the session",
          group: "Session",
          slash: { name: "compact" },
          async run() {
            const route = context.ui.router.current()
            if (route.type !== "session") {
              context.ui.toast.show({ message: "Open a session before compacting", variant: "warning" })
              return
            }
            const sessionID = route.sessionID
            if (pending.has(sessionID)) {
              context.ui.toast.show({ message: "Compaction preparation is already running", variant: "info" })
              return
            }
            try {
              if (context.data.session.status(sessionID) === "running") {
                context.ui.toast.show({ message: "Waiting for the current turn before /compact…", variant: "info" })
                await waitIdle(sessionID)
              }
              const outcome = await new Promise<Outcome>((resolve, reject) => {
                pending.set(sessionID, resolve)
                context.client.session
                  .prompt({ sessionID, text: PREP_PROMPT, delivery: "steer" })
                  .catch((error: unknown) => {
                    pending.delete(sessionID)
                    reject(error)
                  })
              })
              if (outcome !== "succeeded") {
                context.ui.toast.show({
                  message: `Compaction preparation ${outcome}; session was not compacted`,
                  variant: "error",
                })
                return
              }
              await context.client.session.compact({ sessionID, delivery: "queue" })
            } catch (error) {
              context.ui.toast.show({
                message: error instanceof Error ? error.message : String(error),
                variant: "error",
              })
            }
          },
        },
      ],
    }))

    return () => {
      stopSucceeded()
      stopFailed()
      stopInterrupted()
    }
  },
})
