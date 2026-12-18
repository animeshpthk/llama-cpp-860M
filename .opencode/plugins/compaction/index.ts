import { Plugin } from "@opencode/plugin"

// Compaction preparation is orchestrated by the TUI part (tui.ts), which hooks
// the built-in /compact command and uses the server API for prompts/events.
export default Plugin.define({
  id: "local.compaction",
  setup() {},
})
