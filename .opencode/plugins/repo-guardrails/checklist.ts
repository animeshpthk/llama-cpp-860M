export const STATUSES = ["ongoing", "waiting-external", "pr-watchlist", "blocked", "parked", "backlog"] as const
export type ChecklistStatus = (typeof STATUSES)[number]

export const PRIORITIES = ["urgent", "high", "medium", "low", "misc"] as const
export type ChecklistPriority = (typeof PRIORITIES)[number]

export interface ChecklistItem {
  id: string
  status: ChecklistStatus
  priority: ChecklistPriority
  area: string
  title: string
  notes: string[]
  refs: string[]
}

export interface ChecklistData {
  schema: 1
  items: ChecklistItem[]
}

const STATUS_ORDER: readonly ChecklistStatus[] = STATUSES
const PRIORITY_ORDER: readonly ChecklistPriority[] = PRIORITIES

const STATUS_HEADINGS: Record<ChecklistStatus, string> = {
  ongoing: "Active",
  "waiting-external": "Waiting on external review",
  "pr-watchlist": "PR watchlist",
  blocked: "Blocked",
  parked: "Parked / deferred",
  backlog: "Backlog",
}

const PRIORITY_BADGE_COLORS: Record<ChecklistPriority, string> = {
  urgent: "critical",
  high: "orange",
  medium: "yellow",
  low: "blue",
  misc: "lightgrey",
}

export function priorityBadge(priority: ChecklistPriority): string {
  return `![priority: ${priority}](https://img.shields.io/badge/priority-${priority}-${PRIORITY_BADGE_COLORS[priority]})`
}

const ID_RE = /^[a-z0-9][a-z0-9-]*$/
const ALLOWED_KEYS = new Set(["id", "status", "priority", "area", "title", "notes", "refs"])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function normalizeLines(value: string | string[] | undefined): string[] {
  if (value === undefined) return []
  const raw = Array.isArray(value) ? value.join("\n") : value
  if (typeof raw !== "string") throw new Error("notes must be a string or string array")
  if (!raw.trim()) return []
  return raw
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => line.trimEnd())
    .filter((line) => line.trim() !== "")
}

function normalizeStringArray(value: unknown, field: string): string[] {
  if (value === undefined) return []
  if (!Array.isArray(value)) throw new Error(`${field} must be an array of strings`)
  return value.map((entry, index) => {
    if (typeof entry !== "string" || entry.trim() === "") {
      throw new Error(`${field}[${index}] must be a non-empty string`)
    }
    return entry.trim()
  })
}

function validateItem(raw: unknown, index: number): ChecklistItem {
  if (!isRecord(raw)) throw new Error(`items[${index}] must be an object`)
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_KEYS.has(key)) throw new Error(`items[${index}] has unknown field "${key}"`)
  }
  const id = raw.id
  if (typeof id !== "string" || !ID_RE.test(id)) {
    throw new Error(`items[${index}].id must match ${ID_RE}`)
  }
  const status = raw.status
  if (typeof status !== "string" || !(STATUSES as readonly string[]).includes(status)) {
    throw new Error(`items[${index}].status must be one of ${STATUSES.join(", ")}`)
  }
  const priority = raw.priority
  if (typeof priority !== "string" || !(PRIORITIES as readonly string[]).includes(priority)) {
    throw new Error(`items[${index}].priority must be one of ${PRIORITIES.join(", ")}`)
  }
  const area = raw.area
  if (typeof area !== "string" || !area.trim()) throw new Error(`items[${index}].area must be a non-empty string`)
  const title = raw.title
  if (typeof title !== "string" || !title.trim() || title.includes("\n")) {
    throw new Error(`items[${index}].title must be a non-empty single line`)
  }
  return {
    id,
    status: status as ChecklistStatus,
    priority: priority as ChecklistPriority,
    area: area.trim(),
    title: title.trim(),
    notes: normalizeStringArray(raw.notes, `items[${index}].notes`),
    refs: normalizeStringArray(raw.refs, `items[${index}].refs`),
  }
}

export function parseChecklistData(text: string): ChecklistData {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch (error) {
    throw new Error(`bench/checklist.json is not valid JSON: ${(error as Error).message}`)
  }
  if (!isRecord(raw)) throw new Error("bench/checklist.json must contain an object")
  if (raw.schema !== 1) throw new Error("bench/checklist.json schema must be 1")
  for (const key of Object.keys(raw)) {
    if (key !== "schema" && key !== "items") throw new Error(`bench/checklist.json has unknown field "${key}"`)
  }
  if (!Array.isArray(raw.items)) throw new Error("bench/checklist.json items must be an array")
  const items = raw.items.map((item, index) => validateItem(item, index))
  const seen = new Set<string>()
  for (const item of items) {
    if (seen.has(item.id)) throw new Error(`duplicate checklist item id "${item.id}"`)
    seen.add(item.id)
  }
  return { schema: 1, items }
}

export function serializeChecklistData(data: ChecklistData): string {
  return `${JSON.stringify(data, null, 2)}\n`
}

export function slugify(value: string): string {
  const slug = value
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64)
    .replace(/-+$/g, "")
  return slug || "item"
}

function uniqueId(data: ChecklistData, base: string): string {
  const used = new Set(data.items.map((item) => item.id))
  if (!used.has(base)) return base
  for (let n = 2; ; n++) {
    const candidate = `${base}-${n}`
    if (!used.has(candidate)) return candidate
  }
}

function formatChecklist(data: ChecklistData): string {
  const lines: string[] = [
    "# CHECKLIST — working list",
    "",
    "<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->",
    "",
    "Scratchpad of open work only. Keep it **atomized**: one deliverable per item,",
    "split multi-step work into separate items, and keep notes to 1–2 short lines.",
    "Put facts/numbers in `bench/HANDOFF.md` or `bench/results/*.md` and link them in",
    "refs; longer notes/refs stay inside each item's expandable details block.",
    "Delete items when done; edit via the `checklist_*` tools.",
    "",
    "Durable facts live in `bench/docs/HISTORY.md`, `bench/HANDOFF.md`,",
    "`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.",
  ]

  for (const status of STATUS_ORDER) {
    const items = data.items
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => item.status === status)
      .sort((a, b) => {
        const pa = PRIORITY_ORDER.indexOf(a.item.priority)
        const pb = PRIORITY_ORDER.indexOf(b.item.priority)
        return pa - pb || a.index - b.index
      })
    if (items.length === 0) continue

    lines.push("", `## ${STATUS_HEADINGS[status]}`, "")
    for (const { item } of items) {
      lines.push(`- [ ] **${item.title}**`)
      lines.push(`  - **Priority:** \`${item.priority}\` · **Area:** \`${item.area}\` · **ID:** \`${item.id}\``)
      if (item.notes.length > 0 || item.refs.length > 0) {
        const summaryParts: string[] = []
        if (item.notes.length > 0) {
          summaryParts.push(`${item.notes.length} note${item.notes.length === 1 ? "" : "s"}`)
        }
        if (item.refs.length > 0) {
          summaryParts.push(`${item.refs.length} ref${item.refs.length === 1 ? "" : "s"}`)
        }
        lines.push("")
        lines.push(`  <details><summary>${summaryParts.join(" · ")}</summary>`)
        lines.push("")
        if (item.notes.length > 0) {
          lines.push("  **Notes**")
          for (const note of item.notes) {
            for (const noteLine of note.split("\n")) {
              if (noteLine.trim()) lines.push(`  - ${noteLine.trim()}`)
            }
          }
        }
        if (item.notes.length > 0 && item.refs.length > 0) lines.push("")
        if (item.refs.length > 0) {
          lines.push("  **Refs**")
          for (const ref of item.refs) {
            lines.push(`  - \`${ref}\``)
          }
        }
        lines.push("")
        lines.push("  </details>")
      }
      lines.push("")
    }
  }
  return `${lines.join("\n").replace(/\n{3,}/g, "\n\n").replace(/\n+$/, "")}\n`
}

export const renderChecklist = formatChecklist

export function checklistRead(
  data: ChecklistData,
  filter: { status?: ChecklistStatus; priority?: ChecklistPriority; area?: string } = {},
) {
  return {
    schema: data.schema,
    items: data.items.filter((item) => {
      if (filter.status && item.status !== filter.status) return false
      if (filter.priority && item.priority !== filter.priority) return false
      if (filter.area && !item.area.toLowerCase().includes(filter.area.toLowerCase())) return false
      return true
    }),
  }
}

function makeInputItem(
  data: ChecklistData,
  input: {
    id?: string
    status: ChecklistStatus
    priority: ChecklistPriority
    area?: string
    title: string
    notes?: string | string[]
    refs?: string[]
  },
): ChecklistItem {
  const title = input.title.trim()
  if (!title) throw new Error("title must not be empty")
  if (input.id !== undefined && !ID_RE.test(input.id)) {
    throw new Error(`id must match ${ID_RE}`)
  }
  return validateItem(
    {
      id: input.id ?? uniqueId(data, slugify(title)),
      status: input.status,
      priority: input.priority,
      area: input.area ?? "general",
      title,
      notes: normalizeLines(input.notes),
      refs: input.refs ?? [],
    },
    data.items.length,
  )
}

export function addChecklistItem(
  data: ChecklistData,
  input: {
    id?: string
    status: ChecklistStatus
    priority: ChecklistPriority
    area?: string
    title: string
    notes?: string | string[]
    refs?: string[]
  },
): ChecklistData {
  const item = makeInputItem(data, input)
  if (data.items.some((existing) => existing.id === item.id)) {
    throw new Error(`checklist item id "${item.id}" already exists`)
  }
  return { schema: 1, items: [...data.items, item] }
}

export function updateChecklistItem(
  data: ChecklistData,
  input: {
    id: string
    status?: ChecklistStatus
    priority?: ChecklistPriority
    area?: string
    title?: string
    notes?: string | string[]
    refs?: string[]
  },
): ChecklistData {
  const index = data.items.findIndex((item) => item.id === input.id)
  if (index < 0) throw new Error(`checklist item id "${input.id}" not found`)
  const old = data.items[index]
  const updated = validateItem(
    {
      id: old.id,
      status: input.status ?? old.status,
      priority: input.priority ?? old.priority,
      area: input.area ?? old.area,
      title: input.title ?? old.title,
      notes: input.notes !== undefined ? normalizeLines(input.notes) : old.notes,
      refs: input.refs !== undefined ? input.refs : old.refs,
    },
    index,
  )
  const items = [...data.items]
  items[index] = updated
  return { schema: 1, items }
}

export function removeChecklistItem(data: ChecklistData, id: string): ChecklistData {
  if (!data.items.some((item) => item.id === id)) throw new Error(`checklist item id "${id}" not found`)
  return { schema: 1, items: data.items.filter((item) => item.id !== id) }
}
