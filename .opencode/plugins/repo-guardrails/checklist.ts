export interface ChecklistItem {
  id: number;
  section: string;
  checked: boolean;
  title: string;
  notes: string[];
  start: number;
  end: number;
}

export interface ChecklistSection {
  title: string;
  line: number;
}

export interface ParsedChecklist {
  lines: string[];
  sections: ChecklistSection[];
  items: ChecklistItem[];
}

const ITEM_RE = /^- \[([ xX])\]\s+(.*)$/;
const HEADING_RE = /^#{2,6}\s+(.*)$/;

export function parseChecklist(text: string): ParsedChecklist {
  const lines = text.split("\n");
  const sections: ChecklistSection[] = [];
  const items: ChecklistItem[] = [];
  let section = "";

  for (let i = 0; i < lines.length; ) {
    const heading = lines[i].match(HEADING_RE);
    if (heading) {
      section = heading[1].trim();
      sections.push({ title: section, line: i });
      i++;
      continue;
    }

    const item = lines[i].match(ITEM_RE);
    if (!item) {
      i++;
      continue;
    }

    const start = i;
    let end = i + 1;
    while (end < lines.length) {
      const line = lines[end];
      if (line === "" || !/^\s/.test(line) || HEADING_RE.test(line)) break;
      end++;
    }

    items.push({
      id: items.length + 1,
      section,
      checked: item[1].toLowerCase() === "x",
      title: item[2].trim(),
      notes: lines.slice(start + 1, end),
      start,
      end,
    });
    i = end;
  }

  return { lines, sections, items };
}

export function formatChecklistRead(text: string) {
  const parsed = parseChecklist(text);
  return {
    sections: parsed.sections.map((s) => s.title),
    items: parsed.items.map((item) => ({
      id: item.id,
      section: item.section,
      checked: item.checked,
      title: item.title,
      notes: item.notes.map((n) => n.trimStart()).join("\n"),
      start_line: item.start + 1,
      end_line: item.end,
    })),
  };
}

function normalizeSection(value: string): string {
  return value.trim().replace(/^#+\s*/, "").trim();
}

function findSection(parsed: ParsedChecklist, query: string): ChecklistSection {
  const want = normalizeSection(query).toLowerCase();
  if (!want) throw new Error("section must not be empty");
  const exact = parsed.sections.filter((s) => s.title.toLowerCase() === want);
  if (exact.length === 1) return exact[0];
  const partial = parsed.sections.filter((s) => s.title.toLowerCase().includes(want));
  if (partial.length === 1) return partial[0];
  if (partial.length > 1) {
    throw new Error(`section "${query}" is ambiguous: ${partial.map((s) => s.title).join(", ")}`);
  }
  const available = parsed.sections.map((s) => s.title).join("; ") || "(none)";
  throw new Error(`section "${query}" not found; available sections: ${available}`);
}

function formatTitle(value: string): string {
  const title = value.trim();
  if (!title) throw new Error("title must not be empty");
  if (title.startsWith("**") || title.startsWith("__") || title.startsWith("- ")) return title;
  return `**${title}**`;
}

function formatDetails(details: string | string[] | undefined): string[] {
  if (details === undefined) return [];
  const raw = Array.isArray(details) ? details.join("\n") : details;
  if (!raw.trim()) return [];
  return raw
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => {
      const content = line.trimEnd().replace(/^\s+/, "");
      return content === "" ? "" : `      ${content}`;
    });
}

function buildItemLines(title: string, details: string | string[] | undefined, checked: boolean): string[] {
  return [`- [${checked ? "x" : " "}] ${formatTitle(title)}`, ...formatDetails(details)];
}

function insertBlockIntoSection(
  lines: string[],
  parsed: ParsedChecklist,
  sectionQuery: string,
  block: string[],
): void {
  const section = findSection(parsed, sectionQuery);
  const next = parsed.sections.find((s) => s.line > section.line);
  let insert = next ? next.line : lines.length;

  // Keep the blank line(s) that separate this section from the next heading.
  while (insert > section.line + 1 && lines[insert - 1].trim() === "") insert--;

  const outgoing = [...block];
  if (insert > 0 && HEADING_RE.test(lines[insert - 1])) {
    outgoing.unshift("");
  }
  lines.splice(insert, 0, ...outgoing);
}

export function addChecklistItem(
  text: string,
  input: { section: string; title: string; details?: string | string[]; checked?: boolean },
): string {
  const parsed = parseChecklist(text);
  const lines = [...parsed.lines];
  const block = buildItemLines(input.title, input.details, input.checked === true);
  insertBlockIntoSection(lines, parsed, input.section, block);
  return lines.join("\n");
}

function itemOrThrow(parsed: ParsedChecklist, id: number): ChecklistItem {
  if (!Number.isInteger(id) || id < 1 || id > parsed.items.length) {
    throw new Error(`checklist item id ${id} not found (1..${parsed.items.length})`);
  }
  return parsed.items[id - 1];
}

export function updateChecklistItem(
  text: string,
  input: {
    id: number;
    title?: string;
    details?: string | string[];
    checked?: boolean;
    section?: string;
  },
): string {
  const parsed = parseChecklist(text);
  const item = itemOrThrow(parsed, input.id);
  const lines = [...parsed.lines];

  const oldTitle = item.title;
  const title = input.title !== undefined ? formatTitle(input.title) : oldTitle;
  const checked = input.checked !== undefined ? input.checked : item.checked;
  const detailsLine = input.details !== undefined ? formatDetails(input.details) : item.notes;
  const block = [`- [${checked ? "x" : " "}] ${title}`, ...detailsLine];

  if (input.section !== undefined) {
    const current = item.section.toLowerCase();
    const target = normalizeSection(input.section).toLowerCase();
    let targetTitle = "";
    if (target !== current) {
      targetTitle = findSection(parsed, input.section).title;
    }
    if (targetTitle) {
      lines.splice(item.start, item.end - item.start);
      const reparsed = parseChecklist(lines.join("\n"));
      insertBlockIntoSection(lines, reparsed, targetTitle, block);
      return lines.join("\n");
    }
  }

  lines.splice(item.start, item.end - item.start, ...block);
  return lines.join("\n");
}

export function removeChecklistItem(text: string, input: { id: number }): string {
  const parsed = parseChecklist(text);
  const item = itemOrThrow(parsed, input.id);
  const lines = [...parsed.lines];
  lines.splice(item.start, item.end - item.start);

  if (lines[item.start - 1] === "" && lines[item.start] === "") {
    lines.splice(item.start, 1);
  }
  return lines.join("\n");
}
