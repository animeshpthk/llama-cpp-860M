// Commit-message policy: upstream PR/issue numbers belong in docs, not commit
// messages (AGENTS.md rule 10). Keep this module free of runtime imports so
// it can be unit-tested directly with Node.

const REFERENCE_PATTERNS: RegExp[] = [
  /https?:\/\/[^\s]+\/(?:pull|issues?)\/\d+\b/gi,
  /\bgithub\.com\/[^\s]+\/(?:pull|issues?)\/\d+\b/gi,
  /#\d+\b/g,
  /\b(?:pr|pull\s+request|issue|gh)\s*(?:no\.?\s*|number\s*)?[-:#]?\s*\d+\b/gi,
];

export interface CommitRefMention {
  pattern: string;
  match: string;
}

export function findCommitRefMentions(message: string): CommitRefMention[] {
  const found: CommitRefMention[] = [];
  const seen = new Set<string>();

  for (const pattern of REFERENCE_PATTERNS) {
    pattern.lastIndex = 0;
    for (const match of message.matchAll(pattern)) {
      const text = match[0].trim();
      const key = text.toLowerCase();
      if (!text || seen.has(key)) continue;
      seen.add(key);
      found.push({ pattern: pattern.source, match: text });
    }
  }
  return found;
}

export function validateCommitMessage(message: string): void {
  if (!message || !message.trim()) {
    throw new Error("Commit message must not be empty.");
  }

  const mentions = findCommitRefMentions(message);
  if (mentions.length === 0) return;

  const examples = mentions.map((m) => JSON.stringify(m.match)).join(", ");
  throw new Error(
    `Commit rejected by repo-guardrails: commit messages must not mention PR or issue numbers ` +
      `(AGENTS.md rule 10). Found ${examples}. Put upstream references in docs, not the commit message.`,
  );
}
