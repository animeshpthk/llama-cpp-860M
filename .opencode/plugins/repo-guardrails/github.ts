// Read-only GitHub helpers. The plugin invokes gh directly with fixed argument
// arrays (no shell); agent shell access to raw `gh` is blocked separately.

export const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

export function validateRepo(repo: string | undefined): string | undefined {
  if (repo === undefined || repo === "") return undefined;
  if (!REPO_RE.test(repo)) throw new Error(`Invalid repo "${repo}"; expected OWNER/REPO.`);
  return repo;
}

export function validateIssueNumber(value: number): number {
  if (!Number.isInteger(value) || value < 1) throw new Error("number must be a positive integer");
  return value;
}

export function validateSearchQuery(query: string): string {
  const q = query.trim();
  if (!q) throw new Error("query must not be empty");
  return q;
}

export function prViewArgs(number: number, repo?: string): string[] {
  const n = validateIssueNumber(number);
  const r = validateRepo(repo);
  const args = [
    "pr",
    "view",
    String(n),
    "--json",
    "number,title,state,isDraft,author,url,baseRefName,headRefName,createdAt,updatedAt,mergedAt,body",
  ];
  if (r) args.push("--repo", r);
  return args;
}

export function issueViewArgs(number: number, repo?: string): string[] {
  const n = validateIssueNumber(number);
  const r = validateRepo(repo);
  const args = [
    "issue",
    "view",
    String(n),
    "--json",
    "number,title,state,author,url,createdAt,updatedAt,body,labels",
  ];
  if (r) args.push("--repo", r);
  return args;
}

export function searchArgs(input: {
  query: string;
  kind: "prs" | "issues";
  repo?: string;
  limit?: number;
}): string[] {
  const query = validateSearchQuery(input.query);
  if (input.kind !== "prs" && input.kind !== "issues") {
    throw new Error('kind must be "prs" or "issues"');
  }
  const r = validateRepo(input.repo);
  const limit = input.limit === undefined ? 10 : input.limit;
  if (!Number.isInteger(limit) || limit < 1 || limit > 50) {
    throw new Error("limit must be an integer from 1 to 50");
  }
  const fields =
    input.kind === "prs"
      ? "number,title,state,url,repository,author,updatedAt,isDraft"
      : "number,title,state,url,repository,author,updatedAt,isPullRequest";
  const args = ["search", input.kind, "--json", fields, "--limit", String(limit)];
  if (r) args.push("--repo", r);
  args.push("--", query);
  return args;
}
