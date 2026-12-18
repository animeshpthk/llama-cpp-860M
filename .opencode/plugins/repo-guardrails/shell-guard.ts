// Shell guard for raw `gh` CLI access and raw `git commit`.
// The tokenizer handles quotes, command separators, env prefixes, common
// wrappers (command/exec/env/sudo/xargs/nohup/time/nice) and simple
// `sh -c`/`eval` nested scripts. It is intentionally conservative.

export interface BlockedShellCommand {
  kind: "gh" | "commit";
  message: string;
}

const GH_MESSAGE =
  "Raw gh CLI access is blocked by repo-guardrails. Use github_pr_view, github_issue_view, or github_search for read-only GitHub tasks; mutating GitHub actions require explicit owner approval.";
const COMMIT_MESSAGE =
  "Direct git commit via shell is blocked by repo-guardrails so the commit-message gate applies. Use the commit tool.";

interface Token {
  value: string;
  separator: boolean;
}

function tokenize(script: string): Token[] {
  const tokens: Token[] = [];
  let current = "";
  let hasCurrent = false;
  let quote: "'" | '"' | null = null;

  const flush = () => {
    if (hasCurrent) {
      tokens.push({ value: current, separator: false });
      current = "";
      hasCurrent = false;
    }
  };
  const separator = () => {
    flush();
    const last = tokens[tokens.length - 1];
    if (!last || !last.separator) tokens.push({ value: "", separator: true });
  };

  for (let i = 0; i < script.length; i++) {
    const ch = script[i];
    if (quote === "'") {
      if (ch === "'") quote = null;
      else current += ch;
      hasCurrent = true;
      continue;
    }
    if (quote === '"') {
      if (ch === '"') {
        quote = null;
      } else if (ch === "\\" && i + 1 < script.length && '"\\$`'.includes(script[i + 1])) {
        current += script[++i];
      } else {
        current += ch;
      }
      hasCurrent = true;
      continue;
    }

    if (ch === "'" || ch === '"') {
      quote = ch;
      hasCurrent = true;
      continue;
    }
    if (ch === "\\" && i + 1 < script.length) {
      current += script[++i];
      hasCurrent = true;
      continue;
    }
    if (ch === " " || ch === "\t" || ch === "\r") {
      flush();
      continue;
    }
    if (ch === "\n" || ch === ";" || ch === "|" || ch === "&" || ch === "(" || ch === ")") {
      separator();
      // consume &&, ||, >>, etc. as part of separators, not command words
      continue;
    }
    if (ch === "<" || ch === ">") {
      // redirection target: drop the operator token and its target word from
      // command analysis by treating it as a separator; the next word is data.
      separator();
      continue;
    }
    current += ch;
    hasCurrent = true;
  }
  flush();
  return tokens;
}

function isEnvAssignment(word: string): boolean {
  return /^[A-Za-z_][A-Za-z0-9_]*=/.test(word);
}

function baseName(word: string): string {
  const clean = word.replace(/^['"]|['"]$/g, "");
  return clean.split("/").pop() ?? clean;
}

function isOption(word: string): boolean {
  return word.startsWith("-");
}

function skipOptionWithArg(words: string[], index: number, optionsWithArg: Set<string>): number {
  if (optionsWithArg.has(words[index])) return index + 2;
  return index + 1;
}

function analyzeSegment(words: string[], depth: number): BlockedShellCommand | null {
  let i = 0;
  while (i < words.length) {
    if (isEnvAssignment(words[i]) || words[i] === "") {
      i++;
      continue;
    }
    const wrapper = baseName(words[i]);
    if (wrapper === "command" || wrapper === "builtin" || wrapper === "exec" || wrapper === "nohup" || wrapper === "time") {
      i++;
      while (i < words.length && words[i] === "--") i++;
      continue;
    }
    if (wrapper === "env") {
      i++;
      while (i < words.length) {
        if (isEnvAssignment(words[i])) i++;
        else if (words[i] === "-u" || words[i] === "-C" || words[i] === "-S") i += 2;
        else if (isOption(words[i])) i++;
        else break;
      }
      continue;
    }
    if (wrapper === "sudo") {
      i++;
      while (i < words.length && isOption(words[i])) {
        if (["-u", "-g", "-p", "-C", "-h", "-r", "-t", "-T"].includes(words[i])) i += 2;
        else i++;
      }
      continue;
    }
    if (wrapper === "nice") {
      i++;
      if (words[i] === "-n") i += 2;
      else if (words[i]?.startsWith("-")) i++;
      continue;
    }
    if (wrapper === "xargs") {
      i++;
      while (i < words.length && isOption(words[i])) {
        if (["-I", "-L", "-n", "-P", "-s", "-d", "-E", "-a"].includes(words[i])) i += 2;
        else i++;
      }
      continue;
    }
    if (wrapper === "eval") {
      const rest = words.slice(i + 1).join(" ");
      const nested = inspectShellCommand(rest, depth + 1);
      if (nested) return nested;
      return null;
    }

    // Determine whether this is `git commit`.
    if (wrapper === "git") {
      let j = i + 1;
      while (j < words.length) {
        const word = words[j];
        if (word === "-C" || word === "--git-dir" || word === "--work-tree" || word === "--namespace" || word === "--config-env" || word === "--super-prefix") {
          j += 2;
          continue;
        }
        if (word === "-c" || word.startsWith("-c") && word.length > 2) {
          j++;
          if (word === "-c") j++;
          continue;
        }
        if (isOption(word)) {
          j++;
          continue;
        }
        break;
      }
      if (j < words.length && baseName(words[j]) === "commit") {
        return { kind: "commit", message: COMMIT_MESSAGE };
      }
      return null;
    }

    const exe = baseName(words[i]);
    const args = words.slice(i + 1);
    if (exe === "gh" || exe === "gh.exe") {
      return { kind: "gh", message: GH_MESSAGE };
    }

    if (["bash", "sh", "zsh", "dash", "ksh"].includes(exe)) {
      for (let k = 0; k < args.length; k++) {
        const arg = args[k];
        if (/^-[A-Za-z]*c[A-Za-z]*$/.test(arg) && args[k + 1] !== undefined) {
          const nested = inspectShellCommand(args[k + 1], depth + 1);
          if (nested) return nested;
        }
      }
    }
    return null;
  }
  return null;
}

export function inspectShellCommand(command: string, depth = 0): BlockedShellCommand | null {
  if (!command || depth > 3) return null;

  const tokens = tokenize(command);
  let words: string[] = [];
  for (const token of tokens) {
    if (token.separator) {
      if (words.length) {
        const blocked = analyzeSegment(words, depth);
        if (blocked) return blocked;
        words = [];
      }
    } else {
      words.push(token.value);
    }
  }
  if (words.length) {
    const blocked = analyzeSegment(words, depth);
    if (blocked) return blocked;
  }

  // Catch simple command substitutions/backticks invoking the guarded tools.
  const substitution = command.match(/\$\(([^)]*)\)|`([^`]*)`/g);
  if (substitution) {
    for (const sub of substitution) {
      const inner = sub.startsWith("$(") ? sub.slice(2, -1) : sub.slice(1, -1);
      const blocked = inspectShellCommand(inner, depth + 1);
      if (blocked) return blocked;
    }
  }
  return null;
}
