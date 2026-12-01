// Map links and image paths written for GitHub (relative to a markdown file
// in the repository) onto routes and API URLs of the web app.

export interface ModuleRef {
  id: string;
  folder: string | null;
  /** Route prefix of the item's pages. Default "/m/<id>"; practical examples use "/practical/<id>". */
  base?: string;
}

export type Resolved =
  | { kind: "route"; to: string }
  | { kind: "asset"; url: string }
  | { kind: "external"; url: string }
  | { kind: "anchor"; hash: string };

const TAB_FOR_DOC: Record<string, string> = {
  "README.md": "overview",
  "docs/HISTORY.md": "history",
  "docs/HOW_IT_WORKS.md": "how-it-works",
};

/** Directory of a doc inside the repo, e.g. "01-perceptron-1958/docs". "" = repo root. */
export function docDir(folder: string | null, docPath: string | null): string {
  if (!folder || !docPath) return "";
  const parts = `${folder}/${docPath}`.split("/");
  parts.pop();
  return parts.join("/");
}

/** Join and normalise posix paths ("a/b" + "../c" -> "a/c"). Returns null if it escapes the repo. */
export function joinPath(base: string, relative: string): string | null {
  const out: string[] = base ? base.split("/") : [];
  for (const part of relative.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") {
      if (out.length === 0) return null;
      out.pop();
    } else {
      out.push(part);
    }
  }
  return out.join("/");
}

export function resolveLink(href: string, baseDir: string, modules: ModuleRef[], repoUrl?: string): Resolved {
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("//")) return { kind: "external", url: href };
  if (href.startsWith("#")) return { kind: "anchor", hash: href.slice(1) };

  const [pathPart, hash] = href.split("#", 2);
  const suffix = hash ? `#${hash}` : "";
  const repoPath = joinPath(baseDir, decodeURI(pathPart));
  if (repoPath === null) return { kind: "external", url: href };

  if (repoPath === "LEARNING_PLAN.md") return { kind: "route", to: `/plan${suffix}` };

  for (const m of modules) {
    if (!m.folder) continue;
    const base = m.base ?? `/m/${m.id}`;
    if (repoPath === m.folder) return { kind: "route", to: base };
    if (!repoPath.startsWith(`${m.folder}/`)) continue;
    const rest = repoPath.slice(m.folder.length + 1);
    if (TAB_FOR_DOC[rest]) return { kind: "route", to: `${base}/${TAB_FOR_DOC[rest]}${suffix}` };
    if (/\.(py|csv|txt|js|json)$/.test(rest)) return { kind: "route", to: `${base}/code/${rest}` };
    return { kind: "asset", url: `/api/modules/${m.id}/files/${rest}` };
  }
  // Any other file in the repo (e.g. webapp/README.md): show it on GitHub.
  if (repoUrl) return { kind: "external", url: `${repoUrl}/${repoPath}${suffix}` };
  return { kind: "external", url: href };
}

/** GitHub-style heading anchor: "Lesson 03: Digits (1989–1998)" -> "lesson-03-digits-19891998". */
export function slugify(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");
}
