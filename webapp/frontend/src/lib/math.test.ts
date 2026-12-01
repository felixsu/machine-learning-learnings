import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import { describe, expect, it } from "vitest";
import { REMARK_PLUGINS } from "./markdownPlugins";

// Every lesson doc is rendered with the same markdown plugins as the web app,
// but with KaTeX in strict mode: a typo in any $...$ formula fails the test.
// Vite loads the docs as raw text (paths are relative to this file).
const REPO = "../../../../";
const raw = import.meta.glob(
  [
    "../../../../LEARNING_PLAN.md",
    "../../../../0*/README.md",
    "../../../../0*/docs/{HISTORY,HOW_IT_WORKS}.md",
    "../../../../practical/*/README.md",
    "../../../../practical/*/docs/HOW_IT_WORKS.md",
  ],
  { query: "?raw", import: "default", eager: true },
) as Record<string, string>;
const DOCS: Record<string, string> = Object.fromEntries(
  Object.entries(raw).map(([key, text]) => [key.slice(REPO.length), text]),
);
const STRICT_KATEX = [[rehypeKatex, { throwOnError: true, strict: "error" }]] as const;

const docs = Object.keys(DOCS).sort();
const lessonDirs = [...new Set(docs.filter((d) => /^\d\d[a-z]?-/.test(d)).map((d) => d.split("/")[0]))].sort();

function render(markdown: string): string {
  return renderToStaticMarkup(
    createElement(ReactMarkdown, {
      remarkPlugins: REMARK_PLUGINS,
      rehypePlugins: STRICT_KATEX as never,
      children: markdown,
    }),
  );
}

const countFormulas = (html: string) => (html.match(/class="katex"/g) ?? []).length;

describe("math formulas in the lesson docs", () => {
  it("finds the lessons and the practical examples", () => {
    expect(lessonDirs.length).toBeGreaterThanOrEqual(9);
    expect(docs.filter((d) => d.startsWith("practical/")).length).toBeGreaterThanOrEqual(2);
  });

  it.each(docs)("%s: every formula renders with KaTeX", (doc: string) => {
    expect(render(DOCS[doc])).not.toContain("katex-error");
  });

  it.each(lessonDirs.filter((d) => `${d}/docs/HOW_IT_WORKS.md` in DOCS))(
    "%s/docs/HOW_IT_WORKS.md writes its equations as math",
    (dir: string) => {
      expect(countFormulas(render(DOCS[`${dir}/docs/HOW_IT_WORKS.md`]))).toBeGreaterThan(0);
    },
  );

  // GitHub runs markdown before its math renderer, so it strips a backslash in
  // front of punctuation: `\,` shows as a comma, `\\` line breaks vanish and
  // `\_` breaks \text{}. A ```math fence is left untouched, so display formulas
  // go there, and inline $...$ formulas must avoid backslash + punctuation.
  it.each(docs)("%s: math is written so GitHub renders it too", (doc: string) => {
    const prose = DOCS[doc]
      .replace(/^```[\s\S]*?^```/gm, "") // fenced blocks (math, code, mermaid)
      .replace(/`[^`\n]*`/g, ""); // code spans
    expect(prose.match(/^\$\$/gm) ?? [], "use a ```math fence instead of $$").toEqual([]);
    const inline = prose.match(/\$[^$\n]+?\$/g) ?? [];
    expect(
      inline.filter((m) => /\\[!-/:-@[-`{-~]/.test(m)),
      "inline math with \\, \\_ \\{ ... (GitHub strips the backslash)",
    ).toEqual([]);
    // GitHub double-escapes < and > inside inline math; \lt and \gt are safe.
    expect(inline.filter((m) => /[<>]/.test(m)), "use \\lt / \\gt in inline math").toEqual([]);
    // GitHub misses inline math that ends in ")" right before "$)": "($f(x)$)".
    expect(prose.match(/\)\$\)/g) ?? [], 'reword "($f(x)$)", GitHub skips it').toEqual([]);
    // GitHub misses inline math inside *italic* text (bold is fine).
    // Italic can wrap lines in a paragraph but not cross table rows.
    const italicWithMath = prose
      .split(/\n\s*\n|\n(?=\|)/)
      .map((para) => para.replace(/\*\*/g, ""))
      .filter((para) => /(^|[^*\w])\*[^*\s][^*]*\$[^$]+\$[^*]*\*/.test(para));
    expect(italicWithMath, "move inline math out of *italic* text").toEqual([]);
  });

  // Mermaid renders node and edge text as markdown: a label that is only, or
  // starts with, "+ ", "- ", "* " or "1. " becomes a list and shows
  // "Unsupported markdown: list". Write "#43;" for +.
  it.each(docs)("%s: no Mermaid label starts with a list marker", (doc: string) => {
    const blocks = DOCS[doc].match(/^```mermaid\n[\s\S]*?^```/gm) ?? [];
    const bad = blocks.flatMap((b) => [
      ...(b.match(/"\s*([+*-]|\d+\.)(\s[^"]*)?"/g) ?? []), // "quoted" node or edge label
      ...(b.match(/\|\s*([+*-]|\d+\.)(\s[^|]*)?\|/g) ?? []), // -->|edge label|
    ]);
    expect(bad, 'use "#43;" instead of a leading "+"').toEqual([]);
  });

  it("renders inline math and ```math fences, but leaves code spans alone", () => {
    const html = render("Slope $s(1-s)$ and `w1 = 1`.\n\n```math\n\\sigma(z) = \\frac{1}{1 + e^{-z}}\n```\n");
    expect(countFormulas(html)).toBe(2);
    expect(html).toContain("katex-display");
    expect(html).toContain("<code>w1 = 1</code>");
  });
});
