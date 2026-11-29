import type { Options } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

/**
 * Markdown features for the lesson docs, shared by <Markdown> and the tests.
 *
 * - remark-gfm: tables, strikethrough, autolinks (as on GitHub).
 * - remark-math + rehype-katex: `$...$` inline and `$$...$$` display formulas,
 *   rendered with KaTeX. GitHub renders the same syntax, so docs look alike there.
 */
export const REMARK_PLUGINS: NonNullable<Options["remarkPlugins"]> = [remarkGfm, remarkMath];

// throwOnError: false shows a bad formula in red instead of breaking the page.
// The docs test (math.test.ts) uses throwOnError: true so mistakes fail CI.
export const KATEX_OPTIONS = { throwOnError: false, strict: "warn" as const };

export const REHYPE_PLUGINS: NonNullable<Options["rehypePlugins"]> = [[rehypeKatex, KATEX_OPTIONS]];
