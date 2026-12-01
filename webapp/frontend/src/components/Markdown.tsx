import { Children, isValidElement, useEffect, type ReactElement, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import { Link, useLocation } from "react-router-dom";
import "katex/dist/katex.min.css";
import { useCurriculum } from "../lib/hooks";
import { resolveLink, slugify } from "../lib/links";
import { linkTargets } from "../lib/relations";
import { REHYPE_PLUGINS, REMARK_PLUGINS } from "../lib/markdownPlugins";
import Mermaid from "./Mermaid";

function textOf(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (isValidElement(node)) return textOf((node.props as { children?: ReactNode }).children);
  return "";
}

function heading(Tag: "h1" | "h2" | "h3" | "h4") {
  return ({ children }: { children?: ReactNode }) => <Tag id={slugify(textOf(children))}>{children}</Tag>;
}

/**
 * Renders a markdown file from the repo.
 * baseDir: the file's directory inside the repo (e.g. "02-multilayer-backprop-1986/docs"),
 * used to resolve its relative links and images.
 */
export default function Markdown({ markdown, baseDir }: { markdown: string; baseDir: string }) {
  const curriculum = useCurriculum();
  const modules = linkTargets(curriculum);
  const location = useLocation();

  // After the content renders, jump to the #anchor in the URL (if any).
  useEffect(() => {
    if (!location.hash) return;
    const id = decodeURIComponent(location.hash.slice(1));
    const timer = window.setTimeout(() => document.getElementById(id)?.scrollIntoView(), 50);
    return () => window.clearTimeout(timer);
  }, [location.hash, markdown]);

  const components: Components = {
    h1: heading("h1"),
    h2: heading("h2"),
    h3: heading("h3"),
    h4: heading("h4"),
    pre({ children }) {
      const child = Children.toArray(children)[0] as ReactElement<{ className?: string; children?: ReactNode }>;
      if (isValidElement(child) && child.props.className === "language-mermaid") {
        return <Mermaid code={textOf(child.props.children).trimEnd()} />;
      }
      return <pre>{children}</pre>;
    },
    a({ href = "", children }) {
      const target = resolveLink(href, baseDir, modules, curriculum?.repoUrl);
      switch (target.kind) {
        case "route":
          return <Link to={target.to}>{children}</Link>;
        case "anchor":
          return <a href={`#${target.hash}`}>{children}</a>;
        default:
          return (
            <a href={target.url} target="_blank" rel="noreferrer">
              {children}
            </a>
          );
      }
    },
    img({ src = "", alt }) {
      const target = resolveLink(src, baseDir, modules, curriculum?.repoUrl);
      const url = target.kind === "asset" || target.kind === "external" ? target.url : src;
      return <img src={url} alt={alt ?? ""} loading="lazy" />;
    },
  };

  return (
    <article className="markdown">
      <ReactMarkdown remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS} components={components}>
        {markdown}
      </ReactMarkdown>
    </article>
  );
}
