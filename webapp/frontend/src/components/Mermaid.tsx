import { useEffect, useRef, useState } from "react";
import { useDark } from "../lib/hooks";

// Mermaid is large, so it's loaded only when a page actually has a diagram.
let mermaidPromise: Promise<typeof import("mermaid").default> | null = null;
let queue: Promise<unknown> = Promise.resolve();
let counter = 0;

function loadMermaid() {
  mermaidPromise ??= import("mermaid").then((m) => m.default);
  return mermaidPromise;
}

/** Mermaid keeps global state while rendering, so render one diagram at a time. */
function renderDiagram(code: string, dark: boolean): Promise<string> {
  const job = queue.then(async () => {
    const mermaid = await loadMermaid();
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: dark ? "dark" : "default",
      fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
    });
    const { svg } = await mermaid.render(`mermaid-${++counter}`, code);
    return svg;
  });
  queue = job.catch(() => undefined);
  return job;
}

export default function Mermaid({ code }: { code: string }) {
  const dark = useDark();
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    renderDiagram(code, dark).then(
      (svg) => {
        if (alive && ref.current) {
          ref.current.innerHTML = svg;
          // Wide diagrams (e.g. timelines) would shrink until the text is unreadable;
          // keep them at least 1000px wide (or their natural width) and let the box scroll.
          const el = ref.current.querySelector("svg");
          const natural = parseFloat(el?.style.maxWidth ?? "");
          if (el && natural > 0) el.style.minWidth = `${Math.min(natural, 1000)}px`;
          setError(null);
        }
      },
      (err: Error) => alive && setError(err.message),
    );
    return () => {
      alive = false;
    };
  }, [code, dark]);

  if (error) {
    return (
      <div className="mermaid-block">
        <p className="error">Diagram could not be drawn: {error}</p>
        <pre>{code}</pre>
      </div>
    );
  }
  return <div className="mermaid-block" ref={ref} aria-label="diagram" />;
}
