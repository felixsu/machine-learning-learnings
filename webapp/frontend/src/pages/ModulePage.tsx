import { useEffect, useRef } from "react";
import { Link, NavLink, useLocation, useParams } from "react-router-dom";
import { api, type DocName, type Module } from "../api";
import Markdown from "../components/Markdown";
import { DEMOS } from "../demos/registry";
import { useAsync, useCurriculum } from "../lib/hooks";
import { docDir } from "../lib/links";

const TABS: { tab: string; label: string; doc?: DocName; path?: string }[] = [
  { tab: "overview", label: "Overview", doc: "README", path: "README.md" },
  { tab: "history", label: "History", doc: "HISTORY", path: "docs/HISTORY.md" },
  { tab: "how-it-works", label: "How it works", doc: "HOW_IT_WORKS", path: "docs/HOW_IT_WORKS.md" },
  { tab: "demo", label: "Demo" },
];

export default function ModulePage() {
  const { id = "", tab = "overview", "*": rest = "" } = useParams();
  const curriculum = useCurriculum();
  const module = curriculum?.modules.find((m) => m.id === id);
  const { hash } = useLocation();
  const headRef = useRef<HTMLDivElement>(null);
  const prevTab = useRef(tab);

  // Switching tabs while scrolled down: jump back to where the sticky tab strip sits,
  // so the new tab starts at its top instead of mid-page.
  useEffect(() => {
    if (prevTab.current === tab) return;
    prevTab.current = tab;
    const head = headRef.current;
    if (!head || hash) return;
    const headerH = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--header-h")) || 0;
    const top = head.getBoundingClientRect().bottom + window.scrollY - headerH;
    if (window.scrollY > top) window.scrollTo({ top });
  }, [tab, hash]);

  if (!curriculum) return <p className="page-body status-line">Loading…</p>;
  if (!module) return <p className="page-body">Unknown module. <Link to="/">Back to all modules</Link></p>;
  if (module.status !== "done") {
    return (
      <p className="page-body">
        Module {module.id} is planned but not built yet. <Link to="/plan">See the learning plan</Link>.
      </p>
    );
  }

  return (
    <>
      <div className="module-head" ref={headRef}>
        <div className="eyebrow">
          Module {module.id} · {module.year}
        </div>
        <h1>{module.title}</h1>
      </div>
      <div className="module-tabs">
        <nav className="tabs" aria-label="Module sections">
          {TABS.map((t) => (
            <NavLink key={t.tab} to={`/m/${id}/${t.tab}`} className={() => (t.tab === tab ? "active" : "")}>
              {t.label}
            </NavLink>
          ))}
        </nav>
      </div>
      <div className="page-body">
        <TabContent module={module} tab={tab} rest={rest} />
      </div>
    </>
  );
}

function TabContent({ module, tab, rest }: { module: Module; tab: string; rest: string }) {
  if (tab === "code") return <CodeView module={module} path={rest} />;
  if (tab === "demo") {
    const Demo = module.demo ? DEMOS[module.demo] : undefined;
    return Demo ? <Demo moduleId={module.id} /> : <p>This module has no demo yet.</p>;
  }
  const t = TABS.find((x) => x.tab === tab && x.doc);
  if (!t?.doc || !t.path) return <p>Unknown tab.</p>;
  return <DocView module={module} doc={t.doc} path={t.path} />;
}

function DocView({ module, doc, path }: { module: Module; doc: DocName; path: string }) {
  const state = useAsync(() => api.doc(module.id, doc), [module.id, doc]);
  if (state.loading) return <p className="status-line">Loading…</p>;
  if (state.error) return <p className="error">{state.error}</p>;
  return <Markdown markdown={state.data!.markdown} baseDir={docDir(module.folder, path)} />;
}

function CodeView({ module, path }: { module: Module; path: string }) {
  const state = useAsync(() => api.fileText(module.id, path), [module.id, path]);
  return (
    <>
      <p className="status-line">
        <Link to={`/m/${module.id}/how-it-works`}>← How it works</Link> · <code>{module.folder}/{path}</code>
      </p>
      {state.loading && <p className="status-line">Loading…</p>}
      {state.error && <p className="error">{state.error}</p>}
      {state.data !== null && (
        <div className="codeview">
          <table>
            <tbody>
              {state.data.replace(/\n$/, "").split("\n").map((line, n) => (
                <tr key={n}>
                  <td className="ln">{n + 1}</td>
                  <td className="src">{line || " "}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
