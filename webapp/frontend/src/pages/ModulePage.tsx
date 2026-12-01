import { useEffect, useRef } from "react";
import { Link, NavLink, useLocation, useParams } from "react-router-dom";
import { api, type DocName, type Module, type Practical } from "../api";
import Markdown from "../components/Markdown";
import { DEMOS } from "../demos/registry";
import { PretrainedContext, useAsync, useCurriculum } from "../lib/hooks";
import { docDir } from "../lib/links";
import { builtOnModules, displayId, itemBase, practicalsUsing, type ItemKind } from "../lib/relations";

interface Tab {
  tab: string;
  label: string;
  doc?: DocName;
  path?: string;
}

const MODULE_TABS: Tab[] = [
  { tab: "overview", label: "Overview", doc: "README", path: "README.md" },
  { tab: "history", label: "History", doc: "HISTORY", path: "docs/HISTORY.md" },
  { tab: "how-it-works", label: "How it works", doc: "HOW_IT_WORKS", path: "docs/HOW_IT_WORKS.md" },
  { tab: "demo", label: "Demo" },
];

// A practical example has no history page; its demo is a hands-on lab.
const PRACTICAL_TABS: Tab[] = [
  { tab: "overview", label: "Overview", doc: "README", path: "README.md" },
  { tab: "how-it-works", label: "How it works", doc: "HOW_IT_WORKS", path: "docs/HOW_IT_WORKS.md" },
  { tab: "lab", label: "Lab" },
];

const DEMO_TAB: Record<ItemKind, string> = { module: "demo", practical: "lab" };

/** A history module (/m/:id/...) or a practical example (/practical/:id/...). */
export default function ModulePage({ kind = "module" }: { kind?: ItemKind }) {
  const { id = "", tab = "overview", "*": rest = "" } = useParams();
  const curriculum = useCurriculum();
  const items: Module[] = kind === "practical" ? curriculum?.practicals ?? [] : curriculum?.modules ?? [];
  const module = items.find((m) => m.id === id);
  const tabs = kind === "practical" ? PRACTICAL_TABS : MODULE_TABS;
  const base = itemBase(kind, id);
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

  const noun = kind === "practical" ? "Practical example" : "Module";
  if (!curriculum) return <p className="page-body status-line">Loading…</p>;
  if (!module) return <p className="page-body">Unknown {noun.toLowerCase()}. <Link to="/">Back to all modules</Link></p>;
  if (module.status !== "done") {
    return (
      <p className="page-body">
        {noun} {module.id} is planned but not built yet. <Link to="/plan">See the learning plan</Link>.
      </p>
    );
  }

  return (
    <>
      <div className="module-head" ref={headRef}>
        <div className="eyebrow">
          {kind === "practical" ? `Practical example ${displayId(module.id)}` : `Module ${module.id} · ${module.year}`}
        </div>
        <h1>{module.title}</h1>
        {kind === "practical" ? <BuiltOn practical={module as Practical} /> : <UsedInPractice moduleId={module.id} />}
      </div>
      <div className="module-tabs">
        <nav className="tabs" aria-label={`${noun} sections`}>
          {tabs.map((t) => (
            <NavLink key={t.tab} to={`${base}/${t.tab}`} className={() => (t.tab === tab ? "active" : "")}>
              {t.label}
            </NavLink>
          ))}
        </nav>
      </div>
      <div className="page-body">
        <TabContent module={module} kind={kind} tabs={tabs} tab={tab} rest={rest} />
      </div>
    </>
  );
}

/** "Built on" cards under a practical example's title: one per module it uses. */
function BuiltOn({ practical }: { practical: Practical }) {
  const modules = builtOnModules(useCurriculum(), practical);
  if (!modules.length) return null;
  return (
    <section className="built-on" aria-label="Built on these modules">
      <h2 className="built-on-title">Built on</h2>
      <ul className="built-on-list">
        {modules.map((m) => (
          <li key={m.id}>
            <Link to={`/m/${m.id}/overview`} className="built-on-card">
              <span className="built-on-id">{m.id}</span>
              <span className="built-on-name">{m.title}</span>
              <span className="built-on-why">{m.why}</span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** "Used in practice" links under a module's title, to the practical examples that build on it. */
function UsedInPractice({ moduleId }: { moduleId: string }) {
  const practicals = practicalsUsing(useCurriculum(), moduleId);
  if (!practicals.length) return null;
  return (
    <p className="used-in">
      <span className="used-in-label">Used in practice:</span>
      {practicals.map((p) => (
        <Link key={p.id} to={`${itemBase("practical", p.id)}/overview`} className="used-in-chip">
          {displayId(p.id)} · {p.title} →
        </Link>
      ))}
    </p>
  );
}

function TabContent({ module, kind, tabs, tab, rest }: { module: Module; kind: ItemKind; tabs: Tab[]; tab: string; rest: string }) {
  const site = useCurriculum()?.site;
  if (tab === "code") return <CodeView module={module} kind={kind} path={rest} />;
  if (tab === DEMO_TAB[kind]) {
    const Demo = module.demo ? DEMOS[module.demo] : undefined;
    if (!Demo) return <p>This {kind} has no demo yet.</p>;
    return (
      <PretrainedContext.Provider value={(module.demo && site?.publicMode && site.pretrained[module.demo]) || null}>
        <Demo moduleId={module.id} />
      </PretrainedContext.Provider>
    );
  }
  const t = tabs.find((x) => x.tab === tab && x.doc);
  if (!t?.doc || !t.path) return <p>Unknown tab.</p>;
  return <DocView module={module} doc={t.doc} path={t.path} />;
}

function DocView({ module, doc, path }: { module: Module; doc: DocName; path: string }) {
  const state = useAsync(() => api.doc(module.id, doc), [module.id, doc]);
  if (state.loading) return <p className="status-line">Loading…</p>;
  if (state.error) return <p className="error">{state.error}</p>;
  return <Markdown markdown={state.data!.markdown} baseDir={docDir(module.folder, path)} />;
}

function CodeView({ module, kind, path }: { module: Module; kind: ItemKind; path: string }) {
  const state = useAsync(() => api.fileText(module.id, path), [module.id, path]);
  return (
    <>
      <p className="status-line">
        <Link to={`${itemBase(kind, module.id)}/how-it-works`}>← How it works</Link> · <code>{module.folder}/{path}</code>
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
