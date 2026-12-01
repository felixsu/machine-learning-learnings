import { useEffect } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { useCurriculum, type ThemeSetting } from "../lib/hooks";
import { slugify } from "../lib/links";
import { displayId, itemBase } from "../lib/relations";

const THEME_LABEL: Record<ThemeSetting, string> = { system: "◐ Auto", light: "☀ Light", dark: "☾ Dark" };

interface Props {
  open: boolean;
  onClose: () => void;
  themeSetting: ThemeSetting;
  onCycleTheme: () => void;
}

/** Main navigation: a sticky column on wide screens, an off-canvas drawer on narrow ones. */
export default function Sidebar({ open, onClose, themeSetting, onCycleTheme }: Props) {
  const curriculum = useCurriculum();
  const { pathname } = useLocation();

  // Escape closes the drawer (only listens while it is open).
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  return (
    <aside id="sidebar" className={`sidebar${open ? " open" : ""}`} aria-label="Main navigation">
      <Link to="/" className="brand">
        🧠 Learning ML History
      </Link>
      <nav className="side-nav">
        <NavLink to="/" end className="side-link">
          Modules
        </NavLink>
        <ul className="side-modules">
          {curriculum?.modules.map((m) => {
            const done = m.status === "done";
            const active = pathname.startsWith(`/m/${m.id}/`);
            const to = done ? `/m/${m.id}/overview` : `/plan#${slugify(m.planSection ?? "")}`;
            return (
              <li key={m.id}>
                <Link
                  to={to}
                  className={`side-module${active ? " active" : ""}${done ? "" : " planned"}`}
                  aria-current={active ? "page" : undefined}
                >
                  <span className="side-module-id">{m.id}</span>
                  <span className="side-module-title">{m.title}</span>
                </Link>
              </li>
            );
          })}
        </ul>
        {!!curriculum?.practicals?.length && (
          <>
            <Link to="/#practical" className="side-link">
              Practical examples
            </Link>
            <ul className="side-modules">
              {curriculum.practicals.map((p) => {
                const base = itemBase("practical", p.id);
                const active = pathname.startsWith(`${base}/`);
                return (
                  <li key={p.id}>
                    <Link
                      to={`${base}/overview`}
                      className={`side-module${active ? " active" : ""}`}
                      aria-current={active ? "page" : undefined}
                    >
                      <span className="side-module-id">{displayId(p.id)}</span>
                      <span className="side-module-title">{p.title}</span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          </>
        )}
        <NavLink to="/plan" className="side-link">
          Learning plan
        </NavLink>
      </nav>
      <button className="theme-toggle" onClick={onCycleTheme} title="Switch colour theme">
        {THEME_LABEL[themeSetting]}
      </button>
    </aside>
  );
}
