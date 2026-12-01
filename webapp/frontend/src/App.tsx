import { useCallback, useEffect, useState } from "react";
import { Link, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import Sidebar from "./components/Sidebar";
import { CurriculumContext, DarkContext, useAsync, useThemeSetting, type ThemeSetting } from "./lib/hooks";
import Home from "./pages/Home";
import ModulePage from "./pages/ModulePage";
import PlanPage from "./pages/PlanPage";

const NEXT_THEME: Record<ThemeSetting, ThemeSetting> = { system: "light", light: "dark", dark: "system" };

export default function App() {
  const curriculum = useAsync(() => api.curriculum(), []);
  const theme = useThemeSetting();
  const { pathname, hash } = useLocation();
  const [navOpen, setNavOpen] = useState(false);
  const closeNav = useCallback(() => setNavOpen(false), []);

  // Any navigation closes the mobile drawer.
  useEffect(() => setNavOpen(false), [pathname, hash]);

  // Moving to another page (home, plan, a different module) starts at the top.
  // Tab switches inside one module are handled by ModulePage; #anchors by Markdown.
  const page = pathname.split("/").slice(0, 3).join("/");
  useEffect(() => {
    if (!hash) window.scrollTo({ top: 0 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page]);

  // Keep the page behind the open drawer from scrolling.
  useEffect(() => {
    document.body.classList.toggle("nav-open", navOpen);
    return () => document.body.classList.remove("nav-open");
  }, [navOpen]);

  return (
    <DarkContext.Provider value={theme.dark}>
      <CurriculumContext.Provider value={curriculum.data}>
        <div className="app-shell">
          <Sidebar
            open={navOpen}
            onClose={closeNav}
            themeSetting={theme.setting}
            onCycleTheme={() => theme.setSetting(NEXT_THEME[theme.setting])}
          />
          {navOpen && <div className="sidebar-backdrop" onClick={closeNav} aria-hidden="true" />}
          <div className="app-main">
            <header className="mobile-bar">
              <button
                className="menu-button"
                onClick={() => setNavOpen((o) => !o)}
                aria-controls="sidebar"
                aria-expanded={navOpen}
                aria-label={navOpen ? "Close menu" : "Open menu"}
              >
                <span aria-hidden="true">☰</span>
              </button>
              <Link to="/" className="brand">
                🧠 Learning ML History
              </Link>
            </header>
            <main className="container">
              {curriculum.error && <p className="error">Could not reach the API: {curriculum.error}</p>}
              <Routes>
                <Route path="/" element={<Home />} />
                <Route path="/plan" element={<PlanPage />} />
                <Route path="/m/:id" element={<Navigate to="overview" replace />} />
                <Route path="/m/:id/:tab/*" element={<ModulePage />} />
                <Route path="/practical/:id" element={<Navigate to="overview" replace />} />
                <Route path="/practical/:id/:tab/*" element={<ModulePage kind="practical" />} />
                <Route path="*" element={<p className="page-body">Page not found. <Link to="/">Go home</Link></p>} />
              </Routes>
            </main>
          </div>
        </div>
      </CurriculumContext.Provider>
    </DarkContext.Provider>
  );
}
