import { Link, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./api";
import { CurriculumContext, DarkContext, useAsync, useThemeSetting, type ThemeSetting } from "./lib/hooks";
import Home from "./pages/Home";
import ModulePage from "./pages/ModulePage";
import PlanPage from "./pages/PlanPage";

const NEXT_THEME: Record<ThemeSetting, ThemeSetting> = { system: "light", light: "dark", dark: "system" };
const THEME_LABEL: Record<ThemeSetting, string> = { system: "◐ Auto", light: "☀ Light", dark: "☾ Dark" };

export default function App() {
  const curriculum = useAsync(() => api.curriculum(), []);
  const theme = useThemeSetting();

  return (
    <DarkContext.Provider value={theme.dark}>
      <CurriculumContext.Provider value={curriculum.data}>
        <header className="topbar">
          <div className="container">
            <Link to="/" className="brand">
              🧠 Learning ML History
            </Link>
            <nav className="topnav">
              <NavLink to="/" end>
                Modules
              </NavLink>
              <NavLink to="/plan">Learning plan</NavLink>
            </nav>
            <button
              className="theme-toggle"
              onClick={() => theme.setSetting(NEXT_THEME[theme.setting])}
              title="Switch colour theme"
            >
              {THEME_LABEL[theme.setting]}
            </button>
          </div>
        </header>
        <main className="container">
          {curriculum.error && <p className="error">Could not reach the API: {curriculum.error}</p>}
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/plan" element={<PlanPage />} />
            <Route path="/m/:id" element={<Navigate to="overview" replace />} />
            <Route path="/m/:id/:tab/*" element={<ModulePage />} />
            <Route path="*" element={<p className="page-body">Page not found. <Link to="/">Go home</Link></p>} />
          </Routes>
        </main>
      </CurriculumContext.Provider>
    </DarkContext.Provider>
  );
}
