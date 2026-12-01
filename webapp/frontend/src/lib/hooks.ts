import { createContext, useContext, useEffect, useState } from "react";
import type { Curriculum } from "../api";

// ---- async data --------------------------------------------------------------
export interface Async<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
}

export function useAsync<T>(load: () => Promise<T>, deps: unknown[]): Async<T> {
  const [state, setState] = useState<Async<T>>({ data: null, error: null, loading: true });
  useEffect(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true, error: null }));
    load().then(
      (data) => alive && setState({ data, error: null, loading: false }),
      (err: Error) => alive && setState({ data: null, error: err.message, loading: false }),
    );
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export const CurriculumContext = createContext<Curriculum | null>(null);

/** On the public site: the labels of the runs this demo has pre-trained (null = training is live). */
export const PretrainedContext = createContext<string[] | null>(null);
export const useCurriculum = () => useContext(CurriculumContext);

// ---- theme ---------------------------------------------------------------------
export type ThemeSetting = "system" | "light" | "dark";
const STORAGE_KEY = "ml-history-theme";

function readSetting(): ThemeSetting {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v === "light" || v === "dark" || v === "system") return v;
  } catch {
    /* storage unavailable */
  }
  return "system";
}

function systemDark() {
  return typeof window !== "undefined" && window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export function useThemeSetting() {
  const [setting, setSetting] = useState<ThemeSetting>(readSetting);
  const [osDark, setOsDark] = useState(systemDark);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setOsDark(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (setting === "system") delete root.dataset.theme;
    else root.dataset.theme = setting;
    try {
      localStorage.setItem(STORAGE_KEY, setting);
    } catch {
      /* storage unavailable */
    }
  }, [setting]);

  const dark = setting === "dark" || (setting === "system" && osDark);
  return { setting, setSetting, dark };
}

export const DarkContext = createContext(false);
export const useDark = () => useContext(DarkContext);

/** Read a CSS custom property (e.g. "--c0") so canvas drawing uses the theme's colours. */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
