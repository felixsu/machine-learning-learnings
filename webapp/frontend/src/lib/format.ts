/** 4-decimal number with a real minus sign, e.g. −0.3106 (matches the docs). */
export function fmt(v: number, digits = 4): string {
  const s = v.toFixed(digits);
  return s.startsWith("-") ? `−${s.slice(1)}` : s;
}

/** Signed version: +0.0974 / −0.0974. */
export function sfmt(v: number, digits = 4): string {
  return v >= 0 ? `+${v.toFixed(digits)}` : `−${(-v).toFixed(digits)}`;
}

/** Signed, but tiny non-zero values in scientific notation so they don't look like 0: −3.2e−6. */
export function dfmt(v: number, digits = 4): string {
  if (v !== 0 && Math.abs(v) < 0.5 * 10 ** -digits) {
    const [m, e] = Math.abs(v).toExponential(1).split("e");
    return `${v < 0 ? "−" : "+"}${m}e${e.replace("-", "−")}`;
  }
  return sfmt(v, digits);
}

/** Wrap negatives in brackets for formulas: (−1). */
export function pfmt(v: number, digits = 4): string {
  return v < 0 ? `(${fmt(v, digits)})` : fmt(v, digits);
}

/** Short number for inputs like 4.5 or 0 (no trailing zeros). */
export function nfmt(v: number): string {
  const s = String(Math.round(v * 1e6) / 1e6);
  return s.startsWith("-") ? `−${s.slice(1)}` : s;
}

export const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);

export const seriesColor = (j: number) => `var(--c${j % 6})`;
