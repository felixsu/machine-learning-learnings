import { useMemo, useRef, useState } from "react";
import { fmt } from "../lib/format";

export interface Series {
  name: string;
  color: string;
  dash?: string;
  /** values[t] for t = 0..T (null = not measured at this t). */
  values: (number | null)[];
}

interface Props {
  series: Series[];
  cursor: number;
  onPick?: (t: number) => void;
  xLabel: string;
  /** Map a timeline index to the label shown on the x axis. */
  xFormat?: (t: number) => string;
  logY?: boolean;
  height?: number;
  /** Which series are visible (by name); undefined = all, with toggle chips. */
  initiallyVisible?: string[];
  bars?: boolean;
  yFormat?: (v: number) => string;
}

/** Round tick values (steps of 1, 2 or 5 × 10^k) covering [lo, hi]. */
export function niceTicks(lo: number, hi: number, count = 4): { ticks: number[]; lo: number; hi: number; step: number } {
  const raw = (hi - lo) / count || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= end + step / 2; v += step) ticks.push(Math.round(v / step) * step);
  return { ticks, lo: start, hi: end, step };
}

const W = 560;
const PAD = { left: 52, right: 12, top: 10, bottom: 30 };
const MAX_POINTS = 1200;

/** Multi-series line chart with a cursor at the current timeline position. */
export default function LineChart({
  series,
  cursor,
  onPick,
  xLabel,
  xFormat = String,
  logY,
  height = 230,
  initiallyVisible,
  bars,
  yFormat,
}: Props) {
  const [visible, setVisible] = useState<Set<string>>(() => new Set(initiallyVisible ?? series.map((s) => s.name)));
  const [hoverT, setHoverT] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const shown = series.filter((s) => visible.has(s.name));
  const T = Math.max(0, ...series.map((s) => s.values.length - 1));
  const plotW = W - PAD.left - PAD.right;
  const plotH = height - PAD.top - PAD.bottom;

  const [yMin, yMax] = useMemo(() => {
    let lo = Infinity, hi = -Infinity;
    for (const s of shown) for (const v of s.values) if (v != null && (!logY || v > 0)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!isFinite(lo)) return [0, 1];
    if (bars) lo = Math.min(0, lo);
    if (lo === hi) { lo -= 1; hi += 1; }
    if (!logY) { const nice = niceTicks(lo, hi); return [nice.lo, nice.hi]; }
    return [lo, hi];
  }, [shown, logY, bars]);

  const sx = (t: number) => PAD.left + (T === 0 ? 0 : (t / T) * plotW);
  const sy = (v: number) => {
    const f = logY ? (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin) || 1) : (v - yMin) / (yMax - yMin);
    return PAD.top + (1 - f) * plotH;
  };

  const paths = useMemo(() => {
    // Long runs are thinned to at most MAX_POINTS points per line (always keeping the last one).
    const stride = Math.max(1, Math.ceil((T + 1) / MAX_POINTS));
    const indices: number[] = [];
    for (let t = 0; t <= T; t += stride) indices.push(t);
    if (indices[indices.length - 1] !== T) indices.push(T);
    return shown.map((s) => {
      let d = "";
      let pen = false;
      for (const t of indices) {
        const v = s.values[t];
        if (v == null || (logY && v <= 0)) {
          pen = false;
          continue;
        }
        d += `${pen ? "L" : "M"}${sx(t).toFixed(1)},${sy(v).toFixed(1)}`;
        pen = true;
      }
      return { s, d };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown, T, yMin, yMax, logY]);

  const yTicks = useMemo(() => {
    if (logY) {
      const out: number[] = [];
      for (let e = Math.floor(Math.log10(yMin)); e <= Math.ceil(Math.log10(yMax)); e++) {
        const v = 10 ** e;
        if (v >= yMin * 0.999 && v <= yMax * 1.001) out.push(v);
      }
      return out;
    }
    return niceTicks(yMin, yMax).ticks;
  }, [yMin, yMax, logY]);
  const step = logY ? 1 : niceTicks(yMin, yMax).step;
  const formatY = yFormat ?? ((v: number) => fmt(v, Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)))));

  const pickT = (clientX: number) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * W;
    return Math.max(0, Math.min(T, Math.round(((x - PAD.left) / plotW) * T)));
  };

  const ht = hoverT;
  return (
    <div className="chart-wrap">
      <svg
        ref={svgRef}
        className="chart"
        viewBox={`0 0 ${W} ${height}`}
        onMouseMove={(e) => setHoverT(pickT(e.clientX))}
        onMouseLeave={() => setHoverT(null)}
        onClick={(e) => onPick?.(pickT(e.clientX))}
        style={{ cursor: onPick ? "pointer" : "default" }}
      >
        {yTicks.map((v, i) => (
          <g key={i}>
            <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={sy(v)} y2={sy(v)} />
            <text x={PAD.left - 6} y={sy(v) + 3.5} textAnchor="end">
              {logY ? v.toExponential(0) : formatY(v)}
            </text>
          </g>
        ))}
        <line className="axis" x1={PAD.left} x2={W - PAD.right} y1={PAD.top + plotH} y2={PAD.top + plotH} />
        {[0, 0.5, 1].map((f) => {
          const t = Math.round(f * T);
          return (
            <text key={f} x={sx(t)} y={height - 14} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>
              {xFormat(t)}
            </text>
          );
        })}
        <text x={PAD.left + plotW / 2} y={height - 2} textAnchor="middle">
          {xLabel}
        </text>
        {bars
          ? shown.map((s) =>
              s.values.map((v, t) =>
                v == null || t === 0 ? null : (
                  <rect
                    key={`${s.name}${t}`}
                    x={sx(t - 0.5) + 1}
                    width={Math.max(1, sx(1) - sx(0) - 2)}
                    y={sy(v)}
                    height={Math.max(0, sy(yMin) - sy(v))}
                    rx={2}
                    fill={s.color}
                    opacity={t === cursor ? 1 : 0.55}
                  />
                ),
              ),
            )
          : paths.map(({ s, d }) => <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} strokeLinejoin="round" />)}
        <line className="cursor" x1={sx(cursor)} x2={sx(cursor)} y1={PAD.top} y2={PAD.top + plotH} />
        {ht != null && <line className="grid" x1={sx(ht)} x2={sx(ht)} y1={PAD.top} y2={PAD.top + plotH} />}
      </svg>
      {ht != null && shown.length > 0 && (
        <div className="tooltip" style={{ left: `${Math.min(70, (sx(ht) / W) * 100)}%`, top: 8 }}>
          <div style={{ color: "var(--text-muted)" }}>
            {xLabel} {xFormat(ht)}
          </div>
          {shown.slice(0, 14).map((s) => {
            const v = s.values[ht];
            return (
              <div key={s.name}>
                <span style={{ color: s.color }}>■</span> {s.name}: {v == null ? "–" : fmt(v)}
              </div>
            );
          })}
        </div>
      )}
      {series.length > 1 && (
        <div className="legend">
          {series.map((s) => (
            <button
              key={s.name}
              className={`chip ${visible.has(s.name) ? "" : "off"}`}
              onClick={() => {
                const next = new Set(visible);
                if (next.has(s.name)) next.delete(s.name);
                else next.add(s.name);
                setVisible(next);
              }}
              title="Show / hide"
            >
              <i style={{ borderTopColor: s.color, borderTopStyle: s.dash ? "dashed" : "solid" }} />
              {s.name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
