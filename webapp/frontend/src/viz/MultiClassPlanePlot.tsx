import { useEffect, useRef } from "react";
import type { Point, View } from "../api";
import { cssVar, useDark } from "../lib/hooks";
import type { PlaneLine } from "./PlanePlot";

interface Props {
  view: View;
  points: Point[];
  axisNames: [string, string];
  classNames: string[];
  lines: PlaneLine[];
  /** Returns class probabilities [p0, p1, p2] at (x, y) to tint winning territory. */
  probsAt: (x: number, y: number) => number[];
  /** Indices into `points` (train split) belonging to the active mini-batch. */
  batchHighlightIds: number[];
  guideRadii?: number[];
}

const SIZE = 400;
const PAD = { left: 42, right: 12, top: 12, bottom: 38 };
const PLOT = SIZE - PAD.left - PAD.right;

const CLASS_VARS = ["--c0", "--c1", "--c2"] as const;

function clipLine(w: [number, number], b: number, view: View): [number, number][] | null {
  const [[x0, x1], [y0, y1]] = [view.x, view.y];
  const pts: [number, number][] = [];
  if (Math.abs(w[1]) > 1e-12) {
    for (const x of [x0, x1]) {
      const y = -(w[0] * x + b) / w[1];
      if (y >= y0 - 1e-9 && y <= y1 + 1e-9) pts.push([x, y]);
    }
  }
  if (Math.abs(w[0]) > 1e-12) {
    for (const y of [y0, y1]) {
      const x = -(w[1] * y + b) / w[0];
      if (x >= x0 - 1e-9 && x <= x1 + 1e-9) pts.push([x, y]);
    }
  }
  const unique = pts.filter(
    (p, i) => pts.findIndex((q) => Math.abs(p[0] - q[0]) < 1e-9 && Math.abs(p[1] - q[1]) < 1e-9) === i,
  );
  return unique.length >= 2 ? [unique[0], unique[1]] : null;
}

function ticks(lo: number, hi: number): number[] {
  const span = hi - lo;
  const step = span > 4 ? 1 : span > 1.8 ? 0.5 : 0.25;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    out.push(Math.round(v * 100) / 100);
  }
  return out;
}

export default function MultiClassPlanePlot({
  view,
  points,
  axisNames,
  classNames,
  lines,
  probsAt,
  batchHighlightIds,
  guideRadii = [],
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dark = useDark();
  const sx = (x: number) => PAD.left + ((x - view.x[0]) / (view.x[1] - view.x[0])) * PLOT;
  const sy = (y: number) => PAD.top + ((view.y[1] - y) / (view.y[1] - view.y[0])) * PLOT;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = SIZE * dpr;
    canvas.height = SIZE * dpr;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);

    const colors = CLASS_VARS.map((v) => cssVar(v));
    const n = 64;
    const cell = PLOT / n;
    for (let r = 0; r < n; r++) {
      const y = view.y[1] - ((r + 0.5) / n) * (view.y[1] - view.y[0]);
      for (let c = 0; c < n; c++) {
        const x = view.x[0] + ((c + 0.5) / n) * (view.x[1] - view.x[0]);
        const probs = probsAt(x, y);
        let win = 0;
        for (let k = 1; k < probs.length; k++) {
          if (probs[k] > probs[win]) win = k;
        }
        const conf = Math.max(0, Math.min(1, (probs[win] - 1 / 3) / (2 / 3)));
        ctx.globalAlpha = 0.06 + 0.28 * conf;
        ctx.fillStyle = colors[win % colors.length];
        ctx.fillRect(PAD.left + c * cell, PAD.top + r * cell, cell + 0.5, cell + 0.5);
      }
    }
    ctx.globalAlpha = 1;
  }, [probsAt, view, dark]);

  const highlightSet = new Set(batchHighlightIds);

  const renderMarker = (p: Point, i: number) => {
    const cx = sx(p.x[0]);
    const cy = sy(p.x[1]);
    const color = `var(${CLASS_VARS[p.label % CLASS_VARS.length]})`;
    const isTest = p.split === "test";
    const dash = isTest ? "2 1.5" : undefined;
    const stroke = "var(--surface-1)";
    const r = points.length > 180 ? 3.8 : 4.4;

    // Distinct shape per class (circle, upward triangle, diamond) so class identity
    // never relies on colour alone (WCAG 1.4.1 Use of Color).
    if (p.label === 0) {
      return <circle key={i} cx={cx} cy={cy} r={r} fill={color} stroke={stroke} strokeWidth={1.3} strokeDasharray={dash} />;
    }
    if (p.label === 1) {
      const pts = `${cx.toFixed(1)},${(cy - r * 1.18).toFixed(1)} ${(cx - r * 1.08).toFixed(1)},${(cy + r * 0.9).toFixed(1)} ${(cx + r * 1.08).toFixed(1)},${(cy + r * 0.9).toFixed(1)}`;
      return <polygon key={i} points={pts} fill={color} stroke={stroke} strokeWidth={1.3} strokeDasharray={dash} />;
    }
    const pts = `${cx.toFixed(1)},${(cy - r * 1.18).toFixed(1)} ${(cx + r * 1.12).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r * 1.18).toFixed(1)} ${(cx - r * 1.12).toFixed(1)},${cy.toFixed(1)}`;
    return <polygon key={i} points={pts} fill={color} stroke={stroke} strokeWidth={1.3} strokeDasharray={dash} />;
  };

  return (
    <div className="plane-wrap">
      <canvas ref={canvasRef} aria-hidden="true" />
      <svg
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        role="img"
        aria-label={`2D territory plot of ${classNames.join(", ")} across ${axisNames[0]} and ${axisNames[1]}`}
      >
        <defs>
          <clipPath id="mc-plot-clip">
            <rect x={PAD.left} y={PAD.top} width={PLOT} height={PLOT} />
          </clipPath>
        </defs>

        <rect x={PAD.left} y={PAD.top} width={PLOT} height={PLOT} fill="none" stroke="var(--border)" />
        {ticks(view.x[0], view.x[1]).map((v) => (
          <g key={`x${v}`}>
            <line x1={sx(v)} x2={sx(v)} y1={PAD.top + PLOT} y2={PAD.top + PLOT + 4} stroke="var(--border)" />
            <text x={sx(v)} y={PAD.top + PLOT + 16} textAnchor="middle" fontSize="11" fill="var(--text-muted)">
              {v}
            </text>
          </g>
        ))}
        {ticks(view.y[0], view.y[1]).map((v) => (
          <g key={`y${v}`}>
            <line x1={PAD.left - 4} x2={PAD.left} y1={sy(v)} y2={sy(v)} stroke="var(--border)" />
            <text x={PAD.left - 7} y={sy(v) + 3.5} textAnchor="end" fontSize="11" fill="var(--text-muted)">
              {v}
            </text>
          </g>
        ))}
        <text x={PAD.left + PLOT / 2} y={SIZE - 4} textAnchor="middle" fontSize="12" fill="var(--text-secondary)">
          {axisNames[0]}
        </text>
        <text
          transform={`translate(12,${PAD.top + PLOT / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize="12"
          fill="var(--text-secondary)"
        >
          {axisNames[1]}
        </text>

        <g clipPath="url(#mc-plot-clip)">
          {guideRadii.map((rad) => (
            <circle
              key={rad}
              cx={sx(0)}
              cy={sy(0)}
              r={(rad / (view.x[1] - view.x[0])) * PLOT}
              fill="none"
              stroke="var(--text-muted)"
              strokeDasharray="4 4"
            />
          ))}
          {lines.map((l, j) => {
            const seg = clipLine(l.w, l.b, view);
            if (!seg) return null;
            return (
              <line
                key={j}
                x1={sx(seg[0][0])}
                y1={sy(seg[0][1])}
                x2={sx(seg[1][0])}
                y2={sy(seg[1][1])}
                stroke={l.color}
                strokeWidth={1.6}
                strokeDasharray="5 4"
                strokeOpacity={0.75}
              />
            );
          })}
          {points.map(renderMarker)}
          {Array.from(highlightSet).map((idx) => {
            const p = points[idx];
            if (!p) return null;
            return (
              <circle
                key={`hl-${idx}`}
                cx={sx(p.x[0])}
                cy={sy(p.x[1])}
                r={8.5}
                fill="none"
                stroke="var(--text-primary)"
                strokeWidth={2}
              />
            );
          })}
        </g>
      </svg>
    </div>
  );
}

export function MultiClassLegend({
  classNames,
  batchSize,
}: {
  classNames: string[];
  batchSize: number;
}) {
  return (
    <div className="plane-legend">
      <span>
        <svg width="13" height="13" aria-hidden="true">
          <circle cx="6.5" cy="6.5" r="4.5" fill="var(--c0)" />
        </svg>
        {classNames[0]}
      </span>
      <span>
        <svg width="13" height="13" aria-hidden="true">
          <polygon points="6.5,1.5 1.5,11 11.5,11" fill="var(--c1)" />
        </svg>
        {classNames[1]}
      </span>
      <span>
        <svg width="13" height="13" aria-hidden="true">
          <polygon points="6.5,1.2 11.8,6.5 6.5,11.8 1.2,6.5" fill="var(--c2)" />
        </svg>
        {classNames[2]}
      </span>
      <span>
        <svg width="15" height="15" aria-hidden="true">
          <circle cx="7.5" cy="7.5" r="5.8" fill="none" stroke="var(--text-primary)" strokeWidth="1.8" />
        </svg>
        {batchSize === 1 ? "example in this step" : `active mini-batch (${batchSize})`}
      </span>
    </div>
  );
}
