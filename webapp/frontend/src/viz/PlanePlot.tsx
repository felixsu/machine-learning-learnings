import { useEffect, useRef } from "react";
import type { Point, View } from "../api";
import { cssVar, useDark } from "../lib/hooks";

/** A line w[0]·x + w[1]·y + b = 0 drawn on the plane. */
export interface PlaneLine {
  w: [number, number];
  b: number;
  color: string; // CSS colour or var(--x)
  label?: string;
  /** Tint the side where w·x + b ≥ 0. */
  shade?: boolean;
  title?: string;
}

interface Props {
  view: View;
  points: Point[];
  axisNames: [string, string];
  lines: PlaneLine[];
  /** Output of the model (0..1) at any position, drawn as a soft background. */
  region?: (x: number, y: number) => number;
  highlight?: [number, number] | null;
  circleRadius?: number | null;
}

const SIZE = 400;
const PAD = { left: 40, right: 10, top: 10, bottom: 36 };
const PLOT = SIZE - PAD.left - PAD.right; // square plot area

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
  const unique = pts.filter((p, i) => pts.findIndex((q) => Math.abs(p[0] - q[0]) < 1e-9 && Math.abs(p[1] - q[1]) < 1e-9) === i);
  return unique.length >= 2 ? [unique[0], unique[1]] : null;
}

function shadePolygon(w: [number, number], b: number, view: View): [number, number][] {
  const sq: [number, number][] = [
    [view.x[0], view.y[0]],
    [view.x[1], view.y[0]],
    [view.x[1], view.y[1]],
    [view.x[0], view.y[1]],
  ];
  const z = sq.map(([x, y]) => w[0] * x + w[1] * y + b);
  const poly: [number, number][] = [];
  for (let k = 0; k < 4; k++) {
    const p = sq[k], q = sq[(k + 1) % 4], zp = z[k], zq = z[(k + 1) % 4];
    if (zp >= 0) poly.push(p);
    if (zp >= 0 !== zq >= 0) {
      const t = zp / (zp - zq);
      poly.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  }
  return poly;
}

function ticks(lo: number, hi: number): number[] {
  const span = hi - lo;
  const step = span > 4 ? 1 : span > 1.8 ? 0.5 : 0.25;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 100) / 100);
  return out;
}

export default function PlanePlot({ view, points, axisNames, lines, region, highlight, circleRadius }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dark = useDark();
  const sx = (x: number) => PAD.left + ((x - view.x[0]) / (view.x[1] - view.x[0])) * PLOT;
  const sy = (y: number) => PAD.top + ((view.y[1] - y) / (view.y[1] - view.y[0])) * PLOT;

  // Soft background: the model's output at every spot, drawn on a canvas for speed.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = SIZE * dpr;
    canvas.height = SIZE * dpr;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);
    if (!region) return;
    const n = 72;
    const cell = PLOT / n;
    const color = cssVar("--accent");
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const x = view.x[0] + ((c + 0.5) / n) * (view.x[1] - view.x[0]);
        const y = view.y[1] - ((r + 0.5) / n) * (view.y[1] - view.y[0]);
        const v = region(x, y);
        ctx.globalAlpha = 0.04 + 0.34 * v;
        ctx.fillStyle = color;
        ctx.fillRect(PAD.left + c * cell, PAD.top + r * cell, cell + 0.5, cell + 0.5);
      }
    }
    ctx.globalAlpha = 1;
  }, [region, view, dark]);

  const pt = (p: Point, i: number) => {
    const cx = sx(p.x[0]);
    const cy = sy(p.x[1]);
    const filled = p.label === 1;
    const cls = filled ? "var(--text-primary)" : "var(--surface-1)";
    const stroke = filled ? "var(--surface-1)" : "var(--text-secondary)";
    const r = points.length > 50 ? 3.2 : 7;
    return p.split === "test" ? (
      <rect key={i} x={cx - r} y={cy - r} width={2 * r} height={2 * r} fill={cls} stroke={stroke} strokeWidth={1.3} />
    ) : (
      <circle key={i} cx={cx} cy={cy} r={r} fill={cls} stroke={stroke} strokeWidth={1.3} />
    );
  };

  return (
    <div>
      <div className="plane-wrap">
        <canvas ref={canvasRef} />
        <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label="training data and decision lines">
          <defs>
            <clipPath id="plot-area">
              <rect x={PAD.left} y={PAD.top} width={PLOT} height={PLOT} />
            </clipPath>
          </defs>
          <rect x={PAD.left} y={PAD.top} width={PLOT} height={PLOT} fill="none" stroke="var(--border)" />
          {ticks(view.x[0], view.x[1]).map((v) => (
            <text key={`x${v}`} x={sx(v)} y={PAD.top + PLOT + 14} textAnchor="middle" fontSize={11} fill="var(--text-muted)">
              {v}
            </text>
          ))}
          {ticks(view.y[0], view.y[1]).map((v) => (
            <text key={`y${v}`} x={PAD.left - 6} y={sy(v) + 4} textAnchor="end" fontSize={11} fill="var(--text-muted)">
              {v}
            </text>
          ))}
          <text x={PAD.left + PLOT / 2} y={SIZE - 4} textAnchor="middle" fontSize={12} fill="var(--text-secondary)">
            {axisNames[0]}
          </text>
          <text
            transform={`translate(11 ${PAD.top + PLOT / 2}) rotate(-90)`}
            textAnchor="middle"
            fontSize={12}
            fill="var(--text-secondary)"
          >
            {axisNames[1]}
          </text>
          <g clipPath="url(#plot-area)">
            {lines
              .filter((l) => l.shade)
              .map((l, i) => {
                const poly = shadePolygon(l.w, l.b, view);
                return poly.length >= 3 ? (
                  <polygon
                    key={`s${i}`}
                    points={poly.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")}
                    fill={l.color}
                    fillOpacity={0.2}
                  />
                ) : null;
              })}
            {circleRadius ? (
              <circle
                cx={sx(0)}
                cy={sy(0)}
                r={(circleRadius / (view.x[1] - view.x[0])) * PLOT}
                fill="none"
                stroke="var(--text-secondary)"
                strokeDasharray="5 4"
                strokeWidth={1.3}
              />
            ) : null}
            {points.map(pt)}
            {lines.map((l, i) => {
              const seg = clipLine(l.w, l.b, view);
              if (!seg) return null;
              const [[ax, ay], [bx, by]] = seg;
              return (
                <line key={`l${i}`} x1={sx(ax)} y1={sy(ay)} x2={sx(bx)} y2={sy(by)} stroke={l.color} strokeWidth={2.4} strokeLinecap="round">
                  {l.title && <title>{l.title}</title>}
                </line>
              );
            })}
            {lines.map((l, i) => {
              const seg = clipLine(l.w, l.b, view);
              if (!seg || !l.label) return null;
              // Label near the end of the segment that's lower on screen, nudged inwards.
              const [p, q] = sy(seg[0][1]) > sy(seg[1][1]) ? [seg[0], seg[1]] : [seg[1], seg[0]];
              const len = Math.hypot(sx(q[0]) - sx(p[0]), sy(q[1]) - sy(p[1])) || 1;
              const lx = sx(p[0]) + ((sx(q[0]) - sx(p[0])) / len) * 16;
              const ly = sy(p[1]) + ((sy(q[1]) - sy(p[1])) / len) * 16;
              return (
                <text
                  key={`t${i}`}
                  x={lx}
                  y={ly + 4}
                  textAnchor="middle"
                  fontSize={12}
                  fontWeight={700}
                  fill="var(--text-primary)"
                  stroke="var(--surface-1)"
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  {l.label}
                </text>
              );
            })}
            {highlight && (
              <circle cx={sx(highlight[0])} cy={sy(highlight[1])} r={points.length > 50 ? 9 : 14} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            )}
          </g>
        </svg>
      </div>
    </div>
  );
}
