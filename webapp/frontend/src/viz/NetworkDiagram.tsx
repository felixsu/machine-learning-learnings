import { useState } from "react";
import { fmt, sfmt } from "../lib/format";

export interface NetNode {
  id: string;
  label: string;
  /** Column index (0 = inputs). */
  layer: number;
  /** Optional value shown inside / under the node (e.g. activation). */
  value?: string;
  color?: string;
}

export interface NetEdge {
  from: string;
  to: string;
  name: string;
  value: number;
  /** Change caused by the current iteration (0 = unchanged). */
  delta: number;
}

const W = 440;
const H = 280;

/**
 * Nodes in columns, one edge per weight. Edge thickness = size of the weight,
 * colour = sign (blue positive, red negative). Edges changed by the current
 * iteration glow and show their change.
 */
export default function NetworkDiagram({
  nodes,
  edges,
  caption,
  showChanges = true,
}: {
  nodes: NetNode[];
  edges: NetEdge[];
  caption?: string;
  showChanges?: boolean;
}) {
  const [hover, setHover] = useState<NetEdge | null>(null);
  const layers = Math.max(...nodes.map((n) => n.layer)) + 1;
  const pos = new Map<string, { x: number; y: number }>();
  for (let l = 0; l < layers; l++) {
    const col = nodes.filter((n) => n.layer === l);
    const x = 48 + (l * (W - 120)) / Math.max(1, layers - 1);
    col.forEach((n, i) => pos.set(n.id, { x, y: ((i + 1) * H) / (col.length + 1) }));
  }
  const maxAbs = Math.max(1e-9, ...edges.map((e) => Math.abs(e.value)));
  const nodeR = nodes.length > 10 ? 14 : 18;

  return (
    <div className="chart-wrap">
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="network diagram">
        {edges.map((e) => {
          const a = pos.get(e.from)!, b = pos.get(e.to)!;
          const changed = showChanges && Math.abs(e.delta) > 1e-12;
          const width = 0.8 + 5.5 * (Math.abs(e.value) / maxAbs);
          const color = e.value >= 0 ? "var(--pos)" : "var(--neg)";
          return (
            <g key={e.name} onMouseEnter={() => setHover(e)} onMouseLeave={() => setHover(null)} style={{ cursor: "default" }}>
              {changed && <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="var(--c3)" strokeWidth={width + 7} strokeOpacity={0.35} strokeLinecap="round" />}
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={color} strokeWidth={width} strokeOpacity={0.85} strokeLinecap="round" />
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth={14} />
            </g>
          );
        })}
        {nodes.map((n) => {
          const p = pos.get(n.id)!;
          return (
            <g key={n.id}>
              <circle cx={p.x} cy={p.y} r={nodeR} fill="var(--surface-1)" stroke={n.color ?? "var(--text-secondary)"} strokeWidth={n.color ? 2.5 : 1.5} />
              <text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={nodeR > 15 ? 12 : 10} fontWeight={600} fill="var(--text-primary)">
                {n.label}
              </text>
              {n.value && (
                <text x={p.x} y={p.y + nodeR + 13} textAnchor="middle" fontSize={11} fill="var(--text-secondary)" style={{ fontFamily: "var(--mono)" }}>
                  {n.value}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <p className="hint" style={{ margin: "4px 0 0", fontSize: 12.5, color: "var(--text-muted)" }}>
        {hover ? (
          <span style={{ fontFamily: "var(--mono)", color: "var(--text-primary)" }}>
            {hover.name} = {fmt(hover.value)} {Math.abs(hover.delta) > 1e-12 && `(changed ${sfmt(hover.delta)} this step)`}
          </span>
        ) : (
          caption ?? "Thickness = size of the weight · blue = positive, red = negative · glow = changed by this step · hover an edge for its value"
        )}
      </p>
    </div>
  );
}
