// The live 23 → 16 → 8 → 2 network diagram, ported from game-simple-racing's
// public/js/ai-theory.js. Edges: blue positive, red negative, thickness =
// weight size. Nodes are filled by their current activation. The selected
// neuron's incoming weights are drawn strongly.

import { cssVar } from "../../lib/hooks";
import { FEATURE_METADATA, LAYER_SIZES, type FeatureMeta, type PolicyTrace } from "./engine";

export interface NodeRef {
  layer: number;
  index: number;
}

export interface NodeBox extends NodeRef {
  x: number;
  y: number;
  r: number;
}

const color = (name: string, fallback: string) => cssVar(name) || fallback;
const fmt = (v: number, digits = 2) => `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;

export const GROUP_TOKEN: Record<FeatureMeta["group"], string> = {
  Kinematics: "--c0",
  "Curb Alignment": "--c2",
  "Wall Rays": "--c3",
  Lookahead: "--c4",
};

/** Draw the network; returns the node positions (in CSS pixels) for click hit-testing. */
export function drawNetwork(canvas: HTMLCanvasElement, trace: PolicyTrace, selected: NodeRef): { boxes: NodeBox[]; w: number; h: number } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(320, Math.round(rect.width || 620));
  const H = Math.max(290, Math.round(rect.height || 330));
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const pal = {
    bg: color("--surface-1", "#fcfcfb"),
    surface: color("--surface-0", "#f6f5f2"),
    border: color("--border", "#dddcd6"),
    textPrimary: color("--text-primary", "#0b0b0b"),
    textSecondary: color("--text-secondary", "#52514e"),
    textMuted: color("--text-muted", "#7c7b76"),
    pos: color("--pos", "#2a78d6"),
    neg: color("--neg", "#e34948"),
    good: color("--good", "#0a7d0a"),
    gold: color("--c3", "#eda100"),
  };
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const narrow = W < 480;
  const colX = [narrow ? 52 : 64, Math.round(W * 0.37), Math.round(W * 0.64), W - (narrow ? 70 : 84)];
  const top = 32;
  const usable = H - top - 16;
  const column = (count: number, layer: number, r: number): NodeBox[] =>
    Array.from({ length: count }, (_, i) => ({
      x: colX[layer],
      y: count === 1 ? top + usable / 2 : top + (i / (count - 1)) * usable,
      r,
      layer,
      index: i,
    }));
  const cols = [column(LAYER_SIZES[0], 0, 4.5), column(LAYER_SIZES[1], 1, 6.5), column(LAYER_SIZES[2], 2, 8.5), column(LAYER_SIZES[3], 3, 13)];

  ctx.fillStyle = pal.textMuted;
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ["23 inputs", "16 hidden", "8 hidden", "2 outputs"].forEach((label, i) => ctx.fillText(label, colX[i], 17));

  const edges = (from: NodeBox[], to: NodeBox[], weights: Float64Array[], layer: number) => {
    ctx.save();
    ctx.lineCap = "round";
    to.forEach((dst, j) => {
      const isSel = selected.layer === layer && selected.index === j;
      from.forEach((src, i) => {
        const w = weights[j][i];
        const abs = Math.abs(w);
        if (!isSel && abs < 0.08) return;
        const norm = Math.min(1, abs / 1.1);
        ctx.globalAlpha = isSel ? 0.28 + norm * 0.68 : 0.05 + norm * 0.22;
        ctx.strokeStyle = w >= 0 ? pal.pos : pal.neg;
        ctx.lineWidth = isSel ? 0.9 + norm * 2.5 : 0.5 + norm * 1.1;
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(dst.x, dst.y);
        ctx.stroke();
      });
    });
    ctx.restore();
  };
  edges(cols[0], cols[1], trace.hidden1.weights, 1);
  edges(cols[1], cols[2], trace.hidden2.weights, 2);
  edges(cols[2], cols[3], trace.output.weights, 3);

  const node = (n: NodeBox, activation: number, stroke: string, label: string | null, labelLeft = false) => {
    const isSel = selected.layer === n.layer && selected.index === n.index;
    const a = Math.max(-1, Math.min(1, activation));
    ctx.save();
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fillStyle = pal.surface;
    ctx.fill();
    if (Math.abs(a) > 0.02) {
      ctx.globalAlpha = 0.14 + Math.abs(a) * 0.68;
      ctx.fillStyle = a >= 0 ? pal.pos : pal.neg;
      ctx.fill();
    }
    ctx.restore();
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.lineWidth = isSel ? 2.6 : 1.3;
    ctx.strokeStyle = isSel ? pal.gold : stroke;
    ctx.stroke();
    if (label) {
      ctx.fillStyle = isSel ? pal.textPrimary : pal.textSecondary;
      ctx.font = `${isSel ? "700 " : ""}10px ui-monospace, Menlo, monospace`;
      ctx.textAlign = labelLeft ? "right" : "left";
      ctx.fillText(label, labelLeft ? n.x - n.r - 5 : n.x + n.r + 5, n.y + 3);
    }
  };

  const meta = FEATURE_METADATA as readonly FeatureMeta[];
  cols[0].forEach((n, i) =>
    node(n, trace.features[i], color(GROUP_TOKEN[meta[i].group], pal.border), i % 2 === 0 ? meta[i].code : null, true),
  );
  cols[1].forEach((n, j) => node(n, trace.hidden1.a[j], pal.textMuted, null));
  cols[2].forEach((n, j) => node(n, trace.hidden2.a[j], pal.textSecondary, narrow ? null : `h2[${j}]`));
  node(cols[3][0], trace.output.a[0], pal.good, `pedal ${fmt(trace.output.a[0])}`);
  node(cols[3][1], trace.output.a[1], pal.pos, `steer ${fmt(trace.output.a[1])}`);

  return { boxes: cols.flat(), w: W, h: H };
}

/** The neuron under a click, if any (only hidden and output neurons can be selected). */
export function hitNode(e: { clientX: number; clientY: number }, canvas: HTMLCanvasElement, layout: { boxes: NodeBox[]; w: number; h: number } | null): NodeBox | null {
  if (!layout) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const x = ((e.clientX - rect.left) / rect.width) * layout.w;
  const y = ((e.clientY - rect.top) / rect.height) * layout.h;
  return layout.boxes.find((n) => n.layer >= 1 && Math.hypot(x - n.x, y - n.y) <= n.r + 5) ?? null;
}

export interface NeuronMath {
  title: string;
  z: number;
  bias: number;
  activation: number;
  terms: { name: string; w: number; input: number; product: number }[];
}

/** The selected neuron's weighted sum, with its largest terms first (top 6). */
export function neuronMath(trace: PolicyTrace, sel: NodeRef): NeuronMath {
  const meta = FEATURE_METADATA as readonly FeatureMeta[];
  let title: string;
  let layer = trace.output;
  let inputs: ArrayLike<number> = trace.hidden2.a;
  let names: string[] = Array.from({ length: LAYER_SIZES[2] }, (_, i) => `h2[${i}]`);
  if (sel.layer === 1) {
    title = `Hidden neuron h1[${sel.index}]: 23 weights + bias`;
    layer = trace.hidden1;
    inputs = trace.features;
    names = meta.map((m) => `x[${m.index}] ${m.code}`);
  } else if (sel.layer === 2) {
    title = `Hidden neuron h2[${sel.index}]: 16 weights + bias`;
    layer = trace.hidden2;
    inputs = trace.hidden1.a;
    names = Array.from({ length: LAYER_SIZES[1] }, (_, i) => `h1[${i}]`);
  } else {
    title = sel.index === 0 ? "Output 0: pedal (accelerate / coast / brake)" : "Output 1: steering (left / straight / right)";
  }
  const row = layer.weights[sel.index];
  const terms = Array.from(row, (w, i) => ({ name: names[i], w, input: inputs[i], product: w * inputs[i] }))
    .sort((a, b) => Math.abs(b.product) - Math.abs(a.product) || Math.abs(b.w) - Math.abs(a.w))
    .slice(0, 6);
  return { title, z: layer.z[sel.index], bias: layer.biases[sel.index], activation: layer.a[sel.index], terms };
}
