// Draws the word map on a canvas: every word as a dot, the coloured words with
// labels and short trails of where they have just been, and the overlays of
// the Step and Use views (one training example, a search, an analogy).

import { cssVar } from "../../lib/hooks";

export interface Palette {
  bg: string;
  grid: string;
  dot: string;
  text: string;
  muted: string;
  halo: string;
  accent: string;
  pull: string;
  push: string;
  gold: string;
}

export function readPalette(): Palette {
  const v = (name: string, fallback: string) => cssVar(name) || fallback;
  return {
    bg: v("--surface-0", "#f6f5f2"),
    grid: v("--border", "#dddcd6"),
    dot: v("--text-muted", "#7c7b76"),
    text: v("--text-primary", "#0b0b0b"),
    muted: v("--text-secondary", "#52514e"),
    halo: v("--surface-0", "#f6f5f2"),
    accent: v("--accent", "#2a78d6"),
    pull: v("--good", "#0a7d0a"),
    push: v("--bad", "#e34948"),
    gold: v("--c3", "#eda100"),
  };
}

export interface MapScene {
  /** Display positions, [x0, y0, x1, y1, …] in map units. */
  xy: Float64Array;
  words: string[];
  /** Word id → colour, for the coloured (grouped) words. */
  colors: Map<number, string>;
  /** Words that get a label even without an overlay. */
  labelIds: number[];
  /** Recent positions of the coloured words (oldest first). */
  trails: Map<number, number[]>;
  /** The part of the map on screen: centre and half-width / half-height in map units. */
  view: { cx: number; cy: number; hx: number; hy: number };
  selected: number | null;
  /** Words joined to the selected word by a line (its nearest neighbours). */
  neighbours: number[];
  example: { center: number; context: number; negatives: number[] } | null;
  analogy: { a: number; b: number; c: number; answer: number | null } | null;
}

interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

export class MapRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private w = 0;
  private h = 0;
  private scene: MapScene | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /** Pixels per map unit: the same on both axes, so distances on screen are honest. */
  private scale(scene: MapScene) {
    const { hx, hy } = scene.view;
    return Math.min((this.w / 2 - 24) / hx, (this.h / 2 - 16) / hy);
  }

  private toScreen(scene: MapScene, i: number): [number, number] {
    const { cx, cy } = scene.view;
    const s = this.scale(scene);
    return [this.w / 2 + (scene.xy[2 * i] - cx) * s, this.h / 2 - (scene.xy[2 * i + 1] - cy) * s];
  }

  draw(scene: MapScene, pal: Palette) {
    this.scene = scene;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const W = Math.max(280, Math.round(rect.width || 760));
    const H = Math.max(220, Math.round(rect.height || 480));
    if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) {
      this.canvas.width = Math.round(W * dpr);
      this.canvas.height = Math.round(H * dpr);
    }
    this.w = W;
    this.h = H;
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const V = scene.words.length;
    const pos = (i: number) => this.toScreen(scene, i);

    // Axes through the centre of the map, faint.
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.moveTo(W / 2, 0);
    ctx.lineTo(W / 2, H);
    ctx.stroke();
    ctx.setLineDash([]);

    // Every word, as a small grey dot.
    ctx.fillStyle = pal.dot;
    ctx.globalAlpha = 0.45;
    for (let i = 0; i < V; i++) {
      if (scene.colors.has(i)) continue;
      const [x, y] = pos(i);
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Trails: where each coloured word has been over the last second or two.
    const { cx, cy } = scene.view;
    const s = this.scale(scene);
    for (const [id, trail] of scene.trails) {
      if (trail.length < 4) continue;
      ctx.strokeStyle = scene.colors.get(id) ?? pal.dot;
      ctx.lineWidth = 1.6;
      const n = trail.length / 2;
      for (let k = 1; k < n; k++) {
        ctx.globalAlpha = (k / n) * 0.45;
        ctx.beginPath();
        ctx.moveTo(W / 2 + (trail[2 * k - 2] - cx) * s, H / 2 - (trail[2 * k - 1] - cy) * s);
        ctx.lineTo(W / 2 + (trail[2 * k] - cx) * s, H / 2 - (trail[2 * k + 1] - cy) * s);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    const line = (a: number, b: number, color: string, width: number, dash: number[] = [], arrow = false) => {
      const [x1, y1] = pos(a);
      const [x2, y2] = pos(b);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      if (arrow) {
        const ang = Math.atan2(y2 - y1, x2 - x1);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(x2 - Math.cos(ang) * 6, y2 - Math.sin(ang) * 6);
        ctx.lineTo(x2 - Math.cos(ang - 0.45) * 15, y2 - Math.sin(ang - 0.45) * 15);
        ctx.lineTo(x2 - Math.cos(ang + 0.45) * 15, y2 - Math.sin(ang + 0.45) * 15);
        ctx.closePath();
        ctx.fill();
      }
    };

    // Overlays.
    if (scene.selected !== null) for (const n of scene.neighbours) line(scene.selected, n, pal.accent, 1.4, [4, 3]);
    if (scene.example) {
      for (const n of scene.example.negatives) line(scene.example.center, n, pal.push, 1.6, [5, 4]);
      line(scene.example.center, scene.example.context, pal.pull, 2.6);
    }
    if (scene.analogy) {
      const { a, b, c, answer } = scene.analogy;
      line(a, b, pal.accent, 2, [], true);
      if (answer !== null) line(c, answer, pal.gold, 2, [6, 4], true);
    }

    // Coloured words on top.
    for (const [id, color] of scene.colors) {
      const [x, y] = pos(id);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // Highlight rings for the words in an overlay.
    const ring = (i: number, color: string, r = 7.5) => {
      const [x, y] = pos(i);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.stroke();
    };
    const emphasised: [number, string][] = [];
    if (scene.example) {
      emphasised.push([scene.example.center, pal.accent], [scene.example.context, pal.pull]);
      for (const n of scene.example.negatives) emphasised.push([n, pal.push]);
    }
    if (scene.analogy) {
      const { a, b, c, answer } = scene.analogy;
      emphasised.push([a, pal.accent], [b, pal.accent], [c, pal.gold]);
      if (answer !== null) emphasised.push([answer, pal.gold]);
    }
    if (scene.selected !== null) {
      for (const n of scene.neighbours) emphasised.push([n, pal.accent]);
      emphasised.push([scene.selected, pal.gold]);
    }
    for (const [i, color] of emphasised) ring(i, color);

    // Labels: overlay words first, then the selected word's neighbours, then the
    // coloured words. A label that would cover an earlier one tries another side, or is skipped.
    const order: { id: number; strong: boolean; color: string | null }[] = [];
    const seen = new Set<number>();
    const add = (id: number, strong: boolean, color: string | null) => {
      if (id < 0 || id >= V || seen.has(id)) return;
      seen.add(id);
      order.push({ id, strong, color });
    };
    for (const [i, color] of emphasised) add(i, true, color);
    for (const id of scene.labelIds) add(id, false, scene.colors.get(id) ?? null);

    const taken: Box[] = [];
    ctx.textBaseline = "middle";
    for (const { id, strong, color } of order) {
      const [x, y] = pos(id);
      if (x < -20 || x > W + 20 || y < -20 || y > H + 20) continue;
      const text = scene.words[id];
      ctx.font = `${strong ? "700" : "600"} ${strong ? 12.5 : 11.5}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const tw = ctx.measureText(text).width;
      const spots: [number, number, CanvasTextAlign][] = [
        [x + 8, y, "left"],
        [x - 8, y, "right"],
        [x, y - 12, "center"],
        [x, y + 12, "center"],
      ];
      let placed = false;
      for (const [lx, ly, align] of spots) {
        const x0 = align === "left" ? lx : align === "right" ? lx - tw : lx - tw / 2;
        const box = { x0: x0 - 2, y0: ly - 7, x1: x0 + tw + 2, y1: ly + 7 };
        if (box.x0 < 0 || box.x1 > W || box.y0 < 0 || box.y1 > H) continue;
        if (taken.some((t) => overlaps(t, box))) continue;
        taken.push(box);
        ctx.textAlign = align;
        ctx.lineWidth = 3;
        ctx.strokeStyle = pal.halo;
        ctx.lineJoin = "round";
        ctx.strokeText(text, lx, ly);
        ctx.fillStyle = strong ? pal.text : color ?? pal.muted;
        ctx.fillText(text, lx, ly);
        placed = true;
        break;
      }
      if (!placed && strong) {
        // Overlay words are always labelled, even if they overlap.
        ctx.textAlign = "left";
        ctx.fillStyle = pal.text;
        ctx.fillText(text, x + 8, y);
      }
    }
  }

  /** The word under the pointer (within 12 px), if any. */
  hit(clientX: number, clientY: number): number | null {
    const scene = this.scene;
    if (!scene) return null;
    const rect = this.canvas.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * this.w;
    const py = ((clientY - rect.top) / rect.height) * this.h;
    let best: number | null = null;
    let bestD = 12;
    for (let i = 0; i < scene.words.length; i++) {
      const [x, y] = this.toScreen(scene, i);
      // Coloured words win ties, since they are the ones people click.
      const d = Math.hypot(x - px, y - py) - (scene.colors.has(i) ? 3 : 0);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }
}
