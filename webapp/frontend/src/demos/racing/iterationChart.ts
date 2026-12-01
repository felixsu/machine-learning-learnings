// Per-generation convergence chart on a canvas, ported from game-simple-racing's
// public/js/ai-chart.js. Before any car finishes it plots track progress (%);
// afterwards it plots lap time, with crashed generations in a red band on top.
// Gold dots are new records. Clicking a dot replays that generation.

import { cssVar } from "../../lib/hooks";
import type { IterationSummary } from "./engine";

interface Point {
  iteration: number;
  x: number;
  y: number;
  summary: IterationSummary;
}

const color = (name: string, fallback: string) => cssVar(name) || fallback;

export class IterationChart {
  private ctx: CanvasRenderingContext2D;
  private dpr = Math.min(window.devicePixelRatio || 1, 2);
  private history: IterationSummary[] = [];
  private selected: number | null = null;
  private hover: number | null = null;
  private points: Point[] = [];
  private w = 560;
  private h = 230;

  constructor(
    private canvas: HTMLCanvasElement,
    private onSelect: (iteration: number) => void,
  ) {
    this.ctx = canvas.getContext("2d")!;
    canvas.addEventListener("pointermove", this.onMove);
    canvas.addEventListener("pointerleave", this.onLeave);
    canvas.addEventListener("click", this.onClick);
  }

  destroy() {
    this.canvas.removeEventListener("pointermove", this.onMove);
    this.canvas.removeEventListener("pointerleave", this.onLeave);
    this.canvas.removeEventListener("click", this.onClick);
  }

  private onMove = (e: PointerEvent) => {
    const hit = this.hitTest(e);
    const next = hit ? hit.iteration : null;
    if (next !== this.hover) {
      this.hover = next;
      this.canvas.style.cursor = hit ? "pointer" : "default";
      this.render();
    }
  };

  private onLeave = () => {
    if (this.hover !== null) {
      this.hover = null;
      this.canvas.style.cursor = "default";
      this.render();
    }
  };

  private onClick = (e: MouseEvent) => {
    const hit = this.hitTest(e);
    if (hit) this.onSelect(hit.iteration);
  };

  private hitTest(e: MouseEvent): Point | null {
    const rect = this.canvas.getBoundingClientRect();
    if (!this.points.length || rect.width <= 0 || rect.height <= 0) return null;
    const x = ((e.clientX - rect.left) / rect.width) * this.w;
    const y = ((e.clientY - rect.top) / rect.height) * this.h;
    let best: Point | null = null;
    let bestDist = 22;
    for (const pt of this.points) {
      const dx = Math.abs(pt.x - x);
      const dist = dx + Math.abs(pt.y - y) * 0.35;
      if (dx <= 16 && dist < bestDist) {
        bestDist = dist;
        best = pt;
      }
    }
    return best;
  }

  setData(history: IterationSummary[], selected: number | null) {
    this.history = history;
    this.selected = selected;
    this.render();
  }

  private palette() {
    return {
      bg: color("--surface-1", "#fcfcfb"),
      border: color("--border", "#dddcd6"),
      textPrimary: color("--text-primary", "#0b0b0b"),
      textSecondary: color("--text-secondary", "#52514e"),
      textMuted: color("--text-muted", "#7c7b76"),
      accent: color("--c0", "#2a78d6"),
      gold: color("--c3", "#eda100"),
      good: color("--good", "#0a7d0a"),
      bad: color("--bad", "#c03030"),
    };
  }

  render() {
    const rect = this.canvas.getBoundingClientRect();
    const W = Math.max(280, Math.round(rect.width || 560));
    const H = Math.max(180, Math.round(rect.height || 230));
    this.w = W;
    this.h = H;
    const tw = Math.round(W * this.dpr);
    const th = Math.round(H * this.dpr);
    if (this.canvas.width !== tw || this.canvas.height !== th) {
      this.canvas.width = tw;
      this.canvas.height = th;
    }
    const pal = this.palette();
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const padLeft = 54;
    const padTop = 28;
    const plotW = W - padLeft - 16;
    const plotH = H - padTop - 30;
    this.points = [];

    if (!this.history.length) {
      this.drawGrid(pal, padLeft, padTop, plotW, plotH);
      ctx.fillStyle = pal.textSecondary;
      ctx.font = "600 13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Train to record one dot per generation", padLeft + plotW / 2, padTop + plotH / 2 - 4);
      ctx.fillStyle = pal.textMuted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText("Click a dot to replay that generation's best car", padLeft + plotW / 2, padTop + plotH / 2 + 16);
      return;
    }

    const solved = this.history.filter((h) => h.solved && h.bestTimeMs !== null);
    if (solved.length) this.renderLapTimes(pal, padLeft, padTop, plotW, plotH, solved);
    else this.renderProgress(pal, padLeft, padTop, plotW, plotH);
    this.renderHeader(pal, W);
  }

  private drawGrid(pal: ReturnType<IterationChart["palette"]>, x: number, y: number, w: number, h: number) {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    for (let r = 0; r <= 4; r++) {
      const gy = y + (r / 4) * h;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + w, gy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.stroke();
    ctx.restore();
  }

  private xFor(i: number, n: number, padLeft: number, plotW: number) {
    return n <= 1 ? padLeft + plotW * 0.5 : padLeft + (i / (n - 1)) * plotW;
  }

  private dashedLine(pal: ReturnType<IterationChart["palette"]>, pts: [number, number][]) {
    if (pts.length < 2) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = pal.textMuted;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    ctx.restore();
  }

  private bestLine(pal: ReturnType<IterationChart["palette"]>) {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    this.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke();
    ctx.restore();
  }

  private renderProgress(pal: ReturnType<IterationChart["palette"]>, padLeft: number, padTop: number, plotW: number, plotH: number) {
    const ctx = this.ctx;
    this.drawGrid(pal, padLeft, padTop, plotW, plotH);
    ctx.fillStyle = pal.textMuted;
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.textAlign = "right";
    for (let r = 0; r <= 4; r++) ctx.fillText(`${100 - r * 25}%`, padLeft - 7, padTop + (r / 4) * plotH + 3.5);
    const n = this.history.length;
    const yFor = (pct: number) => padTop + (1 - pct / 100) * plotH;
    this.dashedLine(pal, this.history.map((h, i) => [this.xFor(i, n, padLeft, plotW), yFor(h.medianProgressPct)]));
    this.history.forEach((h, i) =>
      this.points.push({ iteration: h.iteration, x: this.xFor(i, n, padLeft, plotW), y: yFor(h.bestProgressPct), summary: h }),
    );
    this.bestLine(pal);
    this.drawPoints(pal, padTop, plotH);
  }

  private renderLapTimes(
    pal: ReturnType<IterationChart["palette"]>,
    padLeft: number,
    padTop: number,
    plotW: number,
    plotH: number,
    solved: IterationSummary[],
  ) {
    const ctx = this.ctx;
    const hasUnsolved = this.history.some((h) => !h.solved);
    const band = hasUnsolved ? 22 : 0;
    const timeTop = padTop + band;
    const timeH = plotH - band;

    let minMs = Infinity;
    let maxMs = -Infinity;
    for (const s of solved) {
      const t = s.bestTimeMs!;
      minMs = Math.min(minMs, t);
      maxMs = Math.max(maxMs, t);
      if (s.medianTimeMs !== null && s.medianTimeMs > maxMs) maxMs = Math.min(t * 1.35, s.medianTimeMs);
    }
    const span = Math.max(400, maxMs - minMs);
    const yMax = maxMs + span * 0.14;
    const yMin = Math.max(500, minMs - span * 0.14);

    if (hasUnsolved) {
      ctx.save();
      ctx.fillStyle = pal.bad;
      ctx.globalAlpha = 0.08;
      ctx.fillRect(padLeft, padTop, plotW, band - 3);
      ctx.restore();
      ctx.fillStyle = pal.bad;
      ctx.font = "600 9.5px ui-monospace, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.fillText("crash", padLeft - 7, padTop + 12);
    }
    this.drawGrid(pal, padLeft, timeTop, plotW, timeH);
    ctx.fillStyle = pal.textMuted;
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.textAlign = "right";
    for (let r = 0; r <= 4; r++) {
      const ms = yMax - (r / 4) * (yMax - yMin);
      ctx.fillText(`${(ms / 1000).toFixed(2)}s`, padLeft - 7, timeTop + (r / 4) * timeH + 3.5);
    }
    const n = this.history.length;
    const yForTime = (ms: number) => timeTop + Math.max(0, Math.min(1, (yMax - ms) / Math.max(1, yMax - yMin))) * timeH;
    this.dashedLine(
      pal,
      this.history.flatMap((h, i): [number, number][] =>
        h.medianTimeMs !== null ? [[this.xFor(i, n, padLeft, plotW), yForTime(Math.min(yMax, h.medianTimeMs))]] : [],
      ),
    );
    this.history.forEach((h, i) =>
      this.points.push({
        iteration: h.iteration,
        x: this.xFor(i, n, padLeft, plotW),
        y: h.solved && h.bestTimeMs !== null ? yForTime(h.bestTimeMs) : padTop + (1 - h.bestProgressPct / 100) * (band - 6) + 3,
        summary: h,
      }),
    );
    this.bestLine(pal);
    this.drawPoints(pal, padTop, plotH);
  }

  private drawPoints(pal: ReturnType<IterationChart["palette"]>, padTop: number, plotH: number) {
    const ctx = this.ctx;
    const n = this.points.length;
    ctx.fillStyle = pal.textMuted;
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    const step = Math.max(1, Math.ceil((n - 1) / Math.max(1, Math.min(n, 8) - 1)));
    for (let i = 0; i < n; i += step) ctx.fillText(`#${this.points[i].iteration}`, this.points[i].x, padTop + plotH + 18);
    if (n > 1 && (n - 1) % step !== 0) ctx.fillText(`#${this.points[n - 1].iteration}`, this.points[n - 1].x, padTop + plotH + 18);

    for (const pt of this.points) {
      const selected = pt.iteration === this.selected;
      const hover = pt.iteration === this.hover;
      if (selected || hover) {
        ctx.save();
        ctx.strokeStyle = selected ? pal.textPrimary : pal.border;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(pt.x, padTop);
        ctx.lineTo(pt.x, padTop + plotH);
        ctx.stroke();
        ctx.restore();
      }
      let fill = pal.accent;
      let r = n > 36 ? 2.8 : 3.6;
      if (!pt.summary.solved) fill = pal.bad;
      else if (pt.summary.isNewRecord) {
        fill = pal.gold;
        r += 0.9;
      }
      if (selected || hover) r += 2;
      ctx.beginPath();
      ctx.fillStyle = fill;
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();
      if (selected) {
        ctx.strokeStyle = pal.textPrimary;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }
  }

  private renderHeader(pal: ReturnType<IterationChart["palette"]>, W: number) {
    const ctx = this.ctx;
    const active = this.hover ?? this.selected ?? this.history[this.history.length - 1]?.iteration;
    const pt = this.points.find((p) => p.iteration === active);
    ctx.fillStyle = pal.textMuted;
    ctx.font = "11.5px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("generation", 12, 17);
    if (!pt) return;
    const s = pt.summary;
    const metric = s.solved && s.bestTimeMs !== null ? `${(s.bestTimeMs / 1000).toFixed(3)}s` : `crash ${s.bestProgressPct.toFixed(1)}%`;
    ctx.textAlign = "right";
    ctx.fillStyle = s.solved ? pal.good : pal.bad;
    ctx.font = "600 11.5px ui-monospace, Menlo, monospace";
    ctx.fillText(`gen #${s.iteration}: ${metric} · ${s.solvedCount}/${s.populationSize} finished`, W - 12, 17);
  }
}
