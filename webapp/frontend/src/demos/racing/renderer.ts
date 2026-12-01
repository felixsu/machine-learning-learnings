// Procedural top-down circuit and car renderer, ported from the original game
// (game-simple-racing/public/js/renderer.js) with types added. It draws turf,
// asphalt, curbs, the start line, skid marks, particles, the car, the 48-car
// ghost swarm, sensor rays and the pedal-coloured racing line.
//
// The track keeps the same dark asphalt in both colour themes, like a real
// broadcast view; the panels around it follow the web app's theme.

import { CAR_CONFIG, type GhostCar, type Pt, type RaceState, type Track, type TrajectoryPoint } from "./engine";

interface Particle extends Pt {
  vx: number;
  vy: number;
  radius: number;
  alpha: number;
  decay: number;
  color: string;
}

export interface RenderOptions {
  showSensors?: boolean;
  ghostCars?: GhostCar[] | null;
  racingLine?: TrajectoryPoint[] | null;
  prevRacingLine?: TrajectoryPoint[] | null;
}

export class RaceRenderer {
  private ctx: CanvasRenderingContext2D;
  private dpr = Math.min(window.devicePixelRatio || 1, 2);
  private trackCanvas = document.createElement("canvas");
  private skidCanvas = document.createElement("canvas");
  private cachedTrackId: string | null = null;
  private prevWheelLeft: Pt | null = null;
  private prevWheelRight: Pt | null = null;
  private particles: Particle[] = [];
  private crashBurstSpawned = false;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d", { alpha: false })!;
  }

  private ensureBufferSize(target: HTMLCanvasElement, worldWidth: number, worldHeight: number) {
    const w = Math.round(worldWidth * this.dpr);
    const h = Math.round(worldHeight * this.dpr);
    if (target.width !== w || target.height !== h) {
      target.width = w;
      target.height = h;
      return true;
    }
    return false;
  }

  resetDynamicEffects(track: Track) {
    this.ensureBufferSize(this.skidCanvas, track.worldWidth, track.worldHeight);
    const sctx = this.skidCanvas.getContext("2d")!;
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.clearRect(0, 0, this.skidCanvas.width, this.skidCanvas.height);
    this.prevWheelLeft = null;
    this.prevWheelRight = null;
    this.particles = [];
    this.crashBurstSpawned = false;
  }

  private traceClosedLoop(ctx: CanvasRenderingContext2D, points: Pt[]) {
    if (!points.length) return;
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
  }

  /** Grass, verge, asphalt, curbs and start line: drawn once per track into an offscreen canvas. */
  private buildStaticTrackLayer(track: Track) {
    const W = track.worldWidth;
    const H = track.worldHeight;
    this.ensureBufferSize(this.trackCanvas, W, H);
    const ctx = this.trackCanvas.getContext("2d", { alpha: false })!;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // 1. Mowed turf
    ctx.fillStyle = "#132d1e";
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.024)";
    ctx.lineWidth = 28;
    for (let offset = -H; offset < W + H; offset += 56) {
      ctx.beginPath();
      ctx.moveTo(offset, 0);
      ctx.lineTo(offset + H * 0.65, H);
      ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = "rgba(0, 0, 0, 0.12)";
    for (let i = 0; i < 420; i++) {
      const gx = ((i * 173 + 41) % (W - 8)) + 4;
      const gy = ((i * 293 + 97) % (H - 8)) + 4;
      ctx.fillRect(gx, gy, 2, 2);
    }

    const roadWidth = track.halfWidth * 2;

    // 2. Run-off shoulder, 3. asphalt, racing groove, dashed centre line
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    this.traceClosedLoop(ctx, track.centerline);
    ctx.strokeStyle = "#0c1a12";
    ctx.lineWidth = roadWidth + 24;
    ctx.stroke();
    this.traceClosedLoop(ctx, track.centerline);
    ctx.strokeStyle = "#252b36";
    ctx.lineWidth = roadWidth;
    ctx.stroke();
    this.traceClosedLoop(ctx, track.centerline);
    ctx.strokeStyle = "#2b323f";
    ctx.lineWidth = roadWidth * 0.64;
    ctx.stroke();
    ctx.setLineDash([14, 16]);
    this.traceClosedLoop(ctx, track.centerline);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.16)";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // 4. Red and white curbs just outside the collision walls
    const N = track.segmentCount;
    const curbThickness = 6.5;
    const shift = curbThickness * 0.42;
    for (let i = 0; i < N; i++) {
      const next = (i + 1) % N;
      ctx.strokeStyle = Math.floor(i / 3) % 2 === 0 ? "#dc2626" : "#f1f5f9";
      ctx.lineWidth = curbThickness;
      ctx.lineCap = "butt";
      const n0 = track.normals[i];
      const n1 = track.normals[next];
      ctx.beginPath();
      ctx.moveTo(track.outerWall[i].x + n0.x * shift, track.outerWall[i].y + n0.y * shift);
      ctx.lineTo(track.outerWall[next].x + n1.x * shift, track.outerWall[next].y + n1.y * shift);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(track.innerWall[i].x - n0.x * shift, track.innerWall[i].y - n0.y * shift);
      ctx.lineTo(track.innerWall[next].x - n1.x * shift, track.innerWall[next].y - n1.y * shift);
      ctx.stroke();
    }
    ctx.save();
    ctx.strokeStyle = "rgba(248, 250, 252, 0.72)";
    ctx.lineWidth = 1.5;
    this.traceClosedLoop(ctx, track.outerWall);
    ctx.stroke();
    this.traceClosedLoop(ctx, track.innerWall);
    ctx.stroke();
    ctx.restore();

    // 5. Chequered start/finish line, direction chevrons, grid box
    const startPt = track.centerline[0];
    ctx.save();
    ctx.translate(startPt.x, startPt.y);
    ctx.rotate(track.spawn.heading);
    const rows = 12;
    const cellW = 6;
    const cellH = (track.halfWidth * 2 - 4) / rows;
    const topY = -track.halfWidth + 2;
    for (let c = 0; c < 2; c++) {
      for (let r = 0; r < rows; r++) {
        ctx.fillStyle = (r + c) % 2 === 0 ? "#f8fafc" : "#0f172a";
        ctx.fillRect(c * cellW - cellW, topY + r * cellH, cellW, cellH);
      }
    }
    ctx.strokeStyle = "rgba(248, 250, 252, 0.22)";
    ctx.lineWidth = 2;
    for (const aheadX of [36, 52]) {
      ctx.beginPath();
      ctx.moveTo(aheadX - 6, -9);
      ctx.lineTo(aheadX + 3, 0);
      ctx.lineTo(aheadX - 6, 9);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(248, 250, 252, 0.35)";
    ctx.beginPath();
    ctx.moveTo(-22, -12);
    ctx.lineTo(-8, -12);
    ctx.lineTo(-8, 12);
    ctx.lineTo(-22, 12);
    ctx.stroke();
    ctx.restore();

    this.cachedTrackId = track.id;
  }

  private updateSkidAndParticles(state: RaceState) {
    const car = state.car;
    const cosH = Math.cos(car.heading);
    const sinH = Math.sin(car.heading);
    const axleBack = -CAR_CONFIG.halfLength * 0.62;
    const trackHalf = CAR_CONFIG.halfWidth * 0.78;
    const leftWheel = { x: car.x + cosH * axleBack + sinH * trackHalf, y: car.y + sinH * axleBack - cosH * trackHalf };
    const rightWheel = { x: car.x + cosH * axleBack - sinH * trackHalf, y: car.y + sinH * axleBack + cosH * trackHalf };

    const leaveSkid = state.status === "running" && (car.drifting || (car.braking && car.speed > 155));
    if (leaveSkid && this.prevWheelLeft && this.prevWheelRight) {
      const sctx = this.skidCanvas.getContext("2d")!;
      sctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      sctx.strokeStyle = car.drifting ? "rgba(10, 12, 18, 0.34)" : "rgba(10, 12, 18, 0.2)";
      sctx.lineWidth = 3.2;
      sctx.lineCap = "round";
      for (const [from, to] of [
        [this.prevWheelLeft, leftWheel],
        [this.prevWheelRight, rightWheel],
      ]) {
        sctx.beginPath();
        sctx.moveTo(from.x, from.y);
        sctx.lineTo(to.x, to.y);
        sctx.stroke();
      }
      if (car.drifting && Math.random() < 0.45) {
        this.particles.push({
          x: (leftWheel.x + rightWheel.x) * 0.5,
          y: (leftWheel.y + rightWheel.y) * 0.5,
          vx: (Math.random() - 0.5) * 18,
          vy: (Math.random() - 0.5) * 18,
          radius: 3.5 + Math.random() * 2.5,
          alpha: 0.36,
          decay: 0.02,
          color: "203, 213, 225",
        });
      }
    }
    this.prevWheelLeft = leftWheel;
    this.prevWheelRight = rightWheel;

    if (state.status === "crashed" && !this.crashBurstSpawned) {
      this.crashBurstSpawned = true;
      const impact = state.crashPoint || { x: car.x, y: car.y };
      for (let i = 0; i < 26; i++) {
        const angle = (i / 26) * Math.PI * 2 + Math.random() * 0.3;
        const spd = 35 + Math.random() * 120;
        const isSpark = i % 2 === 0;
        this.particles.push({
          x: impact.x,
          y: impact.y,
          vx: Math.cos(angle) * spd,
          vy: Math.sin(angle) * spd,
          radius: isSpark ? 2.4 : 5.5,
          alpha: 0.92,
          decay: isSpark ? 0.032 : 0.018,
          color: isSpark ? "251, 146, 60" : "148, 163, 184",
        });
      }
    }

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.x += p.vx / 60;
      p.y += p.vy / 60;
      p.vx *= 0.94;
      p.vy *= 0.94;
      p.radius += 0.08;
      p.alpha -= p.decay;
      if (p.alpha <= 0.01) this.particles.splice(i, 1);
    }
  }

  private drawSensorRays(ctx: CanvasRenderingContext2D, state: RaceState) {
    if (!state.sensors?.rays) return;
    const { x, y } = state.car;
    ctx.save();
    ctx.lineWidth = 1.4;
    for (const ray of state.sensors.rays) {
      // green when far, amber mid-range, red close to a wall
      let stroke = "rgba(16, 185, 129, 0.55)";
      let dot = "#10b981";
      if (ray.normalized < 0.22) {
        stroke = "rgba(239, 68, 68, 0.8)";
        dot = "#ef4444";
      } else if (ray.normalized < 0.45) {
        stroke = "rgba(245, 158, 11, 0.7)";
        dot = "#f59e0b";
      }
      ctx.strokeStyle = stroke;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ray.hitX, ray.hitY);
      ctx.stroke();
      ctx.fillStyle = dot;
      ctx.beginPath();
      ctx.arc(ray.hitX, ray.hitY, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  private drawCar(ctx: CanvasRenderingContext2D, state: RaceState) {
    const car = state.car;
    const hl = CAR_CONFIG.halfLength;
    const hw = CAR_CONFIG.halfWidth;
    ctx.save();
    ctx.translate(car.x, car.y);
    ctx.rotate(car.heading);

    if (state.status !== "crashed") {
      const beam = ctx.createLinearGradient(hl, 0, hl + 48, 0);
      beam.addColorStop(0, "rgba(248, 250, 252, 0.16)");
      beam.addColorStop(1, "rgba(248, 250, 252, 0)");
      ctx.fillStyle = beam;
      ctx.beginPath();
      ctx.moveTo(hl - 1, -hw * 0.7);
      ctx.lineTo(hl + 48, -hw * 1.9);
      ctx.lineTo(hl + 48, hw * 1.9);
      ctx.lineTo(hl - 1, hw * 0.7);
      ctx.closePath();
      ctx.fill();
    }

    ctx.fillStyle = "rgba(0, 0, 0, 0.42)";
    ctx.beginPath();
    ctx.roundRect(-hl + 1, -hw + 2, hl * 2, hw * 2, 5);
    ctx.fill();

    const drawWheel = (wx: number, wy: number, steer: number) => {
      ctx.save();
      ctx.translate(wx, wy);
      ctx.rotate(steer);
      ctx.fillStyle = "#090d14";
      ctx.beginPath();
      ctx.roundRect(-4.2, -2.1, 8.4, 4.2, 1.3);
      ctx.fill();
      ctx.restore();
    };
    const frontSteer = car.steerInput * 0.42;
    drawWheel(-hl * 0.58, -hw - 0.6, 0);
    drawWheel(-hl * 0.58, hw + 0.6, 0);
    drawWheel(hl * 0.56, -hw - 0.6, frontSteer);
    drawWheel(hl * 0.56, hw + 0.6, frontSteer);

    if (car.throttling && state.status === "running") {
      const flicker = 4 + (state.tickCount % 3) * 2.2;
      ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
      ctx.beginPath();
      ctx.moveTo(-hl, -3.5);
      ctx.lineTo(-hl - flicker, -2.2);
      ctx.lineTo(-hl, -1);
      ctx.moveTo(-hl, 1);
      ctx.lineTo(-hl - flicker, 2.2);
      ctx.lineTo(-hl, 3.5);
      ctx.fill();
    }

    const body = ctx.createLinearGradient(-hl, -hw, hl, hw);
    if (state.status === "crashed") {
      body.addColorStop(0, "#7f1d1d");
      body.addColorStop(1, "#ef4444");
    } else {
      body.addColorStop(0, "#0284c7");
      body.addColorStop(0.55, "#38bdf8");
      body.addColorStop(1, "#0ea5e9");
    }
    ctx.fillStyle = body;
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.moveTo(hl, -hw * 0.52);
    ctx.quadraticCurveTo(hl + 1.5, 0, hl, hw * 0.52);
    ctx.lineTo(hl * 0.35, hw * 0.95);
    ctx.lineTo(-hl * 0.85, hw * 0.95);
    ctx.quadraticCurveTo(-hl, hw * 0.85, -hl, hw * 0.55);
    ctx.lineTo(-hl, -hw * 0.55);
    ctx.quadraticCurveTo(-hl, -hw * 0.85, -hl * 0.85, -hw * 0.95);
    ctx.lineTo(hl * 0.35, -hw * 0.95);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "rgba(248, 250, 252, 0.88)";
    ctx.fillRect(-hl * 0.75, -1.5, hl * 1.62, 3);
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.roundRect(-hl * 0.32, -hw * 0.58, hl * 0.82, hw * 1.16, 3);
    ctx.fill();
    ctx.fillStyle = "rgba(186, 230, 253, 0.35)";
    ctx.beginPath();
    ctx.roundRect(hl * 0.08, -hw * 0.48, hl * 0.34, hw * 0.96, 2);
    ctx.fill();
    ctx.fillStyle = "#090d14";
    ctx.fillRect(-hl + 0.5, -hw * 0.92, 3.4, hw * 1.84);

    // Brake lights glow while braking
    if (car.braking) {
      ctx.shadowColor = "#ef4444";
      ctx.shadowBlur = 10;
      ctx.fillStyle = "#ff3b3b";
    } else {
      ctx.fillStyle = "#7f1d1d";
    }
    ctx.fillRect(-hl - 0.5, -hw * 0.76, 2.2, 3.6);
    ctx.fillRect(-hl - 0.5, hw * 0.76 - 3.6, 2.2, 3.6);
    ctx.shadowBlur = 0;
    ctx.restore();
  }

  private drawRacingLines(ctx: CanvasRenderingContext2D, line?: TrajectoryPoint[] | null, prev?: TrajectoryPoint[] | null) {
    // The previous record's line, dashed
    if (prev && prev.length > 1) {
      ctx.save();
      ctx.strokeStyle = "rgba(203, 213, 225, 0.24)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 6]);
      ctx.beginPath();
      ctx.moveTo(prev[0].x, prev[0].y);
      for (let i = 1; i < prev.length; i++) ctx.lineTo(prev[i].x, prev[i].y);
      ctx.stroke();
      ctx.restore();
    }
    // The best car's line, coloured by pedal: green accelerate, amber coast, red brake
    if (line && line.length > 1) {
      ctx.save();
      ctx.lineWidth = 2.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let i = 0; i < line.length - 1; i++) {
        const p0 = line[i];
        const p1 = line[i + 1];
        if (Math.hypot(p1.x - p0.x, p1.y - p0.y) > 90) continue; // lap wrap-around
        ctx.strokeStyle =
          p0.action === "brake"
            ? "rgba(239, 68, 68, 0.88)"
            : p0.action === "coast"
              ? "rgba(245, 158, 11, 0.82)"
              : "rgba(16, 185, 129, 0.78)";
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
      }
      const end = line[line.length - 1];
      if (end?.action === "crash") {
        ctx.strokeStyle = "rgba(239, 68, 68, 0.9)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(end.x - 5, end.y - 5);
        ctx.lineTo(end.x + 5, end.y + 5);
        ctx.moveTo(end.x + 5, end.y - 5);
        ctx.lineTo(end.x - 5, end.y + 5);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  private drawGhostSwarm(ctx: CanvasRenderingContext2D, ghosts: GhostCar[]) {
    const hl = CAR_CONFIG.halfLength;
    const hw = CAR_CONFIG.halfWidth;
    ctx.save();
    for (const g of ghosts) {
      if (g.isLeader) continue; // the leader is drawn as the full car on top
      ctx.save();
      ctx.translate(g.x, g.y);
      ctx.rotate(g.heading);
      if (g.status === "crashed") {
        ctx.fillStyle = "rgba(239, 68, 68, 0.16)";
        ctx.strokeStyle = "rgba(248, 113, 113, 0.3)";
      } else if (g.isChampionSeed) {
        ctx.fillStyle = "rgba(250, 204, 21, 0.34)";
        ctx.strokeStyle = "rgba(253, 224, 71, 0.72)";
      } else {
        ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
        ctx.strokeStyle = "rgba(125, 211, 252, 0.38)";
      }
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.roundRect(-hl, -hw, hl * 2, hw * 2, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = g.status === "crashed" ? "rgba(252, 165, 165, 0.25)" : "rgba(248, 250, 252, 0.45)";
      ctx.fillRect(hl * 0.25, -1.3, hl * 0.6, 2.6);
      ctx.restore();
    }
    ctx.restore();
  }

  render(track: Track, state: RaceState, { showSensors = false, ghostCars = null, racingLine = null, prevRacingLine = null }: RenderOptions = {}) {
    const W = track.worldWidth;
    const H = track.worldHeight;
    const resized = this.ensureBufferSize(this.canvas, W, H);
    if (resized || this.cachedTrackId !== track.id) {
      this.buildStaticTrackLayer(track);
      this.ensureBufferSize(this.skidCanvas, W, H);
    }
    this.updateSkidAndParticles(state);

    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this.trackCanvas, 0, 0);
    ctx.drawImage(this.skidCanvas, 0, 0);
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    if (racingLine || prevRacingLine) this.drawRacingLines(ctx, racingLine, prevRacingLine);
    if (ghostCars?.length) this.drawGhostSwarm(ctx, ghostCars);
    if (showSensors) this.drawSensorRays(ctx, state);
    for (const p of this.particles) {
      ctx.fillStyle = `rgba(${p.color}, ${Math.max(0, p.alpha).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
      ctx.fill();
    }
    this.drawCar(ctx, state);
    if (state.status === "crashed" && state.crashPoint) {
      ctx.save();
      ctx.strokeStyle = "rgba(239, 68, 68, 0.9)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(state.crashPoint.x, state.crashPoint.y, 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
}
