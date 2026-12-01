// The Lab's state machine: one race simulation, one trainer per track and mode,
// a 60 Hz loop, and the Turbo worker. Ported from game-simple-racing's
// public/js/main.js with the DOM code taken out: React renders the controls and
// reads a small snapshot (getSnapshot / subscribe), and calls the methods below.
//
// The instance outlives the React component (see getLab), so training keeps its
// history when you switch to another tab of the page and come back.

import {
  FIXED_DT,
  OBSERVATION_DIM,
  RaceSimulation,
  SeparableCmaTrainer,
  TRACK_PRESETS,
  createInitialMeanWeights,
  deserializeWeights,
  extractPolicyFeatures,
  inspectPolicyForward,
  selectControls,
  type Controls,
  type GhostCar,
  type IterationSummary,
  type PolicyTrace,
  type RaceMode,
  type RaceState,
  type Track,
  type TrackId,
} from "./engine";
import { RaceRenderer } from "./renderer";

export type LabView = "drive" | "train" | "brain";
export type TrainSpeed = "4x" | "1x" | "turbo";
export const POPULATION = 48;
export const QUICK_TRAIN_ITERATIONS = 15;

type Trainer = InstanceType<typeof SeparableCmaTrainer>;
type LiveSession = ReturnType<Trainer["createLiveSession"]>;
interface LiveSnapshot {
  done: boolean;
  activeCount: number;
  populationSize: number;
  leaderState: RaceState;
  ghostCars: GhostCar[];
}

export interface RunResult {
  kind: "finished" | "crashed";
  isNewRecord: boolean;
  timeMs: number | null;
  progressPct: number;
  completedLaps: number;
  mode: RaceMode;
  targetLaps: number;
}

export interface LabSnapshot {
  view: LabView;
  trackId: TrackId;
  trackName: string;
  trackHint: string;
  mode: RaceMode;
  showSensors: boolean;
  showRacingLine: boolean;
  speed: TrainSpeed;
  // telemetry
  badge: { text: string; tone: "ok" | "bad" | "info" };
  stage: string;
  waitingForLaunch: boolean;
  lapMs: number;
  totalMs: number;
  bestMs: number | null;
  speedKmh: number;
  progress: string;
  traction: "GRIP" | "DRIFT" | "IMPACT";
  pads: Controls;
  result: RunResult | null;
  // training
  training: boolean;
  stepping: boolean;
  quickTrainLeft: number;
  iteration: number;
  history: IterationSummary[];
  selectedIteration: number | null;
  // brain
  trace: PolicyTrace | null;
  brainLabel: string;
  frozen: boolean;
}

const NO_CONTROLS: Controls = { accelerate: false, brake: false, turnLeft: false, turnRight: false };
const KEY_TO_CONTROL: Record<string, keyof Controls> = {
  ArrowUp: "accelerate",
  KeyW: "accelerate",
  ArrowDown: "brake",
  KeyS: "brake",
  ArrowLeft: "turnLeft",
  KeyA: "turnLeft",
  ArrowRight: "turnRight",
  KeyD: "turnRight",
};
const UI_INTERVAL_MS = 100; // telemetry refresh for React (the canvas itself draws at 60 fps)

export function formatSeconds(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "--";
  return `${(Math.max(0, ms) / 1000).toFixed(3).padStart(6, "0")}s`;
}

export class RacingLab {
  private sim: InstanceType<typeof RaceSimulation>;
  private renderer: RaceRenderer | null = null;
  private mainCanvas: HTMLCanvasElement | null = null;
  private miniRenderer: RaceRenderer | null = null;
  private trainers = new Map<string, Trainer>();
  private trainer: Trainer | null = null;
  private liveSession: LiveSession | null = null;
  private worker: Worker | null = null;
  private workerFailed = false;

  private view: LabView = "drive";
  private trackId: TrackId = "circuit";
  private mode: RaceMode = "1-lap";
  private showSensors = false;
  private showRacingLine = true;
  private speed: TrainSpeed = "4x";

  private waitingForLaunch = true;
  private result: RunResult | null = null;
  private bestMs = new Map<string, number>();
  private keyControls: Controls = { ...NO_CONTROLS };
  private padControls: Controls = { ...NO_CONTROLS };

  private training = false;
  private stopAfterCurrent = false;
  private quickTrainLeft = 0;
  private replayWeights: Float64Array | null = null;
  private replaySummary: IterationSummary | null = null;
  private replayPauseTicks = 0;
  private readonly untrainedWeights = createInitialMeanWeights();
  private readonly features = new Float64Array(OBSERVATION_DIM);
  private trace: PolicyTrace | null = null;
  private frozen = false;

  private raf = 0;
  private lastFrame = 0;
  private accumulator = 0;
  private lastUiEmit = 0;
  private listeners = new Set<() => void>();
  private liveLeader: LiveSnapshot | null = null;
  private historyCopy: { source: IterationSummary[] | null; length: number; copy: IterationSummary[] } = {
    source: null,
    length: 0,
    copy: [],
  };
  private snapshot: LabSnapshot;

  constructor() {
    this.sim = new RaceSimulation({ trackId: this.trackId, mode: this.mode, computeSensors: true });
    this.snapshot = this.buildSnapshot();
  }

  // ------------------------------------------------------------ lifecycle --
  /** Start drawing into the page's canvases and listening to the keyboard. */
  attach(main: HTMLCanvasElement, mini: HTMLCanvasElement | null) {
    this.mainCanvas = main;
    this.renderer = new RaceRenderer(main);
    this.miniRenderer = mini ? new RaceRenderer(mini) : null;
    this.resetEffects();
    window.addEventListener("keydown", this.onKeyDown);
    window.addEventListener("keyup", this.onKeyUp);
    window.addEventListener("blur", this.clearKeys);
    document.addEventListener("visibilitychange", this.onVisibility);
    this.lastFrame = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  /** Stop drawing and listening (the component unmounted). Training pauses; history is kept. */
  detach() {
    cancelAnimationFrame(this.raf);
    window.removeEventListener("keydown", this.onKeyDown);
    window.removeEventListener("keyup", this.onKeyUp);
    window.removeEventListener("blur", this.clearKeys);
    document.removeEventListener("visibilitychange", this.onVisibility);
    this.pauseTraining();
    this.liveSession = null;
    this.clearKeys();
    this.renderer = null;
    this.miniRenderer = null;
    this.mainCanvas = null;
  }

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  getSnapshot = () => this.snapshot;

  private emit() {
    this.snapshot = this.buildSnapshot();
    this.lastUiEmit = performance.now();
    for (const fn of this.listeners) fn();
  }

  // -------------------------------------------------------------- settings --
  setView(view: LabView) {
    if (view === this.view) return;
    // Live training is only drawn in the Train view; leaving it pauses (history is kept).
    this.pauseTraining();
    this.liveSession = null;
    this.liveLeader = null;
    this.view = view;
    this.result = null;
    if (view === "drive") {
      this.resetManualRace();
    } else {
      this.waitingForLaunch = false;
      this.trainer = this.trainerFor();
      this.showChampionOrUntrained();
    }
    this.emit();
  }

  setTrack(trackId: TrackId) {
    if (!Object.hasOwn(TRACK_PRESETS, trackId)) return;
    this.trackId = trackId;
    this.onSelectionChanged();
  }

  setMode(mode: RaceMode) {
    this.mode = mode;
    this.onSelectionChanged();
  }

  setSensors(on: boolean) {
    this.showSensors = on;
    this.emit();
  }

  setRacingLine(on: boolean) {
    this.showRacingLine = on;
    this.emit();
  }

  setSpeed(speed: TrainSpeed) {
    this.speed = speed;
    if (this.training) {
      const single = this.stopAfterCurrent;
      this.liveSession = null;
      this.worker?.postMessage({ type: "pause" });
      this.startTraining(single);
    } else {
      this.emit();
    }
  }

  setPad(control: keyof Controls, down: boolean) {
    this.padControls[control] = down;
    this.emit();
  }

  toggleFreeze() {
    this.frozen = !this.frozen;
    this.emit();
  }

  // -------------------------------------------------------------- actions --
  restart() {
    this.result = null;
    if (this.view === "drive") {
      this.resetManualRace();
    } else if (this.replaySummary) {
      this.startReplay(this.replaySummary);
    } else if (this.trainer?.history.length) {
      this.replayChampion();
    } else {
      this.showChampionOrUntrained();
    }
    this.emit();
  }

  toggleTraining() {
    if (this.training && !this.stopAfterCurrent) {
      this.pauseTraining();
      if (this.trainer?.history.length) this.replayChampion();
    } else {
      this.startTraining(false);
    }
    this.emit();
  }

  stepOne() {
    this.startTraining(true);
    this.emit();
  }

  /** The Brain view's "Quick-train 15": Turbo generations, then watch the champion. */
  quickTrain() {
    this.trainer = this.trainerFor();
    this.quickTrainLeft = QUICK_TRAIN_ITERATIONS;
    this.training = true;
    this.stopAfterCurrent = false;
    this.runTurbo(false);
    this.emit();
  }

  replayChampion() {
    const history = this.trainer?.history ?? [];
    if (!history.length) return;
    let champ = history[history.length - 1];
    for (let i = history.length - 1; i >= 0; i--) {
      if (history[i].isNewRecord) {
        champ = history[i];
        break;
      }
    }
    this.pauseTraining();
    this.startReplay(champ);
    this.emit();
  }

  replayIteration(iteration: number) {
    const found = this.trainer?.history.find((s: IterationSummary) => s.iteration === iteration);
    if (!found) return;
    this.pauseTraining();
    this.startReplay(found);
    this.emit();
  }

  /** Forget this track's training and start again from generation 0 with fresh random noise. */
  resetAi() {
    this.pauseTraining();
    this.liveSession = null;
    this.replayWeights = null;
    this.replaySummary = null;
    this.trainer = this.trainerFor();
    const seed = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
    this.trainer.reset({ trackId: this.trackId, mode: this.mode, populationSize: POPULATION, seed });
    this.worker?.postMessage({ type: "syncCheckpoint", checkpoint: this.trainer.exportCheckpoint() });
    this.showChampionOrUntrained();
    this.emit();
  }

  // ----------------------------------------------------------- internals --
  private key() {
    return `${this.trackId}:${this.mode}`;
  }

  private trainerFor(): Trainer {
    const key = this.key();
    let t = this.trainers.get(key);
    if (!t) {
      t = new SeparableCmaTrainer({ trackId: this.trackId, mode: this.mode, populationSize: POPULATION });
      this.trainers.set(key, t);
    }
    return t;
  }

  private resetSim() {
    this.sim.reset({ trackId: this.trackId, mode: this.mode, computeSensors: true });
    this.resetEffects();
  }

  private resetEffects() {
    this.renderer?.resetDynamicEffects(this.sim.track);
    this.miniRenderer?.resetDynamicEffects(this.sim.track);
  }

  private onSelectionChanged() {
    this.result = null;
    if (this.view === "drive") {
      this.resetManualRace();
    } else {
      this.pauseTraining();
      this.liveSession = null;
      this.trainer = this.trainerFor();
      this.showChampionOrUntrained();
    }
    this.emit();
  }

  private showChampionOrUntrained() {
    if (this.trainer?.history.length) {
      this.replayChampion();
      return;
    }
    this.replaySummary = null;
    // The Brain view drives the untrained network so its inputs and neurons are live from the start.
    this.replayWeights = this.view === "brain" ? this.untrainedWeights : null;
    this.resetSim();
  }

  private resetManualRace() {
    this.resetSim();
    this.waitingForLaunch = true;
    this.result = null;
    this.accumulator = 0;
  }

  private startReplay(summary: IterationSummary) {
    if (!summary?.bestWeights) return;
    this.liveSession = null;
    this.replaySummary = summary;
    this.replayWeights = deserializeWeights(summary.bestWeights);
    this.replayPauseTicks = 0;
    this.resetSim();
  }

  private pauseTraining() {
    this.training = false;
    this.stopAfterCurrent = false;
    this.quickTrainLeft = 0;
    this.worker?.postMessage({ type: "pause" });
  }

  private startTraining(single: boolean) {
    this.trainer = this.trainerFor();
    this.stopAfterCurrent = single;
    this.training = true;
    this.replayWeights = null;
    this.replaySummary = null;
    if (this.speed === "turbo") {
      this.liveSession = null;
      const history = this.trainer.history;
      if (history.length) this.startReplay(history[history.length - 1]);
      this.runTurbo(single);
    } else {
      this.worker?.postMessage({ type: "pause" });
      if (!this.liveSession) {
        this.liveSession = this.trainer.createLiveSession();
        this.resetEffects();
      }
    }
  }

  private ensureWorker(): Worker | null {
    if (this.worker || this.workerFailed || typeof Worker === "undefined") return this.worker;
    try {
      this.worker = new Worker(new URL("./racing.worker.ts", import.meta.url), { type: "module" });
      this.worker.addEventListener("message", (event: MessageEvent) => {
        const msg = event.data;
        if (msg?.type === "iteration" && msg.summary) {
          if (msg.checkpoint && this.trainer) this.trainer.importCheckpoint(msg.checkpoint);
          this.onIteration(msg.summary, true);
        }
      });
      this.worker.addEventListener("error", () => {
        this.workerFailed = true;
        this.worker = null;
      });
    } catch {
      this.workerFailed = true;
      this.worker = null;
    }
    return this.worker;
  }

  /** Whole generations without drawing: in the worker, or (if workers are unavailable) here. */
  private runTurbo(single: boolean) {
    const worker = this.ensureWorker();
    if (worker && this.trainer) {
      worker.postMessage({ type: "syncCheckpoint", checkpoint: this.trainer.exportCheckpoint() });
      worker.postMessage({ type: single ? "stepOne" : "start" });
      return;
    }
    const trainer = this.trainer;
    const loop = () => {
      if (!this.training || this.trainer !== trainer || !trainer) return;
      this.onIteration(trainer.runIteration(), !single);
      if (!single && this.training) setTimeout(loop, 0);
    };
    setTimeout(loop, 0);
  }

  private onIteration(summary: IterationSummary, fromTurbo: boolean) {
    this.liveSession = null;
    if (summary.solved) {
      const ms = this.mode === "endless" ? summary.bestLapMs : summary.solveTimeMs;
      this.recordBest(ms);
    }

    if (this.quickTrainLeft > 0) {
      this.quickTrainLeft -= 1;
      if (!this.replaySummary || summary.isNewRecord) this.startReplay(summary);
      if (this.quickTrainLeft <= 0) this.replayChampion();
    } else if (fromTurbo && this.training && !this.stopAfterCurrent) {
      // Turbo: keep showing the newest record holder while generations fly by.
      if (!this.replaySummary || summary.isNewRecord) this.startReplay(summary);
    } else if (this.stopAfterCurrent || !this.training) {
      this.training = false;
      this.stopAfterCurrent = false;
      this.startReplay(summary);
    } else if (this.speed !== "turbo" && this.trainer) {
      this.liveSession = this.trainer.createLiveSession();
      this.resetEffects();
    }
    this.emit();
  }

  private recordBest(ms: number | null | undefined) {
    if (ms === null || ms === undefined) return false;
    const prev = this.bestMs.get(this.key());
    if (prev === undefined || ms < prev) {
      this.bestMs.set(this.key(), ms);
      return true;
    }
    return false;
  }

  // ------------------------------------------------------------- keyboard --
  private onKeyDown = (event: KeyboardEvent) => {
    if (this.view !== "drive" || event.metaKey || event.ctrlKey || event.altKey) return;
    const tag = (event.target as HTMLElement | null)?.tagName;
    if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;
    if (!this.trackOnScreen()) return; // scrolled away: leave the keys to the page
    if (event.code === "KeyR" && !event.repeat) {
      event.preventDefault();
      this.restart();
      return;
    }
    if (event.code === "KeyV" && !event.repeat) {
      event.preventDefault();
      this.setSensors(!this.showSensors);
      return;
    }
    const control = KEY_TO_CONTROL[event.code];
    if (control) {
      event.preventDefault(); // keep the arrow keys from scrolling the page while driving
      this.keyControls[control] = true;
    }
  };

  private onKeyUp = (event: KeyboardEvent) => {
    const control = KEY_TO_CONTROL[event.code];
    if (control) this.keyControls[control] = false;
  };

  private trackOnScreen() {
    const canvas = this.mainCanvas;
    if (!canvas) return false;
    const r = canvas.getBoundingClientRect();
    return r.bottom > 0 && r.top < window.innerHeight && r.height > 0;
  }

  private clearKeys = () => {
    this.keyControls = { ...NO_CONTROLS };
    this.padControls = { ...NO_CONTROLS };
  };

  private onVisibility = () => {
    if (!document.hidden) {
      this.lastFrame = performance.now();
      this.accumulator = 0;
    }
  };

  private controls(): Controls {
    return {
      accelerate: this.keyControls.accelerate || this.padControls.accelerate,
      brake: this.keyControls.brake || this.padControls.brake,
      turnLeft: this.keyControls.turnLeft || this.padControls.turnLeft,
      turnRight: this.keyControls.turnRight || this.padControls.turnRight,
    };
  }

  // ----------------------------------------------------------- the loop --
  private frame = (now: number) => {
    this.raf = requestAnimationFrame(this.frame);
    if (document.hidden) return;
    const dt = Math.min(0.1, Math.max(0, (now - this.lastFrame) / 1000));
    this.lastFrame = now;
    const changed = this.view === "drive" ? this.stepDrive(dt) : this.stepAi(dt);
    if (changed || now - this.lastUiEmit > UI_INTERVAL_MS) this.emit();
  };

  /** Returns true when something happened that the UI should show at once. */
  private stepDrive(dt: number): boolean {
    const controls = this.controls();
    if (this.waitingForLaunch && controls.accelerate) {
      this.waitingForLaunch = false;
      this.accumulator = FIXED_DT;
    }
    if (!this.waitingForLaunch && this.sim.status === "running") {
      this.accumulator += dt;
      while (this.accumulator >= FIXED_DT && this.sim.status === "running") {
        this.sim.step(controls);
        this.accumulator -= FIXED_DT;
      }
    }
    const state: RaceState = this.sim.getState();
    const candidate = state.mode === "endless" ? state.bestLapMs : state.status === "finished" ? state.solveTimeMs : null;
    const isNewRecord = this.recordBest(candidate);
    this.renderer?.render(this.sim.track, state, { showSensors: this.showSensors });

    if (state.status !== "running" && !this.result) {
      const pct = Number.isFinite(state.targetLaps)
        ? Math.min(100, Math.max(0, (state.maxProgress / state.targetLaps) * 100))
        : Math.max(0, state.lapProgress) * 100;
      this.result = {
        kind: state.status === "finished" ? "finished" : "crashed",
        isNewRecord,
        timeMs: state.status === "finished" ? state.solveTimeMs : state.elapsedMs,
        progressPct: state.status === "finished" ? 100 : pct,
        completedLaps: state.completedLaps,
        mode: state.mode,
        targetLaps: state.targetLaps,
      };
      return true;
    }
    return false;
  }

  private stepAi(dt: number): boolean {
    const latest = this.trainer?.history.length ? this.trainer.history[this.trainer.history.length - 1] : null;
    const active = this.replaySummary || latest;
    const racingLine = this.showRacingLine && active ? active.bestTrajectory : null;
    const prevRacingLine = this.showRacingLine && active ? active.prevBestTrajectory : null;

    if (this.liveSession) {
      this.accumulator += dt * (this.speed === "4x" ? 4 : 1);
      let snap: LiveSnapshot | null = null;
      let steps = 0;
      while (this.accumulator >= FIXED_DT && !this.liveSession.done && steps < 12) {
        snap = this.liveSession.stepTick({ computeLeaderSensors: this.showSensors });
        this.accumulator -= FIXED_DT;
        steps += 1;
      }
      snap ??= this.liveSession.getSnapshot({ computeLeaderSensors: this.showSensors }) as LiveSnapshot;
      this.liveLeader = snap;
      this.renderer?.render(this.sim.track, snap.leaderState, {
        showSensors: this.showSensors,
        ghostCars: snap.ghostCars,
        racingLine,
        prevRacingLine,
      });
      if (snap.done) {
        this.accumulator = 0;
        const summary = this.liveSession.finalize();
        this.onIteration(summary, false);
        return true;
      }
      return false;
    }
    this.liveLeader = null;

    if (this.replayWeights) {
      this.accumulator += dt;
      while (this.accumulator >= FIXED_DT) {
        this.accumulator -= FIXED_DT;
        if (this.sim.status === "running") {
          extractPolicyFeatures(this.sim, this.features);
          this.sim.step(selectControls(this.replayWeights, this.features));
          if (this.sim.tickCount > 1300 && this.mode === "1-lap") {
            this.replayPauseTicks = 45;
            break;
          }
        } else if (++this.replayPauseTicks >= 54) {
          // Pause a moment at the finish or crash, then run the same car again.
          this.replayPauseTicks = 0;
          this.resetSim();
        }
      }
    }

    const state: RaceState = this.sim.getState();
    if (this.view === "brain") {
      this.miniRenderer?.render(this.sim.track, state, { showSensors: true, racingLine, prevRacingLine });
      if (!this.frozen) {
        extractPolicyFeatures(this.sim, this.features);
        this.trace = inspectPolicyForward(this.replayWeights ?? this.untrainedWeights, this.features);
      }
    } else {
      this.renderer?.render(this.sim.track, state, { showSensors: this.showSensors, racingLine, prevRacingLine });
    }
    return false;
  }

  // ---------------------------------------------------------- snapshot --
  /** A new array only when a generation was added (or the trainer changed), so React can skip re-renders. */
  private historySnapshot(): IterationSummary[] {
    const source: IterationSummary[] = this.trainer?.history ?? [];
    const cache = this.historyCopy;
    if (cache.source !== source || cache.length !== source.length) {
      this.historyCopy = { source, length: source.length, copy: source.slice() };
    }
    return this.historyCopy.copy;
  }

  private buildSnapshot(): LabSnapshot {
    const state: RaceState = this.liveLeader?.leaderState ?? this.sim.getState();
    const preset = TRACK_PRESETS[this.trackId] as { name: string; description: string };
    const history = this.historySnapshot();
    const latest = history[history.length - 1] ?? null;
    const iteration = this.trainer?.iteration ?? 0;
    const track = this.sim.track as Track;

    let badge: LabSnapshot["badge"];
    let stage: string;
    if (this.view === "drive") {
      if (this.waitingForLaunch && state.status === "running") badge = { text: "READY", tone: "info" };
      else if (state.status === "running") badge = { text: "RACING", tone: "ok" };
      else if (state.status === "finished") badge = { text: "FINISHED", tone: "ok" };
      else badge = { text: "CRASHED", tone: "bad" };
      stage = this.waitingForLaunch
        ? `Ready on ${track.name}: press W or ↑ to launch.`
        : state.status === "running"
          ? `Driving ${track.name}: keep all four wheels inside the curbs.`
          : state.status === "finished"
            ? `Finished ${track.name} in ${formatSeconds(state.solveTimeMs)}.`
            : `Hit the wall on ${track.name}: press R to restart.`;
    } else if (this.training && (this.speed === "turbo" || this.quickTrainLeft > 0)) {
      badge = { text: `TURBO #${iteration}`, tone: "info" };
      stage = `Turbo training in the background: generation ${iteration}. Showing the latest record holder.`;
    } else if (this.liveSession && this.liveLeader) {
      badge = { text: `GEN #${iteration + 1}`, tone: "info" };
      stage = `Generation ${iteration + 1}: ${this.liveLeader.activeCount} of ${this.liveLeader.populationSize} cars still driving (${this.speed}).`;
    } else if (this.replaySummary) {
      const s = this.replaySummary;
      badge = { text: `GEN #${s.iteration}`, tone: s.solved ? "ok" : "bad" };
      stage = `Replaying the best car of generation ${s.iteration} (${s.solved ? formatSeconds(s.bestTimeMs) : `crashed at ${s.bestProgressPct.toFixed(1)}%`}).`;
    } else {
      badge = { text: "GEN #0", tone: "info" };
      stage =
        this.view === "brain"
          ? "The untrained network (generation 0) is driving: it floors it into the first wall."
          : "Untrained. Press Train to race the first generation of 48 cars.";
    }

    const lapPct = Math.min(100, Math.max(0, Math.floor(state.lapProgress * 100)));
    const progress = Number.isFinite(state.targetLaps)
      ? `Lap ${Math.min(state.targetLaps, state.completedLaps + 1)}/${state.targetLaps} · ${lapPct}%`
      : `Lap ${state.completedLaps + 1} · ${lapPct}%`;

    const s = this.replaySummary;
    return {
      view: this.view,
      trackId: this.trackId,
      trackName: preset.name,
      trackHint: preset.description,
      mode: this.mode,
      showSensors: this.showSensors,
      showRacingLine: this.showRacingLine,
      speed: this.speed,
      badge,
      stage,
      waitingForLaunch: this.view === "drive" && this.waitingForLaunch,
      lapMs: state.currentLapElapsedMs,
      totalMs: state.elapsedMs,
      bestMs: this.bestMs.get(this.key()) ?? null,
      speedKmh: Math.round(state.car.speed * 0.6),
      progress,
      traction: state.status === "crashed" ? "IMPACT" : state.car.drifting ? "DRIFT" : "GRIP",
      pads: this.view === "drive" ? this.controls() : NO_CONTROLS,
      result: this.result,
      training: this.training,
      stepping: this.training && this.stopAfterCurrent,
      quickTrainLeft: this.quickTrainLeft,
      iteration,
      history,
      selectedIteration: s?.iteration ?? latest?.iteration ?? null,
      trace: this.trace,
      brainLabel: s
        ? `Generation ${s.iteration} (${s.solved ? formatSeconds(s.bestTimeMs) : `crashed at ${s.bestProgressPct.toFixed(0)}%`})`
        : "Untrained (generation 0)",
      frozen: this.frozen,
    };
  }
}

let shared: RacingLab | null = null;

/** One Lab per page load, so training survives switching between the example's tabs. */
export function getLab(): RacingLab {
  shared ??= new RacingLab();
  return shared;
}
