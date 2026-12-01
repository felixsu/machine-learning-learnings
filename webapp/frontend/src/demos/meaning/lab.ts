// The Meaning map Lab's state: one training run, the live 2D map, and the
// Step and Use views. React renders the controls from a small snapshot
// (subscribe / getSnapshot) and calls the methods below.
//
// The instance outlives the React component (see getMeaningLab), so a run
// keeps its vectors when you switch to another tab of the page and come back.

import {
  LiveProjection,
  PRESETS,
  PRESET_TEXT,
  Word2VecTrainer,
  analogy,
  averageCosine,
  coloredWords,
  cosine,
  groupScore,
  groupScoreChance,
  labelWordsForText,
  nearestNeighbours,
  optionsForText,
  STOP_WORDS,
  tokenize,
  unitVectors,
  type CorpusId,
  type Neighbour,
  type PresetId,
  type StepDetail,
} from "./engine";
import { MapRenderer, readPalette, type MapScene, type Palette } from "./mapRenderer";

export type LabView = "train" | "step" | "use";
export type Speed = "slow" | "normal" | "turbo";
export const DIMS = [2, 8, 24, 48] as const;
const PAIRS_PER_SECOND: Record<Exclude<Speed, "turbo">, number> = { slow: 2_000, normal: 20_000 };
const TURBO_BUDGET_MS = 12;
const UI_INTERVAL_MS = 150;
const TRAIL_POINTS = 18;
const AUTO_STEP_MS = 1_400;
const MIN_CUSTOM_WORDS = 200;
const MAX_CUSTOM_CHARS = 2_000_000;
const PASTED_COLOR = "#2a78d6";

type Trainer = InstanceType<typeof Word2VecTrainer>;

export interface EpochRow {
  epoch: number;
  loss: number | null;
  avgCos: number;
  /** Share of coloured words whose nearest coloured word has the same colour, measured with all D numbers. */
  score: number | null;
  /** The same, measured with distances on the 2D map. */
  mapScore: number | null;
}

export interface GuessRow {
  id: number;
  word: string;
  cos: number;
  /** 0 = the secret word itself, 1 = the closest other word, … */
  rank: number;
}

export interface LabSnapshot {
  view: LabView;
  corpusId: CorpusId;
  corpusName: string;
  about: string;
  loading: boolean;
  error: string | null;
  customText: string;
  dim: number;
  seed: number;
  window: number;
  negatives: number;
  speed: Speed;
  running: boolean;
  ready: boolean;
  done: boolean;
  epoch: number;
  epochs: number;
  progress: number;
  pairsTrained: number;
  epochPairs: number;
  lr: number;
  recentLoss: number | null;
  vocabSize: number;
  tokenCount: number;
  paramCount: number;
  words: string[];
  history: EpochRow[];
  current: EpochRow | null;
  chance: number | null;
  groups: { name: string; color: string; count: number }[];
  selected: number | null;
  neighbours: (Neighbour & { word: string })[];
  selectedVector: number[] | null;
  step: StepDetail | null;
  stepNote: string | null;
  follow: number;
  autoStep: boolean;
  analogy: { a: number; b: number; c: number; results: (Neighbour & { word: string })[] } | null;
  presetAnalogies: [string, string, string][];
  game: { secret: number | null; guesses: GuessRow[]; revealed: boolean; secretWord: string | null; neighbours: string[] };
}

const EMPTY_WORDS: string[] = [];

export class MeaningLab {
  private view: LabView = "train";
  private corpusId: CorpusId = "royal";
  private customText = "";
  private dim = 24;
  private seed = 1;
  private window = 3;
  private negatives = 5;
  private speed: Speed = "slow";
  private running = false;
  private loading = false;
  private error: string | null = null;
  private loadToken = 0;

  private trainer: Trainer | null = null;
  private colors = new Map<number, string>();
  private coloredIds: number[] = [];
  private coloredGroups: number[] = [];
  private labelIds: number[] = [];
  private history: EpochRow[] = [];
  private historyCopy: EpochRow[] = [];

  private projection = new LiveProjection();
  private target: Float64Array | null = null;
  private display: Float64Array | null = null;
  private viewBox = { cx: 0, cy: 0, hx: 1, hy: 1 };
  private trails = new Map<number, number[]>();
  private lastTrail = 0;
  private dirty = true;

  private selected: number | null = null;
  private step: StepDetail | null = null;
  private stepNote: string | null = null;
  private follow = -1;
  private autoStep = false;
  private lastAutoStep = 0;
  private analogyIds: { a: number; b: number; c: number } | null = null;
  private game: { secret: number | null; guesses: GuessRow[]; revealed: boolean } = { secret: null, guesses: [], revealed: false };

  private canvas: HTMLCanvasElement | null = null;
  private renderer: MapRenderer | null = null;
  private palette: Palette | null = null;
  private raf = 0;
  private lastFrame = 0;
  private pairCarry = 0;
  private lastUiEmit = 0;
  private listeners = new Set<() => void>();
  private snapshot: LabSnapshot;

  constructor() {
    this.snapshot = this.buildSnapshot();
    void this.newRun();
  }

  // ------------------------------------------------------------ lifecycle --
  attach(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.renderer = new MapRenderer(canvas);
    this.palette = readPalette();
    this.lastFrame = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  detach() {
    cancelAnimationFrame(this.raf);
    this.running = false;
    this.autoStep = false;
    this.renderer = null;
    this.canvas = null;
  }

  /** Re-read the theme's colours (light / dark switch). */
  refreshPalette() {
    this.palette = readPalette();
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

  // ------------------------------------------------------------- settings --
  setView(view: LabView) {
    if (view === this.view) return;
    // Training runs only while you watch the Train view; Step trains by hand.
    this.running = false;
    this.autoStep = false;
    this.view = view;
    if (view === "use" && this.game.secret === null) this.newGame();
    this.emit();
  }

  setCorpus(id: CorpusId) {
    if (id === this.corpusId) return;
    this.corpusId = id;
    if (id === "custom" && !this.customText) {
      this.trainer = null;
      this.error = null;
      this.running = false;
      this.emit();
      return;
    }
    void this.newRun();
  }

  setCustomText(text: string) {
    this.customText = text.slice(0, MAX_CUSTOM_CHARS);
    this.corpusId = "custom";
    void this.newRun();
  }

  setDim(dim: number) {
    this.dim = dim;
    void this.newRun();
  }

  setSeed(seed: number) {
    this.seed = Math.max(0, Math.min(1_000_000, Math.round(seed) || 0));
    void this.newRun();
  }

  setWindow(window: number) {
    this.window = window;
    void this.newRun();
  }

  setNegatives(n: number) {
    this.negatives = n;
    void this.newRun();
  }

  setSpeed(speed: Speed) {
    this.speed = speed;
    this.emit();
  }

  toggleRunning() {
    if (!this.trainer || this.trainer.done) return;
    this.running = !this.running;
    this.emit();
  }

  /** Train one whole epoch at once. */
  trainEpoch() {
    if (!this.trainer || this.trainer.done) return;
    this.running = false;
    const target = this.trainer.epoch + 1;
    while (this.trainer.epoch < target && !this.trainer.done) this.trainChunk(50_000);
    this.dirty = true;
    this.emit();
  }

  /** Start again from new random vectors (same settings). */
  reset() {
    void this.newRun();
  }

  select(id: number | null) {
    this.selected = id;
    this.emit();
  }

  selectWord(word: string) {
    const id = this.trainer?.vocab.id(word.trim().toLowerCase()) ?? -1;
    if (id >= 0) this.select(id);
    return id >= 0;
  }

  // ---------------------------------------------------------------- step --
  setFollow(id: number) {
    this.follow = id;
    this.emit();
  }

  toggleAutoStep() {
    this.autoStep = !this.autoStep;
    this.emit();
  }

  /** Train exactly one pair and keep every number about it. */
  stepOnce() {
    const t = this.trainer;
    if (!t) return;
    let note: string | null = null;
    if (t.done) {
      // The run is finished: keep stepping in one extra epoch, so trained vectors can be inspected too.
      t.options.epochs += 1;
      note = `The run had finished, so Step added epoch ${t.options.epochs}. Press Reset to step through random vectors instead.`;
    }
    const epochBefore = t.epoch;
    const detail = t.stepDetailed({ centerWord: this.follow, maxSkip: 4 * t.epochPairs });
    if (!detail || !detail.found) {
      this.autoStep = false;
      this.stepNote = `"${t.vocab.words[this.follow]}" never came up as the center word: it may have been thinned out every time.`;
    } else {
      this.step = detail as StepDetail;
      this.stepNote = note;
    }
    this.recordFinishedEpochs(epochBefore);
    this.dirty = true;
    this.emit();
  }

  // ----------------------------------------------------------------- use --
  setAnalogy(a: string, b: string, c: string) {
    const v = this.trainer?.vocab;
    if (!v) return;
    const ids = [a, b, c].map((w) => v.id(w));
    if (ids.some((i) => i < 0)) return;
    this.analogyIds = { a: ids[0], b: ids[1], c: ids[2] };
    this.emit();
  }

  setAnalogyIds(a: number, b: number, c: number) {
    this.analogyIds = { a, b, c };
    this.emit();
  }

  newGame() {
    const t = this.trainer;
    if (!t) return;
    const words = t.vocab.words;
    // A secret word that's common enough to have learned something, but not a stop word.
    const pool = words
      .map((w, i) => ({ w, i }))
      .filter(({ w, i }) => !STOP_WORDS.has(w) && w.length > 2 && t.vocab.counts[i] >= 4)
      .slice(0, 160);
    const pick = pool.length ? pool[Math.floor(Math.random() * pool.length)].i : null;
    this.game = { secret: pick, guesses: [], revealed: false };
    this.emit();
  }

  /** Returns an error message, or null when the guess was scored. */
  guess(word: string): string | null {
    const t = this.trainer;
    const secret = this.game.secret;
    if (!t || secret === null) return "Start a new game first.";
    const w = word.trim().toLowerCase();
    const id = t.vocab.id(w);
    if (id < 0) return `"${w}" isn't in this text's vocabulary (${t.vocab.size} words).`;
    if (this.game.guesses.some((g) => g.id === id)) return `You already guessed "${w}".`;
    const D = this.dim;
    const unit = unitVectors(t.model.Win, t.vocab.size, D);
    const cos = cosine(unit, D, secret, id);
    let rank = 0;
    if (id !== secret) {
      rank = 1;
      for (let i = 0; i < t.vocab.size; i++) if (i !== secret && i !== id && cosine(unit, D, secret, i) > cos) rank++;
    }
    this.game.guesses = [...this.game.guesses, { id, word: w, cos, rank }].sort((a, b) => a.rank - b.rank);
    if (rank === 0) this.game.revealed = true;
    this.emit();
    return null;
  }

  reveal() {
    this.game = { ...this.game, revealed: true };
    this.emit();
  }

  // ------------------------------------------------------------ the run --
  private async newRun() {
    const token = ++this.loadToken;
    this.running = false;
    this.autoStep = false;
    this.step = null;
    this.stepNote = null;
    this.error = null;
    let text: string;
    if (this.corpusId === "custom") {
      text = this.customText;
    } else {
      this.loading = true;
      this.emit();
      try {
        text = await PRESET_TEXT[this.corpusId]();
      } catch {
        if (token !== this.loadToken) return;
        this.loading = false;
        this.error = "Couldn't load the text. Check your connection and try again.";
        this.emit();
        return;
      }
      if (token !== this.loadToken) return;
    }
    this.loading = false;

    const preset = this.corpusId === "custom" ? null : PRESETS[this.corpusId as PresetId];
    const tokens = tokenize(text);
    if (!preset && tokens.length < MIN_CUSTOM_WORDS) {
      this.trainer = null;
      this.error = `Paste at least ${MIN_CUSTOM_WORDS} words (this text has ${tokens.length}). A few pages of any text work; a whole book works best.`;
      this.emit();
      return;
    }
    const base = preset ? preset.options : optionsForText(tokens.length);
    let trainer: Trainer;
    try {
      trainer = new Word2VecTrainer(tokens, { ...base, dim: this.dim, seed: this.seed, window: this.window, negatives: this.negatives });
    } catch (e) {
      this.trainer = null;
      this.error = e instanceof Error ? e.message : String(e);
      this.emit();
      return;
    }
    if (!preset && trainer.vocab.size < 10) {
      this.trainer = null;
      this.error = "Too few words repeat in this text to learn anything. Paste a longer text.";
      this.emit();
      return;
    }
    this.trainer = trainer;
    const vocab = trainer.vocab;

    this.colors = new Map();
    if (preset) {
      const { ids, groups } = coloredWords(preset, vocab);
      this.coloredIds = ids;
      this.coloredGroups = groups;
      ids.forEach((id: number, k: number) => this.colors.set(id, preset.groups[groups[k]].color));
      this.labelIds = ids;
    } else {
      this.coloredIds = [];
      this.coloredGroups = [];
      this.labelIds = labelWordsForText(vocab, 36).map((w: string) => vocab.id(w));
      for (const id of this.labelIds) this.colors.set(id, PASTED_COLOR);
    }
    const first = preset?.analogies.find((abc: string[]) => abc.every((w) => vocab.id(w) >= 0));
    this.analogyIds = first ? { a: vocab.id(first[0]), b: vocab.id(first[1]), c: vocab.id(first[2]) } : null;
    this.selected = null;
    this.follow = -1;
    this.game = { secret: null, guesses: [], revealed: false };
    if (this.view === "use") this.newGame();

    this.projection.reset();
    this.target = null;
    this.display = null;
    this.trails = new Map();
    this.pairCarry = 0;
    this.dirty = true;
    this.history = [this.measure(0, null)];
    this.historyCopy = this.history.slice();
    this.emit();
  }

  /** Train up to n pairs without crossing an epoch boundary, so each epoch is measured exactly at its end. */
  private trainChunk(n: number) {
    const t = this.trainer!;
    if (t.pairCount === 0) t.ensurePair();
    const left = t.pairCount - t.pairIndex;
    const epochBefore = t.epoch;
    const trained = t.trainPairs(Math.max(1, Math.min(n, left || n)));
    this.recordFinishedEpochs(epochBefore);
    return trained;
  }

  private recordFinishedEpochs(epochBefore: number) {
    const t = this.trainer!;
    if (t.epoch === epochBefore) return;
    for (const h of t.history.slice(epochBefore)) this.history.push(this.measure(h.epoch, h.loss));
    this.historyCopy = this.history.slice();
    if (t.done) this.running = false;
  }

  /** Average cosine and the grouping scores, for the vectors as they are now. */
  private measure(epoch: number, loss: number | null): EpochRow {
    const t = this.trainer!;
    const V = t.vocab.size;
    const D = this.dim;
    const unit = unitVectors(t.model.Win, V, D);
    const row: EpochRow = { epoch, loss, avgCos: averageCosine(unit, V, D), score: null, mapScore: null };
    if (this.coloredIds.length) {
      row.score = groupScore(this.coloredIds, this.coloredGroups, (i: number, j: number) => cosine(unit, D, i, j)).rate;
      this.target = this.projection.project(t.model.Win, V, D);
      const xy = this.target!;
      row.mapScore = groupScore(this.coloredIds, this.coloredGroups, (i: number, j: number) => -Math.hypot(xy[2 * i] - xy[2 * j], xy[2 * i + 1] - xy[2 * j + 1])).rate;
    }
    return row;
  }

  // ---------------------------------------------------------- frame loop --
  private frame = (now: number) => {
    this.raf = requestAnimationFrame(this.frame);
    const dt = Math.min(0.1, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    const t = this.trainer;
    let trained = false;

    if (t && this.running && this.view === "train" && !t.done) {
      if (this.speed === "turbo") {
        const start = performance.now();
        while (!t.done && performance.now() - start < TURBO_BUDGET_MS) this.trainChunk(1_500);
      } else {
        this.pairCarry += PAIRS_PER_SECOND[this.speed] * dt;
        let n = Math.floor(this.pairCarry);
        this.pairCarry -= n;
        while (n > 0 && !t.done) n -= this.trainChunk(n);
      }
      trained = true;
      if (t.done) {
        this.running = false;
        this.emit();
      }
    }
    if (t && this.autoStep && this.view === "step" && now - this.lastAutoStep > AUTO_STEP_MS) {
      this.lastAutoStep = now;
      this.stepOnce();
    }

    if (t && (trained || this.dirty || !this.target)) {
      this.target = this.projection.project(t.model.Win, t.vocab.size, this.dim);
      this.dirty = false;
    }
    if (t && this.target) this.animate(dt, now);
    this.draw();
    if (trained && now - this.lastUiEmit > UI_INTERVAL_MS) this.emit();
  };

  /** Ease the dots and the visible area toward the latest projection. */
  private animate(dt: number, now: number) {
    const target = this.target!;
    if (!this.display || this.display.length !== target.length) {
      this.display = Float64Array.from(target);
      this.fitView(1);
    } else {
      const k = 1 - Math.exp(-dt * 9);
      for (let i = 0; i < target.length; i++) this.display[i] += (target[i] - this.display[i]) * k;
      this.fitView(1 - Math.exp(-dt * 3));
    }
    if (now - this.lastTrail > 60) {
      this.lastTrail = now;
      for (const id of this.colors.keys()) {
        const trail = this.trails.get(id) ?? [];
        const last = trail.length;
        const x = this.display[2 * id];
        const y = this.display[2 * id + 1];
        if (last && Math.hypot(trail[last - 2] - x, trail[last - 1] - y) < 1e-6) {
          trail.splice(0, 2); // standing still: let the trail fade away
        } else {
          trail.push(x, y);
          if (trail.length > 2 * TRAIL_POINTS) trail.splice(0, 2);
        }
        this.trails.set(id, trail);
      }
    }
  }

  /** Keep 98% of the words on screen (one far-away word shouldn't squash the rest). */
  private fitView(k: number) {
    const xy = this.target!;
    const n = xy.length / 2;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = xy[2 * i];
      ys[i] = xy[2 * i + 1];
    }
    xs.sort();
    ys.sort();
    const q = (a: Float64Array, f: number) => a[Math.min(n - 1, Math.max(0, Math.round(f * (n - 1))))];
    const lo = n > 50 ? 0.01 : 0;
    const x0 = q(xs, lo), x1 = q(xs, 1 - lo), y0 = q(ys, lo), y1 = q(ys, 1 - lo);
    const target = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, hx: Math.max(1e-6, (x1 - x0) / 2) * 1.08, hy: Math.max(1e-6, (y1 - y0) / 2) * 1.08 };
    const v = this.viewBox;
    v.cx += (target.cx - v.cx) * k;
    v.cy += (target.cy - v.cy) * k;
    v.hx += (target.hx - v.hx) * k;
    v.hy += (target.hy - v.hy) * k;
  }

  private draw() {
    const t = this.trainer;
    if (!this.renderer || !this.palette || !t || !this.display) {
      if (this.renderer && this.canvas && this.palette) {
        const ctx = this.canvas.getContext("2d")!;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.fillStyle = this.palette.bg;
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
      }
      return;
    }
    const scene: MapScene = {
      xy: this.display,
      words: t.vocab.words,
      colors: this.colors,
      labelIds: this.labelIds,
      trails: this.view === "train" ? this.trails : new Map(),
      view: this.viewBox,
      selected: this.selected,
      neighbours: this.selected !== null ? this.neighboursOf(this.selected, 6).map((n) => n.id) : [],
      example: this.view === "step" && this.step ? { center: this.step.center, context: this.step.context, negatives: this.step.negatives } : null,
      analogy: null,
    };
    if (this.view === "use" && this.analogyIds) {
      const res = this.analogyResults();
      scene.analogy = { ...this.analogyIds, answer: res[0]?.id ?? null };
    }
    if (this.view === "step") {
      scene.selected = null;
      scene.neighbours = [];
    }
    this.renderer.draw(scene, this.palette);
  }

  /** The word under a click on the map. */
  hitWord(clientX: number, clientY: number) {
    return this.renderer?.hit(clientX, clientY) ?? null;
  }

  private neighboursOf(id: number, k: number): Neighbour[] {
    const t = this.trainer!;
    const unit = unitVectors(t.model.Win, t.vocab.size, this.dim);
    return nearestNeighbours(unit, t.vocab.size, this.dim, id, k);
  }

  private analogyResults(): Neighbour[] {
    const t = this.trainer;
    if (!t || !this.analogyIds) return [];
    const { a, b, c } = this.analogyIds;
    const unit = unitVectors(t.model.Win, t.vocab.size, this.dim);
    return analogy(unit, t.vocab.size, this.dim, a, b, c, 5);
  }

  // ------------------------------------------------------------ snapshot --
  private buildSnapshot(): LabSnapshot {
    const t = this.trainer;
    const preset = this.corpusId === "custom" ? null : PRESETS[this.corpusId as PresetId];
    const words: string[] = t ? t.vocab.words : EMPTY_WORDS;
    const named = (n: Neighbour) => ({ ...n, word: words[n.id] });
    const current = t ? this.liveRow() : null;
    let groups: LabSnapshot["groups"] = [];
    if (preset) {
      groups = preset.groups.map((g: { name: string; color: string }, gi: number) => ({ name: g.name, color: g.color, count: this.coloredGroups.filter((x) => x === gi).length }));
    }
    const secret = this.game.secret;
    return {
      view: this.view,
      corpusId: this.corpusId,
      corpusName: preset ? preset.name : "Your own text",
      about: preset ? preset.about : "Any text you paste in. Words that appear only once or twice are left out.",
      loading: this.loading,
      error: this.error,
      customText: this.customText,
      dim: this.dim,
      seed: this.seed,
      window: this.window,
      negatives: this.negatives,
      speed: this.speed,
      running: this.running,
      ready: !!t,
      done: !!t?.done,
      epoch: t?.epoch ?? 0,
      epochs: t?.options.epochs ?? 0,
      progress: t?.progress ?? 0,
      pairsTrained: t?.pairsTrained ?? 0,
      epochPairs: t?.epochPairs ?? 0,
      lr: t?.learningRate ?? 0,
      recentLoss: t?.recentLoss ?? null,
      vocabSize: t?.vocab.size ?? 0,
      tokenCount: t?.tokens.length ?? 0,
      paramCount: t?.model.parameterCount ?? 0,
      words,
      history: this.historyCopy,
      current,
      chance: this.coloredIds.length ? groupScoreChance(this.coloredGroups) : null,
      groups,
      selected: this.selected,
      neighbours: t && this.selected !== null ? this.neighboursOf(this.selected, 8).map(named) : [],
      selectedVector: t && this.selected !== null ? Array.from(t.model.Win.subarray(this.selected * this.dim, (this.selected + 1) * this.dim)) : null,
      step: this.step,
      stepNote: this.stepNote,
      follow: this.follow,
      autoStep: this.autoStep,
      analogy: t && this.analogyIds ? { ...this.analogyIds, results: this.analogyResults().map(named) } : null,
      presetAnalogies: preset ? (preset.analogies as [string, string, string][]) : [],
      game: {
        secret: this.game.revealed ? secret : null,
        guesses: this.game.guesses,
        revealed: this.game.revealed,
        secretWord: this.game.revealed && secret !== null ? words[secret] : null,
        neighbours: this.game.revealed && secret !== null && t ? this.neighboursOf(secret, 5).map((n) => words[n.id]) : [],
      },
    };
  }

  /** The scores for the vectors right now (between epoch ends). */
  private liveRow(): EpochRow {
    const t = this.trainer!;
    const V = t.vocab.size;
    const D = this.dim;
    const unit = unitVectors(t.model.Win, V, D);
    const row: EpochRow = { epoch: t.epoch, loss: null, avgCos: averageCosine(unit, V, D), score: null, mapScore: null };
    if (this.coloredIds.length) {
      row.score = groupScore(this.coloredIds, this.coloredGroups, (i: number, j: number) => cosine(unit, D, i, j)).rate;
      const xy = this.target;
      if (xy) row.mapScore = groupScore(this.coloredIds, this.coloredGroups, (i: number, j: number) => -Math.hypot(xy[2 * i] - xy[2 * j], xy[2 * i + 1] - xy[2 * j + 1])).rate;
    }
    return row;
  }
}

let shared: MeaningLab | null = null;

/** One Lab per page load, so a run survives switching between the example's tabs. */
export function getMeaningLab(): MeaningLab {
  shared ??= new MeaningLab();
  return shared;
}

export function formatCount(n: number) {
  return n.toLocaleString("en-US");
}
