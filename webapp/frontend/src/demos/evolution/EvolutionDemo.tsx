// Lesson 07: evolution strategies. Step through generations of the lesson's own
// optimisers (es.py, run by the backend): the search cloud closing in on the
// stretched valley, or a neural network learning to balance the pole.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api";
import { cssVar, useDark } from "../../lib/hooks";
import LineChart from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";
import "./evolution.css";

// ---- trace types (webapp/backend/app/demos/evolution.py) -----------------------
interface ValleyGeneration {
  generation: number;
  evaluations: number;
  candidates: [number, number][];
  heights: number[];
  meanBefore: [number, number];
  mean: [number, number];
  meanHeight: number;
  best: [number, number];
  bestHeight: number;
  sigma: number;
  steps: [number, number];
}

interface ValleyTrace {
  kind: "evolution_valley";
  params: Params;
  method: string;
  start: [number, number];
  optimum: [number, number];
  startHeight: number;
  view: { x: [number, number]; y: [number, number] };
  grid: { w: number; h: number; log1pHeight: number[] };
  generations: ValleyGeneration[];
}

interface CartRun {
  steps: number;
  x: number[];
  angle: number[];
}

interface CartGeneration {
  generation: number;
  evaluations: number;
  champion: number;
  championSteps: number[];
  balanced: number;
  genBest: number;
  genMedian: number;
  scores: number[];
  sigma: number;
  runIndex: number;
}

interface CartTrace {
  kind: "evolution_cartpole";
  params: Params;
  method: string;
  nParams: number;
  hidden: number;
  maxSteps: number;
  dt: number;
  xLimit: number;
  angleLimit: number;
  starts: number[][];
  zeroSteps: number[];
  generations: CartGeneration[];
  runs: { generation: number; runs: CartRun[] }[];
}

interface Params {
  problem: "valley" | "cartpole";
  method: string;
  popsize: number;
  sigma: number;
  generations: number;
  stretch: number;
  seed: number;
}

type Trace = ValleyTrace | CartTrace;

interface Form {
  problem: "valley" | "cartpole";
  method: string;
  popsize: string;
  sigma: string;
  generations: string;
  stretch: string;
  seed: string;
}

const METHODS = [
  { value: "sep_cma", label: "sep-CMA-ES (adapts its steps)" },
  { value: "rank", label: "Rank-weighted ES (fixed σ)" },
  { value: "one_plus_one", label: "(1+1)-ES (one child, 1/5 rule)" },
];

const sci = (v: number) => (v === 0 ? "0" : Math.abs(v) >= 0.01 && Math.abs(v) < 1000 ? v.toPrecision(4) : v.toExponential(2));

export default function EvolutionDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({
    problem: "valley",
    method: "sep_cma",
    popsize: "",
    sigma: "0.5",
    generations: "",
    stretch: "20",
    seed: "0",
  });
  const [trace, setTrace] = useState<Trace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const train = useCallback(
    async (f: Form) => {
      setLoading(true);
      setError(null);
      try {
        const t = await api.trace<Trace>(moduleId, {
          problem: f.problem,
          method: f.method,
          popsize: numOrUndefined(f.popsize),
          sigma: numOrUndefined(f.sigma),
          generations: numOrUndefined(f.generations),
          stretch: f.problem === "valley" ? numOrUndefined(f.stretch) : undefined,
          seed: numOrUndefined(f.seed),
        });
        setTrace(t);
        setForm((prev) => ({ ...prev, popsize: String(t.params.popsize), generations: String(t.params.generations) }));
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setLoading(false);
      }
    },
    [moduleId],
  );

  useEffect(() => {
    train(form);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const set = (key: keyof Form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((f) => ({ ...f, [key]: e.target.value }));

  return (
    <div className="demo-layout">
      <ControlsPanel
        title="Evolve"
        hint="No labels, only a score. Pick a problem and an optimiser, then step through the generations."
        onTrain={() => train(form)}
        loading={loading}
        error={error}
      >
        <Field label="Problem">
          <select
            value={form.problem}
            onChange={(e) => {
              const problem = e.target.value as Form["problem"];
              const f = { ...form, problem, popsize: "", generations: "" };
              setForm(f);
              train(f);
            }}
          >
            <option value="valley">Stretched valley (2 weights)</option>
            <option value="cartpole">Cart-pole network (49 weights)</option>
          </select>
        </Field>
        <Field label="Optimiser">
          <select value={form.method} onChange={(e) => setForm((f) => ({ ...f, method: e.target.value, generations: "" }))}>
            {METHODS.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
        </Field>
        {form.method !== "one_plus_one" && (
          <Field label="Children per generation (λ)">
            <input type="number" min={4} max={64} value={form.popsize} onChange={set("popsize")} placeholder="default" />
          </Field>
        )}
        <Field label="Starting step size σ">
          <input type="number" step="any" min={0} max={2} value={form.sigma} onChange={set("sigma")} />
        </Field>
        <Field label="Generations">
          <input type="number" min={1} max={480} value={form.generations} onChange={set("generations")} placeholder="480 scores" />
        </Field>
        {form.problem === "valley" && (
          <Field label="Stretch (y is this much steeper)">
            <input type="number" min={1} max={200} value={form.stretch} onChange={set("stretch")} />
          </Field>
        )}
        <Field label="Seed">
          <input type="number" min={0} value={form.seed} onChange={set("seed")} />
        </Field>
      </ControlsPanel>
      <div className="demo-main">
        {!trace && loading && <p className="status-line">Evolving…</p>}
        {trace?.kind === "evolution_valley" && <ValleyView trace={trace} />}
        {trace?.kind === "evolution_cartpole" && <CartView trace={trace} />}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------- valley --
function ValleyView({ trace }: { trace: ValleyTrace }) {
  const gens = trace.generations;
  const pb = usePlayback(gens.length);
  const g = pb.t > 0 ? gens[pb.t - 1] : null;
  const ratio = g ? g.steps[0] / g.steps[1] : 1;

  const series = useMemo(
    () => [
      { name: "best height", color: "var(--c0)", values: [trace.startHeight, ...gens.map((x) => x.bestHeight)] },
      { name: "mean height", color: "var(--c1)", dash: "4 3", values: [trace.startHeight, ...gens.map((x) => x.meanHeight)] },
    ],
    [trace, gens],
  );
  const sigmaSeries = useMemo(
    () => [
      { name: "step size x", color: "var(--c2)", values: [trace.params.sigma, ...gens.map((x) => x.steps[0])] },
      { name: "step size y", color: "var(--c4)", values: [trace.params.sigma, ...gens.map((x) => x.steps[1])] },
    ],
    [trace, gens],
  );

  return (
    <>
      <Playback
        pb={pb}
        bigStep={10}
        bigStepLabel="10 generations"
        unit="gen"
        describe={(t) =>
          t === 0 ? (
            <>
              Start: mean at <b>({trace.start.join(", ")})</b>, height <b>{trace.startHeight}</b>. Press ▶ or →.
            </>
          ) : (
            <>
              Generation <b>{t}</b> of {gens.length} · <b>{gens[t - 1].evaluations}</b> scores used · best height{" "}
              <b>{sci(gens[t - 1].bestHeight)}</b>
            </>
          )
        }
      />
      <div className="grid-2">
        <Panel
          title="The search cloud"
          hint={
            <>
              Deeper blue = lower (better). <b>o</b> = this generation's children (filled = the parents that set the new mean),
              line = the mean's path, ellipse = one step size around the mean, ★ = the lowest point.
            </>
          }
        >
          <ValleyPlot trace={trace} t={pb.t} />
        </Panel>
        <Panel title="This generation">
          {g ? (
            <div className="inspector">
              <div className="sec">{trace.method}</div>
              <div className="line">
                mean ({g.meanBefore.map((v) => v.toFixed(4)).join(", ")}) → ({g.mean.map((v) => v.toFixed(4)).join(", ")})
              </div>
              <div className="line">height of the new mean {sci(g.meanHeight)}</div>
              <div className="line">best ever {sci(g.bestHeight)} at ({g.best.map((v) => v.toFixed(4)).join(", ")})</div>
              <div className="sec">step sizes (σ × d)</div>
              <div className="line">
                x {sci(g.steps[0])} · y {sci(g.steps[1])} · x/y = {ratio.toFixed(2)}
              </div>
              <div className="note">
                {trace.params.method === "sep_cma"
                  ? `sep-CMA-ES learns a narrower step for the steep y direction. The valley is ${trace.params.stretch}× steeper in y, so √${trace.params.stretch} ≈ ${Math.sqrt(trace.params.stretch).toFixed(1)} would match it exactly.`
                  : trace.params.method === "rank"
                    ? "σ never changes, so the cloud can't shrink: near the bottom most children overshoot."
                    : "One child per generation. The 1/5 rule grows σ when more than 1 in 5 children win, shrinks it otherwise."}
              </div>
              <div className="sec">children, best first</div>
              {g.candidates
                .map((c, i) => ({ c, h: g.heights[i] }))
                .sort((a, b) => a.h - b.h)
                .slice(0, 8)
                .map(({ c, h }, rank) => (
                  <div key={rank} className="line">
                    {String(rank + 1).padStart(2)}. ({c[0].toFixed(3)}, {c[1].toFixed(3)}) height {sci(h)}
                  </div>
                ))}
            </div>
          ) : (
            <p className="hint">
              Every child is scored by its height only. The optimiser never sees the formula. See{" "}
              <Link to="/m/07/how-it-works#6-worked-example-one-real-generation">the worked example</Link> for every number in
              generation 1.
            </p>
          )}
        </Panel>
      </div>
      <div className="grid-2">
        <Panel title="Height per generation (log scale)">
          <LineChart series={series} cursor={pb.t} onPick={pb.setT} xLabel="generation" logY />
        </Panel>
        <Panel title="Step sizes per generation (log scale)">
          <LineChart series={sigmaSeries} cursor={pb.t} onPick={pb.setT} xLabel="generation" logY />
        </Panel>
      </div>
    </>
  );
}

function ValleyPlot({ trace, t }: { trace: ValleyTrace; t: number }) {
  const bgRef = useRef<HTMLCanvasElement>(null);
  const dark = useDark();
  const { x: [x0, x1], y: [y0, y1] } = trace.view;
  const S = 400;
  const H = Math.round((S * (y1 - y0)) / (x1 - x0));
  const sx = (x: number) => ((x - x0) / (x1 - x0)) * S;
  const sy = (y: number) => ((y1 - y) / (y1 - y0)) * H;

  // Heat background: log(1 + height), darkest at the bottom of the valley.
  useEffect(() => {
    const canvas = bgRef.current!;
    const { w, h, log1pHeight } = trace.grid;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d")!;
    const img = ctx.createImageData(w, h);
    const max = Math.max(...log1pHeight);
    const hex = cssVar("--accent") || "#2a78d6";
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    for (let row = 0; row < h; row++) {
      for (let col = 0; col < w; col++) {
        const v = 1 - log1pHeight[row * w + col] / max; // 1 at the bottom
        const k = ((h - 1 - row) * w + col) * 4; // grid row 0 is the lowest y
        img.data[k] = r;
        img.data[k + 1] = g;
        img.data[k + 2] = b;
        img.data[k + 3] = Math.round(25 + v * v * 170);
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [trace, dark]);

  const gens = trace.generations;
  const g = t > 0 ? gens[t - 1] : null;
  const path = [trace.start, ...gens.slice(0, t).map((x) => x.mean)];
  const mu = g ? Math.max(1, Math.floor(g.candidates.length / 2)) : 0;
  const order = g ? g.heights.map((h, i) => [h, i] as const).sort((a, b) => a[0] - b[0]).map(([, i]) => i) : [];
  const parents = new Set(trace.params.method === "one_plus_one" ? [] : order.slice(0, mu));
  const mean = g ? g.mean : trace.start;
  const steps = g ? g.steps : [trace.params.sigma, trace.params.sigma];

  return (
    <div className="valley-wrap" style={{ aspectRatio: `${S} / ${H}` }}>
      <canvas ref={bgRef} className="valley-bg" />
      <svg viewBox={`0 0 ${S} ${H}`} className="valley-svg" role="img" aria-label="Search cloud on the valley">
        {[x0, 0, x1].map((x) => (
          <line key={`gx${x}`} x1={sx(x)} x2={sx(x)} y1={0} y2={H} className="valley-grid" />
        ))}
        {[y0, 0, y1].map((y) => (
          <line key={`gy${y}`} y1={sy(y)} y2={sy(y)} x1={0} x2={S} className="valley-grid" />
        ))}
        <ellipse
          cx={sx(mean[0])}
          cy={sy(mean[1])}
          rx={Math.max(1.5, (steps[0] / (x1 - x0)) * S)}
          ry={Math.max(1.5, (steps[1] / (y1 - y0)) * H)}
          className="valley-sigma"
        />
        <polyline points={path.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")} className="valley-path" />
        {g?.candidates.map(([x, y], i) => (
          <circle key={i} cx={sx(x)} cy={sy(y)} r={4} className={parents.has(i) ? "valley-parent" : "valley-child"} />
        ))}
        <circle cx={sx(mean[0])} cy={sy(mean[1])} r={5.5} className="valley-mean" />
        <text x={sx(trace.optimum[0])} y={sy(trace.optimum[1]) + 5} className="valley-star" textAnchor="middle">
          ★
        </text>
      </svg>
      <div className="valley-axes">
        <span>x {x0} … {x1}</span>
        <span>y {y0} … {y1}</span>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- cartpole --
function CartView({ trace }: { trace: CartTrace }) {
  const gens = trace.generations;
  const pb = usePlayback(gens.length);
  const [start, setStart] = useState(0);
  const runEntry = pb.t === 0 ? trace.runs[0] : trace.runs[gens[pb.t - 1].runIndex];
  const run = runEntry.runs[start];
  const g = pb.t > 0 ? gens[pb.t - 1] : null;
  const zeroScore = trace.zeroSteps.reduce((a, b) => a + b, 0) / trace.zeroSteps.length / trace.maxSteps;

  const series = useMemo(
    () => [
      { name: "champion", color: "var(--c0)", values: [zeroScore, ...gens.map((x) => x.champion)] },
      { name: "generation best", color: "var(--c2)", values: [zeroScore, ...gens.map((x) => x.genBest)] },
      { name: "generation median", color: "var(--c1)", dash: "4 3", values: [zeroScore, ...gens.map((x) => x.genMedian)] },
    ],
    [gens, zeroScore],
  );

  return (
    <>
      <Playback
        pb={pb}
        bigStep={5}
        bigStepLabel="5 generations"
        unit="gen"
        describe={(t) =>
          t === 0 ? (
            <>
              Generation 0: all {trace.nParams} weights are 0, so the network always pushes right. It survives{" "}
              <b>{trace.zeroSteps.join(", ")}</b> steps.
            </>
          ) : (
            <>
              Generation <b>{t}</b> · {gens[t - 1].evaluations} networks scored · champion balances{" "}
              <b>
                {gens[t - 1].balanced}/{trace.starts.length}
              </b>{" "}
              starts for 20 s
            </>
          )
        }
      />
      <div className="grid-2">
        <Panel
          title={`The champion so far${runEntry.generation ? ` (found in generation ${runEntry.generation})` : " (untrained)"}`}
          hint="The best network found up to this generation, balancing from the chosen start state. It replays on a loop."
        >
          <CartAnimation trace={trace} run={run} />
          <div className="cart-starts" role="group" aria-label="Start state">
            {trace.starts.map((s, i) => (
              <button
                key={i}
                type="button"
                className={`cart-start${i === start ? " active" : ""}${runEntry.runs[i].steps === trace.maxSteps ? " ok" : ""}`}
                onClick={() => setStart(i)}
                title={`cart ${s[0] >= 0 ? "+" : ""}${s[0].toFixed(2)} m, pole ${((s[2] * 180) / Math.PI).toFixed(1)}°`}
              >
                {i + 1}
                <small>{runEntry.runs[i].steps}</small>
              </button>
            ))}
          </div>
          <p className="hint">Start states 1–8, with the steps survived (1000 = 20 s, balanced).</p>
        </Panel>
        <Panel title="This generation's population">
          {g ? (
            <>
              <div className="score-strip" aria-label="Every network's score this generation, best first">
                {g.scores.map((s, i) => (
                  <span key={i} style={{ height: `${Math.max(2, s * 100)}%` }} className={s >= 1 ? "ok" : ""} title={s.toFixed(3)} />
                ))}
              </div>
              <div className="inspector">
                <div className="line">
                  best {g.genBest.toFixed(3)} · median {g.genMedian.toFixed(3)} · σ {g.sigma.toFixed(3)}
                </div>
                <div className="line">champion steps per start: {g.championSteps.join(", ")}</div>
                <div className="note">
                  Score = fraction of the 1000 steps survived, averaged over the 8 starts. Each bar is one of the{" "}
                  {g.scores.length} networks tried this generation.
                </div>
              </div>
            </>
          ) : (
            <p className="hint">
              Press ▶. Watch the median climb while the champion stays put, until one child crosses the line: see{" "}
              <Link to="/m/07/how-it-works#8-neuroevolution-the-weights-of-a-network-are-just-numbers">section 8</Link>.
            </p>
          )}
        </Panel>
      </div>
      <Panel title="Score per generation (1.0 = balanced from all 8 starts)">
        <LineChart series={series} cursor={pb.t} onPick={pb.setT} xLabel="generation" />
      </Panel>
    </>
  );
}

function CartAnimation({ trace, run }: { trace: CartTrace; run: CartRun }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const dark = useDark();

  useEffect(() => {
    const canvas = ref.current!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let frame = 0;
    let i = 0;
    let last = performance.now();
    let pause = 0;
    const colors = {
      bg: cssVar("--surface-0"),
      line: cssVar("--border"),
      text: cssVar("--text-muted"),
      cart: cssVar("--accent"),
      pole: cssVar("--c1"),
      bad: cssVar("--bad"),
      good: cssVar("--good"),
    };

    const draw = () => {
      const W = canvas.clientWidth || 480;
      const H = canvas.clientHeight || 200;
      if (canvas.width !== Math.round(W * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      const ctx = canvas.getContext("2d")!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = colors.bg;
      ctx.fillRect(0, 0, W, H);
      const k = Math.min(i, run.x.length - 1);
      const x = run.x[k];
      const angle = run.angle[k];
      const scale = (W - 40) / (2 * trace.xLimit);
      const ground = H - 36;
      const cx = 20 + (x + trace.xLimit) * scale;
      // track and its ends
      ctx.strokeStyle = colors.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(20, ground);
      ctx.lineTo(W - 20, ground);
      ctx.moveTo(20, ground - 10);
      ctx.lineTo(20, ground + 6);
      ctx.moveTo(W - 20, ground - 10);
      ctx.lineTo(W - 20, ground + 6);
      ctx.stroke();
      // cart
      const failed = Math.abs(x) > trace.xLimit || Math.abs(angle) > trace.angleLimit;
      ctx.fillStyle = colors.cart;
      ctx.fillRect(cx - 26, ground - 22, 52, 22);
      // pole (drawn 1 m long = twice the half-length)
      const poleLen = Math.min(H - 95, scale * 1.6); // 1 m pole, drawn a little longer to be visible
      ctx.strokeStyle = failed ? colors.bad : colors.pole;
      ctx.lineWidth = 6;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx, ground - 22);
      ctx.lineTo(cx + Math.sin(angle) * poleLen, ground - 22 - Math.cos(angle) * poleLen);
      ctx.stroke();
      ctx.fillStyle = colors.text;
      ctx.font = "12px ui-monospace, Menlo, monospace";
      ctx.fillText(`t = ${(k * trace.dt).toFixed(2)} s   step ${k}/${run.steps}   angle ${((angle * 180) / Math.PI).toFixed(1)}°`, 20, 18);
      if (k >= run.steps) {
        ctx.fillStyle = run.steps >= trace.maxSteps ? colors.good : colors.bad;
        ctx.fillText(run.steps >= trace.maxSteps ? "balanced for 20 s" : "fell", 20, 36);
      }
    };

    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      if (i >= run.x.length - 1) {
        pause += dt;
        if (pause > 1.2) {
          pause = 0;
          i = 0;
        }
      } else {
        i += Math.max(1, Math.round(dt / trace.dt) * 2); // 2× real time
      }
      draw();
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [trace, run, dark]);

  return <canvas ref={ref} className="cart-canvas" aria-label="Cart and pole animation" />;
}
