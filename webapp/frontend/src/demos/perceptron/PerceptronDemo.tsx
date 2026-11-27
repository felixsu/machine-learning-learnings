import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type PerceptronStep, type PerceptronTrace } from "../../api";
import { fmt, nfmt, pct, pfmt } from "../../lib/format";
import LineChart from "../../viz/LineChart";
import NetworkDiagram from "../../viz/NetworkDiagram";
import PlanePlot from "../../viz/PlanePlot";
import Playback, { usePlayback } from "../../viz/Playback";
import WeightTable from "../../viz/WeightTable";
import { ControlsPanel, Field, Panel, PointLegend, numOrUndefined } from "../common";

const DATASETS = [
  { value: "and", label: "AND gate" },
  { value: "or", label: "OR gate" },
  { value: "xor", label: "XOR gate (impossible!)" },
  { value: "iris", label: "Iris flowers" },
];
const FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"];
const pretty = (f: string) => f.replace("_", " ");

interface Form {
  dataset: string;
  fx: string;
  fy: string;
  lr: string;
  epochs: string;
  seed: string;
  init: string;
}

/** "1 (versicolor)" for named classes, just "1" for the logic gates. */
const withName = (label: number, classNames: string[]) =>
  classNames[label] === String(label) ? String(label) : `${label} (${classNames[label]})`;

export default function PerceptronDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({ dataset: "and", fx: "sepal_length", fy: "petal_length", lr: "", epochs: "", seed: "42", init: "" });
  const [trace, setTrace] = useState<PerceptronTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const train = useCallback(
    async (f: Form) => {
      setLoading(true);
      setError(null);
      try {
        const params = {
          dataset: f.dataset,
          features: [f.fx, f.fy],
          lr: numOrUndefined(f.lr),
          epochs: numOrUndefined(f.epochs),
          seed: numOrUndefined(f.seed),
          init: f.init || undefined,
        };
        const t = await api.trace<PerceptronTrace>(moduleId, params);
        setTrace(t);
        // Show the values actually used (the lesson's defaults fill in blanks).
        setForm((prev) => ({ ...prev, lr: String(t.params.lr), epochs: String(t.params.epochs), init: String(t.params.init) }));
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
        title="Train a perceptron"
        hint="Blank fields use the lesson's defaults. Then step through training one example at a time."
        onTrain={() => train(form)}
        loading={loading}
        error={error}
      >
        <Field label="Dataset">
          <select
            value={form.dataset}
            onChange={(e) => setForm((f) => ({ ...f, dataset: e.target.value, lr: "", epochs: "", init: "" }))}
          >
            {DATASETS.map((d) => (
              <option key={d.value} value={d.value}>
                {d.label}
              </option>
            ))}
          </select>
        </Field>
        {form.dataset === "iris" && (
          <>
            <Field label="Input 1 (horizontal)">
              <select value={form.fx} onChange={set("fx")}>
                {FEATURES.map((f) => (
                  <option key={f} value={f}>
                    {pretty(f)}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Input 2 (vertical)">
              <select value={form.fy} onChange={set("fy")}>
                {FEATURES.map((f) => (
                  <option key={f} value={f}>
                    {pretty(f)}
                  </option>
                ))}
              </select>
            </Field>
          </>
        )}
        <Field label="Learning rate">
          <input type="number" step="any" min="0" value={form.lr} onChange={set("lr")} placeholder="default" />
        </Field>
        <Field label="Max epochs">
          <input type="number" min="1" max="100" value={form.epochs} onChange={set("epochs")} placeholder="default" />
        </Field>
        <Field label="Starting weights">
          <select value={form.init} onChange={set("init")}>
            <option value="">default</option>
            <option value="zeros">all zero</option>
            <option value="random">random (uses seed)</option>
          </select>
        </Field>
        <Field label="Seed (shuffle + random start)">
          <input type="number" min="0" value={form.seed} onChange={set("seed")} />
        </Field>
      </ControlsPanel>
      <div className="demo-main">{trace ? <PerceptronView key={JSON.stringify(trace.params)} trace={trace} /> : <p className="status-line">Training…</p>}</div>
    </div>
  );
}

function PerceptronView({ trace }: { trace: PerceptronTrace }) {
  const T = trace.steps.length;
  const n = trace.trainSize;
  const pb = usePlayback(T);
  const { t, setT } = pb;
  const step: PerceptronStep | null = t > 0 ? trace.steps[t - 1] : null;
  const state = step ? step.after : trace.initial;
  const before = step ? step.before : trace.initial;
  const [f1, f2] = trace.featureNames;
  const cls = trace.classNames;
  const isIris = trace.params.dataset === "iris";
  const currentEpoch = step ? step.epoch : 0;
  const lastEpoch = trace.epochs[trace.epochs.length - 1];

  const series = useMemo(() => {
    const states = [trace.initial, ...trace.steps.map((s) => s.after)];
    return [
      { name: "w1", color: "var(--c0)", values: states.map((s) => s.w[0]) },
      { name: "w2", color: "var(--c1)", values: states.map((s) => s.w[1]) },
      { name: "b", color: "var(--text-secondary)", dash: "5 4", values: states.map((s) => s.b) },
    ];
  }, [trace]);

  const mistakes = useMemo(
    () => [{ name: "mistakes", color: "var(--c0)", values: [null, ...trace.epochs.map((e) => e.mistakes)] }],
    [trace],
  );

  const describe = (tt: number) => {
    if (tt === 0) return <>Before training · weights w1 = {fmt(trace.initial.w[0])}, w2 = {fmt(trace.initial.w[1])}, b = {fmt(trace.initial.b)}</>;
    const s = trace.steps[tt - 1];
    return (
      <>
        Step <b>{tt}</b> of {T} · epoch <b>{s.epoch}</b> · example {s.k + 1} of {n} ·{" "}
        {s.error === 0 ? <span className="tag ok">correct, no change</span> : <span className="tag bad">wrong → weights updated</span>}
      </>
    );
  };

  return (
    <>
      <div className="status-line">
        {trace.converged ? (
          <span className="tag ok">Converged after {trace.epochs.length} epochs</span>
        ) : (
          <span className="tag bad">Still making mistakes after {trace.epochs.length} epochs</span>
        )}{" "}
        {T} learning steps
        {isIris && lastEpoch && <> · accuracy on the {trace.points.length - n} hidden test flowers: {pct(lastEpoch.testAccuracy)}</>}
      </div>
      <Playback pb={pb} bigStep={n} bigStepLabel="1 epoch" unit="step" describe={describe} />
      <div className="grid-2">
        <Panel title="What the perceptron sees" hint="The line is where w1·x1 + w2·x2 + b = 0. The tinted side is where it answers 1.">
          <PlanePlot
            view={trace.view}
            points={trace.points}
            axisNames={[pretty(f1), pretty(f2)]}
            lines={[{ w: [state.w[0], state.w[1]], b: state.b, color: "var(--c0)", shade: true, title: "decision line" }]}
            highlight={step ? [step.x[0], step.x[1]] : null}
          />
          <PointLegend
            classNames={cls}
            hasTest={isIris}
            extra={
              <span>
                <svg width="14" height="12"><rect width="14" height="12" fill="var(--c0)" fillOpacity="0.15" /></svg>
                answers {cls[1]}
              </span>
            }
          />
        </Panel>
        <Panel title="The neuron and its weights" hint="Each step only changes the weights when the guess was wrong.">
          <NetworkDiagram
            nodes={[
              { id: "x1", label: "x1", layer: 0, value: step ? nfmt(step.x[0]) : undefined },
              { id: "x2", label: "x2", layer: 0, value: step ? nfmt(step.x[1]) : undefined },
              { id: "one", label: "1", layer: 0, value: "bias" },
              { id: "out", label: "Σ≥0?", layer: 1, value: step ? `Σ=${fmt(step.sum, 2)} → ${step.prediction}` : undefined, color: "var(--accent)" },
            ]}
            edges={[
              { from: "x1", to: "out", name: "w1", value: state.w[0], delta: state.w[0] - before.w[0] },
              { from: "x2", to: "out", name: "w2", value: state.w[1], delta: state.w[1] - before.w[1] },
              { from: "one", to: "out", name: "b", value: state.b, delta: state.b - before.b },
            ]}
          />
          <WeightTable
            rows={[
              { name: "w1", color: "var(--c0)", before: before.w[0], after: state.w[0] },
              { name: "w2", color: "var(--c1)", before: before.w[1], after: state.w[1] },
              { name: "b", color: "var(--text-secondary)", before: before.b, after: state.b },
            ]}
          />
        </Panel>
      </div>
      <Panel title="This step, with real numbers" hint="Exactly what perceptron.py computes for the current example.">
        <StepInspector step={step} lr={trace.params.lr} classNames={cls} n={n} />
      </Panel>
      <div className="grid-2">
        <Panel title="Weights over time" hint="Click anywhere on the chart to jump to that step.">
          <LineChart series={series} cursor={t} onPick={setT} xLabel="step" />
        </Panel>
        <Panel title="Mistakes per epoch" hint="Training stops after an epoch with zero mistakes. Click a bar to jump to the end of that epoch.">
          <LineChart series={mistakes} cursor={currentEpoch} bars onPick={(e) => setT(e * n)} xLabel="epoch" yFormat={(v) => String(Math.round(v))} />
        </Panel>
      </div>
    </>
  );
}

function StepInspector({ step, lr, classNames, n }: { step: PerceptronStep | null; lr: number; classNames: string[]; n: number }) {
  if (!step) {
    return <p className="inspector note">Press ▶ or “1 ▶” to show the perceptron its first example.</p>;
  }
  const { x, before, after, error } = step;
  const wrongWay = error > 0 ? "guess too LOW → active weights go UP" : "guess too HIGH → active weights go DOWN";
  return (
    <div className="inspector">
      <div className="sec">Epoch {step.epoch} · example {step.k + 1} of {n}</div>
      <div className="line">
        input  x = [{x.map(nfmt).join(", ")}]   target = {withName(step.target, classNames)}
      </div>
      <div className="sec">1 · weighted sum</div>
      <div className="line">
        sum = w1×x1 + w2×x2 + b = {fmt(before.w[0])}×{nfmt(x[0])} + {pfmt(before.w[1])}×{nfmt(x[1])} + {pfmt(before.b)} = {fmt(step.sum)}
      </div>
      <div className="sec">2 · step function</div>
      <div className="line">
        {fmt(step.sum)} {step.sum >= 0 ? "≥" : "<"} 0  →  guess = {withName(step.prediction, classNames)}
      </div>
      <div className="sec">3 · error = target − guess</div>
      <div className="line">
        {step.target} − {step.prediction} = {error}
        {error === 0 ? "   correct, so nothing changes" : `   ${wrongWay}`}
      </div>
      {error !== 0 && (
        <>
          <div className="sec">4 · update: w = w + lr × error × input</div>
          {["w1", "w2"].map((name, i) => (
            <div className="line" key={name}>
              {name}: {fmt(before.w[i])} + {lr} × {pfmt(error, 0)} × {nfmt(x[i])} = {fmt(after.w[i])}
              {x[i] === 0 ? "   (input was 0, so no change)" : ""}
            </div>
          ))}
          <div className="line">
            b:  {fmt(before.b)} + {lr} × {pfmt(error, 0)} × 1 = {fmt(after.b)}
          </div>
        </>
      )}
    </div>
  );
}
