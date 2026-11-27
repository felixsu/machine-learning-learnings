import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type MlpStepDetail, type MlpTrace } from "../../api";
import { dfmt, fmt, nfmt, pct, pfmt, seriesColor, sfmt } from "../../lib/format";
import { forward, unflatten } from "../../lib/mlp";
import LineChart, { type Series } from "../../viz/LineChart";
import NetworkDiagram from "../../viz/NetworkDiagram";
import PlanePlot from "../../viz/PlanePlot";
import Playback, { usePlayback } from "../../viz/Playback";
import WeightTable from "../../viz/WeightTable";
import { ControlsPanel, Field, Panel, PointLegend, numOrUndefined } from "../common";

interface Form {
  dataset: string;
  hidden: string;
  lr: string;
  epochs: string;
  seed: string;
}

export default function MlpDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({ dataset: "xor", hidden: "", lr: "", epochs: "", seed: "1" });
  const [trace, setTrace] = useState<MlpTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const train = useCallback(
    async (f: Form) => {
      setLoading(true);
      setError(null);
      try {
        const t = await api.trace<MlpTrace>(moduleId, {
          dataset: f.dataset,
          hidden: numOrUndefined(f.hidden),
          lr: numOrUndefined(f.lr),
          epochs: numOrUndefined(f.epochs),
          seed: numOrUndefined(f.seed),
        });
        setTrace(t);
        setForm((prev) => ({ ...prev, hidden: String(t.params.hidden), lr: String(t.params.lr), epochs: String(t.params.epochs) }));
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
        title="Train a neural network"
        hint={
          <>
            2 inputs → hidden layer → 1 output, trained with backpropagation. Try XOR seed 3 (gets stuck) or the circle with 3 vs
            12 hidden neurons.
          </>
        }
        onTrain={() => train(form)}
        loading={loading}
        error={error}
      >
        <Field label="Dataset">
          <select value={form.dataset} onChange={(e) => setForm((f) => ({ ...f, dataset: e.target.value, hidden: "", lr: "", epochs: "" }))}>
            <option value="xor">XOR (4 examples)</option>
            <option value="circle">Circle (240 training points)</option>
          </select>
        </Field>
        <Field label="Hidden neurons">
          <input type="number" min="1" max="16" value={form.hidden} onChange={set("hidden")} placeholder="default" />
        </Field>
        <Field label="Learning rate">
          <input type="number" step="any" min="0" value={form.lr} onChange={set("lr")} placeholder="default" />
        </Field>
        <Field label="Epochs">
          <input type="number" min="1" max="10000" value={form.epochs} onChange={set("epochs")} placeholder="default" />
        </Field>
        <Field label="Seed (random starting weights)">
          <input type="number" min="0" value={form.seed} onChange={set("seed")} />
        </Field>
        {loading && form.dataset === "circle" && <p className="hint">The circle takes a few seconds to train…</p>}
      </ControlsPanel>
      <div className="demo-main">{trace ? <MlpView key={JSON.stringify(trace.params)} moduleId={moduleId} trace={trace} /> : <p className="status-line">Training…</p>}</div>
    </div>
  );
}

function paramStyle(name: string, inputs: string[]): { color: string; dash?: string } {
  const m = /^h(\d+)\.(.*)$/.exec(name);
  if (m) {
    const color = seriesColor(Number(m[1]) - 1);
    if (m[2] === "b") return { color, dash: "2 3" };
    return m[2] === `w_${inputs[1]}` ? { color, dash: "6 3" } : { color };
  }
  const o = /^out\.w_h(\d+)$/.exec(name);
  if (o) return { color: seriesColor(Number(o[1]) - 1) };
  return { color: "var(--text-secondary)", dash: "2 3" };
}

const DIRECTIONS = ["right", "upper right", "top", "upper left", "left", "lower left", "bottom", "lower right"];
function direction(wx: number, wy: number) {
  const angle = ((Math.atan2(wy, wx) * 180) / Math.PI + 360) % 360;
  return DIRECTIONS[Math.floor(((angle + 22.5) % 360) / 45)];
}

function MlpView({ moduleId, trace }: { moduleId: string; trace: MlpTrace }) {
  const perStep = trace.resolution === "step";
  const states = useMemo(() => [trace.initial, ...(perStep ? trace.steps : trace.epochs).map((s) => s.w)], [trace, perStep]);
  const T = states.length - 1;
  const n = trace.trainSize;
  const pb = usePlayback(T);
  const { t, setT, playing } = pb;
  const flat = states[t];
  const prev = states[Math.max(0, t - 1)];
  const net = useMemo(() => unflatten(flat, trace.hidden), [flat, trace.hidden]);
  const inputs = trace.inputNames;
  const isCircle = trace.params.dataset === "circle";

  const stepInfo = perStep && t > 0 ? trace.steps[t - 1] : null;
  const epochNow = t === 0 ? 0 : perStep ? stepInfo!.epoch : t;
  const epochRow = epochNow > 0 ? trace.epochs[epochNow - 1] : null;
  const current = stepInfo ? trace.points[stepInfo.k] : null;
  const activations = current ? forward(unflatten(prev, trace.hidden), current.x) : null;

  // Full forward/backward numbers for the current step come from the backend (exact Python values).
  const stepIndex = t === 0 ? 0 : perStep ? t : t * n;
  const detail = useStepDetail(moduleId, trace, stepIndex, playing);

  const region = useCallback((x: number, y: number) => forward(net, [x, y]).out, [net]);
  const lines = net.wHidden.map((w, j) => ({
    w,
    b: net.bHidden[j],
    color: seriesColor(j),
    label: `h${j + 1}`,
    title: `h${j + 1}: ${fmt(w[0], 2)}·${inputs[0]} ${sfmt(w[1], 2)}·${inputs[1]} ${sfmt(net.bHidden[j], 2)} = 0`,
  }));

  const series: Series[] = useMemo(
    () => trace.paramNames.map((name, p) => ({ name, ...paramStyle(name, inputs), values: states.map((s) => s[p]) })),
    [trace, states, inputs],
  );
  const lossSeries: Series[] = useMemo(
    () => [{ name: "loss", color: "var(--c0)", values: [null, ...trace.epochs.map((e) => e.loss)] }],
    [trace],
  );
  const last = trace.epochs[trace.epochs.length - 1];
  const unitLabel = perStep ? "step" : "epoch";

  const describe = (tt: number) => {
    if (tt === 0) return <>Before training · random starting weights (seed {String(trace.params.seed)})</>;
    if (!perStep) return <>After epoch <b>{tt}</b> of {T} · each epoch = {n} weight updates (one per training point)</>;
    const s = trace.steps[tt - 1];
    return (
      <>
        Step <b>{tt}</b> of {T} · epoch <b>{s.epoch}</b> · example {s.k + 1} of {n} · output {fmt(s.out, 3)} for target {trace.points[s.k].label}
      </>
    );
  };

  return (
    <>
      <div className="status-line">
        {last.trainAccuracy === 1 ? (
          <span className="tag ok">Solved: 100% on training data</span>
        ) : isCircle ? (
          <span className="tag ok">Trained: {pct(last.trainAccuracy)} on training data</span>
        ) : (
          <span className="tag bad">Got stuck: {pct(last.trainAccuracy)} on training data</span>
        )}{" "}
        final loss {fmt(last.loss, 5)}
        {isCircle && <> · test accuracy {pct(last.testAccuracy)} on 60 unseen points</>} · {trace.totalSteps.toLocaleString()} weight updates in total
        {!perStep && <> (shown once per epoch)</>}
      </div>
      <Playback pb={pb} bigStep={perStep ? n : 10} bigStepLabel={perStep ? "1 epoch" : "10 epochs"} unit={unitLabel} describe={describe} />
      <div className="grid-2">
        <Panel title="Hidden neurons as lines" hint="Each coloured line is one hidden neuron (where it is exactly 0.5). Blue shading: how strongly the whole network answers 1.">
          <PlanePlot
            view={trace.view}
            points={trace.points}
            axisNames={[inputs[0], inputs[1]]}
            lines={lines}
            region={region}
            highlight={current ? current.x : null}
            circleRadius={trace.trueRadius}
          />
          <PointLegend
            classNames={trace.classNames}
            hasTest={isCircle}
            extra={
              trace.trueRadius ? (
                <span>
                  <svg width="18" height="10"><line x1="0" y1="5" x2="18" y2="5" stroke="var(--text-secondary)" strokeDasharray="4 3" strokeWidth="1.5" /></svg>
                  true circle (hidden from the network)
                </span>
              ) : undefined
            }
          />
        </Panel>
        <Panel title="The network" hint={perStep ? "Glowing edges were changed by this step. Biases are listed in the table below." : "Every weight changes during an epoch, so compare the edges from one epoch to the next."}>
          <NetworkDiagram
            showChanges={perStep}
            nodes={[
              { id: "x0", label: inputs[0], layer: 0, value: current ? nfmt(current.x[0]) : undefined },
              { id: "x1", label: inputs[1], layer: 0, value: current ? nfmt(current.x[1]) : undefined },
              ...net.wHidden.map((_, j) => ({
                id: `h${j}`,
                label: `h${j + 1}`,
                layer: 1,
                color: seriesColor(j),
                value: activations && trace.hidden <= 6 ? fmt(activations.hidden[j], 2) : undefined,
              })),
              { id: "out", label: "out", layer: 2, color: "var(--accent)", value: activations ? fmt(activations.out, 3) : undefined },
            ]}
            edges={[
              ...net.wHidden.flatMap((w, j) => [
                { from: "x0", to: `h${j}`, name: `h${j + 1}.w_${inputs[0]}`, value: w[0], delta: w[0] - prev[3 * j] },
                { from: "x1", to: `h${j}`, name: `h${j + 1}.w_${inputs[1]}`, value: w[1], delta: w[1] - prev[3 * j + 1] },
              ]),
              ...net.wOut.map((w, j) => ({ from: `h${j}`, to: "out", name: `out.w_h${j + 1}`, value: w, delta: w - prev[3 * trace.hidden + j] })),
            ]}
          />
        </Panel>
      </div>
      <Panel title={perStep ? "This step, with real numbers" : `Last update of epoch ${t}, with real numbers`} hint="Forward pass, then backpropagation, computed by the lesson's mlp.py.">
        <MlpInspector detail={detail} t={t} inputs={inputs} n={n} />
      </Panel>
      <div className="grid-2">
        <Panel title={perStep ? "Every weight: before and after this step" : "Every weight: change over this epoch"}>
          <WeightTable rows={trace.paramNames.map((name, p) => ({ name, color: paramStyle(name, inputs).color, before: prev[p], after: flat[p] }))} />
        </Panel>
        <Panel title="Each hidden neuron's line" hint="Where the neuron is exactly 0.5, the side it fires on, and whether its output weight votes for 1 or 0.">
          <HiddenTable net={net} inputs={inputs} />
        </Panel>
      </div>
      <div className="grid-2">
        <Panel title="Weights over time" hint="Output-layer weights shown first; click the chips to add hidden-neuron weights. Click the chart to jump.">
          <LineChart
            series={series}
            cursor={t}
            onPick={setT}
            xLabel={unitLabel}
            initiallyVisible={trace.paramNames.filter((p) => p.startsWith("out."))}
          />
        </Panel>
        <Panel
          title="Loss per epoch (log scale)"
          hint={
            <>
              Lower is better. Current epoch {epochNow}
              {epochRow?.trainAccuracy != null && <> · training accuracy {pct(epochRow.trainAccuracy)}</>}
              {epochRow?.testAccuracy != null && <> · test accuracy {pct(epochRow.testAccuracy)}</>}
            </>
          }
        >
          <LineChart series={lossSeries} cursor={epochNow} logY onPick={(e) => setT(perStep ? e * n : e)} xLabel="epoch" />
        </Panel>
      </div>
    </>
  );
}

function HiddenTable({ net, inputs }: { net: ReturnType<typeof unflatten>; inputs: string[] }) {
  return (
    <div style={{ overflowX: "auto" }}>
    <table className="wtable">
      <thead>
        <tr>
          <th>neuron</th>
          <th>line: z = 0</th>
          <th>fires towards</th>
          <th className="num">vote</th>
        </tr>
      </thead>
      <tbody>
        {net.wHidden.map((w, j) => (
          <tr key={j}>
            <td>
              <span className="swatch" style={{ background: seriesColor(j) }} />h{j + 1}
            </td>
            <td>
              {fmt(w[0], 2)}·{inputs[0]} {sfmt(w[1], 2)}·{inputs[1]} {sfmt(net.bHidden[j], 2)}
            </td>
            <td>{direction(w[0], w[1])}</td>
            <td className={`num ${net.wOut[j] >= 0 ? "up" : "down"}`}>
              {net.wOut[j] >= 0 ? "for 1" : "for 0"} ({sfmt(net.wOut[j], 2)})
            </td>
          </tr>
        ))}
      </tbody>
    </table>
    </div>
  );
}

/** Fetch the exact numbers of one learning step, but not while playing (too many requests). */
function useStepDetail(moduleId: string, trace: MlpTrace, i: number, playing: boolean) {
  const [detail, setDetail] = useState<MlpStepDetail | null>(null);
  const cache = useRef(new Map<number, MlpStepDetail>());
  useEffect(() => {
    if (i === 0) {
      setDetail(null);
      return;
    }
    const hit = cache.current.get(i);
    if (hit) {
      setDetail(hit);
      return;
    }
    if (playing) return;
    let alive = true;
    const timer = window.setTimeout(() => {
      api.mlpStep(moduleId, trace.params, i).then(
        (d) => {
          cache.current.set(i, d);
          if (alive) setDetail(d);
        },
        () => alive && setDetail(null),
      );
    }, 150);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [moduleId, trace, i, playing]);
  return detail && detail.i === i ? detail : null;
}

function MlpInspector({ detail: d, t, inputs, n }: { detail: MlpStepDetail | null; t: number; inputs: string[]; n: number }) {
  if (t === 0) return <p className="inspector note">Press ▶ or “1 ▶” to run the first learning step.</p>;
  if (!d) return <p className="inspector note">Pause to see every number of this step…</p>;
  const b = d.before;
  const a = d.after;
  const H = d.hidden.length;
  const lr = d.lr;
  return (
    <div className="inspector">
      <div className="sec">
        Step {d.i.toLocaleString()} · epoch {d.epoch} · example {d.k + 1} of {n}
      </div>
      <div className="line">
        input [{d.x.map(nfmt).join(", ")}]   target {d.target}
      </div>
      <div className="sec">1 · forward pass</div>
      {d.hidden.map((h, j) => {
        const z = b.wHidden[j][0] * d.x[0] + b.wHidden[j][1] * d.x[1] + b.bHidden[j];
        return (
          <div className="line" key={j}>
            h{j + 1} = sigmoid({fmt(b.wHidden[j][0])}×{nfmt(d.x[0])} + {pfmt(b.wHidden[j][1])}×{nfmt(d.x[1])} + {pfmt(b.bHidden[j])}) = sigmoid({fmt(z)}) = {fmt(h)}
          </div>
        );
      })}
      <div className="line">
        out = sigmoid({b.wOut.map((w, j) => `${pfmt(w)}×${fmt(d.hidden[j])}`).join(" + ")} + {pfmt(b.bOut)}) = {fmt(d.out)}
      </div>
      <div className="sec">2 · how wrong?</div>
      <div className="line">
        loss = ½ × (out − target)² = ½ × ({fmt(d.out)} − {d.target})² = {fmt(d.loss)}
      </div>
      <div className="sec">3 · blame at the output</div>
      <div className="line">
        delta_out = (out − target) × out × (1 − out) = ({fmt(d.out)} − {d.target}) × {fmt(d.out)} × {fmt(1 - d.out)} = {dfmt(d.deltaOut)}
      </div>
      <div className="line note">{d.deltaOut > 0 ? "Output too high: weights fed by positive signals go down." : "Output too low: weights fed by positive signals go up."}</div>
      <div className="sec">4 · pass the blame back</div>
      {d.deltaHidden.map((dh, j) => (
        <div className="line" key={j}>
          delta_h{j + 1} = {dfmt(d.deltaOut)} × {pfmt(b.wOut[j])} × {fmt(d.hidden[j])} × {fmt(1 - d.hidden[j])} = {dfmt(dh)}
        </div>
      ))}
      <div className="sec">5 · update: new = old − lr × delta × incoming signal</div>
      {b.wOut.map((w, j) => (
        <div className="line" key={`o${j}`}>
          out.w_h{j + 1}: {fmt(w)} − {lr} × ({dfmt(d.deltaOut)}) × {fmt(d.hidden[j])} = {fmt(a.wOut[j])}
        </div>
      ))}
      <div className="line">
        out.b: {fmt(b.bOut)} − {lr} × ({dfmt(d.deltaOut)}) × 1 = {fmt(a.bOut)}
      </div>
      {Array.from({ length: H }, (_, j) => (
        <div key={`h${j}`}>
          {[0, 1].map((i) => (
            <div className="line" key={i}>
              h{j + 1}.w_{inputs[i]}: {fmt(b.wHidden[j][i])} − {lr} × ({dfmt(d.deltaHidden[j])}) × {nfmt(d.x[i])} = {fmt(a.wHidden[j][i])}
            </div>
          ))}
          <div className="line">
            h{j + 1}.b: {fmt(b.bHidden[j])} − {lr} × ({dfmt(d.deltaHidden[j])}) × 1 = {fmt(a.bHidden[j])}
          </div>
        </div>
      ))}
      <div className="sec">6 · result</div>
      <div className="line">
        output for this same input: {fmt(d.out)} → {fmt(d.outAfter)} (target {d.target}
        {Math.abs(d.outAfter - d.target) < Math.abs(d.out - d.target) ? ", moved the right way)" : ")"}
      </div>
    </div>
  );
}
