import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { api, type SoftmaxStepDetail, type SoftmaxTrace } from "../../api";
import { dfmt, fmt, nfmt, pct, pfmt, seriesColor, sfmt } from "../../lib/format";
import { forwardSoftmax, unflattenSoftmax, type SoftmaxModelState } from "../../lib/softmax";
import LineChart, { type Series } from "../../viz/LineChart";
import MultiClassPlanePlot, { MultiClassLegend } from "../../viz/MultiClassPlanePlot";
import NetworkDiagram, { type NetEdge, type NetNode } from "../../viz/NetworkDiagram";
import Playback, { usePlayback } from "../../viz/Playback";
import WeightTable from "../../viz/WeightTable";
import { ControlsPanel, Panel, numOrUndefined } from "../common";
import TinyGridBridgeView from "./TinyGridBridgeView";

interface Form {
  dataset: "iris" | "zones";
  lossMode: "cross_entropy" | "mse";
  initMode: "scaled" | "wide";
  hidden: string;
  batchSize: string;
  lr: string;
  epochs: string;
  seed: string;
}

const CLASS_VARS = ["var(--c0)", "var(--c1)", "var(--c2)"];

export default function SoftmaxDemo({ moduleId }: { moduleId: string }) {
  const uid = useId();
  const [part, setPart] = useState<"plane" | "grid">(() =>
    typeof window !== "undefined" && new URLSearchParams(window.location.search).get("part") === "grid" ? "grid" : "plane",
  );
  const planeTabRef = useRef<HTMLButtonElement>(null);
  const gridTabRef = useRef<HTMLButtonElement>(null);
  const [form, setForm] = useState<Form>({
    dataset: "iris",
    lossMode: "cross_entropy",
    initMode: "scaled",
    hidden: "",
    batchSize: "16",
    lr: "",
    epochs: "",
    seed: "1",
  });
  const [trace, setTrace] = useState<SoftmaxTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const train = useCallback(
    async (f: Form) => {
      setLoading(true);
      setError(null);
      try {
        const t = await api.trace<SoftmaxTrace>(moduleId, {
          dataset: f.dataset,
          loss_mode: f.lossMode,
          init_mode: f.initMode,
          hidden: numOrUndefined(f.hidden),
          batch_size: Number(f.batchSize),
          lr: numOrUndefined(f.lr),
          epochs: numOrUndefined(f.epochs),
          seed: numOrUndefined(f.seed),
        });
        setTrace(t);
        setForm((prev) => ({
          ...prev,
          hidden: String(t.params.hidden),
          lr: String(t.params.lr),
          epochs: String(t.params.epochs),
        }));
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

  const onTabKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next = part === "plane" ? "grid" : "plane";
      (next === "plane" ? planeTabRef : gridTabRef).current?.focus();
    }
  };

  return (
    <div>
      <div
        className="demo-part-tabs"
        role="tablist"
        aria-label="Module 03 interactive stages"
        onKeyDown={onTabKeyDown}
        {...({ focusgroup: "tablist nomemory" } as Record<string, string>)}
      >
        <button
          ref={planeTabRef}
          type="button"
          role="tab"
          id={`${uid}-tab-plane`}
          aria-selected={part === "plane"}
          tabIndex={part === "plane" ? 0 : -1}
          onClick={() => setPart("plane")}
          {...(part === "plane" ? ({ focusgroupstart: "" } as Record<string, string>) : {})}
        >
          Part 1 · 2D Dividing Lines (2 inputs: Iris &amp; Zones)
        </button>
        <button
          ref={gridTabRef}
          type="button"
          role="tab"
          id={`${uid}-tab-grid`}
          aria-selected={part === "grid"}
          tabIndex={part === "grid" ? 0 : -1}
          onClick={() => setPart("grid")}
          {...(part === "grid" ? ({ focusgroupstart: "" } as Record<string, string>) : {})}
        >
          Part 2 · 3 × 5 Pixel Stencils (15 inputs → Module 04 bridge)
        </button>
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-plane`} hidden={part !== "plane"}>
        <div className="part-panel-inner">
          <div className="demo-layout">
            <ControlsPanel
              title="Multi-class softmax & mini-batches"
              hint={
                <>
                  2 inputs → hidden layer → 3 competing outputs. Compare <code>batch_size = 1</code> (jittery) vs{" "}
                  <code>16</code> (smooth), or switch to <b>Three Concentric Zones</b> with <code>hidden = 0</code> vs{" "}
                  <code>8</code>.
                </>
              }
              onTrain={() => train(form)}
              loading={loading}
              error={error}
            >
              <label className="field" htmlFor={`${uid}-dataset`}>
                <span>Dataset</span>
                <select
                  id={`${uid}-dataset`}
                  value={form.dataset}
                  onChange={(e) =>
                    setForm((f) => ({
                      ...f,
                      dataset: e.target.value as "iris" | "zones",
                      hidden: "",
                      lr: "",
                      epochs: "",
                    }))
                  }
                >
                  <option value="iris">All 3 Iris species (150 flowers)</option>
                  <option value="zones">3 concentric zones (240 points)</option>
                </select>
              </label>

              <label className="field" htmlFor={`${uid}-loss`}>
                <span>Output &amp; loss rule</span>
                <select id={`${uid}-loss`} value={form.lossMode} onChange={set("lossMode")}>
                  <option value="cross_entropy">Softmax + Cross-Entropy (prob − target)</option>
                  <option value="mse">Sigmoid + Squared Error (Lesson 02 style)</option>
                </select>
              </label>

              <label className="field" htmlFor={`${uid}-batch`}>
                <span>Mini-batch size (B)</span>
                <select id={`${uid}-batch`} value={form.batchSize} onChange={set("batchSize")}>
                  <option value="1">1 (online — 1 example per update)</option>
                  <option value="4">4 (tiny inspectable mini-batch)</option>
                  <option value="16">16 (default mini-batch)</option>
                  <option value="120">120 (large / full-pass batch)</option>
                </select>
              </label>

              <label className="field" htmlFor={`${uid}-hidden`}>
                <span>Hidden neurons (0 = linear baseline)</span>
                <input
                  id={`${uid}-hidden`}
                  type="number"
                  min="0"
                  max="12"
                  value={form.hidden}
                  onChange={set("hidden")}
                  placeholder="default"
                />
              </label>

              <label className="field" htmlFor={`${uid}-init`}>
                <span>Starting weight scale</span>
                <select id={`${uid}-init`} value={form.initMode} onChange={set("initMode")}>
                  <option value="scaled">Scaled 1/√n (healthy slopes)</option>
                  <option value="wide">Wide uniform(−3, +3) (saturates!)</option>
                </select>
              </label>

              <label className="field" htmlFor={`${uid}-lr`}>
                <span>Learning rate</span>
                <input id={`${uid}-lr`} type="number" step="any" min="0.001" max="5" value={form.lr} onChange={set("lr")} />
              </label>

              <label className="field" htmlFor={`${uid}-epochs`}>
                <span>Epochs</span>
                <input id={`${uid}-epochs`} type="number" min="1" max="1500" value={form.epochs} onChange={set("epochs")} />
              </label>

              <label className="field" htmlFor={`${uid}-seed`}>
                <span>Random seed</span>
                <input id={`${uid}-seed`} type="number" min="0" value={form.seed} onChange={set("seed")} />
              </label>
            </ControlsPanel>

            <div className="demo-main">
              {trace ? (
                <SoftmaxView key={JSON.stringify(trace.params)} moduleId={moduleId} trace={trace} />
              ) : (
                <p className="status-line">Training…</p>
              )}
            </div>
          </div>
        </div>
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-grid`} hidden={part !== "grid"}>
        <div className="part-panel-inner">{part === "grid" && <TinyGridBridgeView moduleId={moduleId} />}</div>
      </div>
    </div>
  );
}

function useStepDetail(moduleId: string, trace: SoftmaxTrace, stepIndex: number, playing: boolean) {
  const [detail, setDetail] = useState<SoftmaxStepDetail | null>(null);
  const cache = useRef(new Map<number, SoftmaxStepDetail>());

  useEffect(() => {
    if (stepIndex === 0) {
      setDetail(null);
      return;
    }
    const hit = cache.current.get(stepIndex);
    if (hit) {
      setDetail(hit);
      return;
    }
    if (playing) return;
    let alive = true;
    const timer = window.setTimeout(() => {
      api.softmaxStep(moduleId, trace.params, stepIndex).then(
        (d) => {
          cache.current.set(stepIndex, d);
          if (alive) setDetail(d);
        },
        () => alive && setDetail(null),
      );
    }, 140);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [moduleId, trace, stepIndex, playing]);

  return detail && detail.i === stepIndex ? detail : null;
}

function SoftmaxView({ moduleId, trace }: { moduleId: string; trace: SoftmaxTrace }) {
  const cmCaptionId = useId();
  const perStep = trace.resolution === "step";
  const states = useMemo(
    () => [trace.initial, ...(perStep ? trace.steps : trace.epochs).map((s) => s.w)],
    [trace, perStep],
  );
  const T = states.length - 1;
  const pb = usePlayback(T);
  const { t, setT, playing } = pb;

  const flat = states[t];
  const prev = states[Math.max(0, t - 1)];
  const net = useMemo(() => unflattenSoftmax(flat, trace.hidden, 3), [flat, trace.hidden]);
  const prevNet = useMemo(() => unflattenSoftmax(prev, trace.hidden, 3), [prev, trace.hidden]);

  const stepInfo = perStep && t > 0 ? trace.steps[t - 1] : null;
  const epochNow = t === 0 ? 0 : perStep ? stepInfo!.epoch : t;
  const epochRow = epochNow > 0 ? trace.epochs[epochNow - 1] : null;
  const statsNow = epochRow ?? {
    epoch: 0,
    loss: trace.initialStats.loss,
    trainAccuracy: trace.initialStats.trainAccuracy,
    testAccuracy: trace.initialStats.testAccuracy,
    confusion: trace.initialStats.confusion,
  };

  const stepIndex = t === 0 ? 0 : perStep ? t : t * trace.batchesPerEpoch;
  const detail = useStepDetail(moduleId, trace, stepIndex, playing);

  const batchIds = stepInfo ? stepInfo.batchIds : detail ? detail.batchIds : [];
  const samplePoint = batchIds.length > 0 ? trace.points[batchIds[0]] : trace.points[0];
  const sampleEval = useMemo(
    () => forwardSoftmax(t === 0 ? net : prevNet, samplePoint.x, trace.params.loss_mode),
    [t, net, prevNet, samplePoint, trace.params.loss_mode],
  );

  const probsAt = useCallback(
    (x: number, y: number) => forwardSoftmax(net, [x, y], trace.params.loss_mode).probs,
    [net, trace.params.loss_mode],
  );

  const hiddenLines = useMemo(
    () =>
      net.wHidden.map((w, j) => ({
        w,
        b: net.bHidden[j],
        color: seriesColor(j),
        label: `h${j + 1}`,
      })),
    [net],
  );

  const { nodes, edges } = useMemo(
    () => buildGraph(net, prevNet, trace.inputNames, trace.classNames, samplePoint.x, sampleEval),
    [net, prevNet, trace.inputNames, trace.classNames, samplePoint.x, sampleEval],
  );

  const weightRows = useMemo(
    () =>
      trace.paramNames.map((name, idx) => ({
        name,
        color: colorForParam(name, trace.classNames),
        before: prev[idx],
        after: flat[idx],
      })),
    [trace.paramNames, trace.classNames, prev, flat],
  );

  const lossSeries: Series[] = useMemo(
    () => [
      {
        name: trace.params.loss_mode === "cross_entropy" ? "cross-entropy loss" : "squared error loss",
        color: "var(--accent)",
        values: [trace.initialStats.loss, ...trace.epochs.map((e) => e.loss)],
      },
    ],
    [trace],
  );

  const accSeries: Series[] = useMemo(
    () => [
      {
        name: "train accuracy (%)",
        color: "var(--c0)",
        values: [trace.initialStats.trainAccuracy * 100, ...trace.epochs.map((e) => (e.trainAccuracy != null ? e.trainAccuracy * 100 : null))],
      },
      {
        name: "test accuracy (%)",
        color: "var(--c2)",
        dash: "5 3",
        values: [trace.initialStats.testAccuracy * 100, ...trace.epochs.map((e) => (e.testAccuracy != null ? e.testAccuracy * 100 : null))],
      },
    ],
    [trace],
  );

  return (
    <>
      <Playback
        pb={pb}
        bigStep={perStep ? trace.batchesPerEpoch : 1}
        bigStepLabel={perStep ? "1 epoch" : "10 epochs"}
        unit={perStep ? "mini-batch" : "epoch"}
        describe={(pos) =>
          pos === 0 ? (
            <>
              Before training (random <code>{trace.params.init_mode}</code> weights) · loss{" "}
              <b>{fmt(trace.initialStats.loss, 4)}</b> · test accuracy <b>{pct(trace.initialStats.testAccuracy)}</b>
            </>
          ) : perStep && stepInfo ? (
            <>
              Update <b>{stepInfo.i.toLocaleString()}</b> / {trace.totalUpdates.toLocaleString()} · epoch{" "}
              <b>{stepInfo.epoch}</b> (mini-batch {stepInfo.batchIndex}/{trace.batchesPerEpoch}, B={stepInfo.batchSize}) ·
              batch loss <b>{fmt(stepInfo.loss, 4)}</b>
              {statsNow.testAccuracy != null && (
                <>
                  {" "}
                  · test accuracy <b>{pct(statsNow.testAccuracy)}</b>
                </>
              )}
            </>
          ) : (
            <>
              Epoch <b>{epochNow}</b> / {trace.epochs.length} · loss <b>{fmt(statsNow.loss, 4)}</b>
              {statsNow.testAccuracy != null && (
                <>
                  {" "}
                  · test accuracy <b>{pct(statsNow.testAccuracy)}</b>
                </>
              )}
            </>
          )
        }
      />

      <div className="grid-2">
        <Panel
          title="1 · 2D class territories &amp; active mini-batch"
          hint={
            trace.hidden > 0
              ? "Background tint shows the winning softmax class and confidence; dashed lines are the hidden neurons (z = 0)."
              : "With 0 hidden neurons, each class has one linear score plane — boundaries can only be straight lines!"
          }
        >
          <MultiClassPlanePlot
            view={trace.view}
            points={trace.points}
            axisNames={trace.inputNames}
            classNames={trace.classNames}
            lines={hiddenLines}
            probsAt={probsAt}
            batchHighlightIds={t === 0 ? [] : batchIds}
            guideRadii={trace.guideRadii}
          />
          <MultiClassLegend classNames={trace.classNames} batchSize={trace.params.batch_size} />
        </Panel>

        <Panel
          title={`2 · Network (${trace.hidden === 0 ? "2 → 3 linear" : `2 → ${trace.hidden} → 3`}, ${trace.paramNames.length} weights)`}
          hint={
            trace.params.loss_mode === "cross_entropy"
              ? "Right-hand values are softmax probabilities on the highlighted example — they always add up to 100%."
              : "Independent sigmoid outputs do NOT have to add up to 100%, and their flat tails can stall squared-error blame."
          }
        >
          <NetworkDiagram nodes={nodes} edges={edges} showChanges={t > 0} />
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title="3 · Softmax, cross-entropy &amp; mini-batch blame"
          hint="Exact Python numbers from `03-multiclass-softmax-1989/softmax_mlp.py` for the current update."
        >
          <SoftmaxInspector detail={detail} t={t} classNames={trace.classNames} inputNames={trace.inputNames} />
        </Panel>

        <Panel
          title={`4 · 3 × 3 confusion matrix (${trace.testSize} unseen test examples)`}
          hint="Diagonal cells (✓) are right; off-diagonal cells show which pair of classes gets confused."
        >
          <div tabIndex={0} role="region" aria-labelledby={cmCaptionId} className="cm-wrapper">
            <table className="cm-table">
              <caption id={cmCaptionId} className="sr-only">
                Confusion matrix on {trace.testSize} unseen test examples at epoch {epochNow}
              </caption>
              <thead>
                <tr>
                  <th scope="col" className="corner">
                    true \ pred
                  </th>
                  {trace.classNames.map((c) => (
                    <th key={c} scope="col">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {statsNow.confusion.map((row, r) => (
                  <tr key={trace.classNames[r]}>
                    <th scope="row">{trace.classNames[r]}</th>
                    {row.map((count, c) => {
                      const diag = r === c;
                      const cls = count === 0 ? "zero" : diag ? "cm-diag" : "cm-err";
                      return (
                        <td key={c} className={cls} style={{ padding: "7px 6px", fontWeight: count > 0 ? 700 : 400 }}>
                          {count}
                          {diag && count > 0 ? " ✓" : ""}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint" style={{ marginTop: 10 }}>
            Epoch {epochNow}:{" "}
            <b>
              {statsNow.confusion.reduce((acc, row, r) => acc + row[r], 0)} / {trace.testSize}
            </b>{" "}
            unseen test examples classified right.
          </p>
          <WeightTable rows={weightRows} maxRows={15} />
        </Panel>
      </div>

      <div className="grid-2">
        <Panel title="Loss per epoch" hint="Click the chart to jump the timeline to that epoch.">
          <LineChart
            series={lossSeries}
            cursor={epochNow}
            onPick={(ep) => setT(perStep ? ep * trace.batchesPerEpoch : ep)}
            xLabel="epoch"
          />
        </Panel>
        <Panel title="Train vs. test accuracy (%)" hint="Try `batch_size = 1` vs `16` or `wide` vs `scaled` starting weights.">
          <LineChart
            series={accSeries}
            cursor={epochNow}
            onPick={(ep) => setT(perStep ? ep * trace.batchesPerEpoch : ep)}
            xLabel="epoch"
            yFormat={(v) => `${v.toFixed(0)}%`}
          />
        </Panel>
      </div>
    </>
  );
}

function buildGraph(
  net: SoftmaxModelState,
  prev: SoftmaxModelState,
  inputNames: [string, string],
  classNames: string[],
  x: [number, number],
  evalRes: { hidden: number[]; zOut: number[]; probs: number[] },
): { nodes: NetNode[]; edges: NetEdge[] } {
  const nodes: NetNode[] = [
    { id: "x0", label: inputNames[0].slice(0, 6), layer: 0, value: nfmt(x[0]) },
    { id: "x1", label: inputNames[1].slice(0, 6), layer: 0, value: nfmt(x[1]) },
  ];
  const edges: NetEdge[] = [];

  if (net.hidden === 0) {
    classNames.forEach((cname, c) => {
      nodes.push({
        id: `o${c}`,
        label: cname.slice(0, 6),
        layer: 1,
        value: `${(evalRes.probs[c] * 100).toFixed(1)}%`,
        color: CLASS_VARS[c],
      });
      [0, 1].forEach((i) => {
        edges.push({
          from: `x${i}`,
          to: `o${c}`,
          name: `${cname}.w_${inputNames[i]}`,
          value: net.wOut[c][i],
          delta: net.wOut[c][i] - prev.wOut[c][i],
        });
      });
    });
    return { nodes, edges };
  }

  for (let j = 0; j < net.hidden; j++) {
    nodes.push({
      id: `h${j}`,
      label: `h${j + 1}`,
      layer: 1,
      value: fmt(evalRes.hidden[j], 2),
      color: seriesColor(j),
    });
    [0, 1].forEach((i) => {
      edges.push({
        from: `x${i}`,
        to: `h${j}`,
        name: `h${j + 1}.w_${inputNames[i]}`,
        value: net.wHidden[j][i],
        delta: net.wHidden[j][i] - prev.wHidden[j][i],
      });
    });
  }

  classNames.forEach((cname, c) => {
    nodes.push({
      id: `o${c}`,
      label: cname.slice(0, 6),
      layer: 2,
      value: `${(evalRes.probs[c] * 100).toFixed(1)}%`,
      color: CLASS_VARS[c],
    });
    for (let j = 0; j < net.hidden; j++) {
      edges.push({
        from: `h${j}`,
        to: `o${c}`,
        name: `${cname}.w_h${j + 1}`,
        value: net.wOut[c][j],
        delta: net.wOut[c][j] - prev.wOut[c][j],
      });
    }
  });

  return { nodes, edges };
}

function colorForParam(name: string, classNames: string[]): string {
  const hm = /^h(\d+)\./.exec(name);
  if (hm) return seriesColor(Number(hm[1]) - 1);
  const idx = classNames.findIndex((c) => name.startsWith(`${c}.`));
  if (idx >= 0) return CLASS_VARS[idx];
  return "var(--text-secondary)";
}

function SoftmaxInspector({
  detail: d,
  t,
  classNames,
  inputNames,
}: {
  detail: SoftmaxStepDetail | null;
  t: number;
  classNames: string[];
  inputNames: [string, string];
}) {
  if (t === 0) return <p className="inspector note">Press ▶ or “1 ▶” to run mini-batch update #1.</p>;
  if (!d) return <p className="inspector note">Pause playback to inspect every number of this mini-batch update…</p>;

  const isCe = d.lossMode === "cross_entropy";
  return (
    <div className="inspector">
      <div className="sec">
        Update #{d.i.toLocaleString()} · epoch {d.epoch} · mini-batch {d.batchIndex}/{d.batchesPerEpoch} (B ={" "}
        {d.batchSize})
      </div>
      <div className="line">
        first example in batch (#{d.k + 1}): {inputNames[0]}={nfmt(d.x[0])}, {inputNames[1]}={nfmt(d.x[1])} · true
        class = {classNames[d.target]} ({pfmt(d.oneHot[0])}, {pfmt(d.oneHot[1])}, {pfmt(d.oneHot[2])})
      </div>

      <div className="sec">1 · raw scores (logits) → {isCe ? "softmax probabilities" : "independent sigmoids"}</div>
      {classNames.map((cname, c) => (
        <div className="line" key={cname}>
          {cname.padEnd(10, " ")}: z = {sfmt(d.zOut[c])} → p = {fmt(d.probs[c])} ({(d.probs[c] * 100).toFixed(1)}%)
          {c === d.target ? "  ← true class" : ""}
        </div>
      ))}

      <div className="sec">2 · loss &amp; output blame on this example</div>
      <div className="line">
        {isCe
          ? `loss = −log(p[${classNames[d.target]}]) = −log(${fmt(d.probs[d.target])}) = ${fmt(d.exampleLoss)}`
          : `loss = ½ ∑ (out − target)² = ${fmt(d.exampleLoss)}`}
      </div>
      <div className="line">
        {isCe ? "blame = prob − target  : " : "blame = (out−t)×s(1−s) : "}[
        {d.deltaOut.map((v) => dfmt(v)).join(", ")}]
      </div>

      {d.batchSize > 1 && (
        <>
          <div className="sec">3 · mini-batch averaging across B = {d.batchSize} examples</div>
          {d.batchPreview.slice(0, 3).map((row, idx) => (
            <div className="line" key={row.k}>
              ex {idx + 1} ({classNames[row.target].padEnd(10, " ")}): blame = [
              {row.deltaOut.map((v) => dfmt(v)).join(", ")}]
            </div>
          ))}
          <div className="line">
            averaged delta_out (÷{d.batchSize}): [{d.avgDeltaOut.map((v) => dfmt(v)).join(", ")}]
          </div>
        </>
      )}

      <div className="sec">{d.batchSize > 1 ? "4" : "3"} · after nudging all weights once (lr = {d.lr})</div>
      <div className="line">
        mini-batch average loss: {fmt(d.batchLossBefore)} → {fmt(d.batchLossAfter)}
      </div>
      <div className="line">
        this example’s {classNames[d.target]} prob: {fmt(d.probs[d.target])} → {fmt(d.probsAfter[d.target])}
      </div>
    </div>
  );
}
