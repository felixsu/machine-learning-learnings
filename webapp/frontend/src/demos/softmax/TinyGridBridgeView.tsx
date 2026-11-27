import { useCallback, useEffect, useId, useMemo, useState } from "react";
import { api, type TinyGridTrace } from "../../api";
import { fmt, sfmt } from "../../lib/format";
import { forwardTinyGrid, stencilOverlap } from "../../lib/softmax";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Panel, numOrUndefined } from "../common";

interface GridForm {
  hidden: string;
  trainSize: string;
  batchSize: string;
  lr: string;
  epochs: string;
  seed: string;
}

const DIGIT_NAMES = ["digit 0", "digit 1", "digit 2"];
const CLASS_VARS = ["var(--c0)", "var(--c1)", "var(--c2)"];

export default function TinyGridBridgeView({ moduleId }: { moduleId: string }) {
  const uid = useId();
  const cmCaptionId = useId();
  const [form, setForm] = useState<GridForm>({
    hidden: "6",
    trainSize: "180",
    batchSize: "16",
    lr: "0.5",
    epochs: "150",
    seed: "1",
  });
  const [trace, setTrace] = useState<TinyGridTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [pixels, setPixels] = useState<number[]>([
    1, 1, 1,
    0, 0, 1,
    1, 1, 1,
    1, 0, 0,
    1, 1, 1,
  ]);
  const [selectedUnit, setSelectedUnit] = useState(3); // h4 by default
  const [hoverPixel, setHoverPixel] = useState<number | null>(null);

  const runTrain = useCallback(
    async (f: GridForm) => {
      setLoading(true);
      setError(null);
      try {
        const res = await api.softmaxGrid(moduleId, {
          hidden: numOrUndefined(f.hidden),
          train_size: Number(f.trainSize),
          batch_size: Number(f.batchSize),
          lr: numOrUndefined(f.lr),
          epochs: numOrUndefined(f.epochs),
          seed: numOrUndefined(f.seed),
        });
        setTrace(res);
        setSelectedUnit((prev) => {
          const count = res.hidden === 0 ? 3 : res.hidden;
          return prev < count ? prev : Math.min(3, count - 1);
        });
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setLoading(false);
      }
    },
    [moduleId],
  );

  useEffect(() => {
    runTrain(form);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const set = (key: keyof GridForm) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((f) => ({ ...f, [key]: e.target.value }));

  return (
    <div className="demo-layout">
      <ControlsPanel
        title="3 × 5 pixel stencil lab"
        hint={
          <>
            15 pixel inputs → hidden stroke stencils → 3 digits. Try <b>Training set = 6 grids</b> to see{" "}
            <code>117</code> weights memorise tiny data (overfitting!), or <b>Hidden = 0</b> for rigid templates.
          </>
        }
        onTrain={() => runTrain(form)}
        loading={loading}
        error={error}
      >
        <label className="field" htmlFor={`${uid}-hidden`}>
          <span>Hidden neurons (0 = 3 linear templates)</span>
          <input id={`${uid}-hidden`} type="number" min="0" max="12" value={form.hidden} onChange={set("hidden")} />
        </label>

        <label className="field" htmlFor={`${uid}-train-size`}>
          <span>Training set size</span>
          <select id={`${uid}-train-size`} value={form.trainSize} onChange={set("trainSize")}>
            <option value="180">180 smudged grids (generalises)</option>
            <option value="60">60 smudged grids</option>
            <option value="18">18 smudged grids (6 per digit)</option>
            <option value="6">6 grids only (2 per digit — overfits!)</option>
          </select>
        </label>

        <label className="field" htmlFor={`${uid}-batch`}>
          <span>Mini-batch size</span>
          <select id={`${uid}-batch`} value={form.batchSize} onChange={set("batchSize")}>
            <option value="6">6</option>
            <option value="16">16 (default)</option>
            <option value="60">60</option>
          </select>
        </label>

        <label className="field" htmlFor={`${uid}-lr`}>
          <span>Learning rate</span>
          <input id={`${uid}-lr`} type="number" step="any" min="0.01" max="5" value={form.lr} onChange={set("lr")} />
        </label>

        <label className="field" htmlFor={`${uid}-epochs`}>
          <span>Epochs</span>
          <input id={`${uid}-epochs`} type="number" min="1" max="400" value={form.epochs} onChange={set("epochs")} />
        </label>

        <label className="field" htmlFor={`${uid}-seed`}>
          <span>Random seed</span>
          <input id={`${uid}-seed`} type="number" min="0" value={form.seed} onChange={set("seed")} />
        </label>
      </ControlsPanel>

      <div className="demo-main">
        {trace ? (
          <TinyGridBody
            key={JSON.stringify(trace.params)}
            trace={trace}
            pixels={pixels}
            setPixels={setPixels}
            selectedUnit={selectedUnit}
            setSelectedUnit={setSelectedUnit}
            hoverPixel={hoverPixel}
            setHoverPixel={setHoverPixel}
            cmCaptionId={cmCaptionId}
          />
        ) : (
          <p className="status-line">Training 3 × 5 grid model…</p>
        )}
      </div>
    </div>
  );
}

function TinyGridBody({
  trace,
  pixels,
  setPixels,
  selectedUnit,
  setSelectedUnit,
  hoverPixel,
  setHoverPixel,
  cmCaptionId,
}: {
  trace: TinyGridTrace;
  pixels: number[];
  setPixels: React.Dispatch<React.SetStateAction<number[]>>;
  selectedUnit: number;
  setSelectedUnit: (idx: number) => void;
  hoverPixel: number | null;
  setHoverPixel: (idx: number | null) => void;
  cmCaptionId: string;
}) {
  const T = trace.snapshots.length - 1;
  const pb = usePlayback(T);
  const { t, setT } = pb;

  // Start on the final trained epoch by default so the learned stencils are immediately visible!
  useEffect(() => {
    setT(T);
  }, [T, setT]);

  const snap = trace.snapshots[t];
  const isLinear = trace.hidden === 0;
  const unitCount = isLinear ? 3 : trace.hidden;
  const unitIdx = Math.min(selectedUnit, unitCount - 1);

  const forwardRes = useMemo(() => forwardTinyGrid(snap, pixels, trace.hidden), [snap, pixels, trace.hidden]);
  const predDigit = useMemo(() => {
    let best = 0;
    for (let c = 1; c < 3; c++) if (forwardRes.probs[c] > forwardRes.probs[best]) best = c;
    return best;
  }, [forwardRes]);

  // Extract the selected stencil's 15 weights & bias
  const unitWeights = useMemo(() => {
    if (isLinear) return Array.from({ length: 15 }, (_, i) => snap.wOut[i][unitIdx]);
    return Array.from({ length: 15 }, (_, i) => snap.wHidden[i][unitIdx]);
  }, [isLinear, snap, unitIdx]);

  const unitBias = isLinear ? snap.bOut[unitIdx] : snap.bHidden[unitIdx];
  const overlap = useMemo(
    () => stencilOverlap(pixels, unitWeights, unitBias, !isLinear),
    [pixels, unitWeights, unitBias, isLinear],
  );

  const toggleCell = (idx: number) => {
    setPixels((prev) => {
      const next = prev.slice();
      next[idx] = next[idx] >= 0.5 ? 0 : 1;
      return next;
    });
  };

  const shiftRight = () => {
    setPixels((prev) => {
      const next = new Array<number>(15).fill(0);
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 3; c++) {
          next[r * 3 + ((c + 1) % 3)] = prev[r * 3 + c];
        }
      }
      return next;
    });
  };

  const accSeries: Series[] = useMemo(
    () => [
      {
        name: `train accuracy (${trace.trainSize} grids)`,
        color: "var(--c0)",
        values: trace.snapshots.map((s) => s.trainAccuracy * 100),
      },
      {
        name: `unseen test accuracy (${trace.testSize} grids)`,
        color: "var(--c2)",
        dash: "5 3",
        values: trace.snapshots.map((s) => s.testAccuracy * 100),
      },
    ],
    [trace],
  );

  const lossSeries: Series[] = useMemo(
    () => [
      {
        name: "train loss",
        color: "var(--accent)",
        values: trace.snapshots.map((s) => s.trainLoss),
      },
      {
        name: "test loss",
        color: "var(--c1)",
        dash: "4 3",
        values: trace.snapshots.map((s) => s.testLoss),
      },
    ],
    [trace],
  );

  const overfitGap = snap.trainAccuracy - snap.testAccuracy;

  return (
    <>
      <Playback
        pb={pb}
        bigStep={10}
        bigStepLabel="10 epochs"
        unit="epoch"
        describe={(ep) => (
          <>
            Epoch <b>{ep}</b> / {T} · <b>{trace.parameterCount}</b> weights · train accuracy{" "}
            <b>{(snap.trainAccuracy * 100).toFixed(1)}%</b> · unseen test accuracy{" "}
            <b>{(snap.testAccuracy * 100).toFixed(1)}%</b>
            {overfitGap > 0.1 && (
              <>
                {" "}
                · <span className="tag bad">overfitting gap {(overfitGap * 100).toFixed(1)}%</span>
              </>
            )}
          </>
        )}
      />

      <div className="grid-2">
        <Panel
          title="1 · Unrolling a 3 × 5 picture into 15 inputs"
          hint="Click pixels to paint/erase, or hover any pixel to highlight its exact slot x[0..14] in the flat input vector."
        >
          <div className="filter-bar">
            {[0, 1, 2].map((d) => (
              <button key={d} type="button" className="btn" onClick={() => setPixels(trace.prototypes[d].slice())}>
                Clean “{d}”
              </button>
            ))}
            <button type="button" className="btn" onClick={shiftRight}>
              Shift 1 col →
            </button>
            <button type="button" className="btn" onClick={() => setPixels(new Array<number>(15).fill(0))}>
              Clear
            </button>
          </div>

          <div className="stencil-unroll-row">
            <div>
              <div className="mini-grid-label">2D image (3 × 5)</div>
              <div className="pixel-pad-3x5" role="group" aria-label="Interactive 3 by 5 pixel drawing pad">
                {pixels.map((val, idx) => {
                  const r = Math.floor(idx / 3);
                  const c = idx % 3;
                  const active = hoverPixel === idx;
                  return (
                    <button
                      key={idx}
                      type="button"
                      className={`pad-cell ${active ? "focus-ring" : ""}`}
                      aria-pressed={val >= 0.5}
                      aria-label={`Row ${r + 1}, column ${c + 1}, input x[${idx}] = ${val.toFixed(2)}`}
                      onClick={() => toggleCell(idx)}
                      onMouseEnter={() => setHoverPixel(idx)}
                      onMouseLeave={() => setHoverPixel(null)}
                      onFocus={() => setHoverPixel(idx)}
                      onBlur={() => setHoverPixel(null)}
                      style={{
                        background: `color-mix(in oklab, var(--text-primary) ${Math.round(val * 86)}%, var(--surface-0))`,
                        color: val > 0.5 ? "var(--surface-1)" : "var(--text-muted)",
                      }}
                    >
                      {val.toFixed(1)}
                    </button>
                  );
                })}
              </div>
            </div>

            <div style={{ flex: 1, minWidth: 210 }}>
              <div className="mini-grid-label">Unrolled 15-number input vector x[0..14]</div>
              <div className="unrolled-rows">
                {[0, 1, 2, 3, 4].map((r) => (
                  <div key={r} className="unrolled-row">
                    <span className="row-tag">row {r}:</span>
                    {[0, 1, 2].map((c) => {
                      const idx = r * 3 + c;
                      const v = pixels[idx];
                      const active = hoverPixel === idx;
                      return (
                        <button
                          key={idx}
                          type="button"
                          className={`vec-slot ${active ? "active" : ""} ${v >= 0.5 ? "ink" : ""}`}
                          onClick={() => toggleCell(idx)}
                          onMouseEnter={() => setHoverPixel(idx)}
                          onMouseLeave={() => setHoverPixel(null)}
                          aria-label={`Toggle input x[${idx}], value ${v.toFixed(2)}`}
                        >
                          <small>x[{idx}]</small> {v.toFixed(1)}
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div style={{ marginTop: 14 }}>
            <div className="pred-headline">
              <span>
                Network guess: <b>digit {predDigit}</b> ({(forwardRes.probs[predDigit] * 100).toFixed(1)}%)
              </span>
              <span className="hint" style={{ margin: 0 }}>
                softmax sums to 100%
              </span>
            </div>
            <div className="prob-list">
              {[0, 1, 2].map((c) => {
                const p = forwardRes.probs[c];
                return (
                  <div key={c} className={`prob-row ${c === predDigit ? "active" : ""}`}>
                    <span className="prob-digit">{c}</span>
                    <div className="prob-track">
                      <div className="prob-fill" style={{ width: `${(p * 100).toFixed(1)}%`, background: CLASS_VARS[c] }} />
                    </div>
                    <span className="prob-val">{(p * 100).toFixed(1)}%</span>
                    <span className="prob-logit">z={sfmt(forwardRes.zOut[c], 2)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </Panel>

        <Panel
          title={`2 · Visual dot product: Input × ${isLinear ? `Template "${unitIdx}"` : `Stencil h${unitIdx + 1}`} = Score`}
          hint="Why 15 (or 784) inputs aren't abstract: multiply matching squares, then add all 15 cell scores!"
        >
          <div className="stencil-math-row">
            <MiniNumericGrid title="Input x" values={pixels} mode="ink" hoverIdx={hoverPixel} onHover={setHoverPixel} />
            <span className="math-op" aria-hidden="true">
              ×
            </span>
            <MiniNumericGrid
              title={isLinear ? `Template ${unitIdx} w` : `Neuron h${unitIdx + 1} w`}
              values={unitWeights}
              mode="signed"
              hoverIdx={hoverPixel}
              onHover={setHoverPixel}
            />
            <span className="math-op" aria-hidden="true">
              =
            </span>
            <MiniNumericGrid
              title="Cell score w×x"
              values={overlap.products}
              mode="contrib"
              hoverIdx={hoverPixel}
              onHover={setHoverPixel}
            />
          </div>

          <div className="inspector" style={{ marginTop: 12 }}>
            <div className="sec">Add up all 15 overlapping squares</div>
            <div className="line">
              sum(w[0..14] × x[0..14]) = <b>{sfmt(overlap.dotSum, 3)}</b>
            </div>
            <div className="line">
              + bias ({sfmt(unitBias, 3)}) = raw sum z = <b>{sfmt(overlap.z, 3)}</b>
            </div>
            {!isLinear && (
              <>
                <div className="line">
                  sigmoid({sfmt(overlap.z, 3)}) = activation <b>{fmt(overlap.activation, 4)}</b>
                </div>
                <div className="line note" style={{ marginTop: 4, whiteSpace: "normal" }}>
                  h{unitIdx + 1} votes →{" "}
                  {[0, 1, 2].map((c) => (
                    <span key={c} style={{ marginRight: 10, fontFamily: "var(--mono)" }}>
                      digit {c}: <b>{sfmt(snap.wOut[unitIdx][c], 2)}</b>
                    </span>
                  ))}
                </div>
              </>
            )}
          </div>
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title={
            isLinear
              ? "3 · Learned 3 × 5 linear digit templates (click to inspect)"
              : `3 · Learned 3 × 5 hidden stroke stencils (click h1..h${trace.hidden} to inspect)`
          }
          hint="Blue (+) = ink here boosts this neuron · Red (−) = ink here suppresses it. Scrub the epoch slider above from 0!"
        >
          <div className="weight-tile-grid">
            {Array.from({ length: unitCount }, (_, j) => {
              const col = isLinear
                ? Array.from({ length: 15 }, (__, i) => snap.wOut[i][j])
                : Array.from({ length: 15 }, (__, i) => snap.wHidden[i][j]);
              const actVal = isLinear ? forwardRes.probs[j] : forwardRes.hiddenActs[j];
              let sub = "";
              if (isLinear) {
                sub = `prob ${(actVal * 100).toFixed(0)}%`;
              } else {
                const votes = snap.wOut[j];
                let bestD = 0;
                for (let c = 1; c < 3; c++) if (votes[c] > votes[bestD]) bestD = c;
                sub = `for "${bestD}" (${sfmt(votes[bestD], 1)})`;
              }
              return (
                <button
                  key={j}
                  type="button"
                  className={`weight-card clickable ${unitIdx === j ? "selected" : ""}`}
                  onClick={() => setSelectedUnit(j)}
                  aria-pressed={unitIdx === j}
                >
                  <span className="weight-card-title">{isLinear ? `digit ${j}` : `h${j + 1}`}</span>
                  <MiniWeightSvg weights={col} label={isLinear ? `digit ${j} template` : `hidden neuron h${j + 1} stencil`} />
                  <span className="weight-card-sub">{sub}</span>
                </button>
              );
            })}
          </div>

          <div style={{ marginTop: 14 }}>
            <div className="mini-grid-label">Unseen smudged test grids (click any sample to test in Panel 1)</div>
            <div className="sample-strip">
              {trace.samples.map((s) => {
                const r = forwardTinyGrid(snap, s.pixels, trace.hidden);
                const guess = r.probs.indexOf(Math.max(...r.probs));
                const ok = guess === s.label;
                return (
                  <button
                    key={s.testIndex}
                    type="button"
                    className={`thumb-btn ${ok ? "" : "wrong"}`}
                    onClick={() => setPixels(s.pixels.slice())}
                    aria-label={`Load test sample #${s.testIndex}, true digit ${s.label}, predicted ${guess}`}
                  >
                    <MiniInkSvg pixels={s.pixels} />
                    <div style={{ font: "600 10.5px var(--mono)", color: ok ? "var(--text-secondary)" : "var(--bad)" }}>
                      {s.label}
                      {ok ? "✓" : `→${guess}`}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </Panel>

        <Panel
          title={`4 · Unseen test confusion & overfitting (${trace.testSize} test grids)`}
          hint="Try Training set size = 6 grids vs 180 grids to watch train accuracy hit 100% while unseen test accuracy lags!"
        >
          <div tabIndex={0} role="region" aria-labelledby={cmCaptionId} className="cm-wrapper">
            <table className="cm-table">
              <caption id={cmCaptionId} className="sr-only">
                Confusion matrix on {trace.testSize} unseen 3 by 5 test grids at epoch {snap.epoch}
              </caption>
              <thead>
                <tr>
                  <th scope="col" className="corner">
                    true \ pred
                  </th>
                  {DIGIT_NAMES.map((d) => (
                    <th key={d} scope="col">
                      {d}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {snap.confusion.map((row, r) => (
                  <tr key={r}>
                    <th scope="row">digit {r}</th>
                    {row.map((cnt, c) => {
                      const diag = r === c;
                      const cls = cnt === 0 ? "zero" : diag ? "cm-diag" : "cm-err";
                      return (
                        <td key={c} className={cls} style={{ padding: "6px 5px", fontWeight: cnt > 0 ? 700 : 400 }}>
                          {cnt}
                          {diag && cnt > 0 ? " ✓" : ""}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: 12 }}>
            <LineChart
              series={accSeries}
              cursor={t}
              onPick={setT}
              xLabel="epoch"
              height={175}
              yFormat={(v) => `${v.toFixed(0)}%`}
            />
          </div>
          <div style={{ marginTop: 8 }}>
            <LineChart series={lossSeries} cursor={t} onPick={setT} xLabel="epoch" height={155} />
          </div>
        </Panel>
      </div>
    </>
  );
}

function MiniNumericGrid({
  title,
  values,
  mode,
  hoverIdx,
  onHover,
}: {
  title: string;
  values: number[];
  mode: "ink" | "signed" | "contrib";
  hoverIdx: number | null;
  onHover: (idx: number | null) => void;
}) {
  const maxAbs = useMemo(() => Math.max(0.5, ...values.map((v) => Math.abs(v))), [values]);
  return (
    <div>
      <div className="mini-grid-label">{title}</div>
      <div className="numeric-grid-3x5">
        {values.map((v, idx) => {
          let bg = "var(--surface-0)";
          if (mode === "ink") {
            bg = `color-mix(in oklab, var(--text-primary) ${Math.round(v * 70)}%, var(--surface-0))`;
          } else if (mode === "signed") {
            const pctMix = Math.round(Math.min(1, Math.abs(v) / maxAbs) * 58);
            bg =
              Math.abs(v) < 0.03
                ? "var(--surface-0)"
                : v > 0
                  ? `color-mix(in oklab, var(--pos) ${pctMix}%, var(--surface-0))`
                  : `color-mix(in oklab, var(--neg) ${pctMix}%, var(--surface-0))`;
          } else {
            const pctMix = Math.round(Math.min(1, Math.abs(v) / maxAbs) * 62);
            bg =
              Math.abs(v) < 0.02
                ? "var(--surface-0)"
                : v > 0
                  ? `color-mix(in oklab, var(--good) ${pctMix}%, var(--surface-0))`
                  : `color-mix(in oklab, var(--bad) ${pctMix}%, var(--surface-0))`;
          }
          const lightInk = mode === "ink" && v > 0.55;
          return (
            <div
              key={idx}
              className={`num-cell ${hoverIdx === idx ? "focus-ring" : ""}`}
              onMouseEnter={() => onHover(idx)}
              onMouseLeave={() => onHover(null)}
              style={{
                background: bg,
                color: lightInk ? "var(--surface-1)" : Math.abs(v) < 0.02 && mode !== "ink" ? "var(--text-muted)" : "var(--text-primary)",
              }}
            >
              {mode === "ink" ? v.toFixed(1) : Math.abs(v) < 0.005 ? "0" : sfmt(v, 2)}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function MiniWeightSvg({ weights, label }: { weights: number[]; label: string }) {
  const maxAbs = Math.max(0.2, ...weights.map((w) => Math.abs(w)));
  return (
    <svg width="54" height="86" viewBox="0 0 54 86" role="img" aria-label={label}>
      <rect x="0.5" y="0.5" width="53" height="85" rx="4" fill="var(--surface-1)" stroke="var(--border)" />
      {weights.map((w, idx) => {
        const r = Math.floor(idx / 3);
        const c = idx % 3;
        const op = Math.min(1, Math.abs(w) / maxAbs);
        if (op < 0.06) return null;
        return (
          <rect
            key={idx}
            x={3 + c * 16}
            y={3 + r * 16}
            width={15}
            height={15}
            rx={2}
            fill={w >= 0 ? "var(--pos)" : "var(--neg)"}
            fillOpacity={op}
          />
        );
      })}
    </svg>
  );
}

function MiniInkSvg({ pixels }: { pixels: number[] }) {
  return (
    <svg width="33" height="53" viewBox="0 0 33 53" aria-hidden="true">
      <rect x="0.5" y="0.5" width="32" height="52" rx="3" fill="var(--surface-1)" stroke="var(--border)" />
      {pixels.map((v, idx) => {
        if (v < 0.05) return null;
        const r = Math.floor(idx / 3);
        const c = idx % 3;
        return (
          <rect
            key={idx}
            x={2 + c * 10}
            y={2 + r * 10}
            width={9}
            height={9}
            rx={1.5}
            fill="var(--text-primary)"
            fillOpacity={Math.min(1, v)}
          />
        );
      })}
    </svg>
  );
}
