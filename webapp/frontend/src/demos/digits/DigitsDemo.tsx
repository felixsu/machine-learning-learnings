import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type DigitsTrace, type DigitsWorkedStep, type JobStatus } from "../../api";
import {
  centerDigit,
  decodeSnapshotWeights,
  extractColumn784,
  predictDigits,
  unpackPixels,
  type DecodedDigitsModel,
} from "../../lib/digits";
import { fmt, sfmt } from "../../lib/format";
import { useDark } from "../../lib/hooks";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import WeightTable from "../../viz/WeightTable";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";

interface Form {
  model: "mlp" | "linear";
  hidden: string;
  trainSize: string;
  lr: string;
  batchSize: string;
  epochs: string;
  seed: string;
}

const SAMPLE_SEVEN: number[] = (() => {
  const g = new Array<number>(784).fill(0);
  const put = (r: number, c: number, v = 1) => {
    if (r >= 0 && r < 28 && c >= 0 && c < 28) g[r * 28 + c] = Math.max(g[r * 28 + c], v);
  };
  for (let c = 6; c <= 21; c++) {
    put(5, c, 0.9);
    put(6, c, 1.0);
  }
  for (let step = 0; step < 17; step++) {
    const r = 6 + step;
    const c = Math.round(20 - step * 0.65);
    put(r, c, 1.0);
    put(r, c - 1, 0.95);
    put(r, c + 1, 0.55);
  }
  return g;
})();

function pct2(v: number | null | undefined) {
  return v == null ? "–" : `${(v * 100).toFixed(2)}%`;
}

export default function DigitsDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({
    model: "mlp",
    hidden: "100",
    trainSize: "60000",
    lr: "0.5",
    batchSize: "64",
    epochs: "20",
    seed: "1",
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [trace, setTrace] = useState<DigitsTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const runToken = useRef(0);

  const runTraining = useCallback(
    async (f: Form) => {
      const token = ++runToken.current;
      setLoading(true);
      setError(null);
      try {
        let status = await api.startJob(moduleId, {
          model: f.model,
          hidden: f.model === "mlp" ? numOrUndefined(f.hidden) : undefined,
          train_size: numOrUndefined(f.trainSize),
          lr: numOrUndefined(f.lr),
          batch_size: numOrUndefined(f.batchSize),
          epochs: numOrUndefined(f.epochs),
          seed: numOrUndefined(f.seed),
        });
        if (token !== runToken.current) return;
        setJob(status);

        while (status.status === "queued" || status.status === "running") {
          await new Promise((r) => window.setTimeout(r, 260));
          if (token !== runToken.current) return;
          status = await api.jobStatus(moduleId, status.jobId);
          if (token !== runToken.current) return;
          setJob(status);
        }

        if (status.status === "failed") {
          throw new Error(status.error ?? "Training job failed");
        }

        const result = await api.jobResult<DigitsTrace>(moduleId, status.jobId);
        if (token !== runToken.current) return;
        setTrace(result);
        setForm((prev) => ({
          ...prev,
          hidden: String(result.params.hidden),
          trainSize: String(result.params.train_size),
          lr: String(result.params.lr),
          batchSize: String(result.params.batch_size),
          epochs: String(result.params.epochs),
          seed: String(result.params.seed),
        }));
      } catch (e) {
        if (token === runToken.current) setError((e as Error).message);
      } finally {
        if (token === runToken.current) setLoading(false);
      }
    },
    [moduleId],
  );

  useEffect(() => {
    runTraining(form);
    return () => {
      runToken.current++;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const set = (key: keyof Form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  return (
    <div className="demo-layout">
      <ControlsPanel
        title="Train on MNIST digits"
        hint={
          <>
            28 × 28 pixels (784 inputs) → 10 digit probabilities. Compare the linear baseline (no hidden layer) with 100 hidden
            stroke detectors, or set training images to 500 to watch <b>overfitting</b>.
          </>
        }
        onTrain={() => runTraining(form)}
        loading={loading}
        error={error}
      >
        <Field label="Architecture">
          <select
            value={form.model}
            onChange={(e) => {
              const nextModel = e.target.value as "mlp" | "linear";
              setForm((prev) => ({
                ...prev,
                model: nextModel,
                epochs: nextModel === "linear" ? "15" : "20",
              }));
            }}
          >
            <option value="mlp">1 hidden layer (stroke detectors)</option>
            <option value="linear">No hidden layer (10 templates)</option>
          </select>
        </Field>
        {form.model === "mlp" && (
          <Field label="Hidden neurons">
            <input type="number" min="8" max="256" value={form.hidden} onChange={set("hidden")} />
          </Field>
        )}
        <Field label="Training images (out of 60,000)">
          <select value={form.trainSize} onChange={set("trainSize")}>
            <option value="60000">60,000 — full MNIST</option>
            <option value="5000">5,000 — medium subset</option>
            <option value="1000">1,000 — overfits (~11% gap)</option>
            <option value="500">500 — strong overfitting (~15% gap)</option>
          </select>
        </Field>
        <Field label="Learning rate">
          <input type="number" step="any" min="0.01" max="5" value={form.lr} onChange={set("lr")} />
        </Field>
        <Field label="Mini-batch size">
          <input type="number" min="16" max="512" step="16" value={form.batchSize} onChange={set("batchSize")} />
        </Field>
        <Field label="Epochs">
          <input type="number" min="1" max="40" value={form.epochs} onChange={set("epochs")} />
        </Field>
        <Field label="Seed">
          <input type="number" min="0" value={form.seed} onChange={set("seed")} />
        </Field>

        <div className="job-status" role="status" aria-live="polite">
          {loading && job && (
            <>
              <progress
                className="job-progress"
                max={1}
                value={job.status === "queued" ? undefined : job.progress}
                aria-label="Training progress"
              />
              <p className="hint" style={{ margin: "6px 0 0" }}>
                {job.message}
              </p>
            </>
          )}
          {!loading && job && (
            <p className="hint" style={{ margin: 0 }}>
              {job.cached ? "Loaded instantly from persistent cache." : "Trained and saved to persistent cache."}
            </p>
          )}
        </div>
      </ControlsPanel>

      <div className="demo-main">
        {trace ? (
          <DigitsView key={JSON.stringify(trace.params)} trace={trace} cached={Boolean(job?.cached)} />
        ) : (
          <div className="panel">
            <h3>Training handwritten digit network…</h3>
            <p className="hint">{job?.message ?? "Starting background worker…"}</p>
            <progress
              className="job-progress"
              max={1}
              value={job && job.status !== "queued" ? job.progress : undefined}
              aria-label="Initial training progress"
            />
          </div>
        )}
      </div>
    </div>
  );
}

function DigitsView({ trace, cached }: { trace: DigitsTrace; cached: boolean }) {
  const dark = useDark();
  const T = trace.snapshots.length - 1;
  const pb = usePlayback(T);
  const { t, setT } = pb;

  // Start on the trained model so first load immediately shows learned predictions & strokes;
  // users can press ⏮ or Play to watch epoch 0 -> epoch T from random static!
  useEffect(() => {
    setT(T);
  }, [T, setT]);

  const snap = trace.snapshots[t];
  const prevSnap = trace.snapshots[Math.max(0, t - 1)];
  const finalSnap = trace.snapshots[T];

  const decodedCache = useRef(new Map<number, DecodedDigitsModel>());
  const getDecoded = useCallback(
    (idx: number) => {
      let hit = decodedCache.current.get(idx);
      if (!hit) {
        hit = decodeSnapshotWeights(trace.model, trace.hidden, trace.snapshots[idx].weights);
        decodedCache.current.set(idx, hit);
      }
      return hit;
    },
    [trace],
  );

  const modelNow = useMemo(() => getDecoded(t), [getDecoded, t]);
  const modelPrev = useMemo(() => getDecoded(Math.max(0, t - 1)), [getDecoded, t]);

  // Decode gallery samples once
  const gallery = useMemo(
    () =>
      trace.samples.map((s) => ({
        ...s,
        pixels: unpackPixels(s.pixelsB64),
      })),
    [trace.samples],
  );

  // Interactive Digit Inspector state
  const [inputMode, setInputMode] = useState<"gallery" | "draw">("gallery");
  const [filterMode, setFilterMode] = useState<"all" | "mistakes" | "pair">("all");
  const [pairFilter, setPairFilter] = useState<{ truth: number; pred: number } | null>(null);
  const [selectedTestIdx, setSelectedTestIdx] = useState<number>(() => gallery[0]?.testIndex ?? 0);
  const [drawnPixels, setDrawnPixels] = useState<number[]>(() => [...SAMPLE_SEVEN]);
  const [autoCenter, setAutoCenter] = useState(true);
  const [selectedNeuron, setSelectedNeuron] = useState(0);

  // Compute predictions on all gallery items at current epoch `t`
  const galleryWithPreds = useMemo(
    () =>
      gallery.map((g) => {
        const res = predictDigits(modelNow, g.pixels);
        return { ...g, pred: res.guess, conf: res.probs[res.guess] };
      }),
    [gallery, modelNow],
  );

  const filteredGallery = useMemo(() => {
    if (filterMode === "mistakes") return galleryWithPreds.filter((g) => g.pred !== g.label);
    if (filterMode === "pair" && pairFilter) {
      return galleryWithPreds.filter((g) => g.label === pairFilter.truth && g.pred === pairFilter.pred);
    }
    return galleryWithPreds;
  }, [galleryWithPreds, filterMode, pairFilter]);

  const activeGalleryItem =
    filteredGallery.find((g) => g.testIndex === selectedTestIdx) ?? filteredGallery[0] ?? galleryWithPreds[0];

  const activePixels = useMemo(() => {
    if (inputMode === "gallery") return activeGalleryItem?.pixels ?? new Float64Array(784);
    return autoCenter ? centerDigit(drawnPixels) : Float64Array.from(drawnPixels);
  }, [inputMode, activeGalleryItem, drawnPixels, autoCenter]);

  const prediction = useMemo(() => predictDigits(modelNow, activePixels), [modelNow, activePixels]);

  // Rank hidden neurons by outgoing weight L2 norm at final epoch so tile order stays stable while scrubbing
  const rankedNeurons = useMemo(() => {
    if (trace.model !== "mlp") return [];
    const finalDecoded = getDecoded(T);
    if (finalDecoded.kind !== "mlp") return [];
    const norms = Array.from({ length: finalDecoded.hidden }, (_, j) => {
      let s = 0;
      for (let d = 0; d < 10; d++) s += finalDecoded.wOut[j * 10 + d] ** 2;
      return { j, norm: Math.sqrt(s) };
    });
    norms.sort((a, b) => b.norm - a.norm);
    return norms.slice(0, Math.min(24, finalDecoded.hidden)).map((x) => x.j);
  }, [trace.model, T, getDecoded]);

  useEffect(() => {
    if (rankedNeurons.length > 0 && !rankedNeurons.includes(selectedNeuron)) {
      setSelectedNeuron(rankedNeurons[0]);
    }
  }, [rankedNeurons, selectedNeuron]);

  const lossSeries: Series[] = useMemo(
    () => [
      { name: "train loss", color: "var(--c0)", values: trace.snapshots.map((s) => s.evalTrainLoss) },
      { name: "test loss", color: "var(--c1)", dash: "6 3", values: trace.snapshots.map((s) => s.testLoss) },
    ],
    [trace.snapshots],
  );

  const accSeries: Series[] = useMemo(
    () => [
      { name: "train accuracy", color: "var(--c0)", values: trace.snapshots.map((s) => s.trainAccuracy * 100) },
      { name: "test accuracy", color: "var(--c2)", dash: "6 3", values: trace.snapshots.map((s) => s.testAccuracy * 100) },
    ],
    [trace.snapshots],
  );

  const overfitGap = finalSnap.trainAccuracy - finalSnap.testAccuracy;
  const testMistakesNow = Math.round((1 - snap.testAccuracy) * trace.testSize);

  const describe = (tt: number) => {
    const s = trace.snapshots[tt];
    if (tt === 0) {
      return (
        <>
          <b>Before training</b> (epoch 0 · random weights) · test accuracy <b>{pct2(s.testAccuracy)}</b> · loss {fmt(s.testLoss, 4)}
        </>
      );
    }
    return (
      <>
        After <b>epoch {tt}</b> of {T} ({(tt * trace.batchesPerEpoch).toLocaleString()} mini-batch updates) · train{" "}
        <b>{pct2(s.trainAccuracy)}</b> · test <b>{pct2(s.testAccuracy)}</b> ({Math.round((1 - s.testAccuracy) * trace.testSize).toLocaleString()}{" "}
        mistakes)
      </>
    );
  };

  return (
    <>
      <div className="status-line">
        {overfitGap > 0.05 ? (
          <span className="tag bad">
            Overfitting: {pct2(finalSnap.trainAccuracy)} train vs {pct2(finalSnap.testAccuracy)} test
          </span>
        ) : (
          <span className="tag ok">Test accuracy: {pct2(finalSnap.testAccuracy)} on 10,000 unseen digits</span>
        )}{" "}
        · {trace.parameterCount.toLocaleString()} weights · {trace.totalUpdates.toLocaleString()} mini-batch updates
        {cached && <> · cached</>}
      </div>

      <Playback pb={pb} bigStep={Math.max(1, Math.min(5, T))} bigStepLabel="5 epochs" unit="epoch" describe={describe} />

      <div className="grid-2">
        <Panel
          title="1 · Input image (28 × 28 = 784 numbers)"
          hint="Pick a real unseen test digit (or click a cell in the confusion matrix below), or draw your own digit."
        >
          <div className="mode-tabs" role="tablist" aria-label="Digit input source">
            <button
              type="button"
              className={`btn ${inputMode === "gallery" ? "primary" : ""}`}
              onClick={() => setInputMode("gallery")}
            >
              Test set gallery
            </button>
            <button
              type="button"
              className={`btn ${inputMode === "draw" ? "primary" : ""}`}
              onClick={() => setInputMode("draw")}
            >
              Draw your own digit
            </button>
          </div>

          {inputMode === "gallery" ? (
            <div className="digit-stage">
              <div className="filter-bar">
                <button
                  type="button"
                  className={`chip ${filterMode === "all" ? "" : "off"}`}
                  onClick={() => {
                    setFilterMode("all");
                    setPairFilter(null);
                  }}
                >
                  All samples ({galleryWithPreds.length})
                </button>
                <button
                  type="button"
                  className={`chip ${filterMode === "mistakes" ? "" : "off"}`}
                  onClick={() => {
                    setFilterMode("mistakes");
                    setPairFilter(null);
                  }}
                >
                  Mistakes at epoch {t} ({galleryWithPreds.filter((g) => g.pred !== g.label).length})
                </button>
                {filterMode === "pair" && pairFilter && (
                  <button
                    type="button"
                    className="chip"
                    onClick={() => {
                      setFilterMode("all");
                      setPairFilter(null);
                    }}
                  >
                    True {pairFilter.truth} → Said {pairFilter.pred} ({filteredGallery.length}) ✕
                  </button>
                )}
              </div>

              {filteredGallery.length === 0 ? (
                <p className="hint">No cached gallery examples match this pair at epoch {t}. Pick another filter or cell.</p>
              ) : (
                <>
                  <div className="digit-stage-row">
                    <div>
                      <DigitCanvas pixels={activePixels} size={168} dark={dark} label={`MNIST test digit #${activeGalleryItem.testIndex}`} />
                      <div className="hint" style={{ textAlign: "center", marginTop: 6 }}>
                        test #{activeGalleryItem.testIndex} · true label <b>{activeGalleryItem.label}</b>
                      </div>
                    </div>
                    <div className="thumb-grid" role="list" aria-label="Sample test digits">
                      {filteredGallery.slice(0, 18).map((item) => {
                        const wrong = item.pred !== item.label;
                        const selected = item.testIndex === activeGalleryItem?.testIndex;
                        return (
                          <button
                            type="button"
                            key={item.testIndex}
                            className={`thumb-btn ${selected ? "selected" : ""} ${wrong ? "wrong" : ""}`}
                            onClick={() => setSelectedTestIdx(item.testIndex)}
                            title={`Test #${item.testIndex}: true ${item.label}, model says ${item.pred}`}
                          >
                            <DigitCanvas pixels={item.pixels} size={36} dark={dark} label={`Digit ${item.label}`} />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}
            </div>
          ) : (
            <DrawPad
              rawPixels={drawnPixels}
              processedPixels={activePixels}
              onChange={setDrawnPixels}
              autoCenter={autoCenter}
              onToggleCenter={setAutoCenter}
              dark={dark}
            />
          )}
        </Panel>

        <Panel
          title={`2 · Softmax probabilities at epoch ${t}`}
          hint="Each output neuron scores a digit; softmax turns the 10 scores into probabilities that sum to 100%."
        >
          <ProbabilityBars
            probs={prediction.probs}
            zOut={prediction.zOut}
            guess={prediction.guess}
            truth={inputMode === "gallery" && activeGalleryItem ? activeGalleryItem.label : null}
          />
          {modelNow.kind === "mlp" && prediction.hidden && (
            <TopActiveNeurons
              hidden={prediction.hidden}
              wOut={modelNow.wOut}
              guess={prediction.guess}
              onSelectNeuron={(j) => setSelectedNeuron(j)}
            />
          )}
        </Panel>
      </div>

      <Panel
        title={
          trace.model === "linear"
            ? `3 · Looking inside: the 10 linear digit templates (epoch ${t})`
            : `3 · Looking inside: hidden-neuron stroke detectors (epoch ${t})`
        }
        hint={
          trace.model === "linear"
            ? "Blue = bright pixel votes FOR this digit · Red = bright pixel votes AGAINST it. With no hidden layer, each digit gets only one blurry average picture."
            : "Each tile reshapes one hidden neuron's 784 weights into 28 × 28 (blue = ink excites neuron, red = ink silences it). Click a neuron to inspect its 10 digit votes."
        }
      >
        {modelNow.kind === "linear" ? (
          <div className="weight-tile-grid ten">
            {Array.from({ length: 10 }, (_, d) => (
              <div key={d} className="weight-card">
                <div className="weight-card-title">digit {d}</div>
                <WeightHeatmap pixels={extractColumn784(modelNow.W, 10, d)} size={84} dark={dark} label={`Template for digit ${d}`} />
                <div className="weight-card-sub">b = {sfmt(modelNow.b[d], 2)}</div>
              </div>
            ))}
          </div>
        ) : (
          <div className="hidden-inspector-layout">
            <div className="weight-tile-grid">
              {rankedNeurons.map((j) => {
                const rowBase = j * 10;
                let bestD = 0, worstD = 0;
                for (let d = 1; d < 10; d++) {
                  if (modelNow.wOut[rowBase + d] > modelNow.wOut[rowBase + bestD]) bestD = d;
                  if (modelNow.wOut[rowBase + d] < modelNow.wOut[rowBase + worstD]) worstD = d;
                }
                return (
                  <button
                    type="button"
                    key={j}
                    className={`weight-card clickable ${selectedNeuron === j ? "selected" : ""}`}
                    onClick={() => setSelectedNeuron(j)}
                  >
                    <div className="weight-card-title">h{j + 1}</div>
                    <WeightHeatmap
                      pixels={extractColumn784(modelNow.wHidden, modelNow.hidden, j)}
                      size={76}
                      dark={dark}
                      label={`Hidden neuron h${j + 1}`}
                    />
                    <div className="weight-card-sub">
                      +{bestD} / −{worstD}
                    </div>
                  </button>
                );
              })}
            </div>
            <div className="neuron-detail">
              <h4>
                Hidden neuron h{selectedNeuron + 1} → 10 digit votes (epoch {prevSnap.epoch} → {snap.epoch})
              </h4>
              <WeightTable
                rows={Array.from({ length: 10 }, (_, d) => {
                  const prevW = modelPrev.kind === "mlp" ? modelPrev.wOut[selectedNeuron * 10 + d] : 0;
                  const nowW = modelNow.wOut[selectedNeuron * 10 + d];
                  return {
                    name: `digit ${d}`,
                    before: prevW,
                    after: nowW,
                  };
                })}
              />
            </div>
          </div>
        )}
      </Panel>

      <div className="grid-2">
        <Panel
          title={`4 · Confusion matrix on 10,000 test digits (epoch ${t})`}
          hint={`Row = true digit, column = predicted digit. ${testMistakesNow.toLocaleString()} mistakes at epoch ${t}. Click any cell to filter the gallery above.`}
        >
          <ConfusionMatrixTable
            cm={snap.confusion}
            activePair={filterMode === "pair" ? pairFilter : null}
            onPickCell={(truth, pred) => {
              setInputMode("gallery");
              setFilterMode("pair");
              setPairFilter({ truth, pred });
            }}
          />
        </Panel>

        <Panel
          title="5 · Mini-batch #1, with real numbers"
          hint="Computed by Lesson 04's own network.py (matches `python3 train_digits.py --trace`)."
        >
          <WorkedStepPanel ws={trace.workedStep} dark={dark} />
        </Panel>
      </div>

      <div className="grid-2">
        <Panel title="Cross-entropy loss per epoch" hint="Click the chart to jump the timeline to that epoch.">
          <LineChart series={lossSeries} cursor={t} onPick={setT} xLabel="epoch" />
        </Panel>
        <Panel
          title="Accuracy per epoch (%)"
          hint="When training on a tiny subset (e.g. 500 images), watch training accuracy approach 100% while test accuracy stalls."
        >
          <LineChart series={accSeries} cursor={t} onPick={setT} xLabel="epoch" yFormat={(v) => `${v.toFixed(0)}%`} />
        </Panel>
      </div>
    </>
  );
}

function DigitCanvas({
  pixels,
  size,
  dark,
  label,
}: {
  pixels: ArrayLike<number>;
  size: number;
  dark: boolean;
  label: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(28, 28);
    const bg = dark ? [18, 18, 17] : [246, 245, 242];
    const fg = dark ? [240, 239, 236] : [11, 11, 11];
    for (let i = 0; i < 784; i++) {
      const a = Math.max(0, Math.min(1, pixels[i]));
      img.data[i * 4] = Math.round(bg[0] + (fg[0] - bg[0]) * a);
      img.data[i * 4 + 1] = Math.round(bg[1] + (fg[1] - bg[1]) * a);
      img.data[i * 4 + 2] = Math.round(bg[2] + (fg[2] - bg[2]) * a);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels, dark]);

  return (
    <canvas
      ref={ref}
      width={28}
      height={28}
      className="pixel-canvas"
      style={{ width: size, height: size }}
      role="img"
      aria-label={label}
    />
  );
}

function WeightHeatmap({
  pixels,
  size,
  dark,
  label,
}: {
  pixels: ArrayLike<number>;
  size: number;
  dark: boolean;
  label: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;

    let maxAbs = 1e-9;
    for (let i = 0; i < 784; i++) {
      const a = Math.abs(pixels[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs * 0.85;
    const bg = dark ? [18, 18, 17] : [246, 245, 242];
    const pos = dark ? [57, 135, 229] : [42, 120, 214];
    const neg = dark ? [230, 103, 103] : [227, 73, 72];

    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.max(-1, Math.min(1, pixels[i] / scale));
      const t = Math.abs(v);
      const target = v >= 0 ? pos : neg;
      img.data[i * 4] = Math.round(bg[0] + (target[0] - bg[0]) * t);
      img.data[i * 4 + 1] = Math.round(bg[1] + (target[1] - bg[1]) * t);
      img.data[i * 4 + 2] = Math.round(bg[2] + (target[2] - bg[2]) * t);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels, dark]);

  return (
    <canvas
      ref={ref}
      width={28}
      height={28}
      className="pixel-canvas"
      style={{ width: size, height: size }}
      role="img"
      aria-label={label}
    />
  );
}

function DrawPad({
  rawPixels,
  processedPixels,
  onChange,
  autoCenter,
  onToggleCenter,
  dark,
}: {
  rawPixels: number[];
  processedPixels: ArrayLike<number>;
  onChange: (next: number[]) => void;
  autoCenter: boolean;
  onToggleCenter: (v: boolean) => void;
  dark: boolean;
}) {
  const padRef = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);

  useEffect(() => {
    const cv = padRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(28, 28);
    const bg = dark ? [18, 18, 17] : [246, 245, 242];
    const fg = dark ? [240, 239, 236] : [11, 11, 11];
    for (let i = 0; i < 784; i++) {
      const a = Math.max(0, Math.min(1, rawPixels[i]));
      img.data[i * 4] = Math.round(bg[0] + (fg[0] - bg[0]) * a);
      img.data[i * 4 + 1] = Math.round(bg[1] + (fg[1] - bg[1]) * a);
      img.data[i * 4 + 2] = Math.round(bg[2] + (fg[2] - bg[2]) * a);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [rawPixels, dark]);

  const paintAt = (clientX: number, clientY: number) => {
    const cv = padRef.current;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const gx = ((clientX - rect.left) / rect.width) * 28;
    const gy = ((clientY - rect.top) / rect.height) * 28;
    const next = [...rawPixels];
    for (let r = Math.max(0, Math.floor(gy - 2)); r <= Math.min(27, Math.ceil(gy + 2)); r++) {
      for (let c = Math.max(0, Math.floor(gx - 2)); c <= Math.min(27, Math.ceil(gx + 2)); c++) {
        const dist = Math.hypot(r + 0.5 - gy, c + 0.5 - gx);
        if (dist < 1.9) {
          const brush = Math.max(0, Math.min(1, (1.9 - dist) / 1.2));
          next[r * 28 + c] = Math.min(1, Math.max(next[r * 28 + c], brush));
        }
      }
    }
    onChange(next);
  };

  return (
    <div className="draw-pad-wrap">
      <div className="digit-stage-row">
        <div>
          <canvas
            ref={padRef}
            width={28}
            height={28}
            className="pixel-canvas draw-surface"
            style={{ width: 176, height: 176 }}
            aria-label="28 by 28 digit drawing pad"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              drawing.current = true;
              paintAt(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => {
              if (drawing.current) paintAt(e.clientX, e.clientY);
            }}
            onPointerUp={() => {
              drawing.current = false;
            }}
            onPointerCancel={() => {
              drawing.current = false;
            }}
          />
          <div className="hint" style={{ textAlign: "center", marginTop: 4 }}>
            Drag here to draw
          </div>
        </div>

        <div style={{ display: "grid", gap: 8, alignContent: "start" }}>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button type="button" className="btn" onClick={() => onChange(new Array<number>(784).fill(0))}>
              Clear
            </button>
            <button type="button" className="btn" onClick={() => onChange([...SAMPLE_SEVEN])}>
              Sample “7”
            </button>
          </div>
          <label className="check-row">
            <input type="checkbox" checked={autoCenter} onChange={(e) => onToggleCenter(e.target.checked)} />
            <span>Auto-centre like MNIST (20 × 20 box)</span>
          </label>
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Network receives:
            </div>
            <DigitCanvas pixels={processedPixels} size={76} dark={dark} label="Processed 28 by 28 network input" />
          </div>
        </div>
      </div>
    </div>
  );
}

function ProbabilityBars({
  probs,
  zOut,
  guess,
  truth,
}: {
  probs: number[];
  zOut: number[];
  guess: number;
  truth: number | null;
}) {
  const isRight = truth == null || guess === truth;
  return (
    <div>
      <div className="pred-headline">
        <span>
          Model answers <b>{guess}</b> ({(probs[guess] * 100).toFixed(1)}%)
        </span>
        {truth != null && (
          <span className={`tag ${isRight ? "ok" : "bad"}`}>
            {isRight ? `✔ True ${truth}` : `✘ True ${truth} (${(probs[truth] * 100).toFixed(1)}%)`}
          </span>
        )}
      </div>
      <div className="prob-list">
        {probs.map((p, d) => {
          const isGuess = d === guess;
          const isTruth = d === truth;
          const barColor = isTruth ? "var(--good)" : isGuess && truth != null && !isRight ? "var(--bad)" : "var(--accent)";
          return (
            <div key={d} className={`prob-row ${isGuess ? "active" : ""}`}>
              <span className="prob-digit">{d}</span>
              <div className="prob-track">
                <div className="prob-fill" style={{ width: `${Math.max(0.5, p * 100)}%`, background: barColor }} />
              </div>
              <span className="prob-val">{(p * 100).toFixed(1)}%</span>
              <span className="prob-logit" title="Raw score (logit) before softmax">
                z={sfmt(zOut[d], 2)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function TopActiveNeurons({
  hidden,
  wOut,
  guess,
  onSelectNeuron,
}: {
  hidden: number[];
  wOut: Float64Array;
  guess: number;
  onSelectNeuron: (j: number) => void;
}) {
  const top = useMemo(() => {
    const scored = hidden.map((h, j) => ({
      j,
      h,
      contrib: h * wOut[j * 10 + guess],
    }));
    scored.sort((a, b) => b.contrib - a.contrib);
    return scored.slice(0, 4);
  }, [hidden, wOut, guess]);

  return (
    <div style={{ marginTop: 12 }}>
      <div className="hint" style={{ marginBottom: 6 }}>
        Strongest hidden-neuron votes for digit <b>{guess}</b> on this image (click to inspect below):
      </div>
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
        {top.map(({ j, h, contrib }) => (
          <button type="button" key={j} className="chip" onClick={() => onSelectNeuron(j)}>
            h{j + 1}: act {fmt(h, 2)} × w {sfmt(wOut[j * 10 + guess], 2)} = {sfmt(contrib, 2)}
          </button>
        ))}
      </div>
    </div>
  );
}

function ConfusionMatrixTable({
  cm,
  activePair,
  onPickCell,
}: {
  cm: number[][];
  activePair: { truth: number; pred: number } | null;
  onPickCell: (truth: number, pred: number) => void;
}) {
  let maxErr = 1;
  let maxDiag = 1;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      if (r === c) maxDiag = Math.max(maxDiag, cm[r][c]);
      else maxErr = Math.max(maxErr, cm[r][c]);
    }
  }

  return (
    <div tabIndex={0} role="region" aria-labelledby="cm-caption" className="cm-wrapper">
      <table className="cm-table">
        <caption id="cm-caption" className="sr-only">
          Confusion matrix of true digit rows versus predicted digit columns on 10,000 test images
        </caption>
        <thead>
          <tr>
            <th scope="col" className="corner">
              true \ pred
            </th>
            {Array.from({ length: 10 }, (_, c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cm.map((row, r) => (
            <tr key={r}>
              <th scope="row">{r}</th>
              {row.map((val, c) => {
                const diag = r === c;
                const selected = activePair?.truth === r && activePair?.pred === c;
                const ratio = val === 0 ? 0 : diag ? val / maxDiag : val / maxErr;
                const tint =
                  val === 0
                    ? undefined
                    : diag
                      ? `color-mix(in srgb, var(--pos) ${Math.round(12 + 30 * ratio)}%, var(--surface-1))`
                      : `color-mix(in srgb, var(--neg) ${Math.round(14 + 56 * ratio)}%, var(--surface-1))`;
                return (
                  <td
                    key={c}
                    className={`${diag ? "diag" : val > 0 ? "err" : "zero"} ${selected ? "selected" : ""}`}
                    style={{ background: tint }}
                  >
                    <button
                      type="button"
                      className="cm-cell-btn"
                      onClick={() => onPickCell(r, c)}
                      title={`True ${r}, predicted ${c}: ${val} test images`}
                    >
                      {val === 0 ? "·" : val}
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function WorkedStepPanel({ ws, dark }: { ws: DigitsWorkedStep; dark: boolean }) {
  const pixels = useMemo(() => unpackPixels(ws.pixelsB64), [ws.pixelsB64]);
  return (
    <div className="inspector">
      <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 8 }}>
        <DigitCanvas pixels={pixels} size={56} dark={dark} label={`Training digit ${ws.target}`} />
        <div>
          <div className="sec" style={{ margin: 0 }}>
            Mini-batch #1 ({ws.batchSize} images) · image #{ws.imageIndex}
          </div>
          <div className="note">
            True digit <b>{ws.target}</b> · {ws.nonZeroPixels} non-zero ink pixels · lr {ws.lr}
          </div>
        </div>
      </div>

      {ws.hiddenPreview.length > 0 && (
        <>
          <div className="sec">1 · hidden sigmoid activations (first 5)</div>
          <div className="line">[{ws.hiddenPreview.map((v) => fmt(v)).join(", ")}, …]</div>
        </>
      )}

      <div className="sec">2 · softmax & output blame (prob − target)</div>
      <div className="line">digit   z_out     prob    target   blame</div>
      {ws.zOut.map((z, d) => (
        <div className="line" key={d}>
          {"  "}
          {d}    {sfmt(z)}   {fmt(ws.probsBefore[d])}     {d === ws.target ? 1 : 0}     {sfmt(ws.blame[d])}
          {d === ws.target ? "  ← true digit" : ""}
        </div>
      ))}

      <div className="sec">3 · cross-entropy loss & batch #1 update</div>
      <div className="line">
        this image: −log({fmt(ws.probsBefore[ws.target])}) = {fmt(ws.lossBefore)}
      </div>
      <div className="line">
        batch #1 average loss ({ws.batchSize} images): {fmt(ws.batchLossBefore)} → {fmt(ws.batchLossAfter)}
      </div>
    </div>
  );
}
