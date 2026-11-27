import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type CnnTrace, type CnnWorkedStep, type JobStatus } from "../../api";
import {
  applyFilter5x5,
  decodeCnnWeights,
  forwardCnn,
  inspectPatch5x5,
  shiftPixels28,
  sliceChannel,
  type DecodedCnn,
} from "../../lib/cnn";
import { centerDigit, unpackPixels } from "../../lib/digits";
import { fmt, sfmt } from "../../lib/format";
import { useDark } from "../../lib/hooks";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";

interface Form {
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

export default function CnnDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({
    trainSize: "10000",
    lr: "0.05",
    batchSize: "64",
    epochs: "8",
    seed: "1",
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [trace, setTrace] = useState<CnnTrace | null>(null);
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

        const result = await api.jobResult<CnnTrace>(moduleId, status.jobId);
        if (token !== runToken.current) return;
        setTrace(result);
        setForm({
          trainSize: String(result.params.train_size),
          lr: String(result.params.lr),
          batchSize: String(result.params.batch_size),
          epochs: String(result.params.epochs),
          seed: String(result.params.seed),
        });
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
        title="Train TinyLeNet CNN"
        hint={
          <>
            Two 5 × 5 convolutional + ReLU + 2 × 2 max-pool stages with just <b>5,142 shared weights</b> (15.5× fewer than Lesson 04&apos;s
            79,510-weight MLP).
          </>
        }
        onTrain={() => runTraining(form)}
        loading={loading}
        error={error}
      >
        <Field label="Training images (out of 60,000)">
          <select
            value={form.trainSize}
            onChange={(e) => {
              const nextSize = e.target.value;
              setForm((prev) => ({
                ...prev,
                trainSize: nextSize,
                epochs: nextSize === "60000" ? "6" : prev.epochs === "6" ? "8" : prev.epochs,
              }));
            }}
          >
            <option value="10000">10,000 — fast default (~25s)</option>
            <option value="2000">2,000 — quick preview (~8s)</option>
            <option value="30000">30,000 — half MNIST</option>
            <option value="60000">60,000 — full MNIST (98.52%)</option>
          </select>
        </Field>
        <Field label="Learning rate">
          <input type="number" step="any" min="0.005" max="1" value={form.lr} onChange={set("lr")} />
        </Field>
        <Field label="Mini-batch size">
          <input type="number" min="16" max="256" step="16" value={form.batchSize} onChange={set("batchSize")} />
        </Field>
        <Field label="Epochs">
          <input type="number" min="1" max="20" value={form.epochs} onChange={set("epochs")} />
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
          <CnnView key={JSON.stringify(trace.params)} trace={trace} cached={Boolean(job?.cached)} />
        ) : (
          <div className="panel">
            <h3>Training TinyLeNet convolutional network…</h3>
            <p className="hint">{job?.message ?? "Starting background worker…"}</p>
            <progress
              className="job-progress"
              max={1}
              value={job && job.status !== "queued" ? job.progress : undefined}
              aria-label="Initial CNN training progress"
            />
          </div>
        )}
      </div>
    </div>
  );
}

function CnnView({ trace, cached }: { trace: CnnTrace; cached: boolean }) {
  const dark = useDark();
  const T = trace.snapshots.length - 1;
  const pb = usePlayback(T);
  const { t, setT } = pb;

  useEffect(() => {
    setT(T);
  }, [T, setT]);

  const snap = trace.snapshots[t];
  const finalSnap = trace.snapshots[T];

  const decodedCache = useRef(new Map<number, DecodedCnn>());
  const getDecoded = useCallback(
    (idx: number) => {
      let hit = decodedCache.current.get(idx);
      if (!hit) {
        hit = decodeCnnWeights(trace.snapshots[idx].weights);
        decodedCache.current.set(idx, hit);
      }
      return hit;
    },
    [trace],
  );

  const modelNow = useMemo(() => getDecoded(t), [getDecoded, t]);

  // Decode gallery samples once
  const gallery = useMemo(
    () =>
      trace.samples.map((s) => ({
        ...s,
        pixels: unpackPixels(s.pixelsB64),
      })),
    [trace.samples],
  );

  // Input + shift state
  const [inputMode, setInputMode] = useState<"gallery" | "draw">("gallery");
  const [filterMode, setFilterMode] = useState<"all" | "mistakes" | "pair">("all");
  const [pairFilter, setPairFilter] = useState<{ truth: number; pred: number } | null>(null);
  const [selectedTestIdx, setSelectedTestIdx] = useState<number>(() => gallery[0]?.testIndex ?? 0);
  const [drawnPixels, setDrawnPixels] = useState<number[]>(() => [...SAMPLE_SEVEN]);
  const [autoCenter, setAutoCenter] = useState(true);
  const [shiftX, setShiftX] = useState(0);
  const [shiftY, setShiftY] = useState(0);

  // Inside-the-CNN inspector state
  const [convTab, setConvTab] = useState<"learned" | "hand">("learned");
  const [selectedFilter, setSelectedFilter] = useState(0);
  const [patchPos, setPatchPos] = useState<{ r: number; c: number }>({ r: 8, c: 10 });
  const [layer2Stage, setLayer2Stage] = useState<"pool2" | "conv2">("pool2");

  // Predict on all gallery items at current epoch `t`
  const galleryWithPreds = useMemo(
    () =>
      gallery.map((g) => {
        const res = forwardCnn(modelNow, g.pixels);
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

  const basePixels = useMemo(() => {
    if (inputMode === "gallery") return activeGalleryItem?.pixels ?? new Float64Array(784);
    return autoCenter ? centerDigit(drawnPixels) : Float64Array.from(drawnPixels);
  }, [inputMode, activeGalleryItem, drawnPixels, autoCenter]);

  const activePixels = useMemo(() => shiftPixels28(basePixels, shiftX, shiftY), [basePixels, shiftX, shiftY]);
  const fwd = useMemo(() => forwardCnn(modelNow, activePixels), [modelNow, activePixels]);

  // Hand-designed filters evaluated live on activePixels
  const handOutputs = useMemo(
    () =>
      trace.handFilters.map((hf) => ({
        ...hf,
        ...applyFilter5x5(activePixels, hf.kernel, 0),
      })),
    [trace.handFilters, activePixels],
  );

  const safeFilterIdx =
    convTab === "learned"
      ? Math.min(selectedFilter, modelNow.c1 - 1)
      : Math.min(selectedFilter, Math.max(0, handOutputs.length - 1));

  // Active 5x5 kernel, bias, and 24x24 ReLU feature map for the interactive patch inspector
  const activeKernel25 = useMemo(() => {
    if (convTab === "hand" && handOutputs[safeFilterIdx]) {
      return Float64Array.from(handOutputs[safeFilterIdx].kernel);
    }
    return sliceChannel(modelNow.conv1W, safeFilterIdx, 25);
  }, [convTab, handOutputs, modelNow.conv1W, safeFilterIdx]);

  const activeBias = convTab === "hand" ? 0 : modelNow.conv1B[safeFilterIdx];

  const activeFeatureMap24 = useMemo(() => {
    if (convTab === "hand" && handOutputs[safeFilterIdx]) {
      return handOutputs[safeFilterIdx].relu;
    }
    return sliceChannel(fwd.a1, safeFilterIdx, 24 * 24);
  }, [convTab, handOutputs, fwd.a1, safeFilterIdx]);

  const patchDetail = useMemo(
    () => inspectPatch5x5(activePixels, activeKernel25, activeBias, patchPos.r, patchPos.c),
    [activePixels, activeKernel25, activeBias, patchPos],
  );

  // Charts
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

  const shiftSeries: Series[] = useMemo(
    () => [
      {
        name: `Lesson 05 CNN (${trace.parameterCount.toLocaleString()} weights)`,
        color: "var(--c0)",
        values: trace.shiftCurve.map((p) => p.cnnAcc * 100),
      },
      {
        name: `Lesson 04 MLP (${trace.mlpParameterCount.toLocaleString()} weights)`,
        color: "var(--c1)",
        dash: "6 3",
        values: trace.shiftCurve.map((p) => p.mlpAcc * 100),
      },
    ],
    [trace.shiftCurve, trace.parameterCount, trace.mlpParameterCount],
  );

  const shiftCursor = Math.max(0, Math.min(trace.shiftCurve.length - 1, shiftX + 4));
  const testMistakesNow = Math.round((1 - snap.testAccuracy) * trace.testSize);
  const paramRatio = (trace.mlpParameterCount / trace.parameterCount).toFixed(1);

  const describe = (tt: number) => {
    const s = trace.snapshots[tt];
    if (tt === 0) {
      return (
        <>
          <b>Before training</b> (epoch 0 · random He filters) · test accuracy <b>{pct2(s.testAccuracy)}</b> · loss {fmt(s.testLoss, 4)}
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
        <span className="tag ok">Test accuracy: {pct2(finalSnap.testAccuracy)} on 10,000 unseen digits</span> ·{" "}
        <b>{trace.parameterCount.toLocaleString()}</b> weights ({paramRatio}× fewer than Lesson 04 MLP) ·{" "}
        {trace.totalUpdates.toLocaleString()} mini-batch updates
        {cached && <> · cached</>}
      </div>

      <Playback pb={pb} bigStep={Math.max(1, Math.min(2, T))} bigStepLabel="2 epochs" unit="epoch" describe={describe} />

      <div className="grid-2">
        <Panel
          title="1 · Input image (28 × 28) + live pixel shift"
          hint="Pick an unseen test digit or draw your own, then slide Shift X / Y to watch feature maps move with the strokes. Blue square = active 5 × 5 receptive field."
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
                <p className="hint">No cached gallery examples match this pair at epoch {t}.</p>
              ) : (
                <div className="digit-stage-row">
                  <div>
                    <DigitCanvas
                      pixels={activePixels}
                      size={168}
                      dark={dark}
                      label={`MNIST test digit #${activeGalleryItem.testIndex}`}
                      highlightBox={patchPos}
                    />
                    <div className="hint" style={{ textAlign: "center", marginTop: 6 }}>
                      test #{activeGalleryItem.testIndex} · true <b>{activeGalleryItem.label}</b>
                      {(shiftX !== 0 || shiftY !== 0) && (
                        <>
                          {" "}
                          · shift ({shiftX >= 0 ? `+${shiftX}` : shiftX}, {shiftY >= 0 ? `+${shiftY}` : shiftY})
                        </>
                      )}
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
                          title={`Test #${item.testIndex}: true ${item.label}, CNN says ${item.pred}`}
                        >
                          <DigitCanvas pixels={item.pixels} size={36} dark={dark} label={`Digit ${item.label}`} />
                        </button>
                      );
                    })}
                  </div>
                </div>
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
              highlightBox={patchPos}
            />
          )}

          <div className="shift-controls">
            <label className="shift-slider">
              <span>Shift X: <b>{shiftX >= 0 ? `+${shiftX}` : shiftX} px</b></span>
              <input
                type="range"
                min={-4}
                max={4}
                step={1}
                value={shiftX}
                onChange={(e) => setShiftX(Number(e.target.value))}
              />
            </label>
            <label className="shift-slider">
              <span>Shift Y: <b>{shiftY >= 0 ? `+${shiftY}` : shiftY} px</b></span>
              <input
                type="range"
                min={-4}
                max={4}
                step={1}
                value={shiftY}
                onChange={(e) => setShiftY(Number(e.target.value))}
              />
            </label>
            <div className="shift-presets">
              <button type="button" className="btn" onClick={() => { setShiftX(-3); setShiftY(0); }}>−3 px</button>
              <button type="button" className="btn" onClick={() => { setShiftX(0); setShiftY(0); }}>Reset</button>
              <button type="button" className="btn" onClick={() => { setShiftX(3); setShiftY(0); }}>+3 px</button>
            </div>
          </div>
        </Panel>

        <Panel
          title={`2 · Softmax probabilities at epoch ${t}`}
          hint="Conv1 (156) + Conv2 (2,416) + FC (2,570) = 5,142 shared weights produce these 10 digit probabilities."
        >
          <ProbabilityBars
            probs={fwd.probs}
            zOut={fwd.zOut}
            guess={fwd.guess}
            truth={inputMode === "gallery" && activeGalleryItem ? activeGalleryItem.label : null}
          />
          <div className="param-compare">
            <div className="param-bar-row">
              <span>Lesson 05 CNN</span>
              <div className="prob-track">
                <div
                  className="prob-fill"
                  style={{ width: `${(trace.parameterCount / trace.mlpParameterCount) * 100}%`, background: "var(--c0)" }}
                />
              </div>
              <b>{trace.parameterCount.toLocaleString()}</b>
            </div>
            <div className="param-bar-row">
              <span>Lesson 04 MLP</span>
              <div className="prob-track">
                <div className="prob-fill" style={{ width: "100%", background: "var(--c1)" }} />
              </div>
              <b>{trace.mlpParameterCount.toLocaleString()}</b>
            </div>
            <p className="hint" style={{ margin: "4px 0 0" }}>
              Weight sharing cuts parameter count by <b>{paramRatio}×</b>: Conv1 reuses six 5 × 5 kernels ({trace.layerParams.conv1} params)
              across all 576 image positions.
            </p>
          </div>
        </Panel>
      </div>

      <Panel
        title={`3 · Inside the CNN: sliding 5 × 5 filters, feature maps & receptive field (epoch ${t})`}
        hint="Compare classic hand-designed edge filters with the 6 filters backpropagation learned from scratch. Click any cell on the enlarged 24 × 24 feature map to inspect its exact 5 × 5 dot product."
      >
        <div className="mode-tabs" role="tablist" aria-label="Filter mode">
          <button
            type="button"
            className={`btn ${convTab === "learned" ? "primary" : ""}`}
            onClick={() => { setConvTab("learned"); setSelectedFilter(0); }}
          >
            Learned Conv1 filters (6 · epoch {t})
          </button>
          <button
            type="button"
            className={`btn ${convTab === "hand" ? "primary" : ""}`}
            onClick={() => { setConvTab("hand"); setSelectedFilter(0); }}
          >
            Hand-designed edge filters (4 · no learning)
          </button>
        </div>

        <div className="cnn-filter-strip">
          {convTab === "learned"
            ? Array.from({ length: modelNow.c1 }, (_, f) => {
                const k25 = sliceChannel(modelNow.conv1W, f, 25);
                const rMap = sliceChannel(fwd.a1, f, 24 * 24);
                const pMap = sliceChannel(fwd.p1, f, 12 * 12);
                return (
                  <button
                    type="button"
                    key={f}
                    className={`cnn-filter-card ${safeFilterIdx === f ? "selected" : ""}`}
                    onClick={() => setSelectedFilter(f)}
                  >
                    <div className="weight-card-title">Filter {f + 1}</div>
                    <div className="cnn-filter-trio">
                      <SignedGridCanvas values={k25} cols={5} rows={5} size={40} dark={dark} label={`Filter ${f + 1} weights`} />
                      <FeatureMapCanvas values={rMap} cols={24} rows={24} size={48} dark={dark} label={`Filter ${f + 1} ReLU map`} />
                      <FeatureMapCanvas values={pMap} cols={12} rows={12} size={36} dark={dark} label={`Filter ${f + 1} Pool1 map`} />
                    </div>
                    <div className="weight-card-sub">
                      5×5 · 24×24 · 12×12 · b={sfmt(modelNow.conv1B[f], 2)}
                    </div>
                  </button>
                );
              })
            : handOutputs.map((hf, f) => (
                <button
                  type="button"
                  key={hf.short}
                  className={`cnn-filter-card ${safeFilterIdx === f ? "selected" : ""}`}
                  onClick={() => setSelectedFilter(f)}
                >
                  <div className="weight-card-title">{hf.name}</div>
                  <div className="cnn-filter-trio">
                    <SignedGridCanvas values={hf.kernel} cols={5} rows={5} size={40} dark={dark} label={`${hf.name} weights`} />
                    <FeatureMapCanvas values={hf.relu} cols={24} rows={24} size={48} dark={dark} label={`${hf.name} ReLU map`} />
                    <FeatureMapCanvas values={hf.pool} cols={12} rows={12} size={36} dark={dark} label={`${hf.name} Pool1 map`} />
                  </div>
                  <div className="weight-card-sub">{hf.description}</div>
                </button>
              ))}
        </div>

        <div className="patch-inspector">
          <div>
            <div className="mini-grid-label">
              Click or drag on 24 × 24 ReLU map (selected cell row={patchPos.r}, col={patchPos.c})
            </div>
            <InteractiveFeatureMap
              values={activeFeatureMap24}
              cols={24}
              rows={24}
              size={168}
              dark={dark}
              selected={patchPos}
              onSelect={setPatchPos}
            />
          </div>

          <div className="patch-math-body">
            <div className="mini-grid-label">
              Live 5 × 5 receptive field (image rows {patchPos.r}..{patchPos.r + 4}, cols {patchPos.c}..{patchPos.c + 4})
            </div>
            <div className="patch-grids">
              <div>
                <div className="weight-card-sub" style={{ marginBottom: 4 }}>5 × 5 input patch</div>
                <NumericGrid5x5 values={patchDetail.patch} mode="ink" dark={dark} />
              </div>
              <div className="math-op">×</div>
              <div>
                <div className="weight-card-sub" style={{ marginBottom: 4 }}>5 × 5 filter weights</div>
                <NumericGrid5x5 values={patchDetail.weights} mode="signed" dark={dark} />
              </div>
              <div className="math-op">=</div>
              <div>
                <div className="weight-card-sub" style={{ marginBottom: 4 }}>25 products</div>
                <NumericGrid5x5 values={patchDetail.products} mode="signed" dark={dark} />
              </div>
            </div>
            <div className="inspector" style={{ marginTop: 10 }}>
              <div className="line" style={{ whiteSpace: "normal" }}>
                sum(25 products) = <b>{sfmt(patchDetail.dotSum, 4)}</b> · bias = <b>{sfmt(patchDetail.bias, 4)}</b> → z ={" "}
                <b>{sfmt(patchDetail.z, 4)}</b> → ReLU(z) = <b>{fmt(patchDetail.relu, 4)}</b>
                {patchDetail.z <= 0 && " (clamped to 0 by ReLU)"}
              </div>
            </div>
          </div>
        </div>

        {convTab === "learned" && (
          <div className="layer2-section">
            <div className="layer2-head">
              <div>
                <b>Layer 2 hierarchy — combining 6 edge maps into 16 stroke &amp; curve detectors</b>
                <div className="hint" style={{ margin: 0 }}>
                  Each of Conv2&apos;s 16 filters reads a 5 × 5 patch across all 6 Pool1 maps at once (14 × 14 receptive field).
                </div>
              </div>
              <div className="filter-bar" style={{ marginBottom: 0 }}>
                <button
                  type="button"
                  className={`chip ${layer2Stage === "pool2" ? "" : "off"}`}
                  onClick={() => setLayer2Stage("pool2")}
                >
                  Pool2 (16 × 4×4 → 256)
                </button>
                <button
                  type="button"
                  className={`chip ${layer2Stage === "conv2" ? "" : "off"}`}
                  onClick={() => setLayer2Stage("conv2")}
                >
                  Conv2 ReLU (16 × 8×8)
                </button>
              </div>
            </div>

            <div className="layer2-grid">
              {Array.from({ length: modelNow.c2 }, (_, m) => {
                const isPool = layer2Stage === "pool2";
                const dim = isPool ? 4 : 8;
                const mapVals = sliceChannel(isPool ? fwd.p2 : fwd.a2, m, dim * dim);
                let peak = 0;
                for (let i = 0; i < mapVals.length; i++) if (mapVals[i] > peak) peak = mapVals[i];
                return (
                  <div key={m} className="weight-card">
                    <div className="weight-card-title">m{m + 1}</div>
                    <FeatureMapCanvas values={mapVals} cols={dim} rows={dim} size={52} dark={dark} label={`Layer 2 map m${m + 1}`} />
                    <div className="weight-card-sub">max {fmt(peak, 2)}</div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </Panel>

      <div className="grid-2">
        <Panel
          title="4 · The Shift Test: CNN vs Lesson 04 MLP (−4 .. +4 px)"
          hint="Real test accuracy across 10,000 shifted MNIST digits (both models trained on centered digits only). Click any shift to move the live Shift X slider above!"
        >
          <LineChart
            series={shiftSeries}
            cursor={shiftCursor}
            onPick={(idx) => setShiftX(idx - 4)}
            xLabel="horizontal shift (pixels)"
            xFormat={(idx) => {
              const dx = idx - 4;
              return dx === 0 ? "0 px" : `${dx > 0 ? "+" : ""}${dx} px`;
            }}
            yFormat={(v) => `${v.toFixed(0)}%`}
          />
          <div className="hint" style={{ marginTop: 6 }}>
            At <b>+3 px</b>: CNN holds <b>{pct2(trace.shiftCurve[7]?.cnnAcc)}</b> vs Lesson 04 MLP{" "}
            <b>{pct2(trace.shiftCurve[7]?.mlpAcc)}</b> (<b>+{((trace.shiftCurve[7]?.cnnAcc - trace.shiftCurve[7]?.mlpAcc) * 100).toFixed(1)} pts</b>).
          </div>
        </Panel>

        <Panel
          title={`5 · Confusion matrix on 10,000 test digits (epoch ${t})`}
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
      </div>

      <div className="grid-2">
        <Panel
          title="6 · Mini-batch #1, with real numbers (`--trace`)"
          hint="Computed directly by Lesson 05's cnn.py (exact match with `python3 train_cnn.py --trace`)."
        >
          <WorkedStepPanel ws={trace.workedStep} dark={dark} />
        </Panel>

        <div className="cnn-chart-stack">
          <Panel title="Cross-entropy loss per epoch" hint="Click the chart to jump the timeline to that epoch.">
            <LineChart series={lossSeries} cursor={t} onPick={setT} xLabel="epoch" height={175} />
          </Panel>
          <Panel title="Accuracy per epoch (%)" hint="Watch TinyLeNet jump past 95%+ in the very first epochs.">
            <LineChart series={accSeries} cursor={t} onPick={setT} xLabel="epoch" yFormat={(v) => `${v.toFixed(0)}%`} height={175} />
          </Panel>
        </div>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- helpers -- */

function DigitCanvas({
  pixels,
  size,
  dark,
  label,
  highlightBox,
}: {
  pixels: ArrayLike<number>;
  size: number;
  dark: boolean;
  label: string;
  highlightBox?: { r: number; c: number };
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

  const boxLeft = highlightBox ? (highlightBox.c / 28) * 100 : 0;
  const boxTop = highlightBox ? (highlightBox.r / 28) * 100 : 0;
  const boxPct = (5 / 28) * 100;

  return (
    <div className="canvas-overlay-wrap" style={{ width: size, height: size }}>
      <canvas ref={ref} width={28} height={28} className="pixel-canvas" style={{ width: size, height: size }} aria-label={label} />
      {highlightBox && (
        <div
          className="rf-box"
          style={{ left: `${boxLeft}%`, top: `${boxTop}%`, width: `${boxPct}%`, height: `${boxPct}%` }}
          aria-hidden="true"
        />
      )}
    </div>
  );
}

function SignedGridCanvas({
  values,
  cols,
  rows,
  size,
  dark,
  label,
}: {
  values: ArrayLike<number>;
  cols: number;
  rows: number;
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
    let maxAbs = 0;
    for (let i = 0; i < values.length; i++) {
      const a = Math.abs(values[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs || 1;
    const img = ctx.createImageData(cols, rows);
    const bg = dark ? [26, 26, 25] : [252, 252, 251];
    const pos = dark ? [57, 135, 229] : [42, 120, 214];
    const neg = dark ? [230, 103, 103] : [227, 73, 72];
    for (let i = 0; i < cols * rows; i++) {
      const v = Math.max(-1, Math.min(1, values[i] / scale));
      const t = Math.abs(v);
      const col = v >= 0 ? pos : neg;
      img.data[i * 4] = Math.round(bg[0] + (col[0] - bg[0]) * t);
      img.data[i * 4 + 1] = Math.round(bg[1] + (col[1] - bg[1]) * t);
      img.data[i * 4 + 2] = Math.round(bg[2] + (col[2] - bg[2]) * t);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [values, cols, rows, dark]);

  return <canvas ref={ref} width={cols} height={rows} className="pixel-canvas" style={{ width: size, height: size }} aria-label={label} />;
}

function FeatureMapCanvas({
  values,
  cols,
  rows,
  size,
  dark,
  label,
}: {
  values: ArrayLike<number>;
  cols: number;
  rows: number;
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
    let hi = 0;
    for (let i = 0; i < values.length; i++) if (values[i] > hi) hi = values[i];
    const scale = hi > 1e-12 ? hi : 1;
    const img = ctx.createImageData(cols, rows);
    const bg = dark ? [18, 18, 17] : [246, 245, 242];
    const fg = dark ? [57, 135, 229] : [42, 120, 214];
    for (let i = 0; i < cols * rows; i++) {
      const a = Math.max(0, Math.min(1, values[i] / scale));
      img.data[i * 4] = Math.round(bg[0] + (fg[0] - bg[0]) * a);
      img.data[i * 4 + 1] = Math.round(bg[1] + (fg[1] - bg[1]) * a);
      img.data[i * 4 + 2] = Math.round(bg[2] + (fg[2] - bg[2]) * a);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [values, cols, rows, dark]);

  return <canvas ref={ref} width={cols} height={rows} className="pixel-canvas" style={{ width: size, height: size }} aria-label={label} />;
}

function InteractiveFeatureMap({
  values,
  cols,
  rows,
  size,
  dark,
  selected,
  onSelect,
}: {
  values: ArrayLike<number>;
  cols: number;
  rows: number;
  size: number;
  dark: boolean;
  selected: { r: number; c: number };
  onSelect: (pos: { r: number; c: number }) => void;
}) {
  const dragging = useRef(false);
  const pick = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.max(0, Math.min(cols - 1, Math.floor(((e.clientX - rect.left) / rect.width) * cols)));
    const r = Math.max(0, Math.min(rows - 1, Math.floor(((e.clientY - rect.top) / rect.height) * rows)));
    onSelect({ r, c });
  };

  return (
    <div
      className="canvas-overlay-wrap interactive-fmap"
      style={{ width: size, height: size }}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        dragging.current = true;
        pick(e);
      }}
      onPointerMove={(e) => {
        if (dragging.current) pick(e);
      }}
      onPointerUp={() => {
        dragging.current = false;
      }}
      onPointerCancel={() => {
        dragging.current = false;
      }}
    >
      <FeatureMapCanvas values={values} cols={cols} rows={rows} size={size} dark={dark} label="Interactive 24x24 feature map" />
      <div
        className="rf-cell"
        style={{
          left: `${(selected.c / cols) * 100}%`,
          top: `${(selected.r / rows) * 100}%`,
          width: `${(1 / cols) * 100}%`,
          height: `${(1 / rows) * 100}%`,
        }}
        aria-hidden="true"
      />
    </div>
  );
}

function NumericGrid5x5({ values, mode, dark }: { values: number[]; mode: "ink" | "signed"; dark: boolean }) {
  let scale = 1;
  if (mode === "signed") {
    let m = 0;
    for (const v of values) if (Math.abs(v) > m) m = Math.abs(v);
    scale = m || 1;
  }
  return (
    <div className="numeric-grid-5x5">
      {values.map((v, i) => {
        let bg = "var(--surface-0)";
        let fg = "var(--text-primary)";
        if (mode === "ink") {
          const a = Math.max(0, Math.min(1, v));
          bg = dark ? `rgba(240, 239, 236, ${(a * 0.72).toFixed(2)})` : `rgba(11, 11, 11, ${(a * 0.72).toFixed(2)})`;
          if (a > 0.55) fg = dark ? "#121211" : "#fcfcfb";
        } else {
          const t = Math.min(1, Math.abs(v) / scale);
          const rgb = v >= 0 ? (dark ? "57,135,229" : "42,120,214") : (dark ? "230,103,103" : "227,73,72");
          bg = `rgba(${rgb}, ${(t * 0.45).toFixed(2)})`;
        }
        return (
          <div key={i} className="num-cell-5" style={{ background: bg, color: fg }}>
            {mode === "ink" ? v.toFixed(1) : sfmt(v, 2)}
          </div>
        );
      })}
    </div>
  );
}

function DrawPad({
  rawPixels,
  processedPixels,
  onChange,
  autoCenter,
  onToggleCenter,
  dark,
  highlightBox,
}: {
  rawPixels: number[];
  processedPixels: ArrayLike<number>;
  onChange: (next: number[]) => void;
  autoCenter: boolean;
  onToggleCenter: (v: boolean) => void;
  dark: boolean;
  highlightBox: { r: number; c: number };
}) {
  const cvRef = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const buf = useRef<number[]>(rawPixels);
  buf.current = rawPixels;

  useEffect(() => {
    const cv = cvRef.current;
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
    const cv = cvRef.current;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const cx = ((clientX - rect.left) / rect.width) * 28;
    const cy = ((clientY - rect.top) / rect.height) * 28;
    const next = buf.current.slice();
    for (let r = Math.max(0, Math.floor(cy - 2)); r <= Math.min(27, Math.ceil(cy + 2)); r++) {
      for (let c = Math.max(0, Math.floor(cx - 2)); c <= Math.min(27, Math.ceil(cx + 2)); c++) {
        const d2 = (r + 0.5 - cy) ** 2 + (c + 0.5 - cx) ** 2;
        if (d2 <= 2.4) {
          const ink = Math.exp(-d2 / 1.15);
          const idx = r * 28 + c;
          if (ink > next[idx]) next[idx] = Math.min(1, ink);
        }
      }
    }
    buf.current = next;
    onChange(next);
  };

  return (
    <div className="digit-stage-row">
      <div>
        <canvas
          ref={cvRef}
          width={28}
          height={28}
          className="pixel-canvas draw-surface"
          style={{ width: 168, height: 168 }}
          aria-label="Draw a handwritten digit"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            drawing.current = true;
            paintAt(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (drawing.current) paintAt(e.clientX, e.clientY);
          }}
          onPointerUp={() => { drawing.current = false; }}
          onPointerCancel={() => { drawing.current = false; }}
        />
        <div className="hint" style={{ textAlign: "center", marginTop: 6 }}>
          Draw with mouse or touch
        </div>
      </div>

      <div style={{ display: "grid", gap: 10 }}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={() => onChange(new Array(784).fill(0))}>
            Clear
          </button>
          <button type="button" className="btn" onClick={() => onChange([...SAMPLE_SEVEN])}>
            Sample 7
          </button>
        </div>
        <label className="check-row">
          <input type="checkbox" checked={autoCenter} onChange={(e) => onToggleCenter(e.target.checked)} />
          <span>Auto-center like MNIST</span>
        </label>
        <div>
          <div className="hint" style={{ marginBottom: 4 }}>What the CNN sees (after shift):</div>
          <DigitCanvas pixels={processedPixels} size={84} dark={dark} label="CNN input preview" highlightBox={highlightBox} />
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
  const correct = truth !== null && guess === truth;
  return (
    <div>
      <div className="pred-headline">
        <span>
          Prediction: <b>{guess}</b> ({pct2(probs[guess])})
        </span>
        {truth !== null && (
          <span className={`tag ${correct ? "ok" : "bad"}`}>
            {correct ? `matches true ${truth}` : `true digit is ${truth}`}
          </span>
        )}
      </div>
      <div className="prob-list">
        {probs.map((p, d) => {
          const isGuess = d === guess;
          const isTruth = truth === d;
          const barColor = isTruth
            ? "var(--good)"
            : isGuess && truth !== null && !correct
              ? "var(--bad)"
              : isGuess
                ? "var(--accent)"
                : "var(--text-muted)";
          return (
            <div key={d} className={`prob-row ${isGuess || isTruth ? "active" : ""}`}>
              <span className="prob-digit">{d}</span>
              <div className="prob-track">
                <div className="prob-fill" style={{ width: `${Math.max(0.5, p * 100)}%`, background: barColor }} />
              </div>
              <span className="prob-val">{(p * 100).toFixed(1)}%</span>
              <span className="prob-logit">z={sfmt(zOut[d], 2)}</span>
            </div>
          );
        })}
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
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      if (r !== c && cm[r][c] > maxErr) maxErr = cm[r][c];
    }
  }
  return (
    <div className="cm-wrapper">
      <table className="cm-table">
        <thead>
          <tr>
            <th className="corner">true \ pred</th>
            {Array.from({ length: 10 }, (_, d) => (
              <th key={d} scope="col">{d}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cm.map((row, r) => (
            <tr key={r}>
              <th scope="row">{r}</th>
              {row.map((v, c) => {
                const isDiag = r === c;
                const selected = activePair?.truth === r && activePair?.pred === c;
                const errOp = !isDiag && v > 0 ? 0.1 + 0.55 * (v / maxErr) : 0;
                return (
                  <td
                    key={c}
                    className={`${isDiag ? "cm-diag" : v > 0 ? "cm-err" : "zero"} ${selected ? "selected" : ""}`}
                    style={
                      !isDiag && v > 0
                        ? { background: `color-mix(in oklab, var(--bad) ${Math.round(errOp * 100)}%, var(--surface-1))` }
                        : undefined
                    }
                  >
                    {v > 0 ? (
                      <button
                        type="button"
                        className="cm-cell-btn"
                        onClick={() => onPickCell(r, c)}
                        title={`True ${r}, predicted ${c}: ${v} images`}
                      >
                        {v}
                      </button>
                    ) : (
                      "·"
                    )}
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

function WorkedStepPanel({ ws, dark }: { ws: CnnWorkedStep; dark: boolean }) {
  const pixels = useMemo(() => unpackPixels(ws.pixelsB64), [ws.pixelsB64]);
  return (
    <div className="inspector">
      <div style={{ display: "flex", gap: 14, alignItems: "center", marginBottom: 10, flexWrap: "wrap" }}>
        <DigitCanvas
          pixels={pixels}
          size={84}
          dark={dark}
          label={`Mini-batch #1 image #${ws.imageIndex}`}
          highlightBox={{ r: ws.patchRow, c: ws.patchCol }}
        />
        <div className="note">
          <b>Mini-batch #1 ({ws.batchSize} images)</b> · image <b>#{ws.imageIndex}</b> · true digit <b>{ws.target}</b> ({ws.nonZeroPixels} ink
          pixels)
          <br />
          Conv1 Filter #{ws.filterIndex + 1} at <code>(r={ws.patchRow}, c={ws.patchCol})</code>: sum = <b>{sfmt(ws.dotSum, 4)}</b>, bias ={" "}
          {sfmt(ws.bias, 4)} → ReLU = <b>{fmt(ws.reluVal, 4)}</b> ({ws.conv1ActivePct}% of Conv1 active)
          <br />
          MaxPool1 at <code>(r={ws.poolRow}, c={ws.poolCol})</code>: max([{ws.poolBlock.map((v) => fmt(v, 3)).join(", ")}]) ={" "}
          <b>{fmt(ws.poolVal, 4)}</b> · Conv2 active: {ws.conv2ActivePct}%
        </div>
      </div>

      <div className="sec">Softmax + cross-entropy blame on image #{ws.imageIndex}</div>
      <div className="line"> d │  logit  │ before │   blame │  after</div>
      <div className="line">───┼─────────┼────────┼─────────┼────────</div>
      {ws.probsBefore.map((p, d) => {
        const mark = d === ws.target ? " ◀" : "";
        return (
          <div key={d} className="line" style={d === ws.target ? { color: "var(--accent)", fontWeight: 700 } : undefined}>
            {` ${d} │ ${sfmt(ws.zOut[d], 3).padStart(7)} │ ${fmt(p, 4).padStart(6)} │ ${sfmt(ws.blame[d], 4).padStart(7)} │ ${fmt(ws.probsAfter[d], 4).padStart(6)}${mark}`}
          </div>
        );
      })}

      <div className="sec">After 1 mini-batch update (lr = {ws.lr})</div>
      <div className="line" style={{ whiteSpace: "normal" }}>
        Image #{ws.imageIndex} loss: {fmt(ws.lossBefore, 4)} → <b>{fmt(ws.lossAfter, 4)}</b> · Batch #1 avg loss: {fmt(ws.batchLossBefore, 4)}{" "}
        → <b>{fmt(ws.batchLossAfter, 4)}</b>
      </div>
    </div>
  );
}
