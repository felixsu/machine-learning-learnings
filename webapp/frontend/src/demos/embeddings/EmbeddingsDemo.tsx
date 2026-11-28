import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { api, type JobStatus } from "../../api";
import {
  cosineBetween,
  decodeEmbeddingSpace,
  findNearestNeighbors,
  getWordVector,
  solveAnalogyClient,
  type EmbeddingsTrace,
} from "../../lib/embeddings";
import { fmt } from "../../lib/format";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";
import "./embeddings.css";

interface Form {
  corpus: "alice" | "royal";
  dim: string;
  window: string;
  negatives: string;
  epochs: string;
  lr: string;
  seed: string;
}

export default function EmbeddingsDemo({ moduleId }: { moduleId: string }) {
  const [form, setForm] = useState<Form>({
    corpus: "alice",
    dim: "24",
    window: "3",
    negatives: "5",
    epochs: "16",
    lr: "0.05",
    seed: "1",
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [trace, setTrace] = useState<EmbeddingsTrace | null>(null);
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
          corpus: f.corpus,
          dim: numOrUndefined(f.dim),
          window: numOrUndefined(f.window),
          negatives: numOrUndefined(f.negatives),
          epochs: numOrUndefined(f.epochs),
          lr: numOrUndefined(f.lr),
          seed: numOrUndefined(f.seed),
        });
        if (token !== runToken.current) return;
        setJob(status);

        while (status.status === "queued" || status.status === "running") {
          await new Promise((r) => window.setTimeout(r, 220));
          if (token !== runToken.current) return;
          status = await api.jobStatus(moduleId, status.jobId);
          if (token !== runToken.current) return;
          setJob(status);
        }

        if (status.status === "failed") {
          throw new Error(status.error ?? "Training job failed");
        }

        const result = await api.jobResult<EmbeddingsTrace>(moduleId, status.jobId);
        if (token !== runToken.current) return;
        setTrace(result);
        setForm((prev) => ({
          ...prev,
          dim: String(result.params.dim),
          window: String(result.params.window),
          negatives: String(result.params.negatives),
          epochs: String(result.params.epochs),
          lr: String(result.params.lr),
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
        title="Train Skip-Gram Word2Vec"
        hint={
          <>
            Compare <b>Alice in Wonderland</b> (27,354 real novel words: honest scale!) against{" "}
            <b>Royal &amp; Everyday Stories</b> (balanced contexts where <code>king − man + woman = queen</code>{" "}
            emerges cleanly).
          </>
        }
        onTrain={() => runTraining(form)}
        loading={loading}
        error={error}
      >
        <Field label="Training corpus">
          <select
            value={form.corpus}
            onChange={(e) => {
              const nextCorpus = e.target.value as "alice" | "royal";
              const nextForm: Form = {
                ...form,
                corpus: nextCorpus,
                epochs: nextCorpus === "alice" ? "16" : "30",
              };
              setForm(nextForm);
              runTraining(nextForm);
            }}
          >
            <option value="alice">Alice&apos;s Adventures in Wonderland (27k words)</option>
            <option value="royal">Royal &amp; Everyday Stories (balanced analogies)</option>
          </select>
        </Field>
        <Field label="Vector dimension D (4–64)">
          <input type="number" min="4" max="64" step="4" value={form.dim} onChange={set("dim")} />
        </Field>
        <Field label="Context window (±words)">
          <input type="number" min="1" max="6" value={form.window} onChange={set("window")} />
        </Field>
        <Field label="Negative noise words K">
          <input type="number" min="1" max="12" value={form.negatives} onChange={set("negatives")} />
        </Field>
        <Field label="Epochs">
          <input type="number" min="2" max="40" value={form.epochs} onChange={set("epochs")} />
        </Field>
        <Field label="Initial learning rate">
          <input type="number" step="any" min="0.005" max="0.5" value={form.lr} onChange={set("lr")} />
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
                aria-label="Embedding training progress"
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
          <EmbeddingsView key={JSON.stringify(trace.params)} trace={trace} />
        ) : (
          <div className="panel">
            <h3>Training Skip-Gram word embeddings…</h3>
            <p className="hint">{job?.message ?? "Starting background worker…"}</p>
            <progress
              className="job-progress"
              max={1}
              value={job && job.status !== "queued" ? job.progress : undefined}
              aria-label="Initial embedding training progress"
            />
          </div>
        )}
      </div>
    </div>
  );
}

function EmbeddingsView({ trace }: { trace: EmbeddingsTrace }) {
  const sgnsCaptionId = useId();
  const snaps = trace.snapshots;
  const pb = usePlayback(snaps.length - 1);

  // Jump straight to the trained final epoch once loaded so the user sees organized clusters first,
  // while keeping full playback scrubbing back to Epoch 0!
  useEffect(() => {
    pb.setT(snaps.length - 1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snaps.length]);

  const cur = snaps[pb.t];
  const space = useMemo(() => decodeEmbeddingSpace(cur.vectors), [cur.vectors]);
  const initialSpace = useMemo(() => decodeEmbeddingSpace(snaps[0].vectors), [snaps]);

  const wordToIndex = useMemo(() => {
    const m = new Map<string, number>();
    trace.words.forEach((w, idx) => m.set(w, idx));
    return m;
  }, [trace.words]);

  const defaultQueryWord = trace.corpus === "alice" ? "rabbit" : "king";
  const [selectedWordIdx, setSelectedWordIdx] = useState<number>(
    () => wordToIndex.get(defaultQueryWord) ?? trace.highlightedIndices[0] ?? 0,
  );

  const firstPreset = trace.presetAnalogies[0];
  const [anaA, setAnaA] = useState(() => wordToIndex.get(firstPreset?.a ?? "") ?? 0);
  const [anaB, setAnaB] = useState(() => wordToIndex.get(firstPreset?.b ?? "") ?? 1);
  const [anaC, setAnaC] = useState(() => wordToIndex.get(firstPreset?.c ?? "") ?? 2);

  const neighbors = useMemo(
    () => findNearestNeighbors(space, trace.words, trace.counts, selectedWordIdx, 6),
    [space, trace.words, trace.counts, selectedWordIdx],
  );

  const selectedVec = useMemo(() => getWordVector(space, selectedWordIdx), [space, selectedWordIdx]);

  const analogyResults = useMemo(
    () => solveAnalogyClient(space, trace.words, trace.counts, anaA, anaB, anaC, 5),
    [space, trace.words, trace.counts, anaA, anaB, anaC],
  );

  const colorByWordIdx = useMemo(() => {
    const map = new Map<number, string>();
    for (const g of trace.groups) {
      for (const ix of g.wordIndices) map.set(ix, g.color);
    }
    return map;
  }, [trace.groups]);

  const hiPosMap = useMemo(() => {
    const m = new Map<number, [number, number]>();
    trace.highlightedIndices.forEach((wIdx, k) => {
      const pt = cur.highlightedCoords[k];
      if (pt) m.set(wIdx, pt);
    });
    return m;
  }, [trace.highlightedIndices, cur.highlightedCoords]);

  const lossSeries: Series[] = useMemo(
    () => [
      {
        name: "SGNS loss (1 pos + K neg)",
        color: "var(--c0)",
        values: snaps.map((s) => s.loss),
      },
    ],
    [snaps],
  );

  const W = 580;
  const H = 360;
  const pad = 34;
  const sx = (x: number) => pad + ((x + 1.15) / 2.3) * (W - 2 * pad);
  const sy = (y: number) => pad + (1 - (y + 1.15) / 2.3) * (H - 2 * pad);

  const topAnsIdx = analogyResults[0]?.index;
  const arrowAB = hiPosMap.has(anaA) && hiPosMap.has(anaB) ? [hiPosMap.get(anaA)!, hiPosMap.get(anaB)!] : null;
  const arrowCD =
    topAnsIdx !== undefined && hiPosMap.has(anaC) && hiPosMap.has(topAnsIdx)
      ? [hiPosMap.get(anaC)!, hiPosMap.get(topAnsIdx)!]
      : null;

  const ws = trace.workedStep;

  return (
    <>
      <Playback
        pb={pb}
        bigStep={Math.max(1, Math.floor((snaps.length - 1) / 4))}
        bigStepLabel="4 epochs"
        unit="epoch"
        describe={(t) => {
          const s = snaps[t];
          return t === 0 ? (
            <>
              Epoch <b>0</b> (random 1/√D starting vectors before training) · baseline loss <b>{fmt(s.loss, 4)}</b>
            </>
          ) : (
            <>
              Epoch <b>{s.epoch}</b> / {trace.params.epochs} · <b>{s.pairs.toLocaleString()}</b> skip-gram pairs · SGNS
              loss <b>{fmt(s.loss, 4)}</b>
            </>
          );
        }}
      />

      <div className="grid-2">
        <Panel
          title={`2D PCA Word Map (${trace.corpus === "alice" ? "Alice in Wonderland" : "Royal & Everyday Stories"})`}
          hint="Press ⏮ then ▶ Play above to watch words drift out of a random Epoch-0 ball into neighbourhoods! Click any word dot to inspect it."
        >
          <div className="emb-map-wrap">
            <svg className="emb-map-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="2D PCA projection of word vectors">
              <defs>
                <marker id="emb-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
                </marker>
              </defs>
              <line x1={pad} y1={sy(0)} x2={W - pad} y2={sy(0)} stroke="var(--border)" strokeDasharray="3 4" />
              <line x1={sx(0)} y1={pad} x2={sx(0)} y2={H - pad} stroke="var(--border)" strokeDasharray="3 4" />

              {/* Rays from selected word to any highlighted nearest neighbours */}
              {hiPosMap.has(selectedWordIdx) &&
                neighbors.map((nb) => {
                  const p1 = hiPosMap.get(selectedWordIdx)!;
                  const p2 = hiPosMap.get(nb.index);
                  if (!p2) return null;
                  return (
                    <line
                      key={nb.index}
                      x1={sx(p1[0])}
                      y1={sy(p1[1])}
                      x2={sx(p2[0])}
                      y2={sy(p2[1])}
                      stroke="var(--accent)"
                      strokeWidth={1.4}
                      strokeOpacity={0.45}
                    />
                  );
                })}

              {/* Parallel analogy arrows if A->B and C->topResult are on the map */}
              {arrowAB && (
                <line
                  x1={sx(arrowAB[0][0])}
                  y1={sy(arrowAB[0][1])}
                  x2={sx(arrowAB[1][0])}
                  y2={sy(arrowAB[1][1])}
                  stroke="var(--accent)"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                  markerEnd="url(#emb-arrow)"
                />
              )}
              {arrowCD && (
                <line
                  x1={sx(arrowCD[0][0])}
                  y1={sy(arrowCD[0][1])}
                  x2={sx(arrowCD[1][0])}
                  y2={sy(arrowCD[1][1])}
                  stroke="var(--good)"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                  markerEnd="url(#emb-arrow)"
                />
              )}

              {trace.highlightedIndices.map((wIdx, k) => {
                const pt = cur.highlightedCoords[k];
                if (!pt) return null;
                const cx = sx(pt[0]);
                const cy = sy(pt[1]);
                const isSel = wIdx === selectedWordIdx;
                const col = colorByWordIdx.get(wIdx) ?? "var(--text-secondary)";
                return (
                  <g
                    key={wIdx}
                    style={{ cursor: "pointer" }}
                    onClick={() => setSelectedWordIdx(wIdx)}
                  >
                    {isSel && <circle cx={cx} cy={cy} r={10} fill="none" stroke="var(--accent)" strokeWidth={2} />}
                    <circle cx={cx} cy={cy} r={isSel ? 5.8 : 4.5} fill={col} />
                    <text
                      x={cx + 7}
                      y={cy + 4}
                      fontSize={isSel ? 12.5 : 11}
                      fontWeight={isSel ? 700 : 500}
                      fontFamily="var(--mono)"
                      fill="var(--text-primary)"
                    >
                      {trace.words[wIdx]}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
          <div className="emb-group-legend">
            {trace.groups.map((g) => (
              <span key={g.name}>
                <i className="emb-dot-swatch" style={{ background: g.color }} />
                {g.name}
              </span>
            ))}
          </div>
        </Panel>

        <Panel
          title="Nearest Neighbours & Dense Vector vs One-Hot"
          hint={`Vocabulary V = ${trace.vocabSize} words (${trace.totalTokens.toLocaleString()} corpus tokens, ${trace.parameterCount.toLocaleString()} parameters).`}
        >
          <Field label="Inspect any vocabulary word">
            <select value={selectedWordIdx} onChange={(e) => setSelectedWordIdx(Number(e.target.value))}>
              {trace.words.map((w, idx) => (
                <option key={w} value={idx}>
                  {w} ({trace.counts[idx]}×)
                </option>
              ))}
            </select>
          </Field>

          <p className="hint" style={{ margin: "8px 0 4px" }}>
            <b>One-hot:</b> <code>{trace.vocabSize}</code> numbers (one <code>1</code> and{" "}
            <code>{trace.vocabSize - 1}</code> zeros → dot with every other word = <code>0.0000</code>).
            <br />
            <b>Learned dense vector ({space.dim} floats, unit-normalised):</b>
          </p>
          <div className="emb-vec-strip" aria-label={`Dense vector for ${trace.words[selectedWordIdx]}`}>
            {selectedVec.map((v, d) => {
              const mag = Math.min(1, Math.abs(v) * 2.4);
              const bg =
                v >= 0
                  ? `color-mix(in srgb, var(--pos) ${Math.round(mag * 85)}%, var(--surface-2))`
                  : `color-mix(in srgb, var(--neg) ${Math.round(mag * 85)}%, var(--surface-2))`;
              return (
                <div key={d} className="emb-vec-bar" style={{ background: bg }} title={`dim ${d}: ${v.toFixed(4)}`}>
                  {d}
                </div>
              );
            })}
          </div>

          <div className="mini-grid-label" style={{ marginTop: 10 }}>
            Closest words to <code>&quot;{trace.words[selectedWordIdx]}&quot;</code> at Epoch {cur.epoch}:
          </div>
          <div className="prob-list">
            {neighbors.map((nb, rank) => {
              const ep0Cos = cosineBetween(initialSpace, selectedWordIdx, nb.index);
              return (
                <div key={nb.index} className={`prob-row ${rank === 0 ? "active" : ""}`}>
                  <span className="prob-digit">{rank + 1}</span>
                  <button
                    type="button"
                    onClick={() => setSelectedWordIdx(nb.index)}
                    style={{
                      border: 0,
                      background: "transparent",
                      textAlign: "left",
                      cursor: "pointer",
                      padding: 0,
                      fontFamily: "var(--mono)",
                      color: "var(--accent)",
                    }}
                  >
                    {nb.word}
                  </button>
                  <span className="prob-val">{nb.cosine >= 0 ? `+${nb.cosine.toFixed(3)}` : nb.cosine.toFixed(3)}</span>
                  <span className="prob-logit">ep0: {ep0Cos >= 0 ? `+${ep0Cos.toFixed(2)}` : ep0Cos.toFixed(2)}</span>
                </div>
              );
            })}
          </div>
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title="Vector Arithmetic Lab: vec(B) − vec(A) + vec(C) = ?"
          hint="Pick preset analogies or test your own words! Dashed arrows appear on the 2D map above whenever the words are among the plotted group words."
        >
          <div className="emb-preset-chips">
            {trace.presetAnalogies.map((pr, idx) => (
              <button
                key={idx}
                type="button"
                className="chip"
                onClick={() => {
                  const ia = wordToIndex.get(pr.a);
                  const ib = wordToIndex.get(pr.b);
                  const ic = wordToIndex.get(pr.c);
                  if (ia !== undefined && ib !== undefined && ic !== undefined) {
                    setAnaA(ia);
                    setAnaB(ib);
                    setAnaC(ic);
                  }
                }}
              >
                {pr.label}
              </button>
            ))}
          </div>

          <div className="emb-analogy-bar">
            <select aria-label="Word B" value={anaB} onChange={(e) => setAnaB(Number(e.target.value))}>
              {trace.words.map((w, i) => (
                <option key={w} value={i}>
                  {w}
                </option>
              ))}
            </select>
            <span>−</span>
            <select aria-label="Word A" value={anaA} onChange={(e) => setAnaA(Number(e.target.value))}>
              {trace.words.map((w, i) => (
                <option key={w} value={i}>
                  {w}
                </option>
              ))}
            </select>
            <span>+</span>
            <select aria-label="Word C" value={anaC} onChange={(e) => setAnaC(Number(e.target.value))}>
              {trace.words.map((w, i) => (
                <option key={w} value={i}>
                  {w}
                </option>
              ))}
            </select>
            <span>≈</span>
            <b style={{ color: "var(--accent)" }}>{analogyResults[0]?.word ?? "–"}</b>
          </div>

          <div className="prob-list">
            {analogyResults.map((cand, rank) => (
              <div key={cand.index} className={`prob-row ${rank === 0 ? "active" : ""}`}>
                <span className="prob-digit">#{rank + 1}</span>
                <span style={{ fontFamily: "var(--mono)" }}>{cand.word}</span>
                <span className="prob-val">cos {cand.cosine >= 0 ? `+${cand.cosine.toFixed(3)}` : cand.cosine.toFixed(3)}</span>
                <span className="prob-logit">{cand.count}× in text</span>
              </div>
            ))}
          </div>

          <div className="emb-scale-callout">
            <b>Why corpus scale matters:</b> In this corpus, <code>&quot;king&quot;</code> appears{" "}
            <b>{trace.scaleCounts.king}×</b>, <code>&quot;queen&quot;</code> <b>{trace.scaleCounts.queen}×</b>,{" "}
            <code>&quot;man&quot;</code> <b>{trace.scaleCounts.man}×</b>, and <code>&quot;woman&quot;</code>{" "}
            <b>{trace.scaleCounts.woman}×</b>.{" "}
            {trace.corpus === "alice"
              ? "Because 'woman' appears only twice in Alice in Wonderland, it doesn't even pass min_count=6! Switch Corpus on the left to 'Royal & Everyday Stories' (70× each) to watch king − man + woman hit #1 queen (+0.915)."
              : "With 70 balanced appearances each, vec(king) − vec(man) cancels '+male +village' and adds '+royalty', landing squarely on #1 queen!"}
          </div>
        </Panel>

        <Panel title="Skip-Gram Negative Sampling loss curve" hint="Average binary cross-entropy across 1 positive neighbour + K random negative words per pair.">
          <LineChart
            series={lossSeries}
            cursor={pb.t}
            onPick={(t) => pb.setT(t)}
            xLabel="epoch"
            xFormat={(t) => String(snaps[t]?.epoch ?? t)}
          />
        </Panel>
      </div>

      <Panel
        title={`Worked Negative-Sampling Step: center "${ws.centerWord}" (matches python3 train_embeddings.py --trace)`}
        hint={`Instead of computing a ${trace.vocabSize}-way softmax, SGNS runs 1 pull toward "${ws.contextWord}" (y = 1) and ${ws.negatives.length} pushes away from noise words (y = 0) using Lesson 03's exact blame = prob − target!`}
      >
        <div tabIndex={0} role="region" aria-labelledby={sgnsCaptionId} className="emb-table-wrapper">
          <table className="emb-table">
            <caption id={sgnsCaptionId} className="sr-only">
              Worked Skip-Gram with Negative Sampling single-pair update
            </caption>
            <thead>
              <tr>
                <th>Pair &amp; Target</th>
                <th>Dot before</th>
                <th>sigmoid(dot)</th>
                <th>Blame (p − y)</th>
                <th>sigmoid after</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>
                  (+1) ({ws.centerWord}, {ws.contextWord})
                </th>
                <td>{ws.scorePosBefore >= 0 ? `+${ws.scorePosBefore.toFixed(4)}` : ws.scorePosBefore.toFixed(4)}</td>
                <td>{ws.probPosBefore.toFixed(4)}</td>
                <td style={{ color: "var(--good)" }}>{ws.blamePos.toFixed(4)} (pull)</td>
                <td>
                  <b>{ws.probPosAfter.toFixed(4)} ▲</b>
                </td>
              </tr>
              {ws.negatives.map((n) => (
                <tr key={n.word}>
                  <th>
                    (0) ({ws.centerWord}, {n.word})
                  </th>
                  <td>{n.scoreBefore >= 0 ? `+${n.scoreBefore.toFixed(4)}` : n.scoreBefore.toFixed(4)}</td>
                  <td>{n.probBefore.toFixed(4)}</td>
                  <td style={{ color: "var(--bad)" }}>+{n.blame.toFixed(4)} (push)</td>
                  <td>{n.probAfter.toFixed(4)} ▼</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint" style={{ margin: "8px 0 0" }}>
          Step SGNS loss: <b>{ws.lossBefore.toFixed(4)}</b> → <b>{ws.lossAfter.toFixed(4)}</b> ·{" "}
          <code>
            cosine(W_in[&quot;{ws.centerWord}&quot;], W_out[&quot;{ws.contextWord}&quot;])
          </code>
          : <b>{ws.cosinePosBefore >= 0 ? `+${ws.cosinePosBefore.toFixed(4)}` : ws.cosinePosBefore.toFixed(4)}</b> →{" "}
          <b>{ws.cosinePosAfter >= 0 ? `+${ws.cosinePosAfter.toFixed(4)}` : ws.cosinePosAfter.toFixed(4)}</b>.
        </p>
      </Panel>
    </>
  );
}
