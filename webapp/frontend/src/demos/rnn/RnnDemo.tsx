import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { api, type JobStatus } from "../../api";
import { fmt } from "../../lib/format";
import {
  decodeRnnWeights,
  sampleSequenceClient,
  softmaxTemp,
  traceSequence,
  type RnnTrace,
} from "../../lib/rnn";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";
import "./rnn.css";

interface Form {
  model: "lstm" | "rnn";
  hidden: string;
  seqLen: string;
  batchSize: string;
  steps: string;
  lr: string;
  seed: string;
}

type GateMetric = "c" | "f" | "i" | "o" | "h";

function displayChar(ch: string): string {
  if (ch === " ") return "␣";
  if (ch === "\n") return "↵";
  return ch;
}

export default function RnnDemo({ moduleId }: { moduleId: string }) {
  const uid = useId();
  const [part, setPart] = useState<"alice" | "vanishing">("alice");
  const aliceTabRef = useRef<HTMLButtonElement>(null);
  const vanishTabRef = useRef<HTMLButtonElement>(null);

  const [form, setForm] = useState<Form>({
    model: "lstm",
    hidden: "64",
    seqLen: "40",
    batchSize: "32",
    steps: "900",
    lr: "0.008",
    seed: "1",
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [trace, setTrace] = useState<RnnTrace | null>(null);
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
          hidden: numOrUndefined(f.hidden),
          seq_len: numOrUndefined(f.seqLen),
          batch_size: numOrUndefined(f.batchSize),
          steps: numOrUndefined(f.steps),
          lr: numOrUndefined(f.lr),
          seed: numOrUndefined(f.seed),
        });
        if (token !== runToken.current) return;
        setJob(status);

        while (status.status === "queued" || status.status === "running") {
          await new Promise((r) => window.setTimeout(r, 240));
          if (token !== runToken.current) return;
          status = await api.jobStatus(moduleId, status.jobId);
          if (token !== runToken.current) return;
          setJob(status);
        }

        if (status.status === "failed") {
          throw new Error(status.error ?? "Training job failed");
        }

        const result = await api.jobResult<RnnTrace>(moduleId, status.jobId);
        if (token !== runToken.current) return;
        setTrace(result);
        setForm((prev) => ({
          ...prev,
          hidden: String(result.params.hidden),
          seqLen: String(result.params.seq_len),
          batchSize: String(result.params.batch_size),
          steps: String(result.params.steps),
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

  const selectPart = (next: "alice" | "vanishing", focusBtn = false) => {
    setPart(next);
    const btn = (next === "alice" ? aliceTabRef : vanishTabRef).current;
    btn?.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focusBtn) btn?.focus();
  };

  const onTabKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      selectPart(part === "alice" ? "vanishing" : "alice", true);
    }
  };

  const set = (key: keyof Form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  return (
    <div>
      <div
        className="rnn-tablist"
        role="tablist"
        aria-label="Module 06a interactive stages"
        onKeyDown={onTabKeyDown}
        {...({ focusgroup: "tablist nomemory" } as Record<string, string>)}
      >
        <button
          ref={aliceTabRef}
          type="button"
          role="tab"
          id={`${uid}-tab-alice`}
          aria-selected={part === "alice"}
          tabIndex={part === "alice" ? 0 : -1}
          onClick={() => selectPart("alice")}
          {...(part === "alice" ? ({ focusgroupstart: "" } as Record<string, string>) : {})}
        >
          Part 1 · Wonderland Language Model &amp; LSTM Gate Scanner
        </button>
        <button
          ref={vanishTabRef}
          type="button"
          role="tab"
          id={`${uid}-tab-vanishing`}
          aria-selected={part === "vanishing"}
          tabIndex={part === "vanishing" ? 0 : -1}
          onClick={() => selectPart("vanishing")}
          {...(part === "vanishing" ? ({ focusgroupstart: "" } as Record<string, string>) : {})}
        >
          Part 2 · Vanishing Gradients &amp; Bracket Memory Lab
        </button>
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-alice`} hidden={part !== "alice"}>
        <div className="rnn-tabpanel-inner">
          <div className="demo-layout">
            <ControlsPanel
              title="Train on Alice in Wonderland"
              hint={
                <>
                  Reads <code>alice.txt</code> one character at a time (<code>71</code> unique chars) and predicts the
                  next character. Switch between <b>1997 LSTM</b> (cell conveyor belt) and <b>1990 Elman RNN</b>.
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
                    const next = e.target.value as "lstm" | "rnn";
                    setForm((prev) => ({
                      ...prev,
                      model: next,
                      lr: next === "lstm" ? "0.008" : "0.005",
                    }));
                  }}
                >
                  <option value="lstm">CharLSTM (1997 — 4 gates + cell belt)</option>
                  <option value="rnn">SimpleRNN (1990 — Elman tanh loop)</option>
                </select>
              </Field>
              <Field label="Hidden memory units (16–96)">
                <input type="number" min="16" max="96" step="8" value={form.hidden} onChange={set("hidden")} />
              </Field>
              <Field label="Unrolled sequence length T">
                <input type="number" min="16" max="64" step="4" value={form.seqLen} onChange={set("seqLen")} />
              </Field>
              <Field label="Mini-batch steps (100–2000)">
                <input type="number" min="100" max="2000" step="100" value={form.steps} onChange={set("steps")} />
              </Field>
              <Field label="Learning rate (RMSProp)">
                <input type="number" step="any" min="0.0005" max="0.5" value={form.lr} onChange={set("lr")} />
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
                      aria-label="Sequence training progress"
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
                <RnnAliceView key={JSON.stringify(trace.params)} trace={trace} />
              ) : (
                <div className="panel">
                  <h3>Training recurrent sequence model…</h3>
                  <p className="hint">{job?.message ?? "Starting background worker…"}</p>
                  <progress
                    className="job-progress"
                    max={1}
                    value={job && job.status !== "queued" ? job.progress : undefined}
                    aria-label="Initial sequence training progress"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-vanishing`} hidden={part !== "vanishing"}>
        <div className="rnn-tabpanel-inner">
          {trace ? (
            <VanishingLabView data={trace.vanishing} />
          ) : (
            <div className="panel">
              <p className="hint">Loading vanishing-gradient comparison…</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function RnnAliceView({ trace }: { trace: RnnTrace }) {
  const bpttCaptionId = useId();
  const snaps = trace.snapshots;
  const pb = usePlayback(snaps.length - 1);
  const cur = snaps[pb.t];

  const decodedModel = useMemo(() => decodeRnnWeights(cur.weights), [cur.weights]);
  const isLstm = decodedModel.arch === "lstm";

  const [probeText, setProbeText] = useState(trace.probePrompts[0] ?? "'Oh dear!' said Alice.");
  const [unit, setUnit] = useState(() => Math.min(trace.recommendedUnit, decodedModel.hidden - 1));
  const [metric, setMetric] = useState<GateMetric>(() => (isLstm ? "c" : "h"));
  const [selectedPos, setSelectedPos] = useState<number | null>(null);
  const [temperature, setTemperature] = useState(0.75);
  const [sampleSeed, setSampleSeed] = useState(42);
  const [customPrompt, setCustomPrompt] = useState("Alice ");

  const safeUnit = Math.min(unit, decodedModel.hidden - 1);
  const activeMetric: GateMetric = !isLstm && metric !== "h" ? "h" : metric;

  const charTrace = useMemo(
    () => traceSequence(decodedModel, trace.vocab, probeText),
    [decodedModel, trace.vocab, probeText],
  );

  const inspectIdx =
    charTrace.length === 0 ? -1 : selectedPos !== null && selectedPos < charTrace.length ? selectedPos : charTrace.length - 1;

  const metricValues = useMemo(() => {
    if (charTrace.length === 0) return [];
    const raw = charTrace.map((st) => {
      if (activeMetric === "c" && st.c) return st.c[safeUnit];
      if (activeMetric === "f" && st.f) return st.f[safeUnit];
      if (activeMetric === "i" && st.i) return st.i[safeUnit];
      if (activeMetric === "o" && st.o) return st.o[safeUnit];
      return st.h[safeUnit];
    });
    if (activeMetric === "c") {
      const lo = Math.min(...raw);
      const hi = Math.max(...raw);
      const mid = 0.5 * (lo + hi);
      return raw.map((v) => v - mid);
    }
    return raw;
  }, [charTrace, activeMetric, safeUnit]);

  const maxAbsMetric = useMemo(
    () => Math.max(0.15, ...metricValues.map((v) => Math.abs(v))),
    [metricValues],
  );

  const topNextChars = useMemo(() => {
    if (inspectIdx < 0) return [];
    const st = charTrace[inspectIdx];
    const probs = softmaxTemp(st.logits, temperature);
    const items = Array.from(probs, (p, idx) => ({ idx, ch: trace.vocab[idx], prob: p, logit: st.logits[idx] }));
    items.sort((a, b) => b.prob - a.prob);
    return items.slice(0, 8);
  }, [charTrace, inspectIdx, temperature, trace.vocab]);

  const liveSample = useMemo(
    () => sampleSequenceClient(decodedModel, trace.vocab, customPrompt || "Alice ", 200, temperature, sampleSeed),
    [decodedModel, trace.vocab, customPrompt, temperature, sampleSeed],
  );

  const lossSeries: Series[] = useMemo(
    () => [
      { name: "train loss (nats)", color: "var(--c0)", values: snaps.map((s) => s.trainLoss) },
      { name: "unseen Ch. XII test loss", color: "var(--c1)", dash: "5 3", values: snaps.map((s) => s.testLoss) },
    ],
    [snaps],
  );

  const ws = trace.workedStep;

  return (
    <>
      <Playback
        pb={pb}
        bigStep={Math.max(1, Math.floor((snaps.length - 1) / 3))}
        bigStepLabel="1 stage"
        unit="snapshot"
        describe={(t) => {
          const s = snaps[t];
          return (
            <>
              Step <b>{s.step.toLocaleString()}</b> / {trace.params.steps.toLocaleString()} · unseen test loss{" "}
              <b>{fmt(s.testLoss, 4)}</b> (<b>{fmt(s.bpc, 2)}</b> bits/char · perplexity <b>{fmt(s.perplexity, 2)}</b>)
            </>
          );
        }}
      />

      <div className="grid-2">
        <Panel
          title="Cross-entropy loss across training"
          hint={`Random guessing over ${trace.vocab.length} characters starts at ln(${trace.vocab.length}) = ${trace.randomLoss} nats/char. Click chart to scrub.`}
        >
          <LineChart
            series={lossSeries}
            cursor={pb.t}
            onPick={(t) => pb.setT(t)}
            xLabel="training step"
            xFormat={(t) => String(snaps[t]?.step ?? t)}
          />
        </Panel>

        <Panel
          title={`Wonderland sample at step ${cur.step.toLocaleString()}`}
          hint="Scrub the playback slider above from step 0 to the end to watch gibberish turn into English words and quoted dialogue!"
        >
          <div className="rnn-metrics-strip">
            <span>
              Parameters: <b>{trace.parameterCount.toLocaleString()}</b>
            </span>
            <span>
              Bits/char: <b>{fmt(cur.bpc, 2)}</b>
            </span>
            <span>
              Effective choices/char: <b>{fmt(cur.perplexity, 2)}</b>
            </span>
          </div>
          <div className="rnn-sample-box">{cur.sample}</div>
        </Panel>
      </div>

      <Panel
        title={
          isLstm
            ? "Live LSTM Gate & Cell Conveyor-Belt Scanner (runs in browser at current snapshot)"
            : "Live Elman RNN Hidden-State Scanner (runs in browser at current snapshot)"
        }
        hint="Type any sentence or pick a Wonderland line, choose a memory cell, and click any character to inspect what the network expects next."
      >
        <div className="rnn-gate-controls">
          <label>
            <span>Sentence to scan</span>
            <input
              type="text"
              value={probeText}
              maxLength={140}
              onChange={(e) => {
                setProbeText(e.target.value);
                setSelectedPos(null);
              }}
            />
          </label>
          <label>
            <span>Preset Wonderland line</span>
            <select
              value=""
              onChange={(e) => {
                if (e.target.value) {
                  setProbeText(e.target.value);
                  setSelectedPos(null);
                }
              }}
            >
              <option value="">Choose preset…</option>
              {trace.probePrompts.map((pr, idx) => (
                <option key={idx} value={pr}>
                  {pr.slice(0, 44)}…
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Memory unit (0–{decodedModel.hidden - 1})</span>
            <input
              type="number"
              min={0}
              max={decodedModel.hidden - 1}
              value={safeUnit}
              onChange={(e) => setUnit(Math.max(0, Math.min(decodedModel.hidden - 1, Number(e.target.value) || 0)))}
              style={{ width: 88, background: "var(--surface-0)", border: "1px solid var(--border)", borderRadius: 6, padding: "6px 8px" }}
            />
          </label>
          {isLstm && (
            <label>
              <span>Signal</span>
              <select value={activeMetric} onChange={(e) => setMetric(e.target.value as GateMetric)}>
                <option value="c">Cell shift Δc[t] (conveyor belt)</option>
                <option value="f">Forget gate f[t] (0..1)</option>
                <option value="i">Input gate i[t] (0..1)</option>
                <option value="o">Output gate o[t] (0..1)</option>
                <option value="h">Exposed hidden h[t] (-1..+1)</option>
              </select>
            </label>
          )}
        </div>

        <div className="rnn-char-strip" role="group" aria-label="Scanned characters">
          {charTrace.map((st, idx) => {
            const v = metricValues[idx] ?? 0;
            const isGate01 = activeMetric === "f" || activeMetric === "i" || activeMetric === "o";
            const bg = isGate01
              ? `color-mix(in srgb, var(--c2) ${Math.round(Math.max(4, Math.min(82, v * 82)))}%, transparent)`
              : v >= 0
                ? `color-mix(in srgb, var(--pos) ${Math.round(Math.min(78, (Math.abs(v) / maxAbsMetric) * 78))}%, transparent)`
                : `color-mix(in srgb, var(--neg) ${Math.round(Math.min(78, (Math.abs(v) / maxAbsMetric) * 78))}%, transparent)`;
            return (
              <button
                key={idx}
                type="button"
                className={`rnn-char-cell ${idx === inspectIdx ? "selected" : ""}`}
                style={{ background: bg }}
                onClick={() => setSelectedPos(idx)}
                title={`t=${idx} '${st.char}': ${activeMetric}[${safeUnit}] = ${v.toFixed(3)}`}
              >
                <span className="rnn-char-glyph">{displayChar(st.char)}</span>
                <span className="rnn-char-val">{v.toFixed(2)}</span>
              </button>
            );
          })}
        </div>

        {inspectIdx >= 0 && (
          <div className="grid-2" style={{ marginTop: 14 }}>
            <div>
              <div className="mini-grid-label">
                After reading <code>{probeText.slice(0, inspectIdx + 1)}</code>, top predicted next characters (T ={" "}
                {temperature.toFixed(2)}):
              </div>
              <div className="prob-list">
                {topNextChars.map((item, rank) => (
                  <div key={item.idx} className={`prob-row ${rank === 0 ? "active" : ""}`}>
                    <span className="prob-digit">{displayChar(item.ch)}</span>
                    <div className="prob-track">
                      <div
                        className="prob-fill"
                        style={{
                          width: `${Math.max(1, item.prob * 100).toFixed(1)}%`,
                          background: rank === 0 ? "var(--accent)" : "var(--text-muted)",
                        }}
                      />
                    </div>
                    <span className="prob-val">{(item.prob * 100).toFixed(1)}%</span>
                    <span className="prob-logit">z={item.logit.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <div className="mini-grid-label">Interactive temperature sampler (from current snapshot weights)</div>
              <div className="rnn-temp-bar">
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  Prompt:
                  <input
                    type="text"
                    value={customPrompt}
                    maxLength={40}
                    onChange={(e) => setCustomPrompt(e.target.value)}
                    style={{ width: 130, background: "var(--surface-0)", border: "1px solid var(--border)", borderRadius: 6, padding: "4px 6px" }}
                  />
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  T = <b>{temperature.toFixed(2)}</b>
                  <input
                    type="range"
                    min="0.2"
                    max="1.4"
                    step="0.05"
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                  />
                </label>
                <button type="button" className="btn" onClick={() => setSampleSeed((s) => s + 1)}>
                  Resample
                </button>
              </div>
              <div className="rnn-sample-box" style={{ marginTop: 4 }}>
                {liveSample}
              </div>
            </div>
          </div>
        )}
      </Panel>

      <Panel
        title={`Worked 4-step unrolled BPTT trace on "${ws.word}" (matches python3 train_char_rnn.py --trace)`}
        hint={`Notice how h[0] ('${ws.steps[0]?.inputChar}') receives larger total backward gradient (‖∂L/∂h[0]‖ = ${ws.steps[0]?.dhNorm.toFixed(4)}) than h[3] (${ws.steps[3]?.dhNorm.toFixed(4)}) because BPTT adds future blame backwards in time!`}
      >
        <div tabIndex={0} role="region" aria-labelledby={bpttCaptionId} className="rnn-table-wrapper">
          <table className="rnn-data-table">
            <caption id={bpttCaptionId} className="sr-only">
              Worked four-character unrolled backpropagation through time trace on Alice
            </caption>
            <thead>
              <tr>
                <th>Step t</th>
                <th>x[t] → y[t]</th>
                <th>h[t][0..2] (tanh)</th>
                <th>p(true) before → after</th>
                <th>Blame (p − 1)</th>
                <th>‖∂L/∂h[t]‖</th>
              </tr>
            </thead>
            <tbody>
              {ws.steps.map((s) => (
                <tr key={s.t}>
                  <th>t = {s.t}</th>
                  <td>
                    &apos;{s.inputChar}&apos; → &apos;{s.targetChar}&apos;
                  </td>
                  <td>[{s.hPreview.slice(0, 3).map((v) => v.toFixed(3)).join(", ")}]</td>
                  <td>
                    {s.targetProbBefore.toFixed(4)} → <b>{s.targetProbAfter.toFixed(4)}</b>
                  </td>
                  <td>{s.blameTarget.toFixed(4)}</td>
                  <td>{s.dhNorm.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint" style={{ margin: "8px 0 0" }}>
          Sequence average cross-entropy loss: <b>{ws.rnnLossBefore.toFixed(4)}</b> → <b>{ws.rnnLossAfter.toFixed(4)}</b>{" "}
          in 1 SGD step (CharLSTM with forget bias +2.0 starts at mean <code>f[t] = {ws.steps[0]?.lstmForgetMean.toFixed(4)}</code>,
          dropping loss <b>{ws.lstmLossBefore.toFixed(4)}</b> → <b>{ws.lstmLossAfter.toFixed(4)}</b>).
        </p>
      </Panel>
    </>
  );
}

function VanishingLabView({ data }: { data: RnnTrace["vanishing"] }) {
  const gapCaptionId = useId();
  const T = data.horizon.seqLen;
  const rnnBack = useMemo(() => {
    const rev: number[] = [];
    for (let d = 0; d < T; d++) rev.push(Math.max(1e-6, data.horizon.rnnRelative[T - 1 - d]));
    return rev;
  }, [T, data.horizon.rnnRelative]);

  const lstmBack = useMemo(() => {
    const rev: number[] = [];
    for (let d = 0; d < T; d++) rev.push(Math.max(1e-6, data.horizon.lstmRelative[T - 1 - d]));
    return rev;
  }, [T, data.horizon.lstmRelative]);

  const horizonSeries: Series[] = useMemo(
    () => [
      { name: "CharLSTM cell highway ‖∂L/∂c[t]‖", color: "var(--c0)", values: lstmBack },
      { name: "SimpleRNN hidden loop ‖∂L/∂h[t]‖", color: "var(--bad)", dash: "5 3", values: rnnBack },
    ],
    [lstmBack, rnnBack],
  );

  return (
    <div className="grid-2">
      <Panel
        title="1. Backward gradient surviving N steps earlier (log scale)"
        hint="Error is injected only at the final character. SimpleRNN multiplies by (1 − h²) × W_hh.T at every tick and loses 99.98% of its signal across 22 steps; LSTM's additive cell belt carries 100%+ back to t = 0."
      >
        <LineChart
          series={horizonSeries}
          cursor={T - 1}
          xLabel="steps backwards in time from prediction"
          xFormat={String}
          logY
        />
      </Panel>

      <Panel
        title="2. Closing-bracket memory test: (a..d) → ) vs [a..d] → ] vs {a..d} → }"
        hint="Only x[0] reveals which bracket opened; all middle characters are random letters a..d. Random guessing across 3 closers scores 33.3%."
      >
        <div tabIndex={0} role="region" aria-labelledby={gapCaptionId} className="rnn-table-wrapper">
          <table className="rnn-data-table">
            <caption id={gapCaptionId} className="sr-only">
              Unseen test accuracy on closing-bracket memory task across filler lengths
            </caption>
            <thead>
              <tr>
                <th>Noise gap</th>
                <th>SimpleRNN (1990)</th>
                <th>CharLSTM (1997)</th>
              </tr>
            </thead>
            <tbody>
              {data.gaps.map((g) => (
                <tr key={g.gap}>
                  <th>{g.gap} chars</th>
                  <td>{(g.rnnAcc * 100).toFixed(1)}%</td>
                  <td>
                    <b style={{ color: "var(--good)" }}>{(g.lstmAcc * 100).toFixed(1)}%</b>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint" style={{ marginTop: 10 }}>
          At <code>gap = 22</code>, SimpleRNN&apos;s gradient from the closing bracket shrinks to{" "}
          <b>{(rnnBack[T - 1] * 100).toFixed(3)}%</b> by the time it reaches <code>t = 0</code>, whereas LSTM&apos;s{" "}
          <code>dc[t−1] = dc[t] × f[t]</code> conveyor belt locks onto the opener at <b>100.0%</b>!
        </p>
      </Panel>
    </div>
  );
}
