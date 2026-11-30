import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { api, type JobStatus } from "../../api";
import { fmt } from "../../lib/format";
import { softmaxTemp } from "../../lib/rnn";
import {
  createGptSampler,
  decodeGptWeights,
  encodeText,
  forwardGpt,
  type TransformerTrace,
  type WorkedAttention,
} from "../../lib/transformer";
import LineChart, { type Series } from "../../viz/LineChart";
import Playback, { usePlayback } from "../../viz/Playback";
import { ControlsPanel, Field, Panel, numOrUndefined } from "../common";
import "./transformer.css";

interface Form {
  layers: string;
  heads: string;
  dModel: string;
  blockSize: string;
  pos: "learned" | "sinusoidal";
  steps: string;
  lr: string;
  seed: string;
}

type Part = "attention" | "alice";

/** Show spaces and newlines visibly in character strips and heatmap labels. */
function glyph(ch: string): string {
  if (ch === " ") return "␣";
  if (ch === "\n") return "↵";
  return ch;
}

/** Background for a 0..1 attention weight. */
const heat = (w: number) => `color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, Math.min(1, w)) * 88)}%, transparent)`;

export default function TransformerDemo({ moduleId }: { moduleId: string }) {
  const uid = useId();
  const [part, setPart] = useState<Part>("attention");
  const tabRefs = { attention: useRef<HTMLButtonElement>(null), alice: useRef<HTMLButtonElement>(null) };

  const [form, setForm] = useState<Form>({
    layers: "2",
    heads: "4",
    dModel: "64",
    blockSize: "64",
    pos: "learned",
    steps: "1000",
    lr: "0.003",
    seed: "1",
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [trace, setTrace] = useState<TransformerTrace | null>(null);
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
          layers: numOrUndefined(f.layers),
          heads: numOrUndefined(f.heads),
          d_model: numOrUndefined(f.dModel),
          block_size: numOrUndefined(f.blockSize),
          pos: f.pos,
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
        if (status.status === "failed") throw new Error(status.error ?? "Training job failed");
        const result = await api.jobResult<TransformerTrace>(moduleId, status.jobId);
        if (token !== runToken.current) return;
        setTrace(result);
        const p = result.params;
        setForm({
          layers: String(p.layers),
          heads: String(p.heads),
          dModel: String(p.d_model),
          blockSize: String(p.block_size),
          pos: p.pos,
          steps: String(p.steps),
          lr: String(p.lr),
          seed: String(p.seed),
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

  const selectPart = (next: Part, focus = false) => {
    setPart(next);
    const btn = tabRefs[next].current;
    btn?.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focus) btn?.focus();
  };

  const set = (key: keyof Form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  const waiting = (title: string) => (
    <div className="panel">
      <h3>{title}</h3>
      <p className="hint">{job?.message ?? "Starting background worker…"}</p>
      <progress
        className="job-progress"
        max={1}
        value={job && job.status !== "queued" ? job.progress : undefined}
        aria-label="Transformer training progress"
      />
    </div>
  );

  const tab = (id: Part, label: string) => (
    <button
      ref={tabRefs[id]}
      type="button"
      role="tab"
      id={`${uid}-tab-${id}`}
      aria-selected={part === id}
      tabIndex={part === id ? 0 : -1}
      onClick={() => selectPart(id)}
    >
      {label}
    </button>
  );

  return (
    <div>
      <div
        className="tf-tablist"
        role="tablist"
        aria-label="Module 06c interactive stages"
        onKeyDown={(e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            selectPart(part === "attention" ? "alice" : "attention", true);
          }
        }}
      >
        {tab("attention", "Part 1 · Attention, step by step")}
        {tab("alice", "Part 2 · Train a tiny GPT on Alice")}
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-attention`} hidden={part !== "attention"}>
        <div className="tf-tabpanel-inner">
          {trace ? <WorkedAttentionView masked={trace.workedStep} unmasked={trace.workedStepNoMask} /> : waiting("Loading the worked example…")}
        </div>
      </div>

      <div role="tabpanel" aria-labelledby={`${uid}-tab-alice`} hidden={part !== "alice"}>
        <div className="tf-tabpanel-inner">
          <div className="demo-layout">
            <ControlsPanel
              title="Train a tiny GPT on Alice"
              hint={
                <>
                  The lesson's own <code>TinyGPT</code> (PyTorch) learns to predict the next character of{" "}
                  <code>alice.txt</code>, scored on the same unseen text as Lesson 06a's LSTM.
                </>
              }
              onTrain={() => runTraining(form)}
              loading={loading}
              error={error}
            >
              <Field label="Transformer blocks (1–3)">
                <input type="number" min="1" max="3" value={form.layers} onChange={set("layers")} />
              </Field>
              <Field label="Attention heads per block">
                <select value={form.heads} onChange={set("heads")}>
                  <option value="1">1</option>
                  <option value="2">2</option>
                  <option value="4">4</option>
                </select>
              </Field>
              <Field label="Vector size d_model">
                <select value={form.dModel} onChange={set("dModel")}>
                  <option value="32">32</option>
                  <option value="48">48</option>
                  <option value="64">64</option>
                </select>
              </Field>
              <Field label="Context: characters it can see (16–64)">
                <input type="number" min="16" max="64" step="8" value={form.blockSize} onChange={set("blockSize")} />
              </Field>
              <Field label="Positions">
                <select value={form.pos} onChange={set("pos")}>
                  <option value="learned">Learned table (GPT)</option>
                  <option value="sinusoidal">Sine waves (2017 paper)</option>
                </select>
              </Field>
              <Field label="Training steps (100–2000)">
                <input type="number" min="100" max="2000" step="100" value={form.steps} onChange={set("steps")} />
              </Field>
              <Field label="Learning rate (AdamW)">
                <input type="number" step="any" min="0.0001" max="0.02" value={form.lr} onChange={set("lr")} />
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
                      aria-label="Transformer training progress"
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
              {trace ? <GptAliceView key={JSON.stringify(trace.params)} trace={trace} /> : waiting("Training the tiny GPT…")}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ---- Part 1: "the white rabbit", one step at a time --------------------------------

const STEP_TITLES = [
  "1. Each word becomes a vector (its embedding)",
  "2. Every word makes a query, a key and a value",
  "3. Scores: every query · every key, divided by √d_k",
  "4. Softmax turns each row into attention weights",
  "5. Each word's output is a blend of the values it attended to",
];

function num(v: number | null, digits = 4): string {
  return v === null ? "−∞" : fmt(v, digits);
}

function WorkedAttentionView({ masked, unmasked }: { masked: WorkedAttention; unmasked: WorkedAttention }) {
  const [useMask, setUseMask] = useState(true);
  const w = useMask ? masked : unmasked;
  const pb = usePlayback(STEP_TITLES.length - 1);
  const step = pb.t;
  const words = w.words;

  const matrix = (m: (number | null)[][], heatmap: boolean, caption: string) => (
    <div className="tf-table-wrap" tabIndex={0} role="region" aria-label={caption}>
      <table className="tf-table">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">query ↓ · key →</th>
            {words.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {m.map((row, i) => (
            <tr key={words[i]}>
              <th scope="row">{words[i]}</th>
              {row.map((v, j) => (
                <td key={j} className={v === null ? "tf-masked" : ""} style={heatmap && v !== null ? { background: heat(v) } : undefined}>
                  {num(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );

  return (
    <>
      <Playback
        pb={pb}
        bigStep={1}
        bigStepLabel="1 step"
        unit="step"
        describe={(t) => <b>{STEP_TITLES[t]}</b>}
      />
      <div className="tf-mask-toggle">
        <label>
          <input type="checkbox" checked={useMask} onChange={(e) => setUseMask(e.target.checked)} /> Causal mask (no
          peeking at later words)
        </label>
        {!useMask && <span className="hint">Without the mask, "the" and "white" spread attention onto words that come later.</span>}
      </div>

      <div className="grid-2">
        <Panel title="Embeddings" hint={`Hand-picked features: ${w.features.join(", ")}.`}>
          <div className="tf-table-wrap" tabIndex={0} role="region" aria-label="Word embeddings">
            <table className="tf-table">
              <thead>
                <tr>
                  <th scope="col">word</th>
                  {w.features.map((f) => (
                    <th key={f} scope="col">
                      {f}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {w.embeddings.map((row, i) => (
                  <tr key={words[i]}>
                    <th scope="row">{words[i]}</th>
                    {row.map((v, j) => (
                      <td key={j}>{v}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        {step >= 1 && (
          <Panel title="Queries, keys and values" hint="q = x·W_q (what am I looking for?), k = x·W_k (what do I contain?), v = x·W_v (what do I hand over?).">
            <div className="tf-table-wrap" tabIndex={0} role="region" aria-label="Queries, keys and values">
              <table className="tf-table">
                <thead>
                  <tr>
                    <th scope="col">word</th>
                    <th scope="col">query q</th>
                    <th scope="col">key k</th>
                    <th scope="col">value v (colour, animal)</th>
                  </tr>
                </thead>
                <tbody>
                  {words.map((word, i) => (
                    <tr key={word}>
                      <th scope="row">{word}</th>
                      <td>[{w.Q[i].map((v) => num(v, 1)).join(", ")}]</td>
                      <td>[{w.K[i].map((v) => num(v, 1)).join(", ")}]</td>
                      <td>[{w.V[i].map((v) => num(v, 1)).join(", ")}]</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        )}
      </div>

      {step >= 2 && (
        <div className="grid-2">
          <Panel
            title="Scores"
            hint={`"rabbit" · "white" = 2×2 + 1×0 = 4, and 4 / √${w.dK} = ${num(w.scaled[2][1])}. ${useMask ? "−∞ marks the future (the mask)." : ""}`}
          >
            {matrix(w.masked, false, "Scaled attention scores")}
          </Panel>
          {step >= 3 && (
            <Panel title="Attention weights" hint="Softmax of each row: positive, and each row adds up to 1. Darker = more attention.">
              {matrix(w.weights, true, "Attention weights")}
            </Panel>
          )}
        </div>
      )}

      {step >= 4 && (
        <Panel
          title="Outputs"
          hint={`"rabbit" spends ${fmt((w.weights[2][1] ?? 0) * 100, 1)}% of its attention on "white", so its output picks up white's colour, in one step.`}
        >
          <div className="tf-outputs">
            {words.map((word, i) => (
              <div key={word} className="tf-output-row">
                <span className="tf-output-word">{word}</span>
                {(["colour", "animal"] as const).map((label, j) => (
                  <div key={label} className="tf-output-bar">
                    <span className="tf-output-label">{label}</span>
                    <div className="prob-track">
                      <div className="prob-fill" style={{ width: `${Math.max(0, (w.out[i][j] ?? 0) * 100)}%`, background: "var(--accent)" }} />
                    </div>
                    <span className="tf-output-val">{num(w.out[i][j])}</span>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </Panel>
      )}
    </>
  );
}

// ---- Part 2: the tiny GPT on Alice -------------------------------------------------

function GptAliceView({ trace }: { trace: TransformerTrace }) {
  const snaps = trace.snapshots;
  const pb = usePlayback(snaps.length - 1);
  const cur = snaps[pb.t];
  const model = useMemo(() => decodeGptWeights(cur.weights), [cur.weights]);
  const nLayers = model.blocks.length;

  const [text, setText] = useState(trace.probePrompts[0] ?? "Alice was");
  const [layer, setLayer] = useState(nLayers - 1);
  const [head, setHead] = useState(0);
  const [row, setRow] = useState<number | null>(null);
  const [temperature, setTemperature] = useState(0.75);

  const ids = useMemo(() => encodeText(trace.vocab, text).slice(0, model.blockSize), [trace.vocab, text, model.blockSize]);
  const chars = ids.map((i) => trace.vocab[i]);
  const fwd = useMemo(() => (ids.length ? forwardGpt(model, ids) : null), [model, ids]);
  const T = ids.length;
  const safeLayer = Math.min(layer, nLayers - 1);
  const safeHead = Math.min(head, model.nHeads - 1);
  const att = fwd?.attention[safeLayer]?.[safeHead];
  const focus = row !== null && row < T ? row : T - 1;

  const topNext = useMemo(() => {
    if (!fwd) return [];
    const logits = fwd.logits[fwd.logits.length - 1];
    const probs = softmaxTemp(logits, temperature);
    return Array.from(probs, (p, idx) => ({ idx, ch: trace.vocab[idx], p }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 8);
  }, [fwd, temperature, trace.vocab]);

  const lossSeries: Series[] = useMemo(
    () => [
      { name: "train loss", color: "var(--c0)", values: snaps.map((s) => s.trainLoss) },
      { name: "unseen test loss", color: "var(--c1)", dash: "5 3", values: snaps.map((s) => s.testLoss) },
      { name: "06a LSTM test loss", color: "var(--c2)", dash: "2 3", values: snaps.map(() => trace.lstmReference.testLoss) },
    ],
    [snaps, trace.lstmReference.testLoss],
  );

  const cell = T > 0 ? Math.max(7, Math.min(16, Math.floor(520 / T))) : 12;
  const labelW = 18;

  return (
    <>
      <Playback
        pb={pb}
        bigStep={Math.max(1, Math.floor((snaps.length - 1) / 4))}
        bigStepLabel="2 snapshots"
        unit="snapshot"
        describe={(t) => {
          const s = snaps[t];
          return (
            <>
              Step <b>{s.step.toLocaleString()}</b> / {trace.params.steps.toLocaleString()} · unseen test loss{" "}
              <b>{fmt(s.testLoss, 4)}</b> (<b>{fmt(s.bpc, 2)}</b> bits/char)
            </>
          );
        }}
      />

      <div className="grid-2">
        <Panel
          title="Cross-entropy loss across training"
          hint={`Starts near ln(${trace.vocab.length}) = ${trace.randomLoss}. Green dotted: Lesson 06a's LSTM (${trace.lstmReference.testLoss}) on the same test text. Click to scrub.`}
        >
          <LineChart series={lossSeries} cursor={pb.t} onPick={(t) => pb.setT(t)} xLabel="training step" xFormat={(t) => String(snaps[t]?.step ?? t)} />
        </Panel>
        <Panel title={`Sample at step ${cur.step.toLocaleString()}`} hint='Written after "Alice " at temperature 0.75. Scrub to watch noise turn into Wonderland prose.'>
          <div className="tf-metrics">
            <span>
              Weights: <b>{trace.parameterCount.toLocaleString()}</b>
            </span>
            <span>
              Bits/char: <b>{fmt(cur.bpc, 2)}</b>
            </span>
            <span>
              Blocks × heads: <b>{nLayers} × {model.nHeads}</b>
            </span>
          </div>
          <div className="tf-sample">{cur.sample}</div>
        </Panel>
      </div>

      <Panel
        title="Attention explorer (computed in your browser from these weights)"
        hint="Type any text. Each row is a character looking back; darker cells get more of its attention. Click a row to see where it looks."
      >
        <div className="tf-explorer-controls">
          <label>
            <span>Text (up to {model.blockSize} characters)</span>
            <input
              type="text"
              value={text}
              maxLength={model.blockSize}
              onChange={(e) => {
                setText(e.target.value);
                setRow(null);
              }}
            />
          </label>
          <label>
            <span>Wonderland line</span>
            <select
              value=""
              onChange={(e) => {
                if (e.target.value) {
                  setText(e.target.value);
                  setRow(null);
                }
              }}
            >
              <option value="">Choose…</option>
              {trace.probePrompts.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Block</span>
            <select value={safeLayer} onChange={(e) => setLayer(Number(e.target.value))}>
              {model.blocks.map((_, l) => (
                <option key={l} value={l}>
                  Block {l}
                </option>
              ))}
            </select>
          </label>
        </div>

        {fwd && (
          <div className="tf-heads" role="group" aria-label="Attention heads in this block">
            {fwd.attention[safeLayer].map((w, h) => (
              <button
                key={h}
                type="button"
                className={`tf-head-btn ${h === safeHead ? "selected" : ""}`}
                aria-pressed={h === safeHead}
                onClick={() => setHead(h)}
              >
                <svg width={64} height={64} viewBox={`0 0 ${T} ${T}`} aria-hidden="true">
                  {Array.from({ length: T }, (_, i) =>
                    Array.from({ length: i + 1 }, (_, j) => (
                      <rect key={`${i}-${j}`} x={j} y={i} width={1} height={1} fill="var(--accent)" fillOpacity={w[i * T + j]} />
                    )),
                  )}
                </svg>
                <span>head {h}</span>
              </button>
            ))}
          </div>
        )}

        {att && T > 0 && (
          <div className="tf-heatmap-wrap">
            <svg
              className="tf-heatmap"
              width={labelW + T * cell + 4}
              height={labelW + T * cell + 4}
              role="img"
              aria-label={`Attention of block ${safeLayer}, head ${safeHead} on "${text}"`}
            >
              {chars.map((c, j) => (
                <text key={`c${j}`} x={labelW + j * cell + cell / 2} y={labelW - 5} textAnchor="middle" className="tf-axis">
                  {glyph(c)}
                </text>
              ))}
              {chars.map((c, i) => (
                <g key={`r${i}`} onClick={() => setRow(i)} style={{ cursor: "pointer" }}>
                  <text x={labelW - 4} y={labelW + i * cell + cell * 0.75} textAnchor="end" className={`tf-axis ${i === focus ? "tf-axis-focus" : ""}`}>
                    {glyph(c)}
                  </text>
                  {Array.from({ length: i + 1 }, (_, j) => (
                    <rect
                      key={j}
                      x={labelW + j * cell}
                      y={labelW + i * cell}
                      width={cell - 1}
                      height={cell - 1}
                      fill="var(--accent)"
                      fillOpacity={Math.max(0.03, att[i * T + j])}
                    >
                      <title>{`'${glyph(c)}' looks at '${glyph(chars[j])}': ${(att[i * T + j] * 100).toFixed(1)}%`}</title>
                    </rect>
                  ))}
                </g>
              ))}
              <rect
                x={labelW - 1}
                y={labelW + focus * cell - 1}
                width={(focus + 1) * cell + 1}
                height={cell + 1}
                fill="none"
                stroke="var(--text-primary)"
                strokeWidth={1.2}
                rx={2}
                pointerEvents="none"
              />
            </svg>
            <div className="tf-focus">
              <div className="mini-grid-label">
                Where <code>{glyph(chars[focus])}</code> (position {focus}) looks, block {safeLayer} head {safeHead}:
              </div>
              <div className="prob-list">
                {Array.from({ length: focus + 1 }, (_, j) => ({ j, w: att[focus * T + j] }))
                  .sort((a, b) => b.w - a.w)
                  .slice(0, 6)
                  .map(({ j, w }, rank) => (
                    <div key={j} className={`prob-row ${rank === 0 ? "active" : ""}`}>
                      <span className="prob-digit">{glyph(chars[j])}</span>
                      <div className="prob-track">
                        <div className="prob-fill" style={{ width: `${(w * 100).toFixed(1)}%`, background: rank === 0 ? "var(--accent)" : "var(--text-muted)" }} />
                      </div>
                      <span className="prob-val">{(w * 100).toFixed(1)}%</span>
                      <span className="prob-logit">{focus - j === 0 ? "itself" : `${focus - j} back`}</span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}
      </Panel>

      <div className="grid-2">
        <Panel title="What comes next?" hint={`Probabilities for the character after your text, at temperature ${temperature.toFixed(2)}.`}>
          <label className="tf-temp">
            Temperature <input type="range" min="0.2" max="1.5" step="0.05" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />{" "}
            <b>{temperature.toFixed(2)}</b>
          </label>
          <div className="prob-list">
            {topNext.map((item, rank) => (
              <div key={item.idx} className={`prob-row ${rank === 0 ? "active" : ""}`}>
                <span className="prob-digit">{glyph(item.ch)}</span>
                <div className="prob-track">
                  <div className="prob-fill" style={{ width: `${Math.max(1, item.p * 100).toFixed(1)}%`, background: rank === 0 ? "var(--accent)" : "var(--text-muted)" }} />
                </div>
                <span className="prob-val">{(item.p * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </Panel>
        <StreamingWriter trace={trace} model={model} temperature={temperature} />
      </div>
    </>
  );
}

/** Writes text one character at a time, a few characters per animation frame. */
function StreamingWriter({
  trace,
  model,
  temperature,
}: {
  trace: TransformerTrace;
  model: ReturnType<typeof decodeGptWeights>;
  temperature: number;
}) {
  const [prompt, setPrompt] = useState("Alice ");
  const [seed, setSeed] = useState(42);
  const [out, setOut] = useState("");
  const [writing, setWriting] = useState(false);
  const frame = useRef<number | null>(null);

  const stop = () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
    setWriting(false);
  };

  useEffect(() => stop, []);

  const write = () => {
    stop();
    const sampler = createGptSampler(model, trace.vocab, prompt || "Alice ", temperature, seed);
    let remaining = 200;
    setOut(sampler.text());
    setWriting(true);
    const tick = () => {
      const t0 = performance.now();
      while (remaining > 0 && performance.now() - t0 < 12) {
        sampler.next();
        remaining--;
      }
      setOut(sampler.text());
      if (remaining > 0) frame.current = requestAnimationFrame(tick);
      else stop();
    };
    frame.current = requestAnimationFrame(tick);
  };

  return (
    <Panel title="Let it write" hint="One character at a time, each from a full forward pass over the last characters: the same loop as generate.py (and ChatGPT).">
      <div className="tf-writer-controls">
        <label>
          Prompt <input type="text" value={prompt} maxLength={model.blockSize} onChange={(e) => setPrompt(e.target.value)} />
        </label>
        <label>
          Seed <input type="number" min="0" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} style={{ width: 72 }} />
        </label>
        <button type="button" className="btn primary" onClick={writing ? stop : write}>
          {writing ? "Stop" : "Write 200 characters"}
        </button>
      </div>
      <div className="tf-sample" aria-live="off">
        {out || <span className="hint">Press "Write" to sample at temperature {temperature.toFixed(2)} from the current snapshot.</span>}
      </div>
    </Panel>
  );
}
