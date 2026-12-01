// P2 Meaning map: the Lab tab. Word2vec (Lesson 06b) learns word vectors from
// a text while you watch every word drift from a random spot to its place on a
// 2D map; Step slows one training update down; Use searches by meaning, solves
// analogies and plays hot-or-cold. All of it runs in the browser with the
// practical example's own engine (./engine.ts); ./lab.ts holds the state.

import { useEffect, useId, useRef, useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";
import { useDark } from "../../lib/hooks";
import LineChart from "../../viz/LineChart";
import type { CorpusId } from "./engine";
import { DIMS, formatCount, getMeaningLab, type LabSnapshot, type LabView, type MeaningLab, type Speed } from "./lab";
import "./meaning.css";

const VIEWS: { id: LabView; label: string; hint: string }[] = [
  { id: "train", label: "Train", hint: "words find their place" },
  { id: "step", label: "Step", hint: "one update, slowly" },
  { id: "use", label: "Use", hint: "search, analogies, a game" },
];
const CORPORA: { id: CorpusId; label: string }[] = [
  { id: "royal", label: "Royal & everyday stories (5,710 words)" },
  { id: "alice", label: "Alice in Wonderland (27,354 words)" },
  { id: "custom", label: "Your own text…" },
];
const SPEEDS: { id: Speed; label: string; hint: string }[] = [
  { id: "slow", label: "Slow", hint: "2,000 pairs/s" },
  { id: "normal", label: "Fast", hint: "20,000 pairs/s" },
  { id: "turbo", label: "Turbo", hint: "as fast as it goes" },
];

const pct = (x: number | null | undefined) => (x == null ? "--" : `${Math.round(x * 100)}%`);
const signed = (x: number, d = 3) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;

export default function MeaningDemo() {
  const lab = getMeaningLab();
  const snap = useSyncExternalStore(lab.subscribe, lab.getSnapshot);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dark = useDark();

  useEffect(() => {
    lab.attach(canvasRef.current!);
    return () => lab.detach();
  }, [lab]);
  useEffect(() => lab.refreshPalette(), [lab, dark]);

  return (
    <div className="meaning">
      <div className="lab-views" role="tablist" aria-label="Lab views">
        {VIEWS.map((v) => (
          <button
            key={v.id}
            type="button"
            role="tab"
            aria-selected={snap.view === v.id}
            className={snap.view === v.id ? "active" : ""}
            onClick={() => lab.setView(v.id)}
          >
            <b>{v.label}</b>
            <span>{v.hint}</span>
          </button>
        ))}
      </div>

      <div className="demo-layout">
        <aside className="controls" aria-label="Lab controls">
          <TextPanel lab={lab} snap={snap} />
          {snap.view === "train" && <TrainPanel lab={lab} snap={snap} />}
          {snap.view === "step" && <StepPanel lab={lab} snap={snap} />}
          {snap.view === "use" && <UsePanel snap={snap} />}
        </aside>

        <div className="demo-main">
          <Telemetry snap={snap} />
          <section className="panel map-panel" aria-label="Word map">
            <MapCaption snap={snap} />
            <div className="map-frame">
              <canvas
                ref={canvasRef}
                className="map-canvas"
                aria-label="2D map of the word vectors"
                onClick={(e) => {
                  if (snap.view === "step") return;
                  lab.select(lab.hitWord(e.clientX, e.clientY));
                }}
              />
              {!snap.ready && <div className="map-empty">{snap.loading ? "Loading the text…" : snap.error ?? "Paste a text on the left to start."}</div>}
            </div>
            <MapLegend snap={snap} />
          </section>
          {snap.view === "train" && snap.ready && (
            <>
              <WordInspector lab={lab} snap={snap} />
              <TrainCharts snap={snap} />
            </>
          )}
          {snap.view === "step" && snap.ready && <StepView snap={snap} />}
          {snap.view === "use" && snap.ready && <UseView lab={lab} snap={snap} />}
        </div>
      </div>
    </div>
  );
}

// --------------------------------------------------------------- left side --
function TextPanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  const [draft, setDraft] = useState(snap.customText);
  return (
    <div className="panel controls-card">
      <label className="field">
        <span>Text to learn from</span>
        <select value={snap.corpusId} onChange={(e) => lab.setCorpus(e.target.value as CorpusId)}>
          {CORPORA.map((c) => (
            <option key={c.id} value={c.id}>
              {c.label}
            </option>
          ))}
        </select>
      </label>
      {snap.corpusId === "custom" ? (
        <form
          className="custom-text"
          onSubmit={(e) => {
            e.preventDefault();
            lab.setCustomText(draft);
          }}
        >
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            rows={7}
            placeholder="Paste a few pages of any English text: an article, your notes, a book from Project Gutenberg…"
            aria-label="Your own text"
          />
          <button type="submit" className="btn primary" disabled={!draft.trim()}>
            Learn from this text
          </button>
          <p className="hint">It stays in your browser: nothing is uploaded.</p>
        </form>
      ) : (
        <p className="hint">{snap.about}</p>
      )}
      {snap.error && snap.corpusId === "custom" && <p className="error">{snap.error}</p>}
      {snap.ready && (
        <p className="hint mono-facts">
          {formatCount(snap.tokenCount)} words · {formatCount(snap.vocabSize)} different words learned · {formatCount(snap.paramCount)} numbers
        </p>
      )}
    </div>
  );
}

function TrainPanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  return (
    <div className="panel controls-card">
      <h3>Train</h3>
      <div className="btn-grid-2">
        <button type="button" className={`btn ${snap.running ? "pause" : "primary"}`} disabled={!snap.ready || snap.done} onClick={() => lab.toggleRunning()}>
          {snap.done ? "Finished" : snap.running ? "Pause" : snap.pairsTrained ? "Continue" : "Start training"}
        </button>
        <button type="button" className="btn" disabled={!snap.ready || snap.done} onClick={() => lab.trainEpoch()}>
          +1 epoch
        </button>
      </div>
      <div className="speed-row" role="radiogroup" aria-label="Training speed">
        {SPEEDS.map((s) => (
          <button key={s.id} type="button" role="radio" aria-checked={snap.speed === s.id} className={snap.speed === s.id ? "active" : ""} onClick={() => lab.setSpeed(s.id)} title={s.hint}>
            {s.label}
          </button>
        ))}
      </div>
      <button type="button" className="btn" disabled={!snap.ready} onClick={() => lab.reset()}>
        Reset to random vectors
      </button>
      <label className="field">
        <span>Numbers per word (D)</span>
        <select value={snap.dim} onChange={(e) => lab.setDim(Number(e.target.value))}>
          {DIMS.map((d) => (
            <option key={d} value={d}>
              {d === 2 ? "2: the map is the vectors" : `${d}: the map is a shadow`}
            </option>
          ))}
        </select>
      </label>
      <div className="two-fields">
        <label className="field">
          <span>Window ±</span>
          <select value={snap.window} onChange={(e) => lab.setWindow(Number(e.target.value))}>
            {[1, 2, 3, 4, 5].map((w) => (
              <option key={w}>{w}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Noise words</span>
          <select value={snap.negatives} onChange={(e) => lab.setNegatives(Number(e.target.value))}>
            {[1, 2, 5, 10].map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
      </div>
      <label className="field">
        <span>Random seed</span>
        <input type="number" min={0} max={1000000} value={snap.seed} onChange={(e) => lab.setSeed(Number(e.target.value))} />
      </label>
      <p className="hint">Changing a setting starts again from random vectors.</p>
    </div>
  );
}

function StepPanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  return (
    <div className="panel controls-card">
      <h3>One update at a time</h3>
      <p className="hint">
        Each step trains <b>one</b> pair from the text: a center word, one real neighbour, and {snap.negatives} random noise words. Training
        continues from wherever the run is.
      </p>
      <label className="field">
        <span>Center word</span>
        <select value={snap.follow} onChange={(e) => lab.setFollow(Number(e.target.value))}>
          <option value={-1}>Any (the next pair in the shuffled text)</option>
          {snap.words.map((w, i) => (
            <option key={w} value={i}>
              {w}
            </option>
          ))}
        </select>
      </label>
      <div className="btn-grid-2">
        <button type="button" className="btn primary" disabled={!snap.ready} onClick={() => lab.stepOnce()}>
          Next step
        </button>
        <button type="button" className={`btn ${snap.autoStep ? "pause" : ""}`} disabled={!snap.ready} onClick={() => lab.toggleAutoStep()}>
          {snap.autoStep ? "Stop" : "Auto-step"}
        </button>
      </div>
      {snap.follow >= 0 && (
        <p className="hint">Pairs with other center words are trained normally (and quickly) until the next “{snap.words[snap.follow]}”.</p>
      )}
      {snap.stepNote && <p className="hint step-note">{snap.stepNote}</p>}
    </div>
  );
}

function UsePanel({ snap }: { snap: LabSnapshot }) {
  const trained = snap.epoch > 0;
  return (
    <div className="panel controls-card">
      <h3>Put the vectors to work</h3>
      <p className="hint">
        Search engines, recommendations and chatbots that look up documents all use this idea: turn things into vectors, then
        find the nearest ones.
      </p>
      {!trained && (
        <p className="warn-note">
          These vectors are still random (epoch {snap.epoch} of {snap.epochs}). Try it anyway, then train in the Train view and come back.
        </p>
      )}
    </div>
  );
}

// ------------------------------------------------------------- telemetry --
function Telemetry({ snap }: { snap: LabSnapshot }) {
  const c = snap.current;
  return (
    <section className="panel telemetry" aria-label="Training readout">
      <div className="telemetry-top">
        <span className={`tag ${snap.done ? "ok" : snap.running ? "info" : ""}`}>{snap.done ? "TRAINED" : snap.running ? "TRAINING" : snap.pairsTrained ? "PAUSED" : "RANDOM START"}</span>
        <span className="telemetry-stage">
          {snap.corpusName} · D = {snap.dim}
        </span>
      </div>
      <div className="progress-bar" aria-hidden="true">
        <i style={{ width: `${(snap.progress * 100).toFixed(1)}%` }} />
      </div>
      <div className="telemetry-strip">
        <Tel label="Epoch" value={`${snap.epoch} / ${snap.epochs}`} />
        <Tel label="Pairs trained" value={formatCount(snap.pairsTrained)} />
        <Tel label="Learning rate" value={snap.lr.toFixed(4)} />
        <Tel label="Loss (recent)" value={snap.recentLoss == null ? "--" : snap.recentLoss.toFixed(3)} accent />
        <Tel label="Avg cosine" value={c ? signed(c.avgCos) : "--"} />
        {snap.chance !== null ? (
          <Tel label="Grouped right" value={`${pct(c?.score)} · map ${pct(c?.mapScore)}`} accent />
        ) : (
          <Tel label="Vocabulary" value={formatCount(snap.vocabSize)} />
        )}
      </div>
    </section>
  );
}

function Tel({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="tel-item">
      <span className="tel-label">{label}</span>
      <span className={`tel-val mono${accent ? " tel-accent" : ""}`}>{value}</span>
    </div>
  );
}

// --------------------------------------------------------------------- map --
function MapCaption({ snap }: { snap: LabSnapshot }) {
  let text: ReactNode;
  if (snap.view === "step") {
    text = (
      <>
        The current example: <b className="c-center">center word</b>, its <b className="c-pull">real neighbour</b> (should score high) and the{" "}
        <b className="c-push">noise words</b> (should score low).
      </>
    );
  } else if (snap.view === "use") {
    text = (
      <>
        Analogy arrows: <b className="c-center">a → b</b>, and the same step from <b className="c-gold">c → the answer</b>. Arrows that look parallel here are only roughly parallel in {snap.dim} numbers.
      </>
    );
  } else if (snap.dim === 2) {
    text = <>Each word has just 2 numbers, so each dot <b>is</b> the vector: x = first number, y = second. Nothing is flattened.</>;
  } else {
    text = (
      <>
        Each word has {snap.dim} numbers; the map is their <b>shadow</b> on the 2 directions they spread out in most (PCA). Close on the map usually
        means similar, but not always: click a word to see its true nearest words.
      </>
    );
  }
  return <p className="hint map-caption">{text}</p>;
}

function MapLegend({ snap }: { snap: LabSnapshot }) {
  return (
    <div className="map-legend">
      {snap.groups.map((g) => (
        <span key={g.name}>
          <i style={{ background: g.color }} />
          {g.name} ({g.count})
        </span>
      ))}
      {snap.corpusId === "custom" && snap.ready && (
        <span>
          <i style={{ background: "#2a78d6" }} />
          the most frequent words
        </span>
      )}
      <span>
        <i className="grey" />
        every other word
      </span>
      {snap.view !== "step" && <span className="legend-hint">Click a dot to see its nearest words.</span>}
    </div>
  );
}

// ------------------------------------------------------------- train view --
function WordInspector({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  if (snap.selected === null) {
    return (
      <section className="panel">
        <h3>Inspect a word</h3>
        <p className="hint">
          Click any dot on the map to see the words nearest to it, measured with all {snap.dim} numbers. Try it before training (nonsense) and after.
        </p>
      </section>
    );
  }
  const word = snap.words[snap.selected];
  const avg = snap.current?.avgCos ?? 0;
  return (
    <section className="panel">
      <div className="panel-head">
        <h3>
          Nearest words to <span className="mono">{word}</span>
        </h3>
        <button type="button" className="row-btn" onClick={() => lab.select(null)}>
          Clear
        </button>
      </div>
      <NeighbourBars rows={snap.neighbours} avg={avg} />
      {snap.selectedVector && <VectorStrip label={`${word}'s ${snap.dim} numbers`} values={snap.selectedVector} />}
    </section>
  );
}

function NeighbourBars({ rows, avg }: { rows: { word: string; cos: number }[]; avg: number }) {
  return (
    <>
      <div className="nn-list">
        {rows.map((n) => (
          <div key={n.word} className="nn-row">
            <span className="mono nn-word">{n.word}</span>
            <span className="nn-bar">
              <i style={{ width: `${Math.max(0, n.cos) * 100}%` }} />
              <b style={{ left: `${Math.max(0, avg) * 100}%` }} title="average cosine between any two words" />
            </span>
            <span className="mono nn-val">{signed(n.cos, 2)}</span>
          </div>
        ))}
      </div>
      <p className="hint small">
        Cosine similarity (1 = same direction). The thin mark is the average between any two words ({signed(avg, 2)}): a cosine only means
        something compared with it.
      </p>
    </>
  );
}

function VectorStrip({ label, values, scale }: { label: string; values: number[]; scale?: number }) {
  const max = scale ?? Math.max(1e-9, ...values.map(Math.abs));
  return (
    <div className="vec">
      <span className="vec-label">{label}</span>
      <div className="vec-strip" style={{ gridTemplateColumns: `repeat(${values.length}, minmax(0, 1fr))` }}>
        {values.map((v, i) => (
          <span
            key={i}
            title={`${i}: ${signed(v, 4)}`}
            style={{ background: `color-mix(in srgb, var(${v >= 0 ? "--pos" : "--neg"}) ${Math.round((Math.abs(v) / max) * 100)}%, var(--surface-2))` }}
          />
        ))}
      </div>
    </div>
  );
}

function TrainCharts({ snap }: { snap: LabSnapshot }) {
  const h = snap.history;
  if (h.length < 2) {
    return (
      <section className="panel">
        <h3>Progress per epoch</h3>
        <p className="hint">
          One epoch = one pass over the whole text ({formatCount(snap.epochPairs)} pairs). The charts fill in as epochs finish. Most of the
          movement happens in the first epoch, so watch it at <b>Slow</b>.
        </p>
      </section>
    );
  }
  const cursor = h.length - 1;
  return (
    <div className="grid-2">
      <section className="panel">
        <h3>Loss per epoch</h3>
        <p className="hint">How surprised the model is by real neighbours and noise words, averaged over the epoch. Lower is better.</p>
        <LineChart
          series={[{ name: "Loss", color: "var(--c0)", values: h.map((r) => r.loss) }]}
          cursor={cursor}
          xLabel="epoch"
          height={190}
        />
      </section>
      {snap.chance !== null ? (
        <section className="panel">
          <h3>Grouped right</h3>
          <p className="hint">
            The share of coloured words whose nearest coloured word has the same colour. Chance level is {pct(snap.chance)}.
          </p>
          <LineChart
            series={[
              { name: `in ${snap.dim} numbers`, color: "var(--c2)", values: h.map((r) => (r.score == null ? null : r.score * 100)) },
              { name: "on the map", color: "var(--c1)", dash: "5 4", values: h.map((r) => (r.mapScore == null ? null : r.mapScore * 100)) },
              { name: "chance", color: "var(--text-muted)", dash: "2 4", values: h.map(() => snap.chance! * 100) },
            ]}
            cursor={cursor}
            xLabel="epoch"
            height={190}
            yFormat={(v) => `${Math.round(v)}%`}
          />
        </section>
      ) : (
        <section className="panel">
          <h3>Average cosine</h3>
          <p className="hint">Epoch 1 pulls every word the same way (high), then words separate by the company they keep.</p>
          <LineChart series={[{ name: "Average cosine", color: "var(--c1)", values: h.map((r) => r.avgCos) }]} cursor={cursor} xLabel="epoch" height={190} />
        </section>
      )}
    </div>
  );
}

// -------------------------------------------------------------- step view --
function StepView({ snap }: { snap: LabSnapshot }) {
  const s = snap.step;
  if (!s) {
    return (
      <section className="panel">
        <h3>Press “Next step”</h3>
        <p className="hint">
          You'll see the sentence the pair came from, the {snap.negatives} noise words drawn for it, and every number of the update. Pick a center
          word on the left (try one of the coloured words) to follow it.
        </p>
      </section>
    );
  }
  const w = snap.words;
  const ctx = s.vectorsBefore.context;
  const center = s.vectorsBefore.center;
  const products = center.map((v, i) => v * ctx[i]);
  const change = s.vectorsAfter.center.map((v, i) => v - center[i]);
  const scale = Math.max(1e-9, ...center.map(Math.abs), ...ctx.map(Math.abs));
  return (
    <>
      <section className="panel">
        <h3>Where this pair comes from</h3>
        <p className="sentence">
          {s.sentence.map((t, i) => (
            <span key={i} className={`tok ${t.role}${!t.inVocab ? " oov" : !t.kept ? " dropped" : ""}`} title={!t.inVocab ? "too rare: not in the vocabulary" : !t.kept ? "thinned out this epoch (a very frequent word)" : undefined}>
              {t.word}
            </span>
          ))}
        </p>
        <p className="hint small">
          <span className="tok center">center</span> and its <span className="tok context">neighbour</span>, {Math.abs(s.offset)} word{Math.abs(s.offset) === 1 ? "" : "s"}{" "}
          {s.offset > 0 ? "after" : "before"} it. Faded words are too rare to learn; struck-out words were thinned out this epoch.
          {s.skipped > 0 && ` (${formatCount(s.skipped)} other pairs were trained on the way here.)`}
        </p>
      </section>

      <section className="panel">
        <h3>
          The update: <span className="mono">{w[s.center]}</span> against 1 neighbour and {s.negatives.length} noise words
        </h3>
        <div className="table-scroll">
          <table className="step-table">
            <thead>
              <tr>
                <th>Word</th>
                <th>Target y</th>
                <th>Dot before</th>
                <th>σ(dot) = p</th>
                <th>Blame p − y</th>
                <th>Dot after</th>
                <th>p after</th>
              </tr>
            </thead>
            <tbody>
              {s.before.rows.map((r, i) => {
                const a = s.after.rows[i];
                return (
                  <tr key={i} className={r.target ? "pos" : "neg"}>
                    <td className="mono">{w[r.word]}</td>
                    <td className="mono">{r.target}</td>
                    <td className="mono">{signed(r.dot, 4)}</td>
                    <td>
                      <ProbBar p={r.p} />
                    </td>
                    <td className="mono">{signed(r.blame, 4)}</td>
                    <td className="mono">{signed(a.dot, 4)}</td>
                    <td>
                      <ProbBar p={a.p} better={r.target ? a.p > r.p : a.p < r.p} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="step-loss">
          Loss for this example: <b className="mono">{s.before.loss.toFixed(4)}</b> → <b className="mono">{s.after.loss.toFixed(4)}</b>{" "}
          <span className="hint">(learning rate {s.lr.toFixed(4)}, epoch {s.epoch + 1})</span>
        </p>
        <p className="hint">
          The sigmoid turns each dot product into a probability “these two words appear together”. The real neighbour should get p → 1, each noise
          word p → 0. The blame <span className="mono">p − y</span> is Lesson 03's rule: it says how much, and which way, each vector moves.
        </p>
      </section>

      <section className="panel">
        <h3>Inside the dot product</h3>
        <p className="hint">
          {w[s.center]}'s center vector times {w[s.context]}'s context vector, number by number. The {snap.dim} products add up to the dot product{" "}
          <span className="mono">{signed(s.before.rows[0].dot, 4)}</span>.
        </p>
        <VectorStrip label={`W_in[${w[s.center]}]`} values={center} scale={scale} />
        <VectorStrip label={`W_out[${w[s.context]}]`} values={ctx} scale={scale} />
        <VectorStrip label="products" values={products} />
        <VectorStrip label={`change to W_in[${w[s.center]}]`} values={change} />
        <p className="hint small">
          Blue = positive, red = negative; hover a cell for its value. The change is −learning rate × (blame × neighbour vector + Σ blame × noise
          vector): toward the neighbour, away from the noise.
        </p>
      </section>
    </>
  );
}

function ProbBar({ p, better }: { p: number; better?: boolean }) {
  return (
    <span className="prob">
      <span className="prob-track">
        <i style={{ width: `${p * 100}%` }} />
      </span>
      <span className={`mono${better === undefined ? "" : better ? " up" : " down"}`}>{p.toFixed(4)}</span>
    </span>
  );
}

// --------------------------------------------------------------- use view --
function UseView({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  return (
    <>
      <SearchPanel lab={lab} snap={snap} />
      <AnalogyPanel lab={lab} snap={snap} />
      <GamePanel lab={lab} snap={snap} />
    </>
  );
}

function WordInput({ snap, onSubmit, placeholder, button }: { snap: LabSnapshot; onSubmit: (word: string) => string | null; placeholder: string; button: string }) {
  const listId = useId();
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!value.trim()) return;
    const err = onSubmit(value);
    setError(err);
    if (!err) setValue("");
  };
  return (
    <form className="word-input" onSubmit={submit}>
      <input list={listId} value={value} onChange={(e) => setValue(e.target.value)} placeholder={placeholder} autoComplete="off" aria-label={placeholder} />
      <datalist id={listId}>
        {snap.words.map((w) => (
          <option key={w} value={w} />
        ))}
      </datalist>
      <button type="submit" className="btn primary">
        {button}
      </button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}

function SearchPanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  return (
    <section className="panel">
      <h3>Search by meaning</h3>
      <p className="hint">Type a word: the nearest words by cosine, using all {snap.dim} numbers. No spelling match involved.</p>
      <WordInput
        snap={snap}
        placeholder="a word from the text"
        button="Search"
        onSubmit={(w) => (lab.selectWord(w) ? null : `"${w.trim().toLowerCase()}" isn't in the vocabulary.`)}
      />
      {snap.selected !== null && (
        <>
          <h4 className="sub-head">
            Nearest to <span className="mono">{snap.words[snap.selected]}</span>
          </h4>
          <NeighbourBars rows={snap.neighbours} avg={snap.current?.avgCos ?? 0} />
        </>
      )}
    </section>
  );
}

function AnalogyPanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  const a = snap.analogy;
  const pick = (which: "a" | "b" | "c", id: number) => {
    if (!a) return;
    const next = { a: a.a, b: a.b, c: a.c, [which]: id };
    lab.setAnalogyIds(next.a, next.b, next.c);
  };
  const select = (which: "a" | "b" | "c", value: number) => (
    <select value={value} onChange={(e) => pick(which, Number(e.target.value))} aria-label={`word ${which}`}>
      {snap.words.map((w, i) => (
        <option key={w} value={i}>
          {w}
        </option>
      ))}
    </select>
  );
  return (
    <section className="panel">
      <h3>Analogies: a is to b as c is to ?</h3>
      <p className="hint">The answer is the word nearest to b − a + c: take the step from a to b, and make the same step from c.</p>
      {snap.presetAnalogies.length > 0 && (
        <div className="preset-row">
          {snap.presetAnalogies.map(([x, y, z]) => (
            <button key={`${x}-${y}-${z}`} type="button" className="row-btn" onClick={() => lab.setAnalogy(x, y, z)}>
              {x} : {y} :: {z} : ?
            </button>
          ))}
        </div>
      )}
      {a ? (
        <>
          <div className="analogy-row">
            {select("a", a.a)}
            <span>is to</span>
            {select("b", a.b)}
            <span>as</span>
            {select("c", a.c)}
            <span>is to</span>
            <b className="mono analogy-answer">{a.results[0]?.word ?? "?"}</b>
          </div>
          <div className="nn-list">
            {a.results.map((r) => (
              <div key={r.word} className="nn-row">
                <span className="mono nn-word">{r.word}</span>
                <span className="nn-bar">
                  <i style={{ width: `${Math.max(0, r.cos) * 100}%` }} />
                </span>
                <span className="mono nn-val">{signed(r.cos, 2)}</span>
              </div>
            ))}
          </div>
        </>
      ) : (
        <button type="button" className="btn" onClick={() => snap.words.length > 2 && lab.setAnalogyIds(0, 1, 2)}>
          Try an analogy
        </button>
      )}
      {snap.corpusId === "alice" && <p className="hint small">On a 27,000-word novel analogies are rough; Lesson 06b explains why corpus size matters.</p>}
    </section>
  );
}

function heat(rank: number, vocab: number) {
  if (rank === 0) return { label: "found it!", cls: "found" };
  const share = rank / Math.max(1, vocab - 1);
  if (rank <= 5 || share < 0.01) return { label: "hot", cls: "hot" };
  if (rank <= 25 || share < 0.05) return { label: "warm", cls: "warm" };
  if (share < 0.25) return { label: "cool", cls: "cool" };
  return { label: "cold", cls: "cold" };
}

function GamePanel({ lab, snap }: { lab: MeaningLab; snap: LabSnapshot }) {
  const g = snap.game;
  return (
    <section className="panel">
      <div className="panel-head">
        <h3>Hot or cold: find the secret word</h3>
        <button type="button" className="row-btn" onClick={() => lab.newGame()}>
          New secret word
        </button>
      </div>
      <p className="hint">
        The computer picked a word from this text. Each guess gets its rank among all {formatCount(snap.vocabSize)} words by closeness to the secret
        (#1 = its nearest word). Only the vectors you trained decide what is “close”.
      </p>
      {!g.revealed && <WordInput snap={snap} placeholder="your guess" button="Guess" onSubmit={(w) => lab.guess(w)} />}
      {g.guesses.length > 0 && (
        <div className="guess-list">
          {g.guesses.map((x) => {
            const h = heat(x.rank, snap.vocabSize);
            return (
              <div key={x.word} className="guess-row">
                <span className="mono">{x.word}</span>
                <span className={`heat ${h.cls}`}>{h.label}</span>
                <span className="mono">{x.rank === 0 ? "the secret" : `#${x.rank}`}</span>
                <span className="mono nn-val">{signed(x.cos, 2)}</span>
              </div>
            );
          })}
        </div>
      )}
      {g.revealed ? (
        <p className="reveal">
          The secret word was <b className="mono">{g.secretWord}</b>. Its nearest words: <span className="mono">{g.neighbours.join(", ")}</span>.
        </p>
      ) : (
        g.guesses.length > 0 && (
          <button type="button" className="btn" onClick={() => lab.reveal()}>
            Give up and show it
          </button>
        )
      )}
    </section>
  );
}
