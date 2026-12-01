// P1 Self-driving race car: the Lab tab. Drive the car yourself, train 48 cars
// per generation with sep-CMA-ES (Module 07), and look inside the network.
// All physics and training run in the browser, using the practical example's
// own engine code (see ./engine.ts); ./lab.ts holds the state machine.

import { useEffect, useRef, useState, useSyncExternalStore, type PointerEvent as ReactPointerEvent, type RefObject } from "react";
import { Link } from "react-router-dom";
import { useDark } from "../../lib/hooks";
import { FEATURE_METADATA, type Controls, type FeatureMeta, type RaceMode, type TrackId } from "./engine";
import { IterationChart } from "./iterationChart";
import { POPULATION, QUICK_TRAIN_ITERATIONS, formatSeconds, getLab, type LabSnapshot, type LabView, type RacingLab, type TrainSpeed } from "./lab";
import { GROUP_TOKEN, drawNetwork, hitNode, neuronMath, type NodeBox, type NodeRef } from "./networkDiagram";
import "./racing.css";

const VIEWS: { id: LabView; label: string; hint: string }[] = [
  { id: "drive", label: "Drive", hint: "you drive" },
  { id: "train", label: "Train", hint: "48 cars evolve" },
  { id: "brain", label: "Brain", hint: "inside the network" },
];
const TRACKS: { id: TrackId; label: string }[] = [
  { id: "circuit", label: "Grand Prix Circuit" },
  { id: "oval", label: "Speedway Oval" },
  { id: "circle", label: "Circular Ring" },
];
const MODES: { id: RaceMode; label: string }[] = [
  { id: "1-lap", label: "1-lap time trial" },
  { id: "3-lap", label: "3-lap race" },
  { id: "endless", label: "Endless best lap" },
];
const PADS: { control: keyof Controls; key: string; name: string; cls?: string }[] = [
  { control: "turnLeft", key: "A / ←", name: "Left" },
  { control: "accelerate", key: "W / ↑", name: "Accelerate", cls: "pad-accel" },
  { control: "brake", key: "S / ↓", name: "Brake", cls: "pad-brake" },
  { control: "turnRight", key: "D / →", name: "Right" },
];

export default function RacingDemo() {
  const lab = getLab();
  const snap = useSyncExternalStore(lab.subscribe, lab.getSnapshot);
  const mainRef = useRef<HTMLCanvasElement>(null);
  const miniRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    lab.attach(mainRef.current!, miniRef.current);
    return () => lab.detach();
  }, [lab]);

  return (
    <div className="racing">
      <div className="racing-views" role="tablist" aria-label="Lab views">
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
          <SetupPanel lab={lab} snap={snap} />
          {snap.view === "drive" && <DrivePanel lab={lab} snap={snap} />}
          {snap.view === "train" && <TrainPanel lab={lab} snap={snap} />}
          {snap.view === "brain" && <BrainPanel lab={lab} snap={snap} />}
        </aside>

        <div className="demo-main">
          <Telemetry snap={snap} />
          <section className="panel racing-stage" hidden={snap.view === "brain"} aria-label="Race track">
            <div className="canvas-frame">
              <canvas ref={mainRef} width={1100} height={720} aria-label={`Top-down view of ${snap.trackName}`} />
              {snap.waitingForLaunch && !snap.result && (
                <div className="launch-banner">
                  Press <kbd>W</kbd> or <kbd>↑</kbd> (or the Accelerate pad) to launch
                </div>
              )}
              {snap.result && snap.view === "drive" && <ResultCard lab={lab} snap={snap} />}
            </div>
            {snap.view === "drive" && <Pads lab={lab} snap={snap} className="pads-below" />}
          </section>
          {snap.view === "train" && <TrainAnalytics lab={lab} snap={snap} />}
          <BrainView snap={snap} miniRef={miniRef} />
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ panels --
function SetupPanel({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  return (
    <div className="panel controls-card">
      <label className="field">
        <span>Circuit</span>
        <select value={snap.trackId} onChange={(e) => lab.setTrack(e.target.value as TrackId)}>
          {TRACKS.map((t) => (
            <option key={t.id} value={t.id}>
              {t.label}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Race</span>
        <select value={snap.mode} onChange={(e) => lab.setMode(e.target.value as RaceMode)}>
          {MODES.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
      </label>
      <p className="hint">{snap.trackHint}</p>
      {snap.view !== "brain" && (
        <label className="check-row">
          <input type="checkbox" checked={snap.showSensors} onChange={(e) => lab.setSensors(e.target.checked)} />
          <span>
            Show the 9 wall-sensor rays{snap.view === "drive" && <> (<kbd>V</kbd>)</>}
          </span>
        </label>
      )}
      <button type="button" className="btn" onClick={() => lab.restart()}>
        Restart run{snap.view === "drive" && " (R)"}
      </button>
    </div>
  );
}

function DrivePanel({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  return (
    <div className="panel controls-card">
      <h3>Drive it yourself</h3>
      <p className="hint">
        Brake before the corners: touching a wall with any corner of the car ends the run. Can you beat the AI's{" "}
        <b>6.293 s</b> on the Grand Prix Circuit?
      </p>
      <Pads lab={lab} snap={snap} className="pads-side" />
    </div>
  );
}

/** Touch / click pads. Shown beside the track on wide screens and right under it on phones. */
function Pads({ lab, snap, className }: { lab: RacingLab; snap: LabSnapshot; className: string }) {
  const press = (control: keyof Controls, down: boolean) => (e: ReactPointerEvent) => {
    if (down) {
      e.preventDefault();
      (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    }
    lab.setPad(control, down);
  };
  return (
    <div className={`control-pads ${className}`} aria-label="Driving pads">
        {PADS.map((p) => (
          <button
            key={p.control}
            type="button"
            className={`control-pad${p.cls ? ` ${p.cls}` : ""}${snap.pads[p.control] ? " is-active" : ""}`}
            onPointerDown={press(p.control, true)}
            onPointerUp={press(p.control, false)}
            onPointerCancel={press(p.control, false)}
            onLostPointerCapture={() => lab.setPad(p.control, false)}
          >
            <span className="pad-key">{p.key}</span>
            <span className="pad-name">{p.name}</span>
          </button>
        ))}
    </div>
  );
}

function TrainPanel({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  const running = snap.training && !snap.stepping;
  return (
    <div className="panel controls-card">
      <h3>Train the network</h3>
      <p className="hint">
        <code>23 → 16 → 8 → 2</code> network, 538 weights, evolved by sep-CMA-ES with {POPULATION} cars per generation.
        See <Link to="/m/07/how-it-works">Module 07</Link>.
      </p>
      <label className="field">
        <span>Speed</span>
        <select value={snap.speed} onChange={(e) => lab.setSpeed(e.target.value as TrainSpeed)}>
          <option value="4x">Watch all 48 cars (4× speed)</option>
          <option value="1x">Watch all 48 cars (real time)</option>
          <option value="turbo">Turbo (background, no drawing)</option>
        </select>
      </label>
      <label className="check-row">
        <input type="checkbox" checked={snap.showRacingLine} onChange={(e) => lab.setRacingLine(e.target.checked)} />
        <span>Show the best car's racing line</span>
      </label>
      <button type="button" className={`btn ${running ? "pause" : "primary"}`} onClick={() => lab.toggleTraining()}>
        {running ? "⏸ Pause training" : snap.history.length ? "▶ Resume training" : "▶ Train"}
      </button>
      <div className="btn-grid-2">
        <button type="button" className="btn" disabled={snap.stepping} onClick={() => lab.stepOne()}>
          +1 generation
        </button>
        <button type="button" className="btn" disabled={!snap.history.length} onClick={() => lab.replayChampion()}>
          Champion ▶
        </button>
      </div>
      <button type="button" className="btn" onClick={() => lab.resetAi()}>
        Reset AI (new random seed)
      </button>
      <div className="line-legend" aria-label="Racing line colours">
        <span><i className="sw sw-accel" />accelerate</span>
        <span><i className="sw sw-coast" />coast</span>
        <span><i className="sw sw-brake" />brake</span>
        <span><i className="sw sw-prev" />previous record</span>
      </div>
    </div>
  );
}

function BrainPanel({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  const busy = snap.quickTrainLeft > 0;
  return (
    <div className="panel controls-card">
      <h3>Look inside</h3>
      <p className="hint">
        The car on the left is driven by the network on the right, with real numbers from the engine every frame.
        Click a neuron to see its weighted sum.
      </p>
      <span className="badge done mono">{snap.brainLabel}</span>
      <button type="button" className="btn primary" disabled={busy} onClick={() => lab.quickTrain()}>
        {busy
          ? `Training (${QUICK_TRAIN_ITERATIONS - snap.quickTrainLeft}/${QUICK_TRAIN_ITERATIONS})…`
          : snap.history.length
            ? `Train ${QUICK_TRAIN_ITERATIONS} more generations`
            : `Quick-train ${QUICK_TRAIN_ITERATIONS} generations`}
      </button>
      <button type="button" className="btn" aria-pressed={snap.frozen} onClick={() => lab.toggleFreeze()}>
        {snap.frozen ? "▶ Resume live" : "⏸ Freeze frame"}
      </button>
    </div>
  );
}

// --------------------------------------------------------------- telemetry --
function Telemetry({ snap }: { snap: LabSnapshot }) {
  const latest = snap.history[snap.history.length - 1];
  return (
    <section className="panel telemetry" aria-label="Telemetry">
      <div className="telemetry-top">
        <span className={`tag ${snap.badge.tone}`}>{snap.badge.text}</span>
        <span className="telemetry-stage">{snap.stage}</span>
      </div>
      <div className="telemetry-strip">
        <Stat label="Lap" value={formatSeconds(snap.lapMs)} />
        <Stat label="Total" value={formatSeconds(snap.totalMs)} />
        <Stat label={snap.mode === "endless" ? "Best lap" : "Best finish"} value={formatSeconds(snap.bestMs)} accent />
        <Stat label="Speed" value={`${snap.speedKmh} km/h`} />
        <Stat label="Progress" value={snap.progress} />
        <Stat label="Tyres" value={snap.traction} tone={snap.traction === "GRIP" ? "up" : snap.traction === "DRIFT" ? "warn" : "down"} />
      </div>
      {snap.view === "train" && (
        <div className="telemetry-kpis">
          <span>
            Generation <b>{snap.iteration}</b>
          </span>
          <span>
            Champion{" "}
            <b>
              {latest
                ? latest.allTimeBestTimeMs !== null
                  ? formatSeconds(latest.allTimeBestTimeMs)
                  : `${Math.max(...snap.history.map((h) => h.bestProgressPct)).toFixed(1)}% of the lap`
                : "--"}
            </b>
          </span>
          {latest?.firstSolvedIteration != null && (
            <span>
              First finish <b>gen {latest.firstSolvedIteration}</b>
            </span>
          )}
          <span>
            Finished last gen <b>{latest ? `${latest.solvedCount}/${latest.populationSize}` : `0/${POPULATION}`}</b>
          </span>
          <span>
            σ <b>{latest ? latest.sigma.toFixed(3) : "--"}</b>
          </span>
        </div>
      )}
    </section>
  );
}

function Stat({ label, value, accent, tone }: { label: string; value: string; accent?: boolean; tone?: string }) {
  return (
    <div className="tel-item">
      <span className="tel-label">{label}</span>
      <span className={`tel-val mono${accent ? " tel-accent" : ""}${tone ? ` ${tone}` : ""}`}>{value}</span>
    </div>
  );
}

function ResultCard({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  const r = snap.result!;
  const finished = r.kind === "finished";
  return (
    <div className="result-card" role="status">
      <span className={`tag ${finished ? "ok" : "bad"}`}>{finished ? (r.isNewRecord ? "NEW RECORD ★" : "FINISHED") : "CRASHED"}</span>
      <h3>{finished ? `${formatSeconds(r.timeMs)}` : `Crashed at ${r.progressPct.toFixed(1)}% of the race`}</h3>
      <p>
        {finished
          ? r.targetLaps === 1
            ? "One clean lap."
            : `All ${r.targetLaps} laps, cleanly.`
          : r.mode === "endless"
            ? `${r.completedLaps} ${r.completedLaps === 1 ? "lap" : "laps"} completed. Brake earlier for the corners.`
            : "Keep all four wheels inside the curbs: brake before the corner, not in it."}
      </p>
      <p className="result-best">Your best here: {formatSeconds(snap.bestMs)}</p>
      <button type="button" className="btn primary" onClick={() => lab.restart()}>
        Try again (R)
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- training --
function TrainAnalytics({ lab, snap }: { lab: RacingLab; snap: LabSnapshot }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chartRef = useRef<IterationChart | null>(null);
  const dark = useDark();

  useEffect(() => {
    const chart = new IterationChart(canvasRef.current!, (i) => lab.replayIteration(i));
    chartRef.current = chart;
    const ro = new ResizeObserver(() => chart.render());
    ro.observe(canvasRef.current!);
    return () => {
      ro.disconnect();
      chart.destroy();
    };
  }, [lab]);

  useEffect(() => {
    chartRef.current?.setData(snap.history, snap.selectedIteration);
  }, [snap.history, snap.selectedIteration, dark]);

  const rows = [...snap.history].reverse();
  return (
    <div className="grid-2">
      <section className="panel">
        <h3>Progress per generation</h3>
        <p className="hint">
          Before any car finishes: how far the best car got (median dashed). After: its lap time. Gold = new record.
          Click a dot to replay that generation.
        </p>
        <div className="racing-chart">
          <canvas ref={canvasRef} aria-label="Best car per generation" />
        </div>
      </section>
      <section className="panel">
        <h3>Generations</h3>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Generation history">
          <table className="wtable gen-table">
            <thead>
              <tr>
                <th>gen</th>
                <th>best car</th>
                <th className="num">time / progress</th>
                <th className="num">finished</th>
                <th className="num">σ</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {!rows.length && (
                <tr>
                  <td colSpan={6} className="muted-cell">
                    No generations yet. Press Train or +1 generation.
                  </td>
                </tr>
              )}
              {rows.map((s) => (
                <tr key={s.iteration} className={s.iteration === snap.selectedIteration ? "changed" : ""}>
                  <td>#{s.iteration}</td>
                  <td className={s.solved ? (s.isNewRecord ? "record" : "up") : "down"}>
                    {s.solved ? (s.isNewRecord ? "record ★" : "finished") : s.bestOutcome}
                  </td>
                  <td className="num">{s.solved ? formatSeconds(s.bestTimeMs) : `${s.bestProgressPct.toFixed(1)}%`}</td>
                  <td className="num">
                    {s.solvedCount}/{s.populationSize}
                  </td>
                  <td className="num">{s.sigma.toFixed(3)}</td>
                  <td className="num">
                    <button type="button" className="row-btn" onClick={() => lab.replayIteration(s.iteration)}>
                      Watch
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

// ------------------------------------------------------------------- brain --
function BrainView({ snap, miniRef }: { snap: LabSnapshot; miniRef: RefObject<HTMLCanvasElement> }) {
  const netRef = useRef<HTMLCanvasElement>(null);
  const layout = useRef<{ boxes: NodeBox[]; w: number; h: number } | null>(null);
  const [selected, setSelected] = useState<NodeRef>({ layer: 3, index: 0 });
  const dark = useDark();
  const trace = snap.trace;
  const visible = snap.view === "brain";

  useEffect(() => {
    if (visible && trace && netRef.current) layout.current = drawNetwork(netRef.current, trace, selected);
  }, [visible, trace, selected, dark]);

  const math = trace ? neuronMath(trace, selected) : null;
  const meta = FEATURE_METADATA as readonly FeatureMeta[];
  return (
    <div className="brain" hidden={!visible}>
      <section className="panel brain-left">
        <div className="mini-stage">
          <canvas ref={miniRef} width={1100} height={720} aria-label="The car the network is driving" />
        </div>
        <h3>1 · What the car senses: 23 inputs</h3>
        <p className="hint">Each scaled to −1…+1. Hover a row for its formula.</p>
        <div className="feat-list">
          {meta.map((m, i) => {
            const v = Math.max(-1, Math.min(1, trace?.features[i] ?? 0));
            const mag = Math.abs(v) * 50;
            return (
              <div key={m.index} className="feat-row" title={`${m.description} · ${m.formula}`}>
                <span className="feat-idx mono">x[{String(m.index).padStart(2, "0")}]</span>
                <span className="feat-code mono" style={{ color: `var(${GROUP_TOKEN[m.group]})` }}>
                  {m.code}
                </span>
                <span className="feat-bar">
                  <i className={v < 0 ? "neg" : ""} style={{ left: `${v >= 0 ? 50 : 50 - mag}%`, width: `${mag}%` }} />
                </span>
                <span className="feat-val mono">{(v >= 0 ? "+" : "") + v.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
      </section>
      <section className="panel brain-right">
        <h3>
          2 · The network: <code>23 → 16 → 8 → 2</code>, 538 weights
        </h3>
        <canvas
          ref={netRef}
          className="net-canvas"
          aria-label="The network's weights and activations; click a neuron"
          onClick={(e) => {
            const hit = hitNode(e, netRef.current!, layout.current);
            if (hit) setSelected({ layer: hit.layer, index: hit.index });
          }}
        />
        <p className="hint">Blue = positive weight, red = negative, thicker = bigger. Gold ring = selected neuron.</p>
        {math && (
          <div className="neuron-math inspector">
            <div className="sec">{math.title}</div>
            <div className="line">
              z = Σ w·in + b = {fmt(math.z - math.bias, 3)} + ({fmt(math.bias, 3)}) = {fmt(math.z, 3)} → tanh(z) ={" "}
              <b>{fmt(math.activation, 3)}</b>
            </div>
            <div className="sec">largest terms</div>
            {math.terms.map((t) => (
              <div key={t.name} className="term">
                <span>{t.name}</span>
                <span className={t.product >= 0 ? "up" : "down"}>
                  {fmt(t.w)} × {fmt(t.input)} = {fmt(t.product, 3)}
                </span>
              </div>
            ))}
          </div>
        )}
        <h3>3 · From two outputs to four switches</h3>
        {trace && (
          <div className="gauges">
            <Gauge
              label="pedal"
              value={trace.controls.rawLong}
              zones={[-0.2, 0.1]}
              decision={trace.controls.brake ? "BRAKE" : trace.controls.accelerate ? "ACCELERATE" : "COAST"}
              tone={trace.controls.brake ? "bad" : trace.controls.accelerate ? "ok" : "info"}
            />
            <Gauge
              label="steering"
              value={trace.controls.rawSteer}
              zones={[-0.12, 0.12]}
              decision={trace.controls.turnLeft ? "LEFT" : trace.controls.turnRight ? "RIGHT" : "STRAIGHT"}
              tone="info"
            />
          </div>
        )}
        <p className="hint">
          The shaded band is the deadzone. See <Link to="/practical/p1/how-it-works#3-the-network-and-the-pedals-mlpjs">How it works §3</Link>.
        </p>
      </section>
    </div>
  );
}

function Gauge({ label, value, zones, decision, tone }: { label: string; value: number; zones: [number, number]; decision: string; tone: string }) {
  const pos = (v: number) => `${((Math.max(-1, Math.min(1, v)) + 1) / 2) * 100}%`;
  return (
    <div className="gauge">
      <div className="gauge-head">
        <span className="mono">
          {label} = {fmt(value, 3)}
        </span>
        <span className={`tag ${tone}`}>{decision}</span>
      </div>
      <div className="gauge-track">
        <span className="gauge-dead" style={{ left: pos(zones[0]), width: `${((zones[1] - zones[0]) / 2) * 100}%` }} />
        <span className="gauge-needle" style={{ left: pos(value) }} />
      </div>
      <div className="gauge-scale mono">
        <span>−1</span>
        <span>{zones[0]}</span>
        <span>{zones[1] > 0 ? `+${zones[1]}` : zones[1]}</span>
        <span>+1</span>
      </div>
    </div>
  );
}

const fmt = (v: number, digits = 2) => `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
