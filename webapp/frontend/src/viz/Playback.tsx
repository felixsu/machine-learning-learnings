import { useCallback, useEffect, useRef, useState } from "react";

/** Timeline position t in [0, total]. t = 0 is "before training". */
export function usePlayback(total: number) {
  const [t, setTRaw] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4); // timeline units per second
  const tRef = useRef(0);

  const setT = useCallback(
    (v: number) => {
      const c = Math.max(0, Math.min(total, Math.round(v)));
      tRef.current = c;
      setTRaw(c);
    },
    [total],
  );

  useEffect(() => {
    setT(0);
    setPlaying(false);
  }, [total, setT]);

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let last = performance.now();
    let carry = 0;
    const tick = (now: number) => {
      carry += ((now - last) / 1000) * speed;
      last = now;
      const whole = Math.floor(carry);
      if (whole > 0) {
        carry -= whole;
        const next = Math.min(total, tRef.current + whole);
        setT(next);
        if (next >= total) {
          setPlaying(false);
          return;
        }
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, speed, total, setT]);

  return { t, setT, playing, setPlaying, speed, setSpeed, total };
}

export type PlaybackState = ReturnType<typeof usePlayback>;

const SPEEDS = [1, 2, 4, 10, 25, 100, 400, 2000];

interface Props {
  pb: PlaybackState;
  /** Size of a "big step" (e.g. one epoch worth of iterations). */
  bigStep: number;
  bigStepLabel: string;
  unit: string;
  describe: (t: number) => React.ReactNode;
}

export default function Playback({ pb, bigStep, bigStepLabel, unit, describe }: Props) {
  const { t, setT, playing, setPlaying, speed, setSpeed, total } = pb;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.tagName === "INPUT" || el.tagName === "SELECT" || el.tagName === "TEXTAREA") return;
      if (e.key === "ArrowRight") setT(t + (e.shiftKey ? bigStep : 1));
      else if (e.key === "ArrowLeft") setT(t - (e.shiftKey ? bigStep : 1));
      else if (e.key === " ") {
        e.preventDefault();
        setPlaying(!playing);
      } else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [t, setT, bigStep, playing, setPlaying]);

  return (
    <div className="panel playback">
      <div className="row">
        <button className="btn" onClick={() => setT(0)} disabled={t === 0} title="Back to the start">
          ⏮
        </button>
        <button className="btn" onClick={() => setT(t - bigStep)} disabled={t === 0} title={`Back ${bigStepLabel}`}>
          −{bigStepLabel.replace(/^1 /, "")}
        </button>
        <button className="btn" onClick={() => setT(t - 1)} disabled={t === 0} title={`Back one ${unit} (←)`}>
          ◀ 1
        </button>
        <button
          className="btn primary"
          onClick={() => {
            if (t >= total) setT(0);
            setPlaying(!playing);
          }}
          title="Play / pause (space)"
        >
          {playing ? "⏸ Pause" : "▶ Play"}
        </button>
        <button className="btn" onClick={() => setT(t + 1)} disabled={t >= total} title={`Forward one ${unit} (→)`}>
          1 ▶
        </button>
        <button className="btn" onClick={() => setT(t + bigStep)} disabled={t >= total} title={`Forward ${bigStepLabel}`}>
          +{bigStepLabel.replace(/^1 /, "")}
        </button>
        <button className="btn" onClick={() => setT(total)} disabled={t >= total} title="Jump to the end">
          ⏭
        </button>
        <label className="where" style={{ marginLeft: "auto" }}>
          speed{" "}
          <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s} {unit}/s
              </option>
            ))}
          </select>
        </label>
      </div>
      <input
        type="range"
        min={0}
        max={total}
        value={t}
        onChange={(e) => setT(Number(e.target.value))}
        aria-label="training progress"
      />
      <div className="where">{describe(t)}</div>
    </div>
  );
}
