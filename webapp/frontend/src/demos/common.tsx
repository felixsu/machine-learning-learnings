import { useContext, type ReactNode } from "react";
import { PretrainedContext } from "../lib/hooks";

/** Left-hand controls panel shared by the demos. */
export function ControlsPanel({
  title,
  hint,
  children,
  onTrain,
  loading,
  error,
}: {
  title: string;
  hint: ReactNode;
  children: ReactNode;
  onTrain: () => void;
  loading: boolean;
  error: string | null;
}) {
  const pretrained = useContext(PretrainedContext);
  return (
    <aside className="controls">
      <form
        className="panel"
        onSubmit={(e) => {
          e.preventDefault();
          onTrain();
        }}
        style={{ display: "grid", gap: 12 }}
      >
        <div>
          <h3>{title}</h3>
          <p className="hint">{hint}</p>
        </div>
        {children}
        {pretrained && (
          <p className="pretrained-note">
            <b>Online version:</b> this lesson shows runs trained in advance ({pretrained.join("; ")}). Training with other settings is
            turned off here; run the app on your own computer to train with any settings.
          </p>
        )}
        <button className="btn primary" type="submit" disabled={loading}>
          {loading ? "Training…" : "Train"}
        </button>
        {error && <p className="error">{error}</p>}
      </form>
    </aside>
  );
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}

export function Panel({ title, hint, children }: { title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <section className="panel">
      <h3>{title}</h3>
      {hint && <p className="hint">{hint}</p>}
      {children}
    </section>
  );
}

export function PointLegend({ classNames, hasTest, extra }: { classNames: string[]; hasTest: boolean; extra?: ReactNode }) {
  return (
    <div className="plane-legend">
      <span>
        <svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="var(--text-primary)" /></svg>
        {classNames[1]}
      </span>
      <span>
        <svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="none" stroke="var(--text-secondary)" strokeWidth="1.4" /></svg>
        {classNames[0]}
      </span>
      {hasTest && (
        <span>
          <svg width="12" height="12"><rect x="1.5" y="1.5" width="9" height="9" fill="none" stroke="var(--text-secondary)" strokeWidth="1.4" /></svg>
          test point (never trained on)
        </span>
      )}
      <span>
        <svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="none" stroke="var(--accent)" strokeWidth="2" /></svg>
        example used in this step
      </span>
      {extra}
    </div>
  );
}

/** Parse a number input; blank means "use the lesson's default". */
export function numOrUndefined(v: string): number | undefined {
  if (v.trim() === "") return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}
