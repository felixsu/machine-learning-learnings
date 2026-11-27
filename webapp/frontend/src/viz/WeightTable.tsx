import { fmt, sfmt } from "../lib/format";

export interface WeightRow {
  name: string;
  color?: string;
  before: number;
  after: number;
}

/** Every weight before and after the current iteration, with the change highlighted. */
export default function WeightTable({ rows, maxRows }: { rows: WeightRow[]; maxRows?: number }) {
  const changedCount = rows.filter((r) => Math.abs(r.after - r.before) > 1e-12).length;
  const shown = maxRows ? rows.slice(0, maxRows) : rows;
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="wtable">
        <thead>
          <tr>
            <th>weight</th>
            <th className="num">before</th>
            <th className="num">change</th>
            <th className="num">after</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((r) => {
            const d = r.after - r.before;
            const changed = Math.abs(d) > 1e-12;
            return (
              <tr key={r.name} className={changed ? "changed" : ""}>
                <td>
                  {r.color && <span className="swatch" style={{ background: r.color }} />}
                  {r.name}
                </td>
                <td className="num">{fmt(r.before)}</td>
                <td className={`num ${changed ? (d > 0 ? "up" : "down") : ""}`}>{changed ? `${d > 0 ? "▲" : "▼"} ${sfmt(d)}` : "·"}</td>
                <td className="num">{fmt(r.after)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="hint" style={{ margin: "6px 0 0" }}>
        {changedCount === 0 ? "No weight changed in this step." : `${changedCount} of ${rows.length} weights changed in this step.`}
      </p>
    </div>
  );
}
