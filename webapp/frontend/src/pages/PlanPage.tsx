import { api } from "../api";
import Markdown from "../components/Markdown";
import { useAsync } from "../lib/hooks";

export default function PlanPage() {
  const plan = useAsync(() => api.plan(), []);
  return (
    <div className="page-body">
      {plan.loading && <p className="status-line">Loading…</p>}
      {plan.error && <p className="error">{plan.error}</p>}
      {plan.data && <Markdown markdown={plan.data.markdown} baseDir="" />}
    </div>
  );
}
