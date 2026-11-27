import { Link } from "react-router-dom";
import { useCurriculum } from "../lib/hooks";
import { slugify } from "../lib/links";

export default function Home() {
  const curriculum = useCurriculum();

  return (
    <>
      <section className="hero">
        <h1>How machine learning was invented</h1>
        <p>
          Rebuild the breakthroughs one at a time, from Rosenblatt's 1958 perceptron to the Transformer. Each
          module tells the story, explains how it works, and lets you watch a model learn, one weight update at
          a time.
        </p>
      </section>
      <ol className="timeline">
        {curriculum?.modules.map((m) => {
          const body = (
            <>
              <span className="num">{m.id}</span>
              <div>
                <h2>{m.title}</h2>
                <span className="year">{m.year}</span>
                <p>{m.summary}</p>
              </div>
              <span className={`badge ${m.status}`}>{m.status === "done" ? "Ready" : "Planned"}</span>
            </>
          );
          return (
            <li key={m.id}>
              {m.status === "done" ? (
                <Link className="card" to={`/m/${m.id}/overview`}>
                  {body}
                </Link>
              ) : (
                <Link className="card planned" to={`/plan#${slugify(m.planSection ?? "")}`}>
                  {body}
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </>
  );
}
