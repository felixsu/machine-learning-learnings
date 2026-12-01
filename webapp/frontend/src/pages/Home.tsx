import { useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import { useCurriculum } from "../lib/hooks";
import { slugify } from "../lib/links";
import { builtOnModules, displayId, itemBase } from "../lib/relations";

export default function Home() {
  const curriculum = useCurriculum();
  const { hash } = useLocation();

  // "/#practical" (from the sidebar) jumps to the practical examples once they have rendered.
  useEffect(() => {
    if (!hash || !curriculum) return;
    document.getElementById(decodeURIComponent(hash.slice(1)))?.scrollIntoView();
  }, [hash, curriculum]);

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

      {!!curriculum?.practicals?.length && (
        <section className="practicals" id="practical" aria-labelledby="practical-title">
          <h2 id="practical-title" className="section-title">
            Practical examples
          </h2>
          <p className="section-lead">
            Bigger projects that put several modules to work on one problem. Each one lists the modules it
            builds on.
          </p>
          <ul className="timeline">
            {curriculum.practicals.map((p) => (
              <li key={p.id}>
                <Link className="card practical-card" to={`${itemBase("practical", p.id)}/overview`}>
                  <span className="num">{displayId(p.id)}</span>
                  <div>
                    <h2>{p.title}</h2>
                    <p>{p.summary}</p>
                    <span className="mod-chips" aria-label="Built on modules">
                      {builtOnModules(curriculum, p).map((m) => (
                        <span key={m.id} className="mod-chip" title={m.why}>
                          {m.id} {m.title}
                        </span>
                      ))}
                    </span>
                  </div>
                  <span className="badge done">Try it</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
