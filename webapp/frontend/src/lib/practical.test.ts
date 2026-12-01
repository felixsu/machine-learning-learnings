import { describe, expect, it } from "vitest";
import type { Curriculum } from "../api";
import { SeparableCmaTrainer } from "../demos/racing/engine";
import { docDir, resolveLink } from "./links";
import { builtOnModules, displayId, itemBase, linkTargets, practicalsUsing } from "./relations";

// Loaded through Vite (like math.test.ts loads the docs), so `tsc` in the Docker
// build, whose context has no curriculum.json, never needs to resolve it.
const curriculum = Object.values(
  import.meta.glob("../../../../curriculum.json", { eager: true, import: "default" }),
)[0] as Curriculum;
const targets = linkTargets(curriculum);
const p1 = curriculum.practicals!.find((p) => p.id === "p1")!;

describe("practical examples in the curriculum", () => {
  it("lists P1 with the modules it builds on, all of which exist", () => {
    expect(builtOnModules(curriculum, p1).map((m) => m.id)).toEqual(["01", "02", "03", "07"]);
    expect(p1.builtOn.every((b) => b.why.length > 20)).toBe(true);
  });

  it("links each module back to the practical examples that use it", () => {
    expect(practicalsUsing(curriculum, "07").map((p) => p.id)).toEqual(["p1"]);
    expect(practicalsUsing(curriculum, "02").map((p) => p.id)).toEqual(["p1"]);
    expect(practicalsUsing(curriculum, "05")).toEqual([]);
  });

  it("routes practicals under /practical and shows their ids in capitals", () => {
    expect(itemBase("practical", "p1")).toBe("/practical/p1");
    expect(itemBase("module", "07")).toBe("/m/07");
    expect(displayId("p1")).toBe("P1");
  });
});

describe("links between module and practical docs", () => {
  const p1How = docDir(p1.folder, "docs/HOW_IT_WORKS.md");
  const m07How = docDir("07-evolution-strategies-2001", "docs/HOW_IT_WORKS.md");

  it("resolves a module doc's link to a practical example's page", () => {
    expect(resolveLink("../../practical/p1-racing-neuroevolution/docs/HOW_IT_WORKS.md", m07How, targets)).toEqual({
      kind: "route",
      to: "/practical/p1/how-it-works",
    });
    expect(resolveLink("../../practical/p1-racing-neuroevolution/README.md", m07How, targets)).toEqual({
      kind: "route",
      to: "/practical/p1/overview",
    });
  });

  it("resolves a practical doc's links to modules and to its own JavaScript", () => {
    expect(resolveLink("../../../07-evolution-strategies-2001/docs/HOW_IT_WORKS.md#12-exercises", p1How, targets)).toEqual({
      kind: "route",
      to: "/m/07/how-it-works#12-exercises",
    });
    expect(resolveLink("engine/ai/trainer.js", docDir(p1.folder, "README.md"), targets)).toEqual({
      kind: "route",
      to: "/practical/p1/code/engine/ai/trainer.js",
    });
  });
});

describe("the web app runs the practical example's own engine", () => {
  it("reproduces generation 1 of `npm run train` (docs: 17.2%, 0/48 finished)", () => {
    const trainer = new SeparableCmaTrainer({ trackId: "circuit", mode: "1-lap", populationSize: 48, seed: 20261128 });
    const summary = trainer.runIteration();
    expect(summary.solved).toBe(false);
    expect(summary.bestProgressPct.toFixed(1)).toBe("17.2");
    expect(summary.solvedCount).toBe(0);
    expect(summary.sigma.toFixed(3)).toBe("0.280");
  });
});
