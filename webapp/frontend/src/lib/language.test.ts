import { describe, expect, it } from "vitest";
import {
  cosineBetween,
  findNearestNeighbors,
  solveAnalogyClient,
  type DecodedEmbeddingSpace,
} from "./embeddings";
import rnnFixture from "./__fixtures__/rnn_forward.json";
import { docDir, resolveLink } from "./links";
import { sampleSequenceClient, softmaxTemp, traceSequence, type DecodedRnnModel } from "./rnn";

const f64 = (rows: number[] | number[][]) => Float64Array.from((rows as number[][]).flat());

function expectRows(got: (Float64Array | undefined)[], want: number[][]) {
  expect(got).toHaveLength(want.length);
  want.forEach((row, t) => row.forEach((v, j) => expect(got[t]![j]).toBeCloseTo(v, 12)));
}

describe("forward pass matches lesson 06a rnn.py", () => {
  const { vocab, text, hidden } = rnnFixture;

  it("matches SimpleRNN hidden states, logits and softmax to 12 decimals", () => {
    const r = rnnFixture.rnn;
    const model: DecodedRnnModel = {
      arch: "rnn",
      vocabSize: vocab.length,
      hidden,
      W_xh: f64(r.W_xh),
      W_hh: f64(r.W_hh),
      b_h: f64(r.b_h),
      W_hy: f64(r.W_hy),
      b_y: f64(r.b_y),
    };
    const steps = traceSequence(model, vocab, text);
    expectRows(steps.map((s) => s.h), r.h);
    expectRows(steps.map((s) => s.logits), r.logits);
    expectRows(steps.map((s) => softmaxTemp(s.logits, 1.0)), r.probs);
  });

  it("matches CharLSTM gates, cell belt, hidden states, logits and softmax to 12 decimals", () => {
    const l = rnnFixture.lstm;
    const model: DecodedRnnModel = {
      arch: "lstm",
      vocabSize: vocab.length,
      hidden,
      W_x: f64(l.W_x),
      W_h: f64(l.W_h),
      b_gates: f64(l.b_gates),
      W_hy: f64(l.W_hy),
      b_y: f64(l.b_y),
    };
    const steps = traceSequence(model, vocab, text);
    expectRows(steps.map((s) => s.f), l.f);
    expectRows(steps.map((s) => s.i), l.i);
    expectRows(steps.map((s) => s.g), l.g);
    expectRows(steps.map((s) => s.o), l.o);
    expectRows(steps.map((s) => s.c), l.c);
    expectRows(steps.map((s) => s.h), l.h);
    expectRows(steps.map((s) => s.logits), l.logits);
    expectRows(steps.map((s) => softmaxTemp(s.logits, 1.0)), l.probs);
  });
});

const langModules = [
  { id: "03", folder: "03-multiclass-softmax-1989" },
  { id: "06a", folder: "06a-recurrent-networks-1997" },
  { id: "06b", folder: "06b-word-embeddings-2013" },
  { id: "06c", folder: "06c-transformer-2017" },
];

describe("recurrent forward pass and sampler (06a)", () => {
  it("runs CharLSTM gates and produces normalised next-char probabilities", () => {
    const vocab = ["A", "l", "i", "c", "e"];
    const V = vocab.length;
    const H = 2;
    const model: DecodedRnnModel = {
      arch: "lstm",
      vocabSize: V,
      hidden: H,
      W_x: new Float64Array(V * 4 * H).fill(0.1),
      W_h: new Float64Array(H * 4 * H).fill(-0.05),
      b_gates: Float64Array.from([2, 2, 0, 0, 0.2, -0.2, 0.5, 0.5]),
      W_hy: new Float64Array(H * V).fill(0.25),
      b_y: Float64Array.from([0, 0.4, -0.1, 0.2, 0.8]),
    };

    const steps = traceSequence(model, vocab, "Alic");
    expect(steps).toHaveLength(4);
    for (const st of steps) {
      expect(st.f).toBeDefined();
      expect(st.f![0]).toBeGreaterThan(0.8); // forget bias +2 keeps gate open
      const probs = softmaxTemp(st.logits, 0.75);
      const sum = Array.from(probs).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 12);
    }

    const s1 = sampleSequenceClient(model, vocab, "A", 12, 0.7, 99);
    const s2 = sampleSequenceClient(model, vocab, "A", 12, 0.7, 99);
    expect(s1).toBe(s2);
    expect(s1.length).toBe(13);
  });
});

describe("embedding cosine similarity and parallelogram analogies (06b)", () => {
  it("recovers queen from king - man + woman on exact unit parallelogram", () => {
    // 4D toy space: [human, royal, female, male]
    const rawRows = [
      [1, 0, 0, 1], // 0: man
      [1, 1, 0, 1], // 1: king
      [1, 0, 1, 0], // 2: woman
      [1, 1, 1, 0], // 3: queen
      [0, 0, 0, 0.2], // 4: bread
    ];
    const words = ["man", "king", "woman", "queen", "bread"];
    const counts = [70, 70, 70, 70, 40];
    const unit = new Float64Array(words.length * 4);
    rawRows.forEach((row, i) => {
      const norm = Math.hypot(...row);
      row.forEach((v, d) => {
        unit[i * 4 + d] = v / norm;
      });
    });

    const space: DecodedEmbeddingSpace = { vocabSize: 5, dim: 4, unitVectors: unit };
    expect(cosineBetween(space, 1, 3)).toBeGreaterThan(cosineBetween(space, 1, 4));

    // king = [1,1,0,1]/√3: man shares 2 of 3 features (2/√6 ≈ 0.8165), queen 2/3,
    // bread 1/√3, woman 1/√6. The query word itself is excluded.
    const nns = findNearestNeighbors(space, words, counts, 1, 4);
    expect(nns.map((n) => n.word)).toEqual(["man", "queen", "bread", "woman"]);
    expect(nns[0].cosine).toBeCloseTo(2 / Math.sqrt(6), 12);
    expect(nns[1].cosine).toBeCloseTo(2 / 3, 12);

    const ans = solveAnalogyClient(space, words, counts, 0, 1, 2, 2);
    expect(ans[0].word).toBe("queen");
    expect(ans[0].cosine).toBeGreaterThan(0.95);
  });
});

describe("link rewriting for 06a, 06b and 06c", () => {
  it("maps cross-module language links and SVGs cleanly", () => {
    const how06a = docDir("06a-recurrent-networks-1997", "docs/HOW_IT_WORKS.md");
    const how06b = docDir("06b-word-embeddings-2013", "docs/HOW_IT_WORKS.md");

    expect(resolveLink("../rnn.py", how06a, langModules)).toEqual({ kind: "route", to: "/m/06a/code/rnn.py" });
    expect(resolveLink("../word2vec.py", how06b, langModules)).toEqual({ kind: "route", to: "/m/06b/code/word2vec.py" });
    expect(resolveLink("images/vanishing_gradients.svg", how06a, langModules)).toEqual({
      kind: "asset",
      url: "/api/modules/06a/files/docs/images/vanishing_gradients.svg",
    });
    expect(resolveLink("../../06b-word-embeddings-2013/docs/HOW_IT_WORKS.md", how06a, langModules)).toEqual({
      kind: "route",
      to: "/m/06b/how-it-works",
    });

    // 06c links back into 06a and to its own anchors and figures.
    const how06c = docDir("06c-transformer-2017", "docs/HOW_IT_WORKS.md");
    expect(resolveLink("../gpt.py", how06c, langModules)).toEqual({ kind: "route", to: "/m/06c/code/gpt.py" });
    expect(resolveLink("images/long_range.svg", how06c, langModules)).toEqual({
      kind: "asset",
      url: "/api/modules/06c/files/docs/images/long_range.svg",
    });
    expect(resolveLink("../../06a-recurrent-networks-1997/docs/HOW_IT_WORKS.md", how06c, langModules)).toEqual({
      kind: "route",
      to: "/m/06a/how-it-works",
    });
    expect(resolveLink("HOW_IT_WORKS.md#10-the-long-range-bracket-test", docDir("06c-transformer-2017", "docs/HISTORY.md"), langModules)).toEqual({
      kind: "route",
      to: "/m/06c/how-it-works#10-the-long-range-bracket-test",
    });
  });
});
