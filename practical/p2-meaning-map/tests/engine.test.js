import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Vocabulary, tokenize } from "../engine/corpus.js";
import { PRESETS, coloredWords, optionsForText } from "../engine/presets.js";
import { LiveProjection, alignRotation } from "../engine/projection.js";
import { createRng } from "../engine/random.js";
import { analogy, averageCosine, cosine, groupScore, nearestNeighbours, unitVectors } from "../engine/similarity.js";
import { SkipGram, Word2VecTrainer } from "../engine/word2vec.js";

const corpus = (name) => readFileSync(new URL(`../corpora/${PRESETS[name].file}`, import.meta.url), "utf8");

test("tokenizes like Lesson 06b and builds the same vocabularies", () => {
  assert.deepEqual(tokenize("Alice's tea-party! 'Off with his HEAD'"), ["alice", "s", "tea", "party", "off", "with", "his", "head"]);
  const royal = Vocabulary.fromTokens(tokenize(corpus("royal")), PRESETS.royal.options);
  const alice = Vocabulary.fromTokens(tokenize(corpus("alice")), PRESETS.alice.options);
  assert.equal(royal.size, 136); // 06b: "136 unique"
  assert.equal(alice.size, 596); // 06b: "all 596 vectors"
  assert.equal(alice.words[0], "the");
});

test("noise words are drawn in proportion to count^0.75", () => {
  const vocab = new Vocabulary(["a", "b", "c"], [81, 16, 1]); // ^0.75 → 27, 8, 1
  const rng = createRng(5);
  const hits = [0, 0, 0];
  for (let i = 0; i < 36_000; i++) hits[vocab.sampleNoise(rng)]++;
  assert.ok(Math.abs(hits[0] / 36_000 - 27 / 36) < 0.01);
  assert.ok(Math.abs(hits[1] / 36_000 - 8 / 36) < 0.01);
  assert.ok(Math.abs(hits[2] / 36_000 - 1 / 36) < 0.005);
});

test("one SGD step moves every vector down the slope of the loss (finite-difference check)", () => {
  const model = new SkipGram(12, 6, 3);
  const [c, pos, negs] = [2, 5, [1, 4, 8, 10]];
  const lossAt = () => model.inspect(c, pos, negs).loss;
  const numeric = (W, i) =>
    Array.from({ length: 6 }, (_, d) => {
      const k = i * 6 + d;
      const orig = W[k];
      W[k] = orig + 1e-6;
      const up = lossAt();
      W[k] = orig - 1e-6;
      const down = lossAt();
      W[k] = orig;
      return (up - down) / 2e-6;
    });
  const expected = [numeric(model.Win, c), numeric(model.Wout, pos), ...negs.map((n) => numeric(model.Wout, n))];
  const before = [model.Win.slice(c * 6, c * 6 + 6), model.Wout.slice(pos * 6, pos * 6 + 6), ...negs.map((n) => model.Wout.slice(n * 6, n * 6 + 6))];
  const lr = 1e-7;
  model.trainPair(c, pos, Int32Array.from(negs), lr);
  const after = [model.Win.slice(c * 6, c * 6 + 6), model.Wout.slice(pos * 6, pos * 6 + 6), ...negs.map((n) => model.Wout.slice(n * 6, n * 6 + 6))];
  let maxDiff = 0;
  after.forEach((row, r) => row.forEach((x, d) => (maxDiff = Math.max(maxDiff, Math.abs(-(x - before[r][d]) / lr - expected[r][d])))));
  assert.ok(maxDiff < 1e-4, `max difference ${maxDiff}`);
});

test("the same seed trains exactly the same vectors", () => {
  const text = corpus("royal");
  const a = new Word2VecTrainer(text, { ...PRESETS.royal.options, epochs: 2 });
  const b = new Word2VecTrainer(text, { ...PRESETS.royal.options, epochs: 2 });
  a.trainEpochs();
  b.trainPairs(12_345);
  b.trainEpochs();
  assert.deepEqual(a.model.Win, b.model.Win);
  assert.deepEqual(a.history, b.history);
});

test("royal stories: reproduces the README's run (seed 1, D = 24)", () => {
  const t = new Word2VecTrainer(corpus("royal"), PRESETS.royal.options);
  t.trainEpochs(1);
  assert.equal(t.history[0].pairs, 34_248);
  assert.equal(t.history[0].loss.toFixed(4), "2.5804");
  t.trainEpochs();
  assert.equal(t.history.length, 30);
  assert.equal(t.history[29].loss.toFixed(4), "1.7892");
  const { vocab, model } = t;
  const unit = unitVectors(model.Win, vocab.size, 24);
  const nn = nearestNeighbours(unit, vocab.size, 24, vocab.id("king"), 1)[0];
  assert.equal(vocab.words[nn.id], "queen");
  assert.equal(nn.cos.toFixed(2), "0.98");
  const [best] = analogy(unit, vocab.size, 24, vocab.id("man"), vocab.id("king"), vocab.id("woman"), 1);
  assert.equal(vocab.words[best.id], "queen");
  const { ids, groups } = coloredWords(PRESETS.royal, vocab);
  assert.equal(groupScore(ids, groups, (i, j) => cosine(unit, 24, i, j)).right, 28);
});

test("a slow-motion step shows the real sentence and lowers that example's loss", () => {
  const t = new Word2VecTrainer(corpus("royal"), PRESETS.royal.options);
  const king = t.vocab.id("king");
  const s = t.stepDetailed({ centerWord: king });
  assert.equal(s.center, king);
  assert.equal(s.skipped, 91);
  assert.deepEqual(s.sentence.filter((w) => w.role !== "other").map((w) => w.word).sort(), ["king", "was"]);
  assert.equal(s.before.rows.length, 6);
  assert.ok(s.after.loss < s.before.loss);
  assert.equal(t.pairsTrained, 92);
});

test("average cosine matches the slow way", () => {
  const rng = createRng(9);
  const W = Float64Array.from({ length: 7 * 4 }, () => rng.normal() + 0.3);
  const unit = unitVectors(W, 7, 4);
  let sum = 0;
  let n = 0;
  for (let i = 0; i < 7; i++) for (let j = i + 1; j < 7; j++) (sum += cosine(unit, 4, i, j)), n++;
  assert.ok(Math.abs(averageCosine(unit, 7, 4) - sum / n) < 1e-12);
});

test("the live map undoes a turn or a mirror between frames", () => {
  const P = Float64Array.from([1, 0, 0, 2, -1, -1, 3, 1]);
  for (const [r00, r01, r10, r11] of [
    [Math.cos(1), -Math.sin(1), Math.sin(1), Math.cos(1)],
    [1, 0, 0, -1],
  ]) {
    // Y = P · Rᵀ, so the best R to apply to Y is R itself.
    const Y = new Float64Array(8);
    for (let i = 0; i < 4; i++) {
      Y[2 * i] = P[2 * i] * r00 + P[2 * i + 1] * r01;
      Y[2 * i + 1] = P[2 * i] * r10 + P[2 * i + 1] * r11;
    }
    const [a, b, c, d] = alignRotation(Y, P, 4);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(Y[2 * i] * a + Y[2 * i + 1] * c - P[2 * i]) < 1e-9);
      assert.ok(Math.abs(Y[2 * i] * b + Y[2 * i + 1] * d - P[2 * i + 1]) < 1e-9);
    }
  }
  const W = Float64Array.from([1, 2, 3, 4, 5, 6]);
  assert.deepEqual(Array.from(new LiveProjection().project(W, 3, 2)), [1, 2, 3, 4, 5, 6]); // D = 2: the vectors themselves
});

test("settings for a pasted text scale with its length", () => {
  assert.deepEqual(optionsForText(5_000), { minCount: 2, maxVocab: 1200, epochs: 40, learningRate: 0.05, dynamicWindow: true, subsample: 0 });
  assert.equal(optionsForText(27_000).epochs, 9);
  assert.equal(optionsForText(200_000).minCount, 8);
});
