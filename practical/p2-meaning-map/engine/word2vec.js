// Skip-Gram with Negative Sampling (word2vec, Mikolov et al. 2013), the same
// algorithm as Lesson 06b's word2vec.py, written so it can train a little at a
// time: the browser calls `trainPairs(n)` once per animation frame and redraws
// the map in between.
//
// One difference from 06b: 06b updates 128 pairs at once with NumPy. Here every
// pair updates the vectors straight away (plain stochastic gradient descent,
// like Mikolov's original C code), so each step can be watched on its own.

import { Vocabulary, tokenize } from "./corpus.js";
import { createRng } from "./random.js";

export const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, z))));

/** Two tables of word vectors: W_in (the word as center) and W_out (the word as context). */
export class SkipGram {
  constructor(vocabSize, dim, seed = 1) {
    this.vocabSize = vocabSize;
    this.dim = dim;
    const rng = createRng(seed);
    // Small random starting numbers, so every dot product starts near 0 and
    // every sigmoid near 0.5 (the steep middle of the curve, where it learns fastest).
    const scale = 0.5 / Math.sqrt(dim);
    this.Win = new Float64Array(vocabSize * dim).map(() => rng.normal() * scale);
    this.Wout = new Float64Array(vocabSize * dim).map(() => rng.normal() * scale);
    this.grad = new Float64Array(dim);
  }

  get parameterCount() {
    return this.Win.length + this.Wout.length;
  }

  /** W_in[i] · W_out[j] */
  score(i, j) {
    const D = this.dim;
    const a = i * D;
    const b = j * D;
    let s = 0;
    for (let d = 0; d < D; d++) s += this.Win[a + d] * this.Wout[b + d];
    return s;
  }

  /**
   * The forward pass for one example, without changing anything: one real
   * neighbour (target 1) and K noise words (target 0).
   */
  inspect(center, context, negatives) {
    const targets = [context, ...negatives];
    const rows = targets.map((word, k) => {
      const y = k === 0 ? 1 : 0;
      const dot = this.score(center, word);
      const p = sigmoid(dot);
      return { word, target: y, dot, p, blame: p - y };
    });
    const loss = rows.reduce((sum, r) => sum - Math.log(Math.max(1e-12, r.target ? r.p : 1 - r.p)), 0);
    return { rows, loss };
  }

  /**
   * One stochastic gradient descent step. For each target word u:
   *   p = sigmoid(v · u), blame = p − y      (Lesson 03's "probability − target")
   *   u ← u − lr · blame · v                  (the context/noise vector moves)
   *   v accumulates blame · u, and moves once at the end.
   * Returns the loss before the step.
   */
  trainPair(center, context, negatives, lr) {
    const D = this.dim;
    const { Win, Wout, grad } = this;
    const c = center * D;
    grad.fill(0);
    let loss = 0;
    for (let k = -1; k < negatives.length; k++) {
      const word = k < 0 ? context : negatives[k];
      const y = k < 0 ? 1 : 0;
      const o = word * D;
      let dot = 0;
      for (let d = 0; d < D; d++) dot += Win[c + d] * Wout[o + d];
      const p = sigmoid(dot);
      loss -= Math.log(Math.max(1e-12, y ? p : 1 - p));
      const g = p - y;
      for (let d = 0; d < D; d++) {
        grad[d] += g * Wout[o + d];
        Wout[o + d] -= lr * g * Win[c + d];
      }
    }
    for (let d = 0; d < D; d++) Win[c + d] -= lr * grad[d];
    return loss;
  }
}

export const DEFAULTS = {
  dim: 24,
  window: 3,
  negatives: 5,
  epochs: 16,
  learningRate: 0.05,
  subsample: 1e-3,
  dynamicWindow: true,
  minCount: 5,
  maxVocab: 4000,
  seed: 1,
};

/**
 * Trains word vectors on one text, a few pairs at a time.
 *
 * Every epoch (one pass over the text), like 06b's train_embeddings.py:
 *   1. thin out frequent words ("the", "and") at random,
 *   2. list every (center, neighbour) pair within the window and shuffle them,
 *   3. train each pair against K noise words,
 *   4. lower the learning rate (linearly, down to 25% in the last epoch).
 */
export class Word2VecTrainer {
  /**
   * @param {string | string[]} text the training text, or its tokens
   * @param {Partial<typeof DEFAULTS>} options
   */
  constructor(text, options = {}) {
    this.options = { ...DEFAULTS, ...options };
    const o = this.options;
    this.tokens = Array.isArray(text) ? text : tokenize(text);
    this.vocab = Vocabulary.fromTokens(this.tokens, { minCount: o.minCount, maxVocab: o.maxVocab });
    if (this.vocab.size < 2) throw new Error("The text needs at least two words that appear often enough.");
    const { ids, positions } = this.vocab.encode(this.tokens);
    this.ids = ids;
    this.positions = positions;
    this.keep = this.vocab.keepProbabilities(o.subsample);
    this.model = new SkipGram(this.vocab.size, o.dim, o.seed);
    this.rng = createRng(o.seed + 1_000_003);

    this.epoch = 0; // finished epochs
    this.history = []; // { epoch, loss, pairs } per finished epoch
    this.pairsTrained = 0;
    this.pairIndex = 0;
    this.pairCount = 0;
    this.kept = new Int32Array(0); // indices into `ids` that survived thinning this epoch
    this.pairCenter = new Int32Array(0); // index into `kept`
    this.pairOffset = new Int8Array(0); // neighbour = kept[center + offset]
    this.epochLoss = 0;
    this.recentLoss = null; // smoothed loss of the last few thousand pairs
    this.negBuffer = new Int32Array(o.negatives);
  }

  get done() {
    return this.epoch >= this.options.epochs;
  }

  /** The learning rate for the current epoch. */
  get learningRate() {
    const { learningRate, epochs } = this.options;
    const e = Math.min(this.epoch, epochs - 1);
    return learningRate * (1 - (0.75 * e) / epochs);
  }

  /** How far through all epochs, 0…1. */
  get progress() {
    if (this.done) return 1;
    const inEpoch = this.pairCount ? this.pairIndex / this.pairCount : 0;
    return (this.epoch + inEpoch) / this.options.epochs;
  }

  /** Pairs in the epoch being trained (an estimate before it starts). */
  get epochPairs() {
    return this.pairCount || this.ids.length * this.options.window * (this.options.dynamicWindow ? 1 : 2);
  }

  /** Thin out frequent words, list the window pairs, shuffle them. */
  startEpoch() {
    const { window, dynamicWindow } = this.options;
    const kept = [];
    for (let i = 0; i < this.ids.length; i++) {
      if (this.keep[this.ids[i]] >= 1 || this.rng.next() < this.keep[this.ids[i]]) kept.push(i);
    }
    this.kept = Int32Array.from(kept);
    const centers = [];
    const offsets = [];
    for (let k = 0; k < kept.length; k++) {
      const radius = dynamicWindow ? 1 + this.rng.int(window) : window;
      for (let off = -radius; off <= radius; off++) {
        if (off === 0 || k + off < 0 || k + off >= kept.length) continue;
        centers.push(k);
        offsets.push(off);
      }
    }
    // Fisher–Yates shuffle, so the text isn't learned in reading order.
    for (let i = centers.length - 1; i > 0; i--) {
      const j = this.rng.int(i + 1);
      [centers[i], centers[j]] = [centers[j], centers[i]];
      [offsets[i], offsets[j]] = [offsets[j], offsets[i]];
    }
    this.pairCenter = Int32Array.from(centers);
    this.pairOffset = Int8Array.from(offsets);
    this.pairCount = centers.length;
    this.pairIndex = 0;
    this.epochLoss = 0;
  }

  finishEpoch() {
    this.history.push({ epoch: this.epoch + 1, loss: this.epochLoss / Math.max(1, this.pairCount), pairs: this.pairCount });
    this.epoch += 1;
    this.pairCount = 0;
    this.pairIndex = 0;
  }

  /** Make sure there is a next pair to train (starts or finishes epochs). False when training is done. */
  ensurePair() {
    if (this.pairIndex >= this.pairCount) {
      if (this.pairCount) this.finishEpoch();
      if (this.done) return false;
      this.startEpoch();
      if (!this.pairCount) {
        // Text too short for any pair this epoch: count the epoch and move on.
        this.finishEpoch();
        return this.ensurePair();
      }
    }
    return true;
  }

  /** The (center, neighbour) word ids of the next pair, without training it. */
  peekPair() {
    if (!this.ensurePair()) return null;
    const k = this.pairCenter[this.pairIndex];
    const off = this.pairOffset[this.pairIndex];
    return { center: this.ids[this.kept[k]], context: this.ids[this.kept[k + off]], k, offset: off };
  }

  sampleNegatives() {
    for (let i = 0; i < this.negBuffer.length; i++) this.negBuffer[i] = this.vocab.sampleNoise(this.rng);
    return this.negBuffer;
  }

  /**
   * Train up to `n` pairs (fewer when training ends). Returns how many were trained.
   * An epoch that ends inside the batch is recorded in `history`.
   */
  trainPairs(n) {
    const model = this.model;
    let trained = 0;
    while (trained < n && this.ensurePair()) {
      const lr = this.learningRate;
      const end = Math.min(this.pairCount, this.pairIndex + (n - trained));
      for (; this.pairIndex < end; this.pairIndex++) {
        const k = this.pairCenter[this.pairIndex];
        const center = this.ids[this.kept[k]];
        const context = this.ids[this.kept[k + this.pairOffset[this.pairIndex]]];
        const loss = model.trainPair(center, context, this.sampleNegatives(), lr);
        this.epochLoss += loss;
        this.recentLoss = this.recentLoss === null ? loss : this.recentLoss + 0.0005 * (loss - this.recentLoss);
        trained++;
      }
    }
    this.pairsTrained += trained;
    // Close the epoch now if its last pair was just trained, so `history` is up to date.
    if (this.pairCount && this.pairIndex >= this.pairCount) this.ensurePair();
    return trained;
  }

  /** Train whole epochs (until `epochs` are finished). */
  trainEpochs(count = Infinity, onEpoch = undefined) {
    const target = Math.min(this.options.epochs, this.epoch + count);
    while (this.epoch < target) {
      this.trainPairs(this.epochPairs);
      if (onEpoch && this.history.length && this.history[this.history.length - 1].epoch === this.epoch) onEpoch(this.history[this.history.length - 1]);
    }
  }

  /**
   * Train exactly one pair in slow motion and return everything about it:
   * the sentence it came from, the noise words, and each dot product,
   * sigmoid and blame before and after the update.
   * With `centerWord`, pairs are trained normally until the next one whose
   * center is that word (gives up after `maxSkip` pairs).
   */
  stepDetailed({ centerWord = -1, maxSkip = 2_000_000 } = {}) {
    let skipped = 0;
    if (centerWord >= 0) {
      let next = this.peekPair();
      while (next && next.center !== centerWord && skipped < maxSkip) {
        this.trainPairs(1);
        skipped++;
        next = this.peekPair();
      }
      if (next && next.center !== centerWord) return { skipped, found: false };
    }
    const pair = this.peekPair();
    if (!pair) return null;
    const { center, context, k, offset } = pair;
    const negatives = Array.from(this.sampleNegatives());
    const lr = this.learningRate;
    const D = this.model.dim;
    const copy = (W, i) => Array.from(W.subarray(i * D, i * D + D));
    const before = this.model.inspect(center, context, negatives);
    const vectorsBefore = { center: copy(this.model.Win, center), context: copy(this.model.Wout, context), negatives: negatives.map((n) => copy(this.model.Wout, n)) };
    const loss = this.model.trainPair(center, context, Int32Array.from(negatives), lr);
    this.epochLoss += loss;
    this.recentLoss = this.recentLoss === null ? loss : this.recentLoss + 0.0005 * (loss - this.recentLoss);
    this.pairIndex += 1;
    this.pairsTrained += 1;
    const after = this.model.inspect(center, context, negatives);
    const vectorsAfter = { center: copy(this.model.Win, center), context: copy(this.model.Wout, context), negatives: negatives.map((n) => copy(this.model.Wout, n)) };

    // The sentence around the center word, from the original text.
    const centerPos = this.positions[this.kept[k]];
    const contextPos = this.positions[this.kept[k + offset]];
    const keptPositions = new Set();
    for (let j = Math.max(0, k - 12); j < Math.min(this.kept.length, k + 13); j++) keptPositions.add(this.positions[this.kept[j]]);
    const from = Math.max(0, Math.min(centerPos, contextPos) - 4);
    const to = Math.min(this.tokens.length, Math.max(centerPos, contextPos) + 5);
    const sentence = [];
    for (let p = from; p < to; p++) {
      const word = this.tokens[p];
      sentence.push({
        word,
        role: p === centerPos ? "center" : p === contextPos ? "context" : "other",
        inVocab: this.vocab.index.has(word),
        kept: keptPositions.has(p),
      });
    }
    this.ensurePair();
    return { found: true, skipped, center, context, negatives, offset, lr, before, after, vectorsBefore, vectorsAfter, sentence, epoch: this.epoch };
  }
}
