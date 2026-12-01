// Text → words → word ids. The same rules as Lesson 06b's word2vec.py:
// lowercase a–z words only, keep words seen at least `minCount` times, and
// build the table the negative (noise) words are drawn from.

const WORD_RE = /[a-z]+/g;

/** "Alice's tea-party!" → ["alice", "s", "tea", "party"] */
export function tokenize(text) {
  return text.toLowerCase().match(WORD_RE) ?? [];
}

export class Vocabulary {
  /**
   * @param {string[]} words most frequent first
   * @param {number[]} counts how often each word appears
   */
  constructor(words, counts) {
    this.words = words;
    this.counts = Float64Array.from(counts);
    this.size = words.length;
    this.index = new Map(words.map((w, i) => [w, i]));

    const total = this.counts.reduce((a, b) => a + b, 0) || 1;
    this.freqs = this.counts.map((c) => c / total);

    // Noise words are drawn in proportion to count^0.75 (Mikolov et al. 2013):
    // "the" a bit less often than its raw share, rare words a bit more often.
    const smoothed = this.counts.map((c) => c ** 0.75);
    const sum = smoothed.reduce((a, b) => a + b, 0) || 1;
    this.noiseCdf = new Float64Array(this.size);
    let acc = 0;
    for (let i = 0; i < this.size; i++) {
      acc += smoothed[i] / sum;
      this.noiseCdf[i] = acc;
    }
    if (this.size) this.noiseCdf[this.size - 1] = 1;
  }

  /** Keep words seen at least `minCount` times, the `maxVocab` most frequent (ties alphabetical). */
  static fromTokens(tokens, { minCount = 5, maxVocab = 4000 } = {}) {
    const counter = new Map();
    for (const t of tokens) counter.set(t, (counter.get(t) ?? 0) + 1);
    const kept = [...counter].filter(([, c]) => c >= minCount);
    kept.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    const top = kept.slice(0, maxVocab);
    return new Vocabulary(
      top.map(([w]) => w),
      top.map(([, c]) => c),
    );
  }

  /** The word's id, or -1 if it isn't in the vocabulary. */
  id(word) {
    return this.index.get(word) ?? -1;
  }

  /**
   * Turn tokens into ids, dropping words outside the vocabulary.
   * `positions[i]` is where `ids[i]` sits in the original token list, so the
   * Lab can show the real sentence around a training pair.
   */
  encode(tokens) {
    const ids = [];
    const positions = [];
    tokens.forEach((t, p) => {
      const id = this.index.get(t);
      if (id !== undefined) {
        ids.push(id);
        positions.push(p);
      }
    });
    return { ids: Int32Array.from(ids), positions: Int32Array.from(positions) };
  }

  /**
   * Chance of keeping each occurrence of a word when frequent words are
   * thinned out (Mikolov et al. 2013): min(1, sqrt(t / f) + t / f).
   * With threshold 0, every word is always kept.
   */
  keepProbabilities(threshold) {
    return this.freqs.map((f) => {
      if (threshold <= 0) return 1;
      const ratio = threshold / Math.max(f, 1e-12);
      return Math.min(1, Math.sqrt(ratio) + ratio);
    });
  }

  /** Draw one noise word id. */
  sampleNoise(rng) {
    const u = rng.next();
    // First index whose cumulative probability is above u (binary search).
    let lo = 0;
    let hi = this.size - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.noiseCdf[mid] > u) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }
}
