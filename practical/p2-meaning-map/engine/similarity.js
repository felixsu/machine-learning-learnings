// Using the vectors: cosine similarity, nearest words, analogies, and a score
// for how well the learned map groups words that belong together.
// All of it works on "unit" vectors (every vector scaled to length 1), so a dot
// product is the cosine of the angle between two words, as in Lesson 06b.

/** Copy of the (V × D) table with every row scaled to length 1. */
export function unitVectors(W, V, D) {
  const out = new Float64Array(V * D);
  for (let i = 0; i < V; i++) {
    let n = 0;
    for (let d = 0; d < D; d++) n += W[i * D + d] ** 2;
    const inv = 1 / Math.max(Math.sqrt(n), 1e-12);
    for (let d = 0; d < D; d++) out[i * D + d] = W[i * D + d] * inv;
  }
  return out;
}

/** Cosine between words i and j (dot product of unit vectors). */
export function cosine(unit, D, i, j) {
  let s = 0;
  for (let d = 0; d < D; d++) s += unit[i * D + d] * unit[j * D + d];
  return s;
}

/** The k words whose unit vectors point most nearly along `query` (a D-vector). */
export function nearestToVector(unit, V, D, query, k = 8, exclude = new Set()) {
  const best = [];
  for (let i = 0; i < V; i++) {
    if (exclude.has(i)) continue;
    let s = 0;
    for (let d = 0; d < D; d++) s += unit[i * D + d] * query[d];
    if (best.length < k || s > best[best.length - 1].cos) {
      best.push({ id: i, cos: s });
      best.sort((a, b) => b.cos - a.cos);
      if (best.length > k) best.pop();
    }
  }
  return best;
}

/** The k nearest words to word i (not counting i itself). */
export function nearestNeighbours(unit, V, D, i, k = 8) {
  return nearestToVector(unit, V, D, unit.subarray(i * D, i * D + D), k, new Set([i]));
}

/**
 * "a is to b as c is to ?": the words nearest to unit(b) − unit(a) + unit(c).
 * man : king :: woman : ?  →  king − man + woman ≈ queen.
 */
export function analogy(unit, V, D, a, b, c, k = 5) {
  const q = new Float64Array(D);
  for (let d = 0; d < D; d++) q[d] = unit[b * D + d] - unit[a * D + d] + unit[c * D + d];
  const n = Math.sqrt(q.reduce((s, x) => s + x * x, 0)) || 1;
  for (let d = 0; d < D; d++) q[d] /= n;
  return nearestToVector(unit, V, D, q, k, new Set([a, b, c]));
}

/**
 * Average cosine over every pair of different words, in O(V·D):
 * the sum over all pairs is (|Σ u|² − V) / 2, because each unit vector's own
 * u·u = 1. A cosine only means something compared with this baseline (06b §7).
 */
export function averageCosine(unit, V, D) {
  if (V < 2) return 0;
  const sum = new Float64Array(D);
  for (let i = 0; i < V; i++) for (let d = 0; d < D; d++) sum[d] += unit[i * D + d];
  const sq = sum.reduce((s, x) => s + x * x, 0);
  return (sq - V) / (V * (V - 1));
}

/**
 * How well the space groups words that belong together. For each coloured
 * word, find its nearest other coloured word; count it right if both have the
 * same colour. `nearest(i, j)` returns a similarity (higher = closer).
 * @param {number[]} ids word ids of the coloured words
 * @param {number[]} groups the colour (group index) of each
 */
export function groupScore(ids, groups, similarity) {
  if (ids.length < 2) return { right: 0, total: 0, rate: 0 };
  let right = 0;
  for (let a = 0; a < ids.length; a++) {
    let best = -Infinity;
    let bestB = -1;
    for (let b = 0; b < ids.length; b++) {
      if (a === b) continue;
      const s = similarity(ids[a], ids[b]);
      if (s > best) {
        best = s;
        bestB = b;
      }
    }
    if (groups[bestB] === groups[a]) right++;
  }
  return { right, total: ids.length, rate: right / ids.length };
}

/** The score a random arrangement gets on average: the chance a random other word has your colour. */
export function groupScoreChance(groups) {
  const n = groups.length;
  if (n < 2) return 0;
  const size = new Map();
  for (const g of groups) size.set(g, (size.get(g) ?? 0) + 1);
  return groups.reduce((s, g) => s + (size.get(g) - 1) / (n - 1), 0) / n;
}
