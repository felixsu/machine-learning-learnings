import type { PackedTensor } from "../api";
import { unpackInt16Tensor } from "./rnn";

export interface EmbeddingsSnapshot {
  epoch: number;
  loss: number;
  pairs: number;
  vectors: PackedTensor;
  highlightedCoords: [number, number][];
}

export interface EmbeddingsWorkedNeg {
  word: string;
  scoreBefore: number;
  probBefore: number;
  blame: number;
  probAfter: number;
}

export interface EmbeddingsWorkedStep {
  corpus: "alice" | "royal";
  dim: number;
  lr: number;
  centerWord: string;
  contextWord: string;
  negativeWords: string[];
  scorePosBefore: number;
  probPosBefore: number;
  blamePos: number;
  scorePosAfter: number;
  probPosAfter: number;
  negatives: EmbeddingsWorkedNeg[];
  lossBefore: number;
  lossAfter: number;
  cosinePosBefore: number;
  cosinePosAfter: number;
}

export interface EmbeddingsGroup {
  name: string;
  color: string;
  wordIndices: number[];
}

export interface PresetAnalogy {
  a: string;
  b: string;
  c: string;
  label: string;
  expected: string;
}

export interface EmbeddingsTrace {
  kind: "embeddings";
  params: {
    corpus: "alice" | "royal";
    dim: number;
    window: number;
    negatives: number;
    epochs: number;
    lr: number;
    seed: number;
  };
  corpus: "alice" | "royal";
  totalTokens: number;
  vocabSize: number;
  parameterCount: number;
  words: string[];
  counts: number[];
  highlightedIndices: number[];
  groups: EmbeddingsGroup[];
  presetAnalogies: PresetAnalogy[];
  scaleCounts: {
    man: number;
    woman: number;
    king: number;
    queen: number;
  };
  snapshots: EmbeddingsSnapshot[];
  workedStep: EmbeddingsWorkedStep;
}

export interface DecodedEmbeddingSpace {
  vocabSize: number;
  dim: number;
  /** Row-major unit-normalised `(V, D)` vectors. */
  unitVectors: Float64Array;
}

export function decodeEmbeddingSpace(packed: PackedTensor): DecodedEmbeddingSpace {
  const [vocabSize, dim] = packed.shape;
  const raw = unpackInt16Tensor(packed);
  const unitVectors = new Float64Array(raw.length);
  for (let i = 0; i < vocabSize; i++) {
    const off = i * dim;
    let sq = 0;
    for (let d = 0; d < dim; d++) sq += raw[off + d] * raw[off + d];
    const inv = 1 / Math.max(1e-12, Math.sqrt(sq));
    for (let d = 0; d < dim; d++) unitVectors[off + d] = raw[off + d] * inv;
  }
  return { vocabSize, dim, unitVectors };
}

export function getWordVector(space: DecodedEmbeddingSpace, wordIndex: number): number[] {
  const off = wordIndex * space.dim;
  const out: number[] = [];
  for (let d = 0; d < space.dim; d++) out.push(space.unitVectors[off + d]);
  return out;
}

export function cosineBetween(space: DecodedEmbeddingSpace, i1: number, i2: number): number {
  const o1 = i1 * space.dim;
  const o2 = i2 * space.dim;
  let dot = 0;
  for (let d = 0; d < space.dim; d++) dot += space.unitVectors[o1 + d] * space.unitVectors[o2 + d];
  return dot;
}

export interface NeighborHit {
  index: number;
  word: string;
  count: number;
  cosine: number;
}

export function findNearestNeighbors(
  space: DecodedEmbeddingSpace,
  words: string[],
  counts: number[],
  queryIndex: number,
  topK = 8,
): NeighborHit[] {
  const qOff = queryIndex * space.dim;
  const scored: NeighborHit[] = [];
  for (let j = 0; j < space.vocabSize; j++) {
    if (j === queryIndex) continue;
    const jOff = j * space.dim;
    let dot = 0;
    for (let d = 0; d < space.dim; d++) dot += space.unitVectors[qOff + d] * space.unitVectors[jOff + d];
    scored.push({ index: j, word: words[j], count: counts[j], cosine: dot });
  }
  scored.sort((a, b) => b.cosine - a.cosine);
  return scored.slice(0, topK);
}

export function solveAnalogyClient(
  space: DecodedEmbeddingSpace,
  words: string[],
  counts: number[],
  idxA: number,
  idxB: number,
  idxC: number,
  topK = 6,
): NeighborHit[] {
  const D = space.dim;
  const query = new Float64Array(D);
  let sq = 0;
  for (let d = 0; d < D; d++) {
    const v =
      space.unitVectors[idxB * D + d] -
      space.unitVectors[idxA * D + d] +
      space.unitVectors[idxC * D + d];
    query[d] = v;
    sq += v * v;
  }
  const inv = 1 / Math.max(1e-12, Math.sqrt(sq));
  for (let d = 0; d < D; d++) query[d] *= inv;

  const hits: NeighborHit[] = [];
  for (let j = 0; j < space.vocabSize; j++) {
    if (j === idxA || j === idxB || j === idxC) continue;
    const jOff = j * D;
    let dot = 0;
    for (let d = 0; d < D; d++) dot += query[d] * space.unitVectors[jOff + d];
    hits.push({ index: j, word: words[j], count: counts[j], cosine: dot });
  }
  hits.sort((a, b) => b.cosine - a.cosine);
  return hits.slice(0, topK);
}
