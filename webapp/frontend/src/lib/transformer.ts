import type { PackedTensor } from "../api";
import { mulberry32, softmaxTemp, unpackInt16Tensor } from "./rnn";

// ---- trace payload (webapp/backend/app/demos/transformer.py) -----------------

interface PackedBlock {
  ln1_w: PackedTensor;
  ln1_b: PackedTensor;
  q: PackedTensor; // (heads, d_head, d_model)
  k: PackedTensor;
  v: PackedTensor;
  proj_w: PackedTensor; // (d_model, d_model)
  proj_b: PackedTensor;
  ln2_w: PackedTensor;
  ln2_b: PackedTensor;
  fc1_w: PackedTensor; // (4 d_model, d_model)
  fc1_b: PackedTensor;
  fc2_w: PackedTensor; // (d_model, 4 d_model)
  fc2_b: PackedTensor;
}

export interface PackedGpt {
  tok_emb: PackedTensor; // (V, d_model)
  pos_emb: PackedTensor; // (block_size, d_model): learned or sinusoidal
  blocks: PackedBlock[];
  lnf_w: PackedTensor;
  lnf_b: PackedTensor;
  head_w: PackedTensor; // (V, d_model)
  head_b: PackedTensor;
}

export interface TransformerSnapshot {
  step: number;
  trainLoss: number;
  testLoss: number;
  bpc: number;
  perplexity: number;
  sample: string;
  weights: PackedGpt;
}

/** One cell is null where the causal mask put -infinity. */
type Matrix = (number | null)[][];

export interface WorkedAttention {
  words: string[];
  features: string[];
  embeddings: number[][];
  dK: number;
  Wq: number[][];
  Wk: number[][];
  Wv: number[][];
  Q: Matrix;
  K: Matrix;
  V: Matrix;
  scores: Matrix;
  scaled: Matrix;
  masked: Matrix;
  weights: Matrix;
  out: Matrix;
  causal: boolean;
}

export interface TransformerConfig {
  vocab_size: number;
  d_model: number;
  n_layers: number;
  n_heads: number;
  block_size: number;
  pos: "learned" | "sinusoidal";
}

export interface TransformerTrace {
  kind: "transformer";
  params: {
    layers: number;
    heads: number;
    d_model: number;
    block_size: number;
    pos: "learned" | "sinusoidal";
    batch_size: number;
    steps: number;
    lr: number;
    seed: number;
  };
  config: TransformerConfig;
  vocab: string[];
  trainChars: number;
  testChars: number;
  parameterCount: number;
  randomLoss: number;
  lstmReference: { testLoss: number; bpc: number; params: number };
  probePrompts: string[];
  snapshots: TransformerSnapshot[];
  workedStep: WorkedAttention;
  workedStepNoMask: WorkedAttention;
}

// ---- decoded model ------------------------------------------------------------

/** A dense row-major matrix. */
export interface Mat {
  rows: number;
  cols: number;
  data: Float64Array;
}

export interface DecodedBlock {
  ln1W: Float64Array;
  ln1B: Float64Array;
  q: Mat[]; // per head (d_head, d_model), PyTorch's (out, in) layout
  k: Mat[];
  v: Mat[];
  proj: Mat;
  projB: Float64Array;
  ln2W: Float64Array;
  ln2B: Float64Array;
  fc1: Mat;
  fc1B: Float64Array;
  fc2: Mat;
  fc2B: Float64Array;
}

export interface DecodedGpt {
  vocabSize: number;
  dModel: number;
  nHeads: number;
  blockSize: number;
  tokEmb: Mat;
  posEmb: Mat;
  blocks: DecodedBlock[];
  lnfW: Float64Array;
  lnfB: Float64Array;
  head: Mat;
  headB: Float64Array;
}

/** Raw (unquantised) weights in the same layout, as nested arrays (used by the parity test). */
export type RawGpt = {
  [K in Exclude<keyof PackedGpt, "blocks">]: number[] | number[][];
} & { blocks: Record<keyof PackedBlock, number[] | number[][] | number[][][]>[] };

const mat = (data: Float64Array, rows: number, cols: number): Mat => ({ rows, cols, data });

function splitHeads(data: Float64Array, shape: number[]): Mat[] {
  const [h, dh, d] = shape;
  return Array.from({ length: h }, (_, i) => mat(data.slice(i * dh * d, (i + 1) * dh * d), dh, d));
}

function decode(get: (t: string, b?: number) => { data: Float64Array; shape: number[] }, nBlocks: number): DecodedGpt {
  const m2 = (t: string, b?: number) => {
    const { data, shape } = get(t, b);
    return mat(data, shape[0], shape[1]);
  };
  const v1 = (t: string, b?: number) => get(t, b).data;
  const tok = m2("tok_emb");
  const blocks: DecodedBlock[] = Array.from({ length: nBlocks }, (_, b) => {
    const q = get("q", b);
    return {
      ln1W: v1("ln1_w", b),
      ln1B: v1("ln1_b", b),
      q: splitHeads(q.data, q.shape),
      k: splitHeads(get("k", b).data, get("k", b).shape),
      v: splitHeads(get("v", b).data, get("v", b).shape),
      proj: m2("proj_w", b),
      projB: v1("proj_b", b),
      ln2W: v1("ln2_w", b),
      ln2B: v1("ln2_b", b),
      fc1: m2("fc1_w", b),
      fc1B: v1("fc1_b", b),
      fc2: m2("fc2_w", b),
      fc2B: v1("fc2_b", b),
    };
  });
  const pos = m2("pos_emb");
  return {
    vocabSize: tok.rows,
    dModel: tok.cols,
    nHeads: blocks[0]?.q.length ?? 1,
    blockSize: pos.rows,
    tokEmb: tok,
    posEmb: pos,
    blocks,
    lnfW: v1("lnf_w"),
    lnfB: v1("lnf_b"),
    head: m2("head_w"),
    headB: v1("head_b"),
  };
}

/** Decode a snapshot's int16-packed weights. */
export function decodeGptWeights(w: PackedGpt): DecodedGpt {
  return decode((t, b) => {
    const p = (b === undefined ? w[t as keyof PackedGpt] : w.blocks[b][t as keyof PackedBlock]) as PackedTensor;
    return { data: unpackInt16Tensor(p), shape: p.shape };
  }, w.blocks.length);
}

/** Decode raw float weights (nested arrays), e.g. the Python-generated test fixture. */
export function decodeRawGptWeights(w: RawGpt): DecodedGpt {
  const shapeOf = (a: unknown): number[] => (Array.isArray(a) ? [a.length, ...shapeOf(a[0])] : []);
  return decode((t, b) => {
    const a = (b === undefined ? w[t as Exclude<keyof PackedGpt, "blocks">] : w.blocks[b][t as keyof PackedBlock]) as unknown[];
    return { data: Float64Array.from(a.flat(3) as number[]), shape: shapeOf(a) };
  }, w.blocks.length);
}

// ---- the forward pass (gpt.py, step by step) -------------------------------------

/** erf(x) via its all-positive series, accurate to ~1e-16 (JavaScript has no Math.erf). */
export function erf(x: number): number {
  const ax = Math.abs(x);
  if (ax > 6) return Math.sign(x);
  let term = ax;
  let sum = ax;
  for (let n = 1; n < 200; n++) {
    term *= (2 * ax * ax) / (2 * n + 1);
    sum += term;
    if (term < 1e-17 * sum) break;
  }
  return Math.sign(x) * (2 / Math.sqrt(Math.PI)) * Math.exp(-ax * ax) * sum;
}

/** PyTorch's nn.GELU(): x * Phi(x), with the exact normal CDF. */
export const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** y = x W^T + b for one vector x, with W stored as (out, in) like nn.Linear. */
function linear(x: Float64Array, W: Mat, b?: Float64Array): Float64Array {
  const y = new Float64Array(W.rows);
  for (let o = 0; o < W.rows; o++) {
    let s = b ? b[o] : 0;
    const off = o * W.cols;
    for (let i = 0; i < W.cols; i++) s += W.data[off + i] * x[i];
    y[o] = s;
  }
  return y;
}

/** nn.LayerNorm: mean 0, variance 1 (biased variance, eps 1e-5), then scale and shift. */
function layerNorm(x: Float64Array, w: Float64Array, b: Float64Array): Float64Array {
  let mean = 0;
  for (const v of x) mean += v;
  mean /= x.length;
  let variance = 0;
  for (const v of x) variance += (v - mean) ** 2;
  variance /= x.length;
  const inv = 1 / Math.sqrt(variance + 1e-5);
  return x.map((v, i) => (v - mean) * inv * w[i] + b[i]);
}

export interface GptForward {
  /** logits[t] = scores for the character after position t. */
  logits: Float64Array[];
  /** attention[layer][head] = row-major (T, T) weights; row t looks at columns 0..t. */
  attention: Float64Array[][];
}

/** Run the whole model on character IDs (at most blockSize of them). */
export function forwardGpt(model: DecodedGpt, ids: number[]): GptForward {
  const T = Math.min(ids.length, model.blockSize);
  const d = model.dModel;
  let x: Float64Array[] = [];
  for (let t = 0; t < T; t++) {
    const row = new Float64Array(d);
    for (let i = 0; i < d; i++) row[i] = model.tokEmb.data[ids[t] * d + i] + model.posEmb.data[t * d + i];
    x.push(row);
  }

  const attention: Float64Array[][] = [];
  for (const blk of model.blocks) {
    // 1) causal multi-head self-attention on LayerNorm(x), added back to x
    const h = x.map((r) => layerNorm(r, blk.ln1W, blk.ln1B));
    const headOuts: Float64Array[][] = [];
    const layerAtt: Float64Array[] = [];
    for (let hi = 0; hi < blk.q.length; hi++) {
      const q = h.map((r) => linear(r, blk.q[hi]));
      const k = h.map((r) => linear(r, blk.k[hi]));
      const v = h.map((r) => linear(r, blk.v[hi]));
      const dh = blk.q[hi].rows;
      const scale = 1 / Math.sqrt(dh);
      const w = new Float64Array(T * T);
      const out: Float64Array[] = [];
      for (let t = 0; t < T; t++) {
        let max = -Infinity;
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let i = 0; i < dh; i++) dot += q[t][i] * k[s][i];
          w[t * T + s] = dot * scale;
          if (w[t * T + s] > max) max = w[t * T + s];
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) {
          w[t * T + s] = Math.exp(w[t * T + s] - max);
          sum += w[t * T + s];
        }
        const o = new Float64Array(dh);
        for (let s = 0; s <= t; s++) {
          w[t * T + s] /= sum;
          for (let i = 0; i < dh; i++) o[i] += w[t * T + s] * v[s][i];
        }
        out.push(o); // positions s > t stay 0: the causal mask
      }
      headOuts.push(out);
      layerAtt.push(w);
    }
    attention.push(layerAtt);
    x = x.map((r, t) => {
      const joined = new Float64Array(d);
      let off = 0;
      for (const ho of headOuts) {
        joined.set(ho[t], off);
        off += ho[t].length;
      }
      const a = linear(joined, blk.proj, blk.projB);
      return r.map((val, i) => val + a[i]);
    });
    // 2) MLP on LayerNorm(x), added back to x
    x = x.map((r) => {
      const hidden = linear(layerNorm(r, blk.ln2W, blk.ln2B), blk.fc1, blk.fc1B).map(gelu);
      const m = linear(hidden, blk.fc2, blk.fc2B);
      return r.map((val, i) => val + m[i]);
    });
  }
  const logits = x.map((r) => linear(layerNorm(r, model.lnfW, model.lnfB), model.head, model.headB));
  return { logits, attention };
}

/** Encode text with the vocabulary, dropping unknown characters (like CharVocab.encode). */
export function encodeText(vocab: string[], text: string): number[] {
  const ix = new Map(vocab.map((c, i) => [c, i]));
  return Array.from(text)
    .map((c) => ix.get(c))
    .filter((i): i is number => i !== undefined);
}

/**
 * A seeded writer that adds one character per `next()` call, reading the last
 * blockSize characters each time (gpt.py's generate()). One step is a full
 * forward pass, so the demo calls it a few times per animation frame and the
 * text appears as it is written.
 */
export function createGptSampler(model: DecodedGpt, vocab: string[], prompt: string, temperature: number, seed: number) {
  const rand = mulberry32(seed);
  const ids = encodeText(vocab, prompt);
  if (ids.length === 0) ids.push(0);
  return {
    text: () => ids.map((i) => vocab[i]).join(""),
    next(): string {
      const { logits } = forwardGpt(model, ids.slice(-model.blockSize));
      const probs = softmaxTemp(logits[logits.length - 1], temperature);
      let r = rand();
      let pick = probs.length - 1;
      for (let i = 0; i < probs.length; i++) {
        r -= probs[i];
        if (r <= 0) {
          pick = i;
          break;
        }
      }
      ids.push(pick);
      return vocab[pick];
    },
  };
}
