import type { PackedTensor } from "../api";

export interface RnnPackedLstm {
  arch: "lstm";
  W_x: PackedTensor;
  W_h: PackedTensor;
  b_gates: PackedTensor;
  W_hy: PackedTensor;
  b_y: PackedTensor;
}

export interface RnnPackedSimple {
  arch: "rnn";
  W_xh: PackedTensor;
  W_hh: PackedTensor;
  b_h: PackedTensor;
  W_hy: PackedTensor;
  b_y: PackedTensor;
}

export type RnnPackedWeights = RnnPackedLstm | RnnPackedSimple;

export interface RnnSnapshot {
  step: number;
  trainLoss: number;
  testLoss: number;
  bpc: number;
  perplexity: number;
  sample: string;
  weights: RnnPackedWeights;
}

export interface RnnWorkedCharStep {
  t: number;
  inputChar: string;
  targetChar: string;
  hPreview: number[];
  topPredChar: string;
  topPredProb: number;
  targetProbBefore: number;
  targetProbAfter: number;
  stepLossBefore: number;
  blameTarget: number;
  dhNorm: number;
  lstmForgetMean: number;
  lstmInputMean: number;
  lstmCellPreview: number[];
}

export interface RnnWorkedStep {
  word: string;
  vocabSize: number;
  hidden: number;
  lr: number;
  rnnLossBefore: number;
  rnnLossAfter: number;
  lstmLossBefore: number;
  lstmLossAfter: number;
  steps: RnnWorkedCharStep[];
}

export interface RnnVanishingData {
  horizon: {
    seqLen: number;
    rnnNorms: number[];
    lstmCellNorms: number[];
    rnnRelative: number[];
    lstmRelative: number[];
  };
  gaps: {
    gap: number;
    rnnAcc: number;
    lstmAcc: number;
  }[];
}

export interface RnnTrace {
  kind: "rnn";
  params: {
    model: "lstm" | "rnn";
    hidden: number;
    seq_len: number;
    batch_size: number;
    steps: number;
    lr: number;
    seed: number;
  };
  vocab: string[];
  trainChars: number;
  testChars: number;
  parameterCount: number;
  randomLoss: number;
  probePrompts: string[];
  recommendedUnit: number;
  snapshots: RnnSnapshot[];
  workedStep: RnnWorkedStep;
  vanishing: RnnVanishingData;
}

export type DecodedRnnModel =
  | {
      arch: "lstm";
      vocabSize: number;
      hidden: number;
      W_x: Float64Array;
      W_h: Float64Array;
      b_gates: Float64Array;
      W_hy: Float64Array;
      b_y: Float64Array;
    }
  | {
      arch: "rnn";
      vocabSize: number;
      hidden: number;
      W_xh: Float64Array;
      W_hh: Float64Array;
      b_h: Float64Array;
      W_hy: Float64Array;
      b_y: Float64Array;
    };

export function unpackInt16Tensor(packed: PackedTensor): Float64Array {
  const binary = atob(packed.b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const len = bytes.byteLength >> 1;
  const out = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = view.getInt16(i * 2, true) * packed.scale;
  }
  return out;
}

export function decodeRnnWeights(w: RnnPackedWeights): DecodedRnnModel {
  if (w.arch === "lstm") {
    const [vocabSize, fourH] = w.W_x.shape;
    return {
      arch: "lstm",
      vocabSize,
      hidden: fourH >> 2,
      W_x: unpackInt16Tensor(w.W_x),
      W_h: unpackInt16Tensor(w.W_h),
      b_gates: unpackInt16Tensor(w.b_gates),
      W_hy: unpackInt16Tensor(w.W_hy),
      b_y: unpackInt16Tensor(w.b_y),
    };
  }
  const [vocabSize, hidden] = w.W_xh.shape;
  return {
    arch: "rnn",
    vocabSize,
    hidden,
    W_xh: unpackInt16Tensor(w.W_xh),
    W_hh: unpackInt16Tensor(w.W_hh),
    b_h: unpackInt16Tensor(w.b_h),
    W_hy: unpackInt16Tensor(w.W_hy),
    b_y: unpackInt16Tensor(w.b_y),
  };
}

function sigmoid(z: number): number {
  const c = Math.max(-60, Math.min(60, z));
  return 1 / (1 + Math.exp(-c));
}

export function softmaxTemp(logits: Float64Array, temperature = 1.0): Float64Array {
  const invT = 1 / Math.max(0.05, temperature);
  let maxZ = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const s = logits[i] * invT;
    if (s > maxZ) maxZ = s;
  }
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] * invT - maxZ);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

export interface CharGateStep {
  char: string;
  charIndex: number;
  h: Float64Array;
  c?: Float64Array;
  f?: Float64Array;
  i?: Float64Array;
  g?: Float64Array;
  o?: Float64Array;
  logits: Float64Array;
}

function stepRnnOnce(model: DecodedRnnModel, charIdx: number, hPrev: Float64Array, cPrev: Float64Array) {
  const H = model.hidden;
  const V = model.vocabSize;
  const hNext = new Float64Array(H);
  const logits = new Float64Array(V);

  if (model.arch === "rnn") {
    const xOff = charIdx * H;
    for (let j = 0; j < H; j++) {
      let sum = model.W_xh[xOff + j] + model.b_h[j];
      for (let k = 0; k < H; k++) {
        sum += hPrev[k] * model.W_hh[k * H + j];
      }
      hNext[j] = Math.tanh(sum);
    }
    for (let v = 0; v < V; v++) {
      let z = model.b_y[v];
      for (let j = 0; j < H; j++) z += hNext[j] * model.W_hy[j * V + v];
      logits[v] = z;
    }
    return { h: hNext, c: cPrev, logits };
  }

  const fourH = 4 * H;
  const gatesZ = new Float64Array(fourH);
  const xOff = charIdx * fourH;
  for (let m = 0; m < fourH; m++) {
    gatesZ[m] = model.W_x[xOff + m] + model.b_gates[m];
  }
  for (let k = 0; k < H; k++) {
    const hk = hPrev[k];
    const rowOff = k * fourH;
    for (let m = 0; m < fourH; m++) {
      gatesZ[m] += hk * model.W_h[rowOff + m];
    }
  }

  const f = new Float64Array(H);
  const iGate = new Float64Array(H);
  const g = new Float64Array(H);
  const o = new Float64Array(H);
  const cNext = new Float64Array(H);

  for (let j = 0; j < H; j++) {
    f[j] = sigmoid(gatesZ[j]);
    iGate[j] = sigmoid(gatesZ[H + j]);
    g[j] = Math.tanh(gatesZ[2 * H + j]);
    o[j] = sigmoid(gatesZ[3 * H + j]);
    cNext[j] = f[j] * cPrev[j] + iGate[j] * g[j];
    hNext[j] = o[j] * Math.tanh(cNext[j]);
  }
  for (let v = 0; v < V; v++) {
    let z = model.b_y[v];
    for (let j = 0; j < H; j++) z += hNext[j] * model.W_hy[j * V + v];
    logits[v] = z;
  }
  return { h: hNext, c: cNext, f, i: iGate, g, o, logits };
}

export function traceSequence(model: DecodedRnnModel, vocab: string[], text: string): CharGateStep[] {
  const charToIx = new Map<string, number>();
  vocab.forEach((ch, idx) => charToIx.set(ch, idx));

  let h: Float64Array = new Float64Array(model.hidden);
  let c: Float64Array = new Float64Array(model.hidden);
  const steps: CharGateStep[] = [];

  for (const ch of text) {
    const ix = charToIx.get(ch);
    if (ix === undefined) continue;
    const res = stepRnnOnce(model, ix, h, c);
    h = res.h;
    c = res.c;
    steps.push({
      char: ch,
      charIndex: ix,
      h: res.h,
      c: model.arch === "lstm" ? res.c : undefined,
      f: res.f,
      i: res.i,
      g: res.g,
      o: res.o,
      logits: res.logits,
    });
  }
  return steps;
}

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleSequenceClient(
  model: DecodedRnnModel,
  vocab: string[],
  prompt: string,
  length: number,
  temperature: number,
  seed = 42,
): string {
  const charToIx = new Map<string, number>();
  vocab.forEach((ch, idx) => charToIx.set(ch, idx));

  const promptIds: number[] = [];
  for (const ch of prompt) {
    const ix = charToIx.get(ch);
    if (ix !== undefined) promptIds.push(ix);
  }
  if (promptIds.length === 0) promptIds.push(0);

  let h: Float64Array = new Float64Array(model.hidden);
  let c: Float64Array = new Float64Array(model.hidden);
  for (let p = 0; p < promptIds.length - 1; p++) {
    const step = stepRnnOnce(model, promptIds[p], h, c);
    h = step.h;
    c = step.c;
  }

  let currId = promptIds[promptIds.length - 1];
  const out = promptIds.map((id) => vocab[id]).join("");
  const generated: string[] = [out];
  const rand = mulberry32(seed);

  for (let stepIdx = 0; stepIdx < length; stepIdx++) {
    const res = stepRnnOnce(model, currId, h, c);
    h = res.h;
    c = res.c;
    const probs = softmaxTemp(res.logits, temperature);
    const r = rand();
    let acc = 0;
    let picked = probs.length - 1;
    for (let v = 0; v < probs.length; v++) {
      acc += probs[v];
      if (r <= acc) {
        picked = v;
        break;
      }
    }
    currId = picked;
    generated.push(vocab[currId]);
  }
  return generated.join("");
}
