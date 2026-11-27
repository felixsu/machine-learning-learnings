// Client-side tensor decoding, forward pass, and MNIST centring for Lesson 04.
// Mirrors `04-handwritten-digits-1998/network.py` and `mnist_loader.py` so epoch
// scrubbing and live 28x28 digit drawing run at 60 fps in the browser.

import type { DigitsLinearPacked, DigitsMlpPacked, PackedTensor } from "../api";

export function sigmoid(z: number): number {
  const c = Math.max(-60, Math.min(60, z));
  return 1 / (1 + Math.exp(-c));
}

export function softmax(z: ArrayLike<number>): number[] {
  let max = -Infinity;
  for (let i = 0; i < z.length; i++) {
    if (z[i] > max) max = z[i];
  }
  const exps = new Array<number>(z.length);
  let sum = 0;
  for (let i = 0; i < z.length; i++) {
    const e = Math.exp(z[i] - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < z.length; i++) exps[i] /= sum;
  return exps;
}

export function unpackTensor(packed: PackedTensor): Float64Array {
  const bin = atob(packed.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const count = bytes.byteLength / 2;
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = view.getInt16(i * 2, true) * packed.scale;
  }
  return out;
}

export function unpackPixels(b64: string): Float64Array {
  const bin = atob(b64);
  const out = new Float64Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i) / 255;
  return out;
}

export interface DecodedLinear {
  kind: "linear";
  W: Float64Array; // (784, 10) row-major
  b: Float64Array; // (10,)
}

export interface DecodedMlp {
  kind: "mlp";
  hidden: number;
  wHidden: Float64Array; // (784, hidden) row-major
  bHidden: Float64Array; // (hidden,)
  wOut: Float64Array;    // (hidden, 10) row-major
  bOut: Float64Array;    // (10,)
}

export type DecodedDigitsModel = DecodedLinear | DecodedMlp;

export function decodeSnapshotWeights(
  model: "mlp" | "linear",
  hidden: number,
  packed: DigitsLinearPacked | DigitsMlpPacked,
): DecodedDigitsModel {
  if (model === "linear") {
    const p = packed as DigitsLinearPacked;
    return { kind: "linear", W: unpackTensor(p.W), b: unpackTensor(p.b) };
  }
  const p = packed as DigitsMlpPacked;
  return {
    kind: "mlp",
    hidden,
    wHidden: unpackTensor(p.wHidden),
    bHidden: unpackTensor(p.bHidden),
    wOut: unpackTensor(p.wOut),
    bOut: unpackTensor(p.bOut),
  };
}

export function forwardLinear(
  x: ArrayLike<number>,
  W: ArrayLike<number>,
  b: ArrayLike<number>,
  nInputs = 784,
  nClasses = 10,
): { zOut: number[]; probs: number[] } {
  const zOut = new Array<number>(nClasses);
  for (let d = 0; d < nClasses; d++) zOut[d] = b[d];
  for (let i = 0; i < nInputs; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const base = i * nClasses;
    for (let d = 0; d < nClasses; d++) {
      zOut[d] += xi * W[base + d];
    }
  }
  return { zOut, probs: softmax(zOut) };
}

export function forwardMlp(
  x: ArrayLike<number>,
  wHidden: ArrayLike<number>,
  bHidden: ArrayLike<number>,
  wOut: ArrayLike<number>,
  bOut: ArrayLike<number>,
  nHidden: number,
  nInputs = 784,
  nClasses = 10,
): { zHidden: number[]; hidden: number[]; zOut: number[]; probs: number[] } {
  const zHidden = new Array<number>(nHidden);
  for (let j = 0; j < nHidden; j++) zHidden[j] = bHidden[j];
  for (let i = 0; i < nInputs; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const base = i * nHidden;
    for (let j = 0; j < nHidden; j++) {
      zHidden[j] += xi * wHidden[base + j];
    }
  }
  const hidden = new Array<number>(nHidden);
  for (let j = 0; j < nHidden; j++) hidden[j] = sigmoid(zHidden[j]);

  const zOut = new Array<number>(nClasses);
  for (let d = 0; d < nClasses; d++) zOut[d] = bOut[d];
  for (let j = 0; j < nHidden; j++) {
    const hj = hidden[j];
    const base = j * nClasses;
    for (let d = 0; d < nClasses; d++) {
      zOut[d] += hj * wOut[base + d];
    }
  }
  return { zHidden, hidden, zOut, probs: softmax(zOut) };
}

export function predictDigits(
  decoded: DecodedDigitsModel,
  x: ArrayLike<number>,
): { zOut: number[]; probs: number[]; hidden: number[] | null; guess: number } {
  if (decoded.kind === "linear") {
    const { zOut, probs } = forwardLinear(x, decoded.W, decoded.b);
    return { zOut, probs, hidden: null, guess: argmax(probs) };
  }
  const { hidden, zOut, probs } = forwardMlp(
    x,
    decoded.wHidden,
    decoded.bHidden,
    decoded.wOut,
    decoded.bOut,
    decoded.hidden,
  );
  return { zOut, probs, hidden, guess: argmax(probs) };
}

export function argmax(arr: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}

/** Extract column `col` (length 784) from a row-major (784, nCols) matrix. */
export function extractColumn784(matrix: ArrayLike<number>, nCols: number, col: number): Float64Array {
  const out = new Float64Array(784);
  for (let i = 0; i < 784; i++) out[i] = matrix[i * nCols + col];
  return out;
}

/**
 * Normalise a 28x28 drawing like MNIST: crop ink (> 0.05), fit longest side to
 * 20 pixels, and shift its centre of mass to (13.5, 13.5).
 */
export function centerDigit(pixels784: ArrayLike<number>): Float64Array {
  let rMin = 28, rMax = -1, cMin = 28, cMax = -1;
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      if (pixels784[r * 28 + c] > 0.05) {
        if (r < rMin) rMin = r;
        if (r > rMax) rMax = r;
        if (c < cMin) cMin = c;
        if (c > cMax) cMax = c;
      }
    }
  }
  if (rMax < rMin) return Float64Array.from(pixels784);

  const h = rMax - rMin + 1;
  const w = cMax - cMin + 1;
  const scale = 20 / Math.max(h, w);
  const newH = Math.max(1, Math.min(20, Math.round(h * scale)));
  const newW = Math.max(1, Math.min(20, Math.round(w * scale)));

  const canvas = new Float64Array(784);
  const top = Math.floor((28 - newH) / 2);
  const left = Math.floor((28 - newW) / 2);

  for (let nr = 0; nr < newH; nr++) {
    const ry = newH === 1 ? 0 : (nr / (newH - 1)) * (h - 1);
    const y0 = Math.floor(ry);
    const y1 = Math.min(y0 + 1, h - 1);
    const wy = ry - y0;
    for (let nc = 0; nc < newW; nc++) {
      const rx = newW === 1 ? 0 : (nc / (newW - 1)) * (w - 1);
      const x0 = Math.floor(rx);
      const x1 = Math.min(x0 + 1, w - 1);
      const wx = rx - x0;
      const v =
        (1 - wy) * (1 - wx) * pixels784[(rMin + y0) * 28 + (cMin + x0)] +
        (1 - wy) * wx * pixels784[(rMin + y0) * 28 + (cMin + x1)] +
        wy * (1 - wx) * pixels784[(rMin + y1) * 28 + (cMin + x0)] +
        wy * wx * pixels784[(rMin + y1) * 28 + (cMin + x1)];
      canvas[(top + nr) * 28 + (left + nc)] = v;
    }
  }

  let mass = 0, sumR = 0, sumC = 0;
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const v = canvas[r * 28 + c];
      mass += v;
      sumR += r * v;
      sumC += c * v;
    }
  }
  if (mass <= 0) return canvas;

  const dy = Math.round(13.5 - sumR / mass);
  const dx = Math.round(13.5 - sumC / mass);
  const shifted = new Float64Array(784);
  for (let r = 0; r < 28; r++) {
    const tr = r + dy;
    if (tr < 0 || tr >= 28) continue;
    for (let c = 0; c < 28; c++) {
      const tc = c + dx;
      if (tc < 0 || tc >= 28) continue;
      shifted[tr * 28 + tc] = canvas[r * 28 + c];
    }
  }
  return shifted;
}
