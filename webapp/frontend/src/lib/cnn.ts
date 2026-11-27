// Client-side TinyLeNet forward pass, hand-designed filter runner, 5x5 patch
// inspector, and 28x28 pixel shifter for Lesson 05 (Convolutional Networks).
// Mirrors `05-convolutional-networks-1998/cnn.py` exactly so epoch scrubbing,
// live digit drawing, shift sliders, and receptive-field inspection run at 60 fps.

import type { CnnWeightsPacked } from "../api";
import { argmax, softmax, unpackTensor } from "./digits";

export interface DecodedCnn {
  c1: number; // 6
  c2: number; // 16
  kSize: number; // 5
  conv1W: Float64Array; // (6, 1, 5, 5)
  conv1B: Float64Array; // (6,)
  conv2W: Float64Array; // (16, 6, 5, 5)
  conv2B: Float64Array; // (16,)
  fcW: Float64Array;    // (256, 10)
  fcB: Float64Array;    // (10,)
}

export interface CnnForwardResult {
  z1: Float64Array;    // (6, 24, 24)
  a1: Float64Array;    // (6, 24, 24)
  p1: Float64Array;    // (6, 12, 12)
  z2: Float64Array;    // (16, 8, 8)
  a2: Float64Array;    // (16, 8, 8)
  p2: Float64Array;    // (16, 4, 4)
  zOut: number[];      // (10,)
  probs: number[];     // (10,)
  guess: number;
}

export function decodeCnnWeights(packed: CnnWeightsPacked): DecodedCnn {
  const c1 = packed.conv1W.shape[0];
  const kSize = packed.conv1W.shape[2];
  const c2 = packed.conv2W.shape[0];
  return {
    c1,
    c2,
    kSize,
    conv1W: unpackTensor(packed.conv1W),
    conv1B: unpackTensor(packed.conv1B),
    conv2W: unpackTensor(packed.conv2W),
    conv2B: unpackTensor(packed.conv2B),
    fcW: unpackTensor(packed.fcW),
    fcB: unpackTensor(packed.fcB),
  };
}

/** Valid stride-1 2D convolution on a single (cIn, h, w) tensor. */
export function conv2dSingle(
  input: ArrayLike<number>,
  cIn: number,
  h: number,
  w: number,
  kernel: ArrayLike<number>,
  bias: ArrayLike<number>,
  cOut: number,
  kSize = 5,
): Float64Array {
  const outH = h - kSize + 1;
  const outW = w - kSize + 1;
  const out = new Float64Array(cOut * outH * outW);
  const inPlane = h * w;
  const kPlane = kSize * kSize;
  const outPlane = outH * outW;

  for (let oc = 0; oc < cOut; oc++) {
    const bVal = bias[oc];
    const kOutBase = oc * cIn * kPlane;
    const outBase = oc * outPlane;
    for (let r = 0; r < outH; r++) {
      for (let c = 0; c < outW; c++) {
        let sum = bVal;
        for (let ic = 0; ic < cIn; ic++) {
          const inBase = ic * inPlane;
          const kInBase = kOutBase + ic * kPlane;
          for (let kr = 0; kr < kSize; kr++) {
            const inRow = inBase + (r + kr) * w + c;
            const kRow = kInBase + kr * kSize;
            for (let kc = 0; kc < kSize; kc++) {
              sum += input[inRow + kc] * kernel[kRow + kc];
            }
          }
        }
        out[outBase + r * outW + c] = sum;
      }
    }
  }
  return out;
}

export function reluCopy(arr: ArrayLike<number>): Float64Array {
  const out = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    out[i] = arr[i] > 0 ? arr[i] : 0;
  }
  return out;
}

/** 2x2 stride-2 max-pooling on a single (channels, h, w) tensor. */
export function maxPool2dSingle(
  input: ArrayLike<number>,
  channels: number,
  h: number,
  w: number,
): Float64Array {
  const oh = h >> 1;
  const ow = w >> 1;
  const out = new Float64Array(channels * oh * ow);
  const inPlane = h * w;
  const outPlane = oh * ow;

  for (let ch = 0; ch < channels; ch++) {
    const inBase = ch * inPlane;
    const outBase = ch * outPlane;
    for (let r = 0; r < oh; r++) {
      const r0 = inBase + (r * 2) * w;
      const r1 = r0 + w;
      for (let c = 0; c < ow; c++) {
        const c2 = c * 2;
        const v00 = input[r0 + c2];
        const v01 = input[r0 + c2 + 1];
        const v10 = input[r1 + c2];
        const v11 = input[r1 + c2 + 1];
        let best = v00;
        if (v01 > best) best = v01;
        if (v10 > best) best = v10;
        if (v11 > best) best = v11;
        out[outBase + r * ow + c] = best;
      }
    }
  }
  return out;
}

/** Full TinyLeNet forward pass returning every intermediate feature map. */
export function forwardCnn(model: DecodedCnn, pixels784: ArrayLike<number>): CnnForwardResult {
  const k = model.kSize;
  const h1 = 28 - k + 1; // 24
  const p1Size = h1 >> 1; // 12
  const h2 = p1Size - k + 1; // 8
  const p2Size = h2 >> 1; // 4

  const z1 = conv2dSingle(pixels784, 1, 28, 28, model.conv1W, model.conv1B, model.c1, k);
  const a1 = reluCopy(z1);
  const p1 = maxPool2dSingle(a1, model.c1, h1, h1);

  const z2 = conv2dSingle(p1, model.c1, p1Size, p1Size, model.conv2W, model.conv2B, model.c2, k);
  const a2 = reluCopy(z2);
  const p2 = maxPool2dSingle(a2, model.c2, h2, h2);

  const flatDim = model.c2 * p2Size * p2Size;
  const nClasses = model.fcB.length;
  const zOut = new Array<number>(nClasses);
  for (let d = 0; d < nClasses; d++) zOut[d] = model.fcB[d];
  for (let i = 0; i < flatDim; i++) {
    const v = p2[i];
    if (v === 0) continue;
    const base = i * nClasses;
    for (let d = 0; d < nClasses; d++) {
      zOut[d] += v * model.fcW[base + d];
    }
  }
  const probs = softmax(zOut);
  return { z1, a1, p1, z2, a2, p2, zOut, probs, guess: argmax(probs) };
}

/** Run a single 5x5 filter (25 weights + bias) -> ReLU (24x24) -> MaxPool (12x12). */
export function applyFilter5x5(
  pixels784: ArrayLike<number>,
  kernel25: ArrayLike<number>,
  bias = 0,
): { z: Float64Array; relu: Float64Array; pool: Float64Array } {
  const z = conv2dSingle(pixels784, 1, 28, 28, kernel25, [bias], 1, 5);
  const r = reluCopy(z);
  const p = maxPool2dSingle(r, 1, 24, 24);
  return { z, relu: r, pool: p };
}

/** Exact arithmetic for one 5x5 receptive field at Conv1 output cell (outRow, outCol). */
export function inspectPatch5x5(
  pixels784: ArrayLike<number>,
  kernel25: ArrayLike<number>,
  bias: number,
  outRow: number,
  outCol: number,
): {
  patch: number[];
  weights: number[];
  products: number[];
  dotSum: number;
  bias: number;
  z: number;
  relu: number;
} {
  const patch = new Array<number>(25);
  const weights = new Array<number>(25);
  const products = new Array<number>(25);
  let dotSum = 0;
  for (let kr = 0; kr < 5; kr++) {
    for (let kc = 0; kc < 5; kc++) {
      const idx = kr * 5 + kc;
      const px = pixels784[(outRow + kr) * 28 + (outCol + kc)];
      const w = kernel25[idx];
      const prod = px * w;
      patch[idx] = px;
      weights[idx] = w;
      products[idx] = prod;
      dotSum += prod;
    }
  }
  const z = dotSum + bias;
  return { patch, weights, products, dotSum, bias, z, relu: z > 0 ? z : 0 };
}

/** Zero-padded translation of a 28x28 image by (dx columns, dy rows). */
export function shiftPixels28(pixels784: ArrayLike<number>, dx: number, dy: number): Float64Array {
  if (dx === 0 && dy === 0) return Float64Array.from(pixels784);
  const out = new Float64Array(784);
  for (let r = 0; r < 28; r++) {
    const tr = r + dy;
    if (tr < 0 || tr >= 28) continue;
    for (let c = 0; c < 28; c++) {
      const tc = c + dx;
      if (tc < 0 || tc >= 28) continue;
      out[tr * 28 + tc] = pixels784[r * 28 + c];
    }
  }
  return out;
}

/** Extract slice of one channel `ch` of size `plane` from a flat (C, H, W) tensor. */
export function sliceChannel(tensor: ArrayLike<number>, ch: number, plane: number): Float64Array {
  const out = new Float64Array(plane);
  const base = ch * plane;
  for (let i = 0; i < plane; i++) out[i] = tensor[base + i];
  return out;
}
