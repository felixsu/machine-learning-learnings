// Client-side forward pass for Lesson 03 (`03-multiclass-softmax-1989/softmax_mlp.py`),
// used to shade 2D 3-class probability territories smoothly at 60 fps while scrubbing.

import { sigmoid, softmax } from "./digits";

export interface SoftmaxModelState {
  hidden: number;
  wHidden: [number, number][];
  bHidden: number[];
  wOut: number[][];
  bOut: number[];
}

/** Unpack the flat parameter array emitted by `app/demos/softmax.py` (`flatten()`). */
export function unflattenSoftmax(flat: number[], hidden: number, nClasses = 3): SoftmaxModelState {
  const wHidden: [number, number][] = [];
  const bHidden: number[] = [];
  let p = 0;

  for (let j = 0; j < hidden; j++) {
    wHidden.push([flat[p], flat[p + 1]]);
    bHidden.push(flat[p + 2]);
    p += 3;
  }

  const fanIn = hidden === 0 ? 2 : hidden;
  const wOut: number[][] = [];
  const bOut: number[] = [];
  for (let c = 0; c < nClasses; c++) {
    wOut.push(flat.slice(p, p + fanIn));
    bOut.push(flat[p + fanIn]);
    p += fanIn + 1;
  }

  return { hidden, wHidden, bHidden, wOut, bOut };
}

export function forwardSoftmax(
  net: SoftmaxModelState,
  x: [number, number],
  lossMode: "cross_entropy" | "mse" = "cross_entropy",
): { hidden: number[]; zOut: number[]; probs: number[] } {
  const hiddenActs: number[] = [];
  if (net.hidden > 0) {
    for (let j = 0; j < net.hidden; j++) {
      const [w0, w1] = net.wHidden[j];
      hiddenActs.push(sigmoid(w0 * x[0] + w1 * x[1] + net.bHidden[j]));
    }
  }

  const inp = net.hidden === 0 ? x : hiddenActs;
  const zOut: number[] = [];
  for (let c = 0; c < net.wOut.length; c++) {
    const wc = net.wOut[c];
    let z = net.bOut[c];
    for (let k = 0; k < inp.length; k++) {
      z += wc[k] * inp[k];
    }
    zOut.push(z);
  }

  const probs = lossMode === "cross_entropy" ? softmax(zOut) : zOut.map(sigmoid);
  return { hidden: hiddenActs, zOut, probs };
}

/** Compute cell-by-cell `pixel * weight` overlap for a 15-pixel (3x5) stencil. */
export function stencilOverlap(
  pixels: ArrayLike<number>,
  weights: ArrayLike<number>,
  bias: number,
  applySigmoid = true,
): { products: number[]; dotSum: number; z: number; activation: number } {
  const products: number[] = [];
  let dotSum = 0;
  for (let i = 0; i < 15; i++) {
    const p = pixels[i] * weights[i];
    products.push(p);
    dotSum += p;
  }
  const z = dotSum + bias;
  return {
    products,
    dotSum,
    z,
    activation: applySigmoid ? sigmoid(z) : z,
  };
}

/** Run the 15-input (3x5 grid) forward pass on a snapshot from `/api/modules/03/demo/grid`. */
export function forwardTinyGrid(
  snap: { wHidden: number[][]; bHidden: number[]; wOut: number[][]; bOut: number[] },
  pixels: ArrayLike<number>,
  hidden: number,
): { zHidden: number[]; hiddenActs: number[]; zOut: number[]; probs: number[] } {
  if (hidden === 0) {
    // Linear 15 -> 3: wOut has shape [15][3]
    const zOut = [snap.bOut[0], snap.bOut[1], snap.bOut[2]];
    for (let i = 0; i < 15; i++) {
      const px = pixels[i];
      for (let c = 0; c < 3; c++) {
        zOut[c] += px * snap.wOut[i][c];
      }
    }
    return { zHidden: [], hiddenActs: [], zOut, probs: softmax(zOut) };
  }

  // Multi-layer 15 -> H -> 3: wHidden is [15][H], wOut is [H][3]
  const zHidden = new Array<number>(hidden);
  const hiddenActs = new Array<number>(hidden);
  for (let j = 0; j < hidden; j++) {
    let z = snap.bHidden[j];
    for (let i = 0; i < 15; i++) {
      z += pixels[i] * snap.wHidden[i][j];
    }
    zHidden[j] = z;
    hiddenActs[j] = sigmoid(z);
  }

  const zOut = [snap.bOut[0], snap.bOut[1], snap.bOut[2]];
  for (let j = 0; j < hidden; j++) {
    const hj = hiddenActs[j];
    for (let c = 0; c < 3; c++) {
      zOut[c] += hj * snap.wOut[j][c];
    }
  }
  return { zHidden, hiddenActs, zOut, probs: softmax(zOut) };
}
