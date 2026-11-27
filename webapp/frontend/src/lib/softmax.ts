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
