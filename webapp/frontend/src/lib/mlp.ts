// The lesson 02 network's forward pass, mirrored from mlp.py so the browser can
// draw the output region for any snapshot of weights. Training itself always
// runs in Python (the backend); this file only *evaluates* a snapshot.
//
// Flat weight order (see webapp/backend/app/demos/mlp.py):
//   h1.w1, h1.w2, h1.b, h2.w1, h2.w2, h2.b, ..., out.w_h1, ..., out.w_hH, out.b

export function sigmoid(z: number): number {
  const c = Math.max(-60, Math.min(60, z)); // same clamp as mlp.py
  return 1 / (1 + Math.exp(-c));
}

export interface Unflattened {
  wHidden: [number, number][];
  bHidden: number[];
  wOut: number[];
  bOut: number;
}

export function unflatten(flat: number[], hidden: number): Unflattened {
  const wHidden: [number, number][] = [];
  const bHidden: number[] = [];
  for (let j = 0; j < hidden; j++) {
    wHidden.push([flat[3 * j], flat[3 * j + 1]]);
    bHidden.push(flat[3 * j + 2]);
  }
  const wOut = flat.slice(3 * hidden, 4 * hidden);
  return { wHidden, bHidden, wOut, bOut: flat[4 * hidden] };
}

export function forward(net: Unflattened, x: [number, number]): { hidden: number[]; out: number } {
  const hidden = net.wHidden.map((w, j) => {
    // Same order of additions as mlp.py: sum(w * xi) + bias
    const z = w[0] * x[0] + w[1] * x[1] + net.bHidden[j];
    return sigmoid(z);
  });
  let zOut = 0;
  for (let j = 0; j < hidden.length; j++) zOut += net.wOut[j] * hidden[j];
  zOut += net.bOut;
  return { hidden, out: sigmoid(zOut) };
}
