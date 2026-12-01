// Flattening D-number word vectors onto a 2D map, frame after frame.
//
// Lesson 06b projects onto the axes of the *finished* model, so its replay
// never jumps. A live map doesn't know the finished model yet, so it does
// two things every frame:
//   1. PCA: find the two directions in which the (unit) word vectors spread
//      out most, and read each word's position along them (06b §11).
//   2. Alignment: PCA's answer may come out rotated or mirrored compared with
//      the last frame (any rotation of the same two directions is an equally
//      good answer). Turn and/or flip the new map so it lies as close as
//      possible to the previous one (the "orthogonal Procrustes" problem).
//      Words then drift smoothly instead of the whole map spinning.
//
// With D = 2 nothing is flattened: the dots are the vectors themselves.

/** Top-2 principal axes of the centred rows of X (V × D), by power iteration. */
export function principalAxes(X, V, D, warmStart = null, iterations = 30) {
  // Covariance C = Xᵀ X (D × D), from rows that are already centred.
  const C = new Float64Array(D * D);
  for (let i = 0; i < V; i++) {
    const r = i * D;
    for (let a = 0; a < D; a++) {
      const xa = X[r + a];
      if (xa === 0) continue;
      for (let b = a; b < D; b++) C[a * D + b] += xa * X[r + b];
    }
  }
  for (let a = 0; a < D; a++) for (let b = 0; b < a; b++) C[a * D + b] = C[b * D + a];

  const axes = [];
  for (let k = 0; k < 2; k++) {
    let v = warmStart ? Float64Array.from(warmStart[k]) : Float64Array.from({ length: D }, (_, d) => Math.cos(1 + d * (k + 1.3)));
    for (let it = 0; it < iterations; it++) {
      const w = new Float64Array(D);
      for (let a = 0; a < D; a++) {
        let s = 0;
        for (let b = 0; b < D; b++) s += C[a * D + b] * v[b];
        w[a] = s;
      }
      // Stay at right angles to the first axis (Gram–Schmidt).
      for (const prev of axes) {
        const p = w.reduce((s, x, d) => s + x * prev[d], 0);
        for (let d = 0; d < D; d++) w[d] -= p * prev[d];
      }
      const n = Math.sqrt(w.reduce((s, x) => s + x * x, 0));
      if (n < 1e-15) break;
      for (let d = 0; d < D; d++) w[d] /= n;
      v = w;
    }
    axes.push(v);
  }
  return axes;
}

/**
 * The 2 × 2 turn-or-flip R that puts Y (rows of 2D points) closest to P:
 * minimise |Y R − P|. Closed form for 2D: compare the best rotation with the
 * best reflection. Returns [r00, r01, r10, r11].
 */
export function alignRotation(Y, P, n) {
  let m00 = 0, m01 = 0, m10 = 0, m11 = 0; // M = Yᵀ P
  for (let i = 0; i < n; i++) {
    const y0 = Y[2 * i], y1 = Y[2 * i + 1], p0 = P[2 * i], p1 = P[2 * i + 1];
    m00 += y0 * p0;
    m01 += y0 * p1;
    m10 += y1 * p0;
    m11 += y1 * p1;
  }
  const rot = Math.hypot(m00 + m11, m10 - m01);
  const ref = Math.hypot(m00 - m11, m01 + m10);
  if (rot >= ref) {
    const t = Math.atan2(m10 - m01, m00 + m11);
    const c = Math.cos(t), s = Math.sin(t);
    return [c, -s, s, c];
  }
  const t = Math.atan2(m01 + m10, m00 - m11);
  const c = Math.cos(t), s = Math.sin(t);
  return [c, s, s, -c];
}

export class LiveProjection {
  constructor() {
    this.reset();
  }

  /** Forget the previous frame (after a new training run starts). */
  reset() {
    this.axes = null;
    this.previous = null;
  }

  /**
   * 2D map coordinates for all V words: Float64Array [x0, y0, x1, y1, …].
   * @param {Float64Array} W the word vectors (W_in), V × D
   */
  project(W, V, D) {
    const out = new Float64Array(2 * V);
    if (D === 2) {
      out.set(W.subarray(0, 2 * V));
      return out;
    }
    // Unit vectors (direction is what cosine measures), centred.
    const X = new Float64Array(V * D);
    const mean = new Float64Array(D);
    for (let i = 0; i < V; i++) {
      let n = 0;
      for (let d = 0; d < D; d++) n += W[i * D + d] ** 2;
      const inv = 1 / Math.max(Math.sqrt(n), 1e-12);
      for (let d = 0; d < D; d++) {
        X[i * D + d] = W[i * D + d] * inv;
        mean[d] += X[i * D + d] / V;
      }
    }
    for (let i = 0; i < V; i++) for (let d = 0; d < D; d++) X[i * D + d] -= mean[d];

    this.axes = principalAxes(X, V, D, this.axes, this.axes ? 6 : 60);
    const [a0, a1] = this.axes;
    for (let i = 0; i < V; i++) {
      let x = 0, y = 0;
      for (let d = 0; d < D; d++) {
        x += X[i * D + d] * a0[d];
        y += X[i * D + d] * a1[d];
      }
      out[2 * i] = x;
      out[2 * i + 1] = y;
    }
    if (this.previous && this.previous.length === out.length) {
      const [r00, r01, r10, r11] = alignRotation(out, this.previous, V);
      for (let i = 0; i < V; i++) {
        const x = out[2 * i], y = out[2 * i + 1];
        out[2 * i] = x * r00 + y * r10;
        out[2 * i + 1] = x * r01 + y * r11;
      }
    }
    this.previous = out;
    return out;
  }
}
