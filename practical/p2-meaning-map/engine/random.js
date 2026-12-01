// A small seeded random number generator, so a training run is the same every
// time: same seed → same starting vectors, same noise words, same map.
// (Math.random() can't be seeded.)

/**
 * mulberry32: 32 bits of state, good enough for shuffling and sampling.
 * @param {number} seed any integer
 */
export function createRng(seed) {
  let state = (Math.imul(seed | 0, 0x9e3779b1) ^ 0x6d2b79f5) >>> 0;
  let spare = null;

  /** Uniform number in [0, 1). */
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  /** Whole number in 0 … n-1. */
  const int = (n) => Math.floor(next() * n);

  /** Standard normal number (mean 0, spread 1), by the Box–Muller method. */
  const normal = () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = next();
    const v = next();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };

  return { next, int, normal };
}
