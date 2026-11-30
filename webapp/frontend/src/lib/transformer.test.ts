import { describe, expect, it } from "vitest";
import fixture from "./__fixtures__/transformer_forward.json";
import { decodeRawGptWeights, erf, forwardGpt, type RawGpt } from "./transformer";

interface Case {
  ids: number[];
  weights: RawGpt;
  logits: number[][];
  attention: number[][][][]; // (layers, heads, T, T)
}

describe("forward pass matches lesson 06c gpt.py (PyTorch, float64)", () => {
  it.each(["learned", "sinusoidal"] as const)("%s positions: logits and every attention weight to 12 decimals", (pos) => {
    const f = (fixture as unknown as Record<string, Case>)[pos];
    const model = decodeRawGptWeights(f.weights);
    const { logits, attention } = forwardGpt(model, f.ids);

    const T = f.ids.length;
    expect(logits).toHaveLength(T);
    f.logits.forEach((row, t) => row.forEach((v, c) => expect(logits[t][c]).toBeCloseTo(v, 12)));

    expect(attention).toHaveLength(f.attention.length);
    f.attention.forEach((layer, l) =>
      layer.forEach((head, h) =>
        head.forEach((row, t) => row.forEach((v, s) => expect(attention[l][h][t * T + s]).toBeCloseTo(v, 12))),
      ),
    );
  });

  it("erf is accurate to ~1e-14 (GELU depends on it)", () => {
    // Reference values of the error function.
    expect(erf(0)).toBe(0);
    expect(erf(0.5)).toBeCloseTo(0.5204998778130465, 14);
    expect(erf(1)).toBeCloseTo(0.8427007929497149, 14);
    expect(erf(-2)).toBeCloseTo(-0.9953222650189527, 14);
    expect(erf(3.5)).toBeCloseTo(0.9999992569016276, 14);
  });
});
