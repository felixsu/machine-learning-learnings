// The word2vec engine lives in the practical example's own folder
// (practical/p2-meaning-map/engine) and is imported as-is, so the browser runs
// exactly the code `npm run train` runs in the terminal. This file is the one
// place the web app reaches into it, plus the types the UI needs (the engine
// is plain JavaScript).

export { tokenize } from "@practical/p2-meaning-map/engine/corpus.js";
export { PRESETS, STOP_WORDS, coloredWords, labelWordsForText, optionsForText } from "@practical/p2-meaning-map/engine/presets.js";
export { LiveProjection } from "@practical/p2-meaning-map/engine/projection.js";
export {
  analogy,
  averageCosine,
  cosine,
  groupScore,
  groupScoreChance,
  nearestNeighbours,
  unitVectors,
} from "@practical/p2-meaning-map/engine/similarity.js";
export { Word2VecTrainer } from "@practical/p2-meaning-map/engine/word2vec.js";

export type PresetId = "royal" | "alice";
export type CorpusId = PresetId | "custom";

/** The built-in texts are loaded on demand (Alice is 144 KB). */
export const PRESET_TEXT: Record<PresetId, () => Promise<string>> = {
  royal: () => import("@practical/p2-meaning-map/corpora/royal_kingdom.txt?raw").then((m) => m.default),
  alice: () => import("@practical/p2-meaning-map/corpora/alice.txt?raw").then((m) => m.default),
};

export interface Neighbour {
  id: number;
  cos: number;
}

export interface ExampleRow {
  word: number;
  target: 0 | 1;
  dot: number;
  p: number;
  blame: number;
}

export interface SentenceToken {
  word: string;
  role: "center" | "context" | "other";
  inVocab: boolean;
  kept: boolean;
}

/** Everything about one slow-motion training step (Word2VecTrainer.stepDetailed). */
export interface StepDetail {
  found: true;
  skipped: number;
  center: number;
  context: number;
  negatives: number[];
  offset: number;
  lr: number;
  before: { rows: ExampleRow[]; loss: number };
  after: { rows: ExampleRow[]; loss: number };
  vectorsBefore: { center: number[]; context: number[]; negatives: number[][] };
  vectorsAfter: { center: number[]; context: number[]; negatives: number[][] };
  sentence: SentenceToken[];
  epoch: number;
}
