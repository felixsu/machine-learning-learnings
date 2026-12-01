// The two built-in texts, their training settings (the same as Lesson 06b's
// train_embeddings.py), and the words coloured on the map. The texts
// themselves are in ../corpora/: Node reads them from disk, the browser
// bundles them.

export const PRESETS = {
  royal: {
    id: "royal",
    name: "Royal & everyday stories",
    file: "royal_kingdom.txt",
    about: "630 short made-up sentences (5,710 words) from Lesson 06b, written so that kings, queens, families and capital cities appear in balanced, matching sentences.",
    options: { minCount: 2, maxVocab: 200, epochs: 30, learningRate: 0.05, dynamicWindow: false, subsample: 0 },
    groups: [
      { name: "Royalty", color: "#2a78d6", words: ["king", "queen", "prince", "princess", "crown", "throne", "palace", "kingdom"] },
      { name: "Family & people", color: "#eb6834", words: ["man", "woman", "boy", "girl", "father", "mother", "brother", "sister"] },
      { name: "Capitals & lands", color: "#1baf7a", words: ["paris", "france", "rome", "italy", "london", "england", "capital"] },
      { name: "Woodland", color: "#8a5cf6", words: ["fox", "wolf", "rabbit", "lion", "forest", "garden"] },
    ],
    analogies: [
      ["man", "king", "woman"],
      ["france", "paris", "italy"],
      ["boy", "prince", "girl"],
    ],
    probe: ["king", "paris", "fox", "mother"],
  },
  alice: {
    id: "alice",
    name: "Alice's Adventures in Wonderland",
    file: "alice.txt",
    about: "Lewis Carroll's 1865 novel (about 27,000 words): real writing, with no sentences arranged for the computer.",
    options: { minCount: 6, maxVocab: 1200, epochs: 16, learningRate: 0.05, dynamicWindow: true, subsample: 1e-3 },
    groups: [
      { name: "Characters", color: "#2a78d6", words: ["alice", "rabbit", "queen", "king", "hatter", "hare", "dormouse", "cat", "duchess", "mouse"] },
      { name: "Speech & mind", color: "#eb6834", words: ["said", "thought", "cried", "asked", "replied", "remarked", "knew", "looked"] },
      { name: "Numbers & size", color: "#1baf7a", words: ["two", "three", "four", "five", "little", "large", "small", "long"] },
      { name: "Places & things", color: "#8a5cf6", words: ["garden", "door", "table", "tea", "head", "hand", "eyes", "voice"] },
    ],
    analogies: [
      ["king", "queen", "he"],
      ["two", "three", "four"],
    ],
    probe: ["rabbit", "hatter", "three", "said"],
  },
};

/**
 * Settings for a text you paste in, chosen from its length:
 * rarer words are dropped from longer texts, frequent words are thinned out
 * once the text is long enough to have very frequent words, and the number of
 * epochs is picked so a run trains about a million pairs.
 */
export function optionsForText(tokenCount) {
  return {
    minCount: tokenCount < 10_000 ? 2 : tokenCount < 50_000 ? 5 : 8,
    maxVocab: 1200,
    epochs: Math.max(4, Math.min(40, Math.round(1_000_000 / Math.max(1, tokenCount * 4)))),
    learningRate: 0.05,
    dynamicWindow: true,
    subsample: tokenCount >= 10_000 ? 1e-3 : 0,
  };
}

/** Very common words that make poor labels on a map of your own text. */
export const STOP_WORDS = new Set(
  (
    "a about after again all also an and any are as at be been before but by can could did do does down for from had has have he her here him his how i if in into is it its just like made make many may me more most much must my no not now of on one only or other our out over said she should so some such than that the their them then there these they this those through to too under up upon very was we were what when where which while who will with would you your s t"
  ).split(" "),
);

/**
 * Words to label on the map of a pasted text (it has no colour groups):
 * the most frequent words that aren't stop words.
 */
export function labelWordsForText(vocab, count = 36) {
  return vocab.words.filter((w) => !STOP_WORDS.has(w) && w.length > 1).slice(0, count);
}

/** Group ids and colours for the words of a preset that made it into the vocabulary. */
export function coloredWords(preset, vocab) {
  const ids = [];
  const groups = [];
  preset.groups.forEach((g, gi) => {
    for (const w of g.words) {
      const id = vocab.id(w);
      if (id >= 0) {
        ids.push(id);
        groups.push(gi);
      }
    }
  });
  return { ids, groups };
}
