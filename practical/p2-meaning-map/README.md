# P2 — Meaning Map: Word Vectors, Live

A practical example: watch a computer learn what words mean, from nothing but
a text. Every word starts at a random spot on a map. As word2vec reads the
text, the words drift: `king` finds `queen`, `paris` finds `london` and
`rome`, `fox` finds `wolf` and `rabbit`. After one pass over the text,
every coloured word sits closest to another word of its own colour.

Nobody tells it that a king and a queen are both royalty. All it ever sees is
**which words appear near which other words**.

In the web app's **Lab** tab you can:

- **Train** on the built-in stories, on *Alice in Wonderland*, or on **any text
  you paste in**, and watch the words move, slowly or at full speed. Click a
  word to see its real nearest words.
- **Step** through training one update at a time: the sentence the pair came
  from, the noise words, and every dot product, sigmoid and nudge.
- **Use** the vectors the way search engines and chatbots do: search by
  meaning, solve analogies like `man : king :: woman : ?`, and play a
  hot-or-cold guessing game scored by your own vectors.

## Built on these modules

Nothing here is new. Every piece comes from a module:

| Module | What this example uses from it |
|--------|--------------------------------|
| [02 Backpropagation](../../02-multilayer-backprop-1986/README.md) | Gradient descent: each update moves the vectors a small step downhill on the loss, through a sigmoid, by the chain rule. |
| [03 Softmax & matrices](../../03-multiclass-softmax-1989/README.md) | A word's vector is one row of a weight matrix (a one-hot input times the matrix picks that row), and the blame on each score is the familiar "probability − target". |
| [06b Word embeddings](../../06b-word-embeddings-2013/README.md) | The training method itself: Skip-Gram with negative sampling, thinning frequent words, cosine similarity, analogies and the PCA map. |

What this example adds is **watching it happen**: Lesson 06b trains with NumPy
and shows the result; here the same algorithm runs in your browser, one pair at
a time, while the map redraws 60 times a second.

## Project structure

```txt
practical/p2-meaning-map/
├── README.md              ← you are here
├── package.json           ← no dependencies; `npm run train`, `npm test` (Node.js 20+)
├── train.js               ← train in the terminal and print one row per epoch
├── engine/                ← plain JavaScript shared by the terminal and the browser
│   ├── corpus.js          ← text → words → ids, the vocabulary and the noise-word table
│   ├── word2vec.js        ← Skip-Gram with negative sampling, trained a few pairs at a time
│   ├── similarity.js      ← cosine, nearest words, analogies, the "grouped right" score
│   ├── projection.js      ← the live 2D map: PCA plus turning each frame to match the last
│   ├── presets.js         ← the two built-in texts, their settings and coloured word groups
│   └── random.js          ← a seeded random number generator (same seed → same run)
├── corpora/               ← royal_kingdom.txt (from Lesson 06b) and alice.txt (from Lesson 06a)
├── tests/                 ← engine tests (`npm test`)
└── docs/
    └── HOW_IT_WORKS.md    ← the training loop, one update, the live map, and what to try
```

The web app imports `engine/` directly (`webapp/frontend/src/demos/meaning/`),
so the browser runs exactly the code the terminal runs. A run is
deterministic: the same text, settings and seed give the same vectors to the
last digit, whatever speed you watch it at.

## Quick start

In the web app: open **Practical examples → P2 Meaning map → Lab**, press
**Start training** and watch the first epoch at **Slow** speed.

In the terminal (Node.js 20 or newer, nothing to install):

```bash
cd practical/p2-meaning-map

npm run train                              # royal stories, 24 numbers per word, 30 epochs (~1 s)
npm run train -- --corpus alice            # Alice's Adventures in Wonderland
npm run train -- --file ~/notes.txt        # any plain-text file
npm run train -- --dim 2                   # 2 numbers per word: the map is the vectors
npm run train -- --trace                   # one update in slow motion
npm test                                   # engine tests (~1 s)
```

## What you'll see

`npm run train` on the royal stories (seed 1). "Grouped right" counts the 29
coloured words whose nearest coloured word has the same colour, measured with
all 24 numbers and, separately, with distances on the 2D map. By chance it
would be about 23%.

```txt
Epoch |   Pairs | Learn rate | Loss   | Avg cos | Grouped right (D numbers) | (on the map)
------------------------------------------------------------------------------------------
    0 |       0 |     0.0500 |   --   |  -0.003 |                6/29 (21%) | 3/29 (10%)
    1 |   34248 |     0.0500 | 2.5804 |  +0.423 |              29/29 (100%) | 14/29 (48%)
    2 |   34248 |     0.0488 | 2.0541 |  +0.322 |              29/29 (100%) | 17/29 (59%)
   10 |   34248 |     0.0388 | 1.8917 |  +0.243 |              29/29 (100%) | 27/29 (93%)
   30 |   34248 |     0.0138 | 1.7892 |  +0.224 |               28/29 (97%) | 24/29 (83%)

After training:
  king      → queen +0.98, protected +0.50, man +0.50, horse +0.46, wise +0.43
  paris     → london +0.91, rome +0.68, capital +0.53, grand +0.53, admired +0.52
  fox       → clever +0.76, rabbit +0.72, wolf +0.67, swift +0.64, hunted +0.60
  mother    → father +0.77, gentle +0.58, garden +0.55, river +0.53, kitchen +0.52

Analogies (a is to b as c is to ?  →  words nearest to b − a + c):
  man : king :: woman : ?   → queen +0.94, protected +0.55, horse +0.53
  boy : prince :: girl : ?   → princess +0.95, rode +0.60, with +0.59
```

- **Before training** `king`'s nearest words are `capital`, `help` and
  `london`: random vectors, random neighbours.
- **After one epoch** (34,248 pairs, a fraction of a second) every coloured word
  already sits nearest a word of its own colour, in all 24 numbers.
- **The map lags behind.** On the flat map only 14 of 29 are grouped right
  after epoch 1, and 24 of 29 at the end. The map is a shadow of 24 numbers:
  `protected` is `king`'s second-nearest word but sits far away on the map.

## Reading order

1. [Lesson 06b](../../06b-word-embeddings-2013/README.md) if you haven't yet:
   it explains Skip-Gram, negative sampling and cosine similarity step by step.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): the training loop, one update
   with real numbers, how the live map stays steady, and what the scores mean.
3. [engine/word2vec.js](engine/word2vec.js): `trainPair()` is the whole update,
   in about 25 lines.
4. Train it in the Lab, paste in your own text, then try the exercises at the
   end of `HOW_IT_WORKS.md`.
