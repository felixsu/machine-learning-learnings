# How the Meaning Map Learns

The whole example is one loop. The text is cut into (center word, neighbour)
pairs; each pair nudges a few word vectors; and between animation frames the
vectors are flattened onto a 2D map:

```mermaid
flowchart LR
    Text["text<br/>(corpora/*.txt or pasted)"] -->|"words → ids<br/>(corpus.js)"| Pairs["shuffled pairs<br/>(center, neighbour)"]
    Pairs -->|"one pair and<br/>K noise words"| Update["one SGD update<br/>(word2vec.js)"]
    Update -->|"W_in, W_out<br/>V × D numbers"| Vectors["word vectors"]
    Vectors -->|"PCA, then turn to<br/>match last frame"| Map["2D map<br/>(projection.js)"]
    Vectors -->|"cosine"| Use["nearest words, analogies,<br/>hot or cold (similarity.js)"]
```

Every number on this page comes from running the code in this folder
(`npm run train`, seed 1, unless it says otherwise).

---

## 1. From text to training pairs (`corpus.js`, `word2vec.js`)

**Words and the vocabulary.** The text is lowercased and cut into runs of
letters a–z, exactly like Lesson 06b: `"Alice's tea-party!"` becomes `alice`,
`s`, `tea`, `party`. Words that appear too rarely to learn anything are
dropped:

| Text | Words in it | Keep words seen at least | Vocabulary V |
|------|------------:|-------------------------:|-------------:|
| Royal & everyday stories | 5,710 | 2 times | 136 |
| *Alice's Adventures in Wonderland* | 27,354 | 6 times | 596 |

**Two tables of numbers.** Every vocabulary word gets two vectors of D numbers
each, filled with small random numbers: `W_in[w]` (the word as the center) and
`W_out[w]` (the word as somebody's neighbour). With V = 136 and D = 24 that is
2 × 136 × 24 = 6,528 numbers to learn. The map always shows `W_in`, the
classic word2vec output.

**One epoch** is one pass over the text:

1. **Thin out frequent words** (Alice only). "the" and "and" are dropped at
   random with Mikolov's rule from 06b, so they don't drown out the rest.
2. **List the pairs.** Every word is a center once; every word within the
   window (±3) is its neighbour. On Alice the window size is drawn at random
   between 1 and 3 for each center, so close neighbours count more.
3. **Shuffle** the pairs, so the text isn't learned in reading order.
4. **Train each pair** (section 2).
5. **Lower the learning rate** a little: from 0.05 in epoch 1 down to 25% of
   that in the last epoch.

The royal stories give 34,248 pairs per epoch, Alice about 60,000. A full run
(30 epochs on the stories, 16 on Alice) trains about a million pairs and takes
under a second in Node.js. The browser shows the same run slowed down, so you
can watch it.

## 2. One update, with real numbers (`trainPair`)

`npm run train -- --trace` trains until the first pair whose center is `king`
(91 pairs in), then shows that one update:

```txt
Sentence: spoke kindly because the [king] <was> a gentle father merchants

Word         | target | dot before | sigmoid | blame (p − y) | dot after | sigmoid after
-------------+--------+------------+---------+---------------+-----------+--------------
was          |   1    |    +0.0526 | 0.5131  |       -0.4869 |   +0.0664 | 0.5166
to           |   0    |    +0.0692 | 0.5173  |       +0.5173 |   +0.0524 | 0.5131
sent         |   0    |    +0.0631 | 0.5158  |       +0.5158 |   +0.0487 | 0.5122
with         |   0    |    -0.0599 | 0.4850  |       +0.4850 |   -0.0765 | 0.4809
city         |   0    |    +0.0718 | 0.5179  |       +0.5179 |   +0.0582 | 0.5146
the          |   0    |    +0.0539 | 0.5135  |       +0.5135 |   +0.0415 | 0.5104

Loss for this example: 4.2345 → 4.1905 (learning rate 0.05)
```

The real neighbour `was` has target 1. The five **noise words** were drawn at
random, in proportion to how common they are (raised to the power 0.75, as in
06b), and have target 0. For each target word with vector $u$, and the center
word's vector $v$:

```math
p = \sigma(v \cdot u) = \frac{1}{1 + e^{-v \cdot u}}, \qquad \text{blame} = p - y
```

This is a tiny logistic regression: "do these two words appear together?". The
loss for the whole example is the cross-entropy of all six answers:

```math
L = -\log \sigma(v \cdot u_{+}) - \sum_{k=1}^{K} \log\bigl(1 - \sigma(v \cdot u_k)\bigr)
```

Its slope with respect to each dot product is just the blame $p - y$ (Lesson
03's rule), and the chain rule (Lesson 02) turns that into a step for each
vector, with learning rate $\eta$:

```math
u \leftarrow u - \eta\,(p - y)\,v \qquad\qquad v \leftarrow v - \eta \sum_{\text{all 6 targets}} (p - y)\,u
```

Read the table with that in mind:

- At the start every dot product is near 0, so every $p$ is near 0.5 and
  every blame is about ±0.5: the model is equally unsure about everything.
- `was` has blame −0.4869, so `king` and `was` move **toward** each other: their
  dot product rises from +0.0526 to +0.0664.
- Each noise word has blame about +0.5, so it moves **away**: `the` drops from
  +0.0539 to +0.0415.
- The loss for this example falls from 4.2345 to 4.1905. One step is tiny;
  a million of them make the map.

The code is the same formulas, in `trainPair()`:

```txt
for each target word (the neighbour, then the K noise words):
  dot = W_in[center] · W_out[word];   p = sigmoid(dot);   g = p − y
  grad += g · W_out[word]                  // collect the center word's step
  W_out[word] −= lr · g · W_in[center]     // the target word moves now
W_in[center] −= lr · grad                  // the center word moves once, at the end
```

Lesson 06b does the same with NumPy, 128 pairs at a time. Here every pair is
applied straight away (plain stochastic gradient descent, as in Mikolov's
original C program), so a single step can be shown on its own. In the Lab, the
**Step** view shows this table, the sentence and the D products inside the dot
product for any pair you like.

## 3. What happens in the first epoch

Most of the movement happens in the first epoch. Training the royal stories
pair by pair and measuring along the way:

| Pairs trained | Avg cosine between any two words | Coloured words grouped right | `king`'s nearest words |
|--------------:|---------------------------------:|-----------------------------:|------------------------|
| 0 | −0.003 | 6 / 29 | capital, help, london |
| 1,000 | +0.010 | 5 / 29 | capital, proud, london |
| 2,000 | +0.138 | 6 / 29 | capital, a, of |
| 5,000 | **+0.722** | 10 / 29 | when, london, queen |
| 10,000 | +0.792 | 19 / 29 | queen, he, through |
| 20,000 | +0.599 | 26 / 29 | queen, guard, inherit |
| 34,248 (end of epoch 1) | +0.423 | **29 / 29** | queen, guard, protected |

The same two phases as Lesson 06b's
[section 7](../../../06b-word-embeddings-2013/docs/HOW_IT_WORKS.md#7-where-do-the-numbers-come-from-from-random-noise-to-meaning):

1. **Everything moves together.** Every word is pulled toward the same common
   neighbours ("the", "a", "of"), so by 5,000 pairs all vectors point roughly
   the same way: the average cosine jumps from 0 to +0.72. On the map, the
   cloud collapses and swings around as one.
2. **Words separate by their company.** From about 10,000 pairs, words with
   different neighbours are pushed apart by the noise words, the average cosine
   falls, and the groups appear. By the end of epoch 1 all 29 coloured words
   have a same-coloured nearest word.

The remaining 29 epochs mostly sharpen what is there: the loss creeps from
2.5804 to 1.7892, and `king ↔ queen` rises to +0.98.

## 4. The live map (`projection.js`)

A word has 24 numbers; a screen has 2. The map uses **PCA** (Lesson 06b
[section 11](../../../06b-word-embeddings-2013/docs/HOW_IT_WORKS.md#11-seeing-24-dimensions-on-a-flat-screen-pca-in-5-lines-of-numpy)):
scale every vector to length 1 (cosine cares about direction only), subtract
the average, and find the two directions in which the words spread out most.
Each word's map position is how far it lies along those two directions.

06b draws its replay on the axes of the *finished* model, so its map never
jumps. A live map can't know the finished model, so it recomputes PCA every
frame, and that causes a problem: any rotation or mirror image of the two best
directions is an equally good answer. Frame by frame the answer can flip, and
the whole map would spin.

The fix is to turn (and if needed mirror) each new map so it lies as close as
possible to the previous one. With $Y$ the new 2D points and $P$ the previous
ones, find the 2 × 2 rotation or reflection $R$ that minimises the total
distance $\lVert Y R - P \rVert$. In 2D this has a closed form: with
$M = Y^\top P$,

```math
\theta_{\text{rotate}} = \operatorname{atan2}(M_{10} - M_{01},\; M_{00} + M_{11}),
\qquad
\theta_{\text{mirror}} = \operatorname{atan2}(M_{01} + M_{10},\; M_{00} - M_{11})
```

and whichever of the two fits better wins (`alignRotation()`). This is called
the **orthogonal Procrustes problem**. Turning and mirroring never change any
distance on the map, so they can't make the map more or less truthful: they
only stop it spinning. On top of that the dots glide toward their new
positions and the visible area eases in and out, so the eye can follow a word.

**With D = 2 nothing is flattened.** The two numbers of each word are drawn
directly, x and y, so the dots *are* the vectors.

**The map is a shadow.** PCA keeps the two directions with the most spread
and throws the rest away, so two words can look close on the map and be far
apart in 24 numbers, or the other way round. That's why the Lab measures
"grouped right" twice, with all D numbers and with map distances, and why
clicking a word lists its true nearest words. After the full royal run, 28 of
29 coloured words are grouped right in 24 numbers but only 24 of 29 on the map.

## 5. How many numbers per word?

The same royal run with different D (`npm run train -- --dim 2`, etc.):

| D | Numbers to learn | Final loss | Avg cosine | Grouped right (D numbers) | (on the map) | man : king :: woman : ? |
|--:|-----------------:|-----------:|-----------:|--------------------------:|-------------:|-------------------------|
| 2 | 544 | 2.4791 | +0.619 | 21 / 29 | 20 / 29 | brother |
| 8 | 2,176 | 2.0054 | +0.338 | 27 / 29 | 22 / 29 | queen |
| 24 | 6,528 | 1.7892 | +0.224 | 28 / 29 | 24 / 29 | queen |
| 48 | 13,056 | 1.7635 | +0.204 | 29 / 29 | 28 / 29 | queen |

- **D = 2 is too few.** With 2 numbers, a cosine only measures the angle of an
  arrow on a flat page, so hundreds of words must share a few directions:
  `king`'s nearest words are `mother`, `queen`, `guard`, `a` and `help`, all at
  +1.00. In the Lab the trained words squeeze onto one curved band.
- **D = 8 already works on this small text**, but the words stay crowded (an
  average cosine of +0.338): `fox`'s neighbours include `walked` and `throne`.
- **More numbers spread the words out**: the average cosine falls and the loss
  keeps dropping. Real models use hundreds of numbers per word because real
  vocabularies have tens of thousands of words (Lesson 06b section 10).

## 6. Real writing: *Alice in Wonderland*

The royal stories were written so that kings, queens and capitals appear in
matching sentences. Alice was not. `npm run train -- --corpus alice`:

```txt
Epoch |   Pairs | Learn rate | Loss   | Avg cos | Grouped right (D numbers) | (on the map)
    0 |       0 |     0.0500 |   --   |  -0.000 |                4/34 (12%) | 5/34 (15%)
    1 |   60096 |     0.0500 | 3.0031 |  +0.788 |                5/34 (15%) | 9/34 (26%)
    2 |   60218 |     0.0477 | 2.6346 |  +0.668 |               19/34 (56%) | 8/34 (24%)
   16 |   59773 |     0.0148 | 2.3846 |  +0.269 |               21/34 (62%) | 14/34 (41%)

After training:
  rabbit    → white +0.79, distance +0.75, hastily +0.69, fan +0.64, read +0.61
  hatter    → hare +0.80, dormouse +0.76, march +0.76, butter +0.71, isn +0.71
  three     → gardeners +0.83, two +0.75, these +0.75, soldiers +0.75, white +0.69
```

- The **average cosine** goes +0.788 after epoch 1, then down to +0.269: the
  same two phases, and almost exactly 06b's numbers (+0.81 and +0.27).
- 21 of 34 coloured words end up grouped right. That is far above chance
  (about 23%) but not perfect, because the groups are ours, not Carroll's:
  `three` keeps company with `gardeners` and `soldiers` (the playing-card
  gardeners), not with `four`.
- The neighbours tell the story of the book: the `hatter` sits with the March
  `hare` and the `dormouse`, and the `rabbit` is `white`.
- Analogies are rough: `two : three :: four : ?` gives `times` first and
  `five` second. 27,000 words is very little text (06b section 6).

## 7. Your own text

Paste any English text into the Lab, or run `npm run train -- --file your.txt`.
Settings come from its length (`optionsForText()` in `presets.js`):

| Text length | Keep words seen at least | Thin out frequent words | Epochs |
|-------------|-------------------------:|-------------------------|-------:|
| under 10,000 words | 2 times | no | enough for about a million pairs, 4 to 40 |
| 10,000 to 50,000 | 5 times | yes | the same rule |
| over 50,000 | 8 times | yes | the same rule |

The map labels the 36 most frequent words that aren't stop words ("the",
"of", "and"…). What works well:

- **Longer is better.** A few pages give rough neighbours; a whole book from
  Project Gutenberg gives clear ones.
- **One topic with repeated names**: a manual, a set of recipes, a season of
  match reports. Words that are used in the same way end up together.
- The text never leaves your browser.

## 8. Key terms

| Term | Meaning |
|------|---------|
| **Word vector (embedding)** | The D numbers learned for a word. Words used in similar company end up with similar vectors. |
| **Center word, neighbour** | One training pair: a word, and a word within the window around it. |
| **Noise word (negative sample)** | A random word the center should *not* predict; target 0. |
| **Epoch** | One pass over all the pairs in the text. |
| **Cosine similarity** | The cosine of the angle between two vectors: 1 = same direction, 0 = unrelated. |
| **Average cosine** | The cosine between two random words. A similarity only means something compared with it. |
| **PCA** | Finding the directions in which the vectors spread out most; the map uses the top two. |
| **Procrustes alignment** | Turning or mirroring this frame's map to match the last one, so it doesn't spin. |
| **Grouped right** | The share of coloured words whose nearest coloured word has the same colour. |

---

## 9. Exercises

1. **Watch the two phases.** In the Lab, train the royal stories at **Slow**.
   Watch the *Avg cosine* readout: when does it peak, and what does the map do
   at that moment? Compare with the table in section 3.
2. **Step before and after.** Press **Reset**, open **Step**, set the center
   word to `king` and step a few times: every blame is about ±0.5. Now train to
   the end and step again. Why are the blames for the noise words now close to
   0 (in one trained step, the noise word `studied` got +0.0004), while the
   real neighbour can still get a large one?
3. **Two numbers per word.** Run `npm run train -- --dim 2` and compare with
   section 5. `man : king :: woman : ?` gives `brother`. Why can't a 2D arrow
   from `man` to `king` carry the meaning "royal" without also changing other
   things?
4. **Fewer noise words.** Run `npm run train -- --negatives 1`. The final loss
   is 0.8220, much lower than 1.7892. Is the model better? (No: 27 of 29 are
   grouped right instead of 28. The loss adds up one term per noise word, so
   losses with different K can't be compared.)
5. **A smaller window.** Run `npm run train -- --window 1`. There are only
   11,418 pairs per epoch and 25 of 29 words are grouped right; `king`'s nearest
   words include `italy` (+0.58). What does a word's very next neighbour tell
   you, and what does it miss?
6. **Luck of the draw.** Run `npm run train -- --seed 2` and `-- --seed 3`.
   On the map the final scores are 26 and 24 of 29, while in 24 numbers they
   are 29 and 28. Which of the two scores would you trust to compare settings?
7. **Your own text.** Paste a long article or a book chapter into the Lab. Pick
   a word you know well, click it, and check its nearest words. Then play hot
   or cold on your own text: what makes a secret word easy to find?
8. **Match the code to Lesson 06b.** Put `trainPair()` in `engine/word2vec.js`
   next to `train_batch()` in `06b-word-embeddings-2013/word2vec.py`. Find the
   blame $p - y$, the step for the context and noise vectors, and the step for
   the center vector in both.
