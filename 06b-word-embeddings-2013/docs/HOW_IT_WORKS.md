# How Word Embeddings Work (`word2vec` Skip-Gram with Negative Sampling)

This guide explains everything in [`word2vec.py`](../word2vec.py) and
[`train_embeddings.py`](../train_embeddings.py), building directly on
[Lesson 03](../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md) ($\text{prob} - \text{target}$
cross-entropy gradients and matrices) and
[Lesson 06a](../../06a-recurrent-networks-1997/docs/HOW_IT_WORKS.md) (sequences
and token vocabularies).

---

## 1. One-hot vectors vs dense embeddings — and why lookup = matrix multiply

Suppose our vocabulary has `V = 596` words (every word appearing at least 6 times
in *Alice's Adventures in Wonderland*):

| Representation | `"alice"` (ID `#10`) | `"rabbit"` (ID `#44`) | `"hatter"` (ID `#53`) | `"hare"` (ID `#109`) |
|----------------|---------------------:|----------------------:|----------------------:|---------------------:|
| **One-hot** (`596` numbers) | `[0, …, 1 at #10, …, 0]` | `[0, …, 1 at #44, …, 0]` | `[0, …, 1 at #53, …, 0]` | `[0, …, 1 at #109, …, 0]` |
| **Dense `D = 24`** (learned) | `[+0.01, −0.28, −0.17, …]` | `[−0.19, −0.04, +0.22, …]` | `[+0.21, −0.31, +0.09, …]` | `[+0.18, −0.25, +0.14, …]` |

With one-hot vectors, `dot("hatter", "hare") = 0.0000` because their `1`s sit in
different slots. With learned 24-number embeddings, `"hatter"` and `"hare"` sit at
almost the same angle (**cosine similarity `+0.7528`**)!

### Why an "embedding table" is secretly Lesson 03's first weight matrix

In Lesson 03, feeding a one-hot row `x` (`1 × V`) into a weight matrix `W_in`
(`V × D`) computed `x @ W_in`. Because `x` is `0` everywhere except `1` at index
`c`, multiplying by `x` throws away $V - 1$ rows and returns **row `c` of `W_in`
unchanged**:

```mermaid
flowchart LR
    OH["One-hot vector for 'alice'<br/>[0, 0, ..., 1 at #10, ..., 0]<br/>(1 × 596)"] -- "@ W_in (596 × 24)" --> MUL["595 multiplications by 0<br/>+ 1 multiplication by 1"]
    ID["Integer ID #10"] -- "W_in[10] (array indexing!)" --> ROW["Row #10 of W_in<br/>[+0.006, -0.278, -0.165, ...]<br/>(24 numbers)"]
    MUL --> ROW
```

So `W_in[center_id]` in [`word2vec.py`](../word2vec.py) is **mathematically
identical** to a linear neural layer — just `596×` faster because we skip
multiplying by 595 zeros!

---

## 2. The Skip-Gram game: predict nearby words from the center word

Slide a window of radius `window = 3` across a sentence from *Alice*:

```txt
Sentence :  ...  alice   followed   the   white   [ rabbit ]   down   the   hole  ...
Offsets  :                  -3       -2     -1     center      +1     +2     +3
```

When `"rabbit"` is the **center** word, **Skip-Gram** creates training pairs asking
the model to recognise its real neighbours:
`("rabbit", "white")`, `("rabbit", "down")`, `("rabbit", "followed")`, `("rabbit", "hole")`, …

*(Just like Mikolov's original C code, `Vocabulary.subsample` also randomly skips
ultra-frequent glue words like `"the"` — which appears `1,644` times in Alice! —
so content words like `"white"` and `"gloves"` get more informative training pairs.)*

---

## 3. Why Negative Sampling replaces full Softmax

How should `"alice"` score candidate context words? Give every word **two**
`D`-dimensional vectors:
- **`W_in[w]`**: used when `w` is the **center** word (`v_c`).
- **`W_out[w]`**: used when `w` is a **candidate context** word (`u`).

If we used Lesson 03's full $\text{softmax}(v_c W_{\text{out}}^{\top})$, every single `(center, context)`
pair would compute **all `V` dot products** (for Google News, `V = 1,000,000`
dot products *per word*!).

Mikolov's **Negative Sampling** shortcut turns one slow `V`-choice question into
**`1 + K` fast yes/no sigmoid questions** (`K = 5` by default):

1. **1 positive pair** `(center, true_context)` → target $y = 1$: we want
   $p_{\text{pos}} = \text{sigmoid}(v_c \cdot u_{\text{pos}})$ close to **`1.0`**.
2. **`K` random negative (noise) words** `(center, noise_k)` drawn from the
   dictionary (weighted by $\text{count}^{0.75}$ so rare words still get pushed) → target
   $y = 0$: we want $p_{\text{neg}} = \text{sigmoid}(v_c \cdot u_{\text{neg}})$ close to **`0.0`**.

![One Skip-Gram Negative Sampling step pulls positive neighbours together and pushes random noise words apart](images/sgns_pull_push.svg)

Look at the binary cross-entropy loss and its gradient — it is **Lesson 03's
exact `probability − target` rule**:

```math
\begin{aligned}
\text{loss} &= -\log p_{\text{pos}} - \sum_{k=1}^{K} \log\bigl(1 - p_{\text{neg}}[k]\bigr) \\
\text{blame}_{\text{pos}} &= p_{\text{pos}} - 1.0 && \leftarrow \text{always negative: pulls } v_c \text{ TOWARD } u_{\text{pos}} \\
\text{blame}_{\text{neg}} &= p_{\text{neg}} - 0.0 && \leftarrow \text{always positive: pushes } v_c \text{ AWAY from } u_{\text{neg}}
\end{aligned}
```

---

## 4. Worked example with real numbers (`--trace`)

Run `python3 train_embeddings.py --trace` (`D = 24`, `lr = 0.15`, `seed = 1`, with
`K = 3` distinct noise words from `alice.txt`):

- **Center word:** `"alice"` (`v_c = W_in[10]`)
- **True neighbour (`y = 1`):** `"rabbit"` (`u_pos = W_out[44]`)
- **Random noise words (`y = 0`):** `"table"`, `"three"`, `"queen"`

| Role & Pair | Dot $v_c \cdot u$ (before) | $\text{sigmoid}(\text{dot})$ | Blame ($p - y$) | Force on `"alice"` | $\text{sigmoid}(\text{dot})$ (after 1 step) |
|-------------|-----------------------:|---------------:|----------------:|--------------------|------------------------------:|
| **+1** `("alice", "rabbit")` | `−0.0302` | **`0.4925`** | **`−0.5075`** | $+0.15 \times 0.5075 \times u_{\text{rabbit}}$ (**pull closer!**) | **`0.4985`** (▲ up toward `1`) |
| **0** `("alice", "table")` | `−0.0401` | `0.4900` | `+0.4900` | $-0.15 \times 0.4900 \times u_{\text{table}}$ (push away) | `0.4813` (▼ down toward `0`) |
| **0** `("alice", "three")` | `−0.0009` | `0.4998` | `+0.4998` | $-0.15 \times 0.4998 \times u_{\text{three}}$ (push away) | `0.4927` (▼ down toward `0`) |
| **0** `("alice", "queen")` | `+0.0241` | `0.5060` | `+0.5060` | $-0.15 \times 0.5060 \times u_{\text{queen}}$ (push away) | `0.4973` (▼ down toward `0`) |

- **SGNS loss on this pair:** drops from **`2.7796` → `2.7189`** in one update
  (analytical vs finite-difference check: max difference $\mathbf{3.78 \times 10^{-10}}$).
- **Center-to-context cosine $\cos(W_{\text{in}}[\text{alice}], W_{\text{out}}[\text{rabbit}])$:** jumps from **`−0.2166` → `−0.0420`** (`+0.1746` closer in one nudge)!

Now imagine repeating that tiny tug-of-war **60,000 times per epoch** across the
whole book: whenever `"hatter"` and `"hare"` both get pulled toward `"tea"`,
`"march"`, `"dormouse"`, and `"table"`, they have nowhere to go except **right
next to each other**!

---

## 5. Cosine similarity: measuring the angle between two arrows

Frequent words get nudged more often, which can make their arrows slightly longer
than rare words' arrows. **Cosine similarity** ignores arrow length by dividing
both vectors to length `1.0` first, then taking their dot product:

```math
\text{cosine}(u, v) = \frac{u \cdot v}{\lVert u \rVert \times \lVert v \rVert}
```

- **`+1.0`**: identical direction (synonyms / interchangeable roles)
- **` 0.0`**: `90°` apart (unrelated — where *all* one-hot vectors are stuck!)
- **`−1.0`**: opposite directions

After 16 epochs on *Alice's Adventures in Wonderland* (`2.9886` → `2.3851` loss):
- `"rabbit"` → **`white (+0.90)`**, **`gloves (+0.70)`**, **`fan (+0.69)`**
- `"queen"` → **`hearts (+0.79)`**, **`shouted (+0.73)`**, **`croquet (+0.72)`**
- `"three"` → **`gardeners (+0.83)`**, **`soldiers (+0.79)`**, **`two (+0.70)`**
- `"hatter"` ↔ `"hare"` → **`+0.7528`**

![2D PCA map of learned 24D word vectors from Alice's Adventures in Wonderland](images/alice_word_map.svg)

---

## 6. Analogies as vector subtraction — and the honest truth about corpus scale

Why did $\text{vec}(\text{king}) - \text{vec}(\text{man}) + \text{vec}(\text{woman}) \approx \text{vec}(\text{queen})$ become the most
famous equation of 2013?

```mermaid
flowchart LR
    M["vec('man')<br/>(+human, +male, +village)"] -- "+ (royalty − village)" --> K["vec('king')<br/>(+human, +male, +royalty)"]
    W["vec('woman')<br/>(+human, +female, +village)"] -- "+ (royalty − village)" --> Q["vec('queen')<br/>(+human, +female, +royalty)"]
```

When `"king"` and `"queen"` share royal contexts (`palace, throne, crown, ruled`)
while `"king"`/`"man"` share male contexts (`he, his, father`) and `"queen"`/`"woman"`
share female contexts (`she, her, mother`), the offset $\text{vec}(\text{king}) - \text{vec}(\text{man})$
cancels out `+male` and leaves pure **`+royalty`**. Adding $\text{vec}(\text{woman})$ lands
right on $\textbf{vec}(\textbf{queen})$!

### Why corpus scale decides whether analogies work

Compare our two corpora side by side:

| Corpus | Total words | `"king"` / `"queen"` count | `"man"` / `"woman"` count | $\text{king} - \text{man} + \text{woman}$ result |
|--------|------------:|---------------------------:|--------------------------:|-----------------------------|
| `royal_kingdom.txt` (balanced) | `5,710` | `70` / `70` | `70` / `70` | **`#1 queen (+0.9147)`** (`paris − france + italy → #1 rome +0.79`) |
| `alice.txt` (1 real novel) | `27,354` | `63` / `75` | **`5` / `2`** | `"woman"` isn't even in the `min_count=6` vocabulary! |
| Google News (Mikolov 2013) | **`~6,000,000,000`** | `> 100,000` each | `> 500,000` each | Crisp analogies across thousands of cities, verbs & nouns |

In a single children's book, `"Queen"` almost always means the furious **Queen of
Hearts** shouting at croquet, while `"woman"` appears only twice! Reliable vector
arithmetic requires every word in the four-corner parallelogram to appear
hundreds or thousands of times across balanced contexts — which is why scaling
from kilobytes to **gigabytes of text** became a central theme of modern AI.

![Parallel analogy arrows learned on balanced royal and capital-city sentences](images/analogy_parallelogram.svg)

---

## 7. Seeing 24 dimensions on a flat screen: PCA in 5 lines of NumPy

How did we draw 24-number vectors on a 2D chart without inventing positions by
hand? **Principal Component Analysis (PCA)** finds the two perpendicular 24D
directions along which the cloud of word points spreads out the widest, using
Singular Value Decomposition (`np.linalg.svd` in [`word2vec.py`](../word2vec.py)):

```python
centered = vectors - np.mean(vectors, axis=0, keepdims=True)
_, _, vt = np.linalg.svd(centered, full_matrices=False)
coords_2d = centered @ vt[:2].T     # project (N, 24) -> (N, 2)!
```

---

## 8. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Distributional hypothesis** | Words that appear in similar surrounding contexts tend to share related meanings (Firth, 1957). |
| **Word embedding** | Representing each vocabulary word as a short learned vector of `D` real numbers instead of `V` one-hot zeros. |
| **Lookup table (`W_in[id]`)** | Picking row `id` of `W_in` directly; mathematically identical to `one_hot(id) @ W_in`. |
| **Skip-Gram** | Predicting surrounding context words within `±window` tokens from a single center word. |
| **Negative sampling (SGNS)** | Training `1` real `(center, context)` pair toward `1` and `K` random noise pairs toward `0` with binary sigmoids instead of a `V`-way softmax. |
| **Subsampling** | Randomly skipping very common stop words (`"the"`, `"and"`) during pair creation so content words dominate training. |
| **Cosine similarity** | $u \cdot v / (\lVert u \rVert \lVert v \rVert)$ — dot product of unit-normalised vectors, measuring direction (`−1 .. +1`) independent of length. |
| **PCA (Principal Component Analysis)** | Projecting `D`-dimensional vectors onto the two flat axes of greatest spread so we can plot them in 2D. |

---

## 9. Exercises

1. **Shrink and grow the embedding dimension `D`:** run
   `python3 train_embeddings.py --corpus royal --dim 4 --no-svg` vs `--dim 24 --no-svg`.
   At `--dim 4`, how many of the 6 royal and capital analogies still land on `#1`?
   Why is 4 dimensions too cramped to keep royalty, age, gender, countries, and
   woodland animals all separate?
2. **Narrow vs wide context windows:** run
   `python3 train_embeddings.py --corpus alice --window 1 --no-svg` vs
   `--window 6 --no-svg`. Which window makes `"said"` cluster tighter with other
   verbs (`asked, replied`) versus character names (`hatter, queen`)?
3. **Vary negative samples `K`:** run
   `python3 train_embeddings.py --corpus royal --negatives 1 --no-svg` vs
   `--negatives 8 --no-svg`. What happens to nearest-neighbour cosines when the
   network barely pushes random non-neighbours away (`K = 1`)?
4. **Explore Wonderland pairs:** run
   `python3 explore_words.py --corpus alice --word dormouse` and
   `python3 explore_words.py --corpus alice --pair cat grin`. Why does `"cat"`
   sit close to Cheshire tea-party words even if `"cat"` and `"grin"` aren't
   always adjacent?
5. **Spot the static-vector blind spot (preview of Lesson 06c):** in *Alice*,
   `"march"` appears both in `"the March Hare"` and as a verb (`"march!"`). Run
   `python3 explore_words.py --corpus alice --word march`. Why can't `word2vec`
   give `"march"` two separate vectors depending on the sentence?

Next up: [Lesson 06c — Attention & the Transformer](../../06c-transformer-2017/docs/HOW_IT_WORKS.md), where
self-attention lets every token reshape its vector dynamically using the rest of
the sentence!
