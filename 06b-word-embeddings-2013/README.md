# 06b — Word Embeddings (2013): Words as Numbers (`word2vec`)

[Lesson 06a](../06a-recurrent-networks-1997/README.md) gave neural networks a
working memory so they could read text one character at a time. Yet every symbol
still entered the network as a **one-hot vector** — all zeros except a single `1`.

If we scale that up to a 50,000-word English dictionary, **`"rabbit"` and
`"hare"` have dot product `0.0`** — to a one-hot vector, they are just as
unrelated as `"rabbit"` and `"teacup"`!

In 2013, **Tomas Mikolov** and colleagues at Google turned linguist **J. R.
Firth's** 1957 insight (*"You shall know a word by the company it keeps"*) into
**word2vec (Skip-Gram with Negative Sampling)**: instead of 50,000 zeros, give
every word a short **dense vector of `D` learned numbers** (`D = 24` here), and
nudge words closer together whenever they share nearby context words.

This sub-project builds Skip-Gram with Negative Sampling from scratch in NumPy,
trains it on **Lewis Carroll's *Alice's Adventures in Wonderland*** (`27,354`
words) and on a **controlled 630-sentence kingdom corpus**, and explores both
why nearest neighbours emerge immediately and why famous analogies like
$\text{king} - \text{man} + \text{woman} \approx \text{queen}$ depend heavily on corpus scale.

## Project structure

```txt
06b-word-embeddings-2013/
├── README.md                  ← you are here
├── requirements.txt           ← numpy
├── word2vec.py                ← Skip-Gram + Negative Sampling, cosine, analogies & 5-line SVD PCA
├── make_royal_corpus.py       ← generates data/royal_kingdom.txt (balanced royal/capital contexts)
├── train_embeddings.py        ← trains on Alice & Royal corpora, --trace step, --shuffle, --dim-sweep + SVGs
├── count_vectors.py           ← word vectors with no training: count table + PPMI + SVD (the 1990 way)
├── explore_words.py           ← query nearest neighbours, cosine pairs & analogies from CLI
├── data/
│   └── royal_kingdom.txt      ← 630 readable sentences (5,710 words); Alice shared from ../06a
└── docs/
    ├── HISTORY.md             ← Firth & Osgood (1957), LSA (1990), word2vec (2013), Levy & Goldberg, bias
    ├── HOW_IT_WORKS.md        ← lookup tables, negative sampling, where vectors come from, choosing D
    └── images/                ← light/dark SVG word maps, analogy arrows & pull/push diagram
```

## Requirements

Python 3 plus **NumPy** (`pip install -r requirements.txt`). Shares
[`../06a-recurrent-networks-1997/data/alice.txt`](../06a-recurrent-networks-1997/data/alice.txt)
automatically.

## Quick start

```bash
cd 06b-word-embeddings-2013

python3 make_royal_corpus.py                                    # build 630-sentence controlled corpus
python3 train_embeddings.py --trace                             # worked SGNS update + gradient check!
python3 train_embeddings.py                                     # train on both Royal & Alice (~3s)
python3 explore_words.py --word alice                           # dense 24D vector vs 596D one-hot
python3 explore_words.py --pair hatter hare                     # cosine +0.7528 (vs 0.0000 one-hot)
python3 explore_words.py --corpus royal --analogy man king woman  # -> #1 queen (+0.9147)!
python3 explore_words.py --corpus alice --analogy man king woman  # honest look at small-corpus limits!

python3 count_vectors.py                                        # same vectors by counting, no training
python3 train_embeddings.py --corpus alice --shuffle            # shuffle the words: the meaning vanishes
python3 train_embeddings.py --dim-sweep                         # how many numbers per word? (~1 min)
```

## What you'll see

- **`train_embeddings.py --trace`** verifies analytical gradients against finite
  differences (`3.78e-10`) and shows how **Negative Sampling** replaces an
  expensive `V`-way softmax with **1 gravitational pull** toward a real context
  word (`"rabbit"`) plus **`K` repulsive pushes** away from random noise words —
  using Lesson 03's exact $\textbf{prob} - \textbf{target}$ slope:

![One Skip-Gram Negative Sampling step pulls positive neighbours together and pushes random noise words apart](docs/images/sgns_pull_push.svg)

- **On *Alice's Adventures in Wonderland* (`27,354` words, `596`-word vocabulary)**:
  in under 2 seconds, `SkipGramWord2Vec` groups Wonderland characters, speech
  verbs, numbers, and objects purely from word order (`rabbit → white +0.90,
  gloves +0.70, fan +0.69`; `queen → hearts +0.79, shouted +0.73, croquet +0.72`;
  `hatter ↔ hare +0.75`):

![2D PCA map of learned 24D word vectors from Alice's Adventures in Wonderland](docs/images/alice_word_map.svg)

- **Honesty about scale (`27k` words vs `6 billion` words)**: why doesn't
  $\text{king} - \text{man} + \text{woman}$ give `queen` on *Alice*? Run
  `python3 explore_words.py --corpus alice --analogy man king woman` and see why:
  `"woman"` appears **only 2 times** in the entire novel! On our balanced
  `royal_kingdom.txt` corpus (where `man`, `woman`, `king`, and `queen` each
  appear `70` times in symmetric contexts), all 6 royal and capital analogies hit
  **rank `#1`** (`king − man + woman → queen` at **`+0.9147`**):

![Parallel analogy arrows learned on balanced royal and capital-city sentences](docs/images/analogy_parallelogram.svg)

- **Where the numbers come from**: every vector starts as random noise
  (`rabbit → drink, idea, speak`). `count_vectors.py` builds vectors with **no
  training at all**, by counting which words appear near each other and
  compressing the table with SVD, and gets nearly the same answer
  (`rabbit → white`, `hatter ↔ hare +0.7539` vs word2vec's `+0.7528`).
  `--shuffle` keeps every word but destroys the sentences, and `hatter ↔ hare`
  falls to `+0.2519`, below the average pair: the vectors come *only* from the
  company words keep. `--dim-sweep` shows why the number of dimensions is a
  choice (24 here, 768 in BERT) and why bigger is not always better.

## Reading order

1. [docs/HISTORY.md](docs/HISTORY.md): from Firth's 1957 linguistics and
   Osgood's hand-rated word scales, through counting (LSA, 1990), to Bengio
   (2003), Mikolov's 2013 `word2vec` breakthrough, GloVe, and bias in vectors.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): why lookup tables equal
   one-hot matrix multiplies, negative sampling math, cosine similarity, vector
   arithmetic, why corpus scale matters, where the vector's numbers come from
   (counting vs predicting, the shuffled book), how to choose `D`, and 5-line SVD PCA.
3. [word2vec.py](word2vec.py), [train_embeddings.py](train_embeddings.py) and
   [count_vectors.py](count_vectors.py): read the algorithm top to bottom, then try the exercises in `HOW_IT_WORKS.md`.

## The whole algorithm in 6 lines

```txt
lookup:    v_c   = W_in[center]                      # row lookup == one_hot @ W_in!
           u_pos = W_out[context]; u_neg = W_out[noise_ids]
forward:   p_pos = sigmoid(v_c · u_pos)              # want -> 1.0 (real neighbour)
           p_neg = sigmoid(u_neg @ v_c)              # want -> 0.0 (random noise)
blame:     g_pos = p_pos - 1.0;    g_neg = p_neg     # Lesson 03's (prob - target)!
update:    nudge v_c toward u_pos (-lr * g_pos * u_pos) and away from u_neg
```

## Put it to work

[P2 — Meaning map](../practical/p2-meaning-map/README.md): the same
algorithm in JavaScript, running live in the web app. Watch every word drift
from a random spot to its place on the map, step through single updates, and
train on any text you paste in.

## Next lesson

[06c — Attention & the Transformer (2017)](../06c-transformer-2017/README.md):
static word vectors give `"bank"` one fixed arrow whether it means a river bank
or a money bank. Self-attention lets every token look at every other token to
blend meaning in context.
