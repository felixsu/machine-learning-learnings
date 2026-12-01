# Learning Plan: How Machine Learning Was Invented

A hands-on path through the history of machine learning. Each lesson is a
self-contained sub-project with **code, a training dataset and markdown docs**.
Each one rebuilds a historical breakthrough from scratch and fixes the
weakness of the lesson before it.

> **All nine lessons are built.** The details of each lesson are below, and
> [06c's README](06c-transformer-2017/README.md#the-whole-journey) recaps the
> main path. Lesson 07 steps off it to learn from a score instead of labels,
> and the [practical examples](#practical-examples) put the lessons to work on
> bigger projects. To go further, pick a side quest at the end of this file
> and build it the same way (code, data, docs, web demo).

> **Web app:** every finished lesson is also available as an interactive web
> page (History, How it works, and a demo where you step through training one
> weight update at a time). Run `docker compose up --build` and open
> http://localhost:8080. See [webapp/README.md](webapp/README.md).

---

## Progress

| # | Lesson | Era | Status | Folder |
|---|--------|-----|--------|--------|
| 01 | The Perceptron | 1958 | ✅ done | [01-perceptron-1958](01-perceptron-1958/README.md) |
| 02 | Multi-layer networks & backpropagation | 1986 | ✅ done | [02-multilayer-backprop-1986](02-multilayer-backprop-1986/README.md) |
| 03 | Multi-class networks, softmax & mini-batches | 1987–1990 | ✅ done | [03-multiclass-softmax-1989](03-multiclass-softmax-1989/README.md) |
| 04 | Handwritten digit recognition | 1989–1998 | ✅ done | [04-handwritten-digits-1998](04-handwritten-digits-1998/README.md) |
| 05 | Convolutional neural networks | 1989–1998 | ✅ done | [05-convolutional-networks-1998](05-convolutional-networks-1998/README.md) |
| 06a | Recurrent networks: learning sequences | 1990–1997 | ✅ done | [06a-recurrent-networks-1997](06a-recurrent-networks-1997/README.md) |
| 06b | Word embeddings: words as numbers | 2013 | ✅ done | [06b-word-embeddings-2013](06b-word-embeddings-2013/README.md) |
| 06c | Attention & the Transformer | 2017 | ✅ done | [06c-transformer-2017](06c-transformer-2017/README.md) |
| 07 | Learning from a score: evolution strategies | 1964–2017 | ✅ done | [07-evolution-strategies-2001](07-evolution-strategies-2001/README.md) |
| P1 | Practical: self-driving race car | – | ✅ done | [practical/p1-racing-neuroevolution](practical/p1-racing-neuroevolution/README.md) |
| P2 | Practical: meaning map, word vectors live | – | ✅ done | [practical/p2-meaning-map](practical/p2-meaning-map/README.md) |

```mermaid
flowchart LR
    L01["01 Perceptron<br/>1958<br/>one line"] --> L02["02 Backprop<br/>1986<br/>hidden layers"]
    L02 --> L03["03 Softmax & Batches<br/>1989<br/>multi-class + matrices"]
    L03 --> L04["04 Digits<br/>1998<br/>real images"]
    L04 --> L05["05 CNN<br/>1998<br/>seeing shapes"]
    L03 --> L06a["06a RNN / LSTM<br/>1997<br/>memory"]
    L06a --> L06b["06b Embeddings<br/>2013<br/>word meaning"]
    L06b --> L06c["06c Transformer<br/>2017<br/>attention"]
    L05 --> L06c
    L06c --> NOW(["Modern AI:<br/>ChatGPT, Claude"])
    L02 --> L07["07 Evolution strategies<br/>1964–2017<br/>learning from a score"]
    L07 --> P1[["P1 practical:<br/>self-driving race car"]]
    L01 --> P1
    L03 --> P1
    L06b --> P2[["P2 practical:<br/>meaning map"]]
    L02 --> P2
    L03 --> P2

    classDef done fill:#2e7d32,color:#ffffff,stroke:#1b5e20
    classDef todo fill:#eceff1,color:#263238,stroke:#90a4ae
    classDef practical fill:#1565c0,color:#ffffff,stroke:#0d47a1
    class L01,L02,L03,L04,L05,L06a,L06b,L06c,L07 done
    class P1,P2 practical
```

What each lesson fixes:

| Lesson | Weakness of the previous step | Fix introduced |
|--------|-------------------------------|----------------|
| 01 | Computers needed hand-written rules | Learn weights from examples |
| 02 | One perceptron = one straight line (no XOR) | Hidden layers + backpropagation |
| 03 | Only yes/no outputs, slow Python loops, and flat-sigmoid stalls | Softmax probabilities, cross-entropy ($\text{prob} - \text{target}$), mini-batches, $1/\sqrt{n}$ init & matrices |
| 04 | Only tiny 2D / 15-pixel tables so far | Real 28 × 28 images, 10 classes, 60,000 examples & overfitting |
| 05 | A plain network ignores that nearby pixels belong together | Convolution: small filters that scan the image |
| 06a | Networks have no memory of what came before | Recurrent loops that carry a hidden state |
| 06b | Words are just IDs with no meaning | Vectors where similar words sit close together |
| 06c | RNNs forget long-range context and are slow to train | Attention: every word looks at every other word |
| 07 | Every lesson needs labels and a gradient | Learn from one score per run: mutate, rank, select (evolution strategies, CMA-ES) |

---

## Conventions every lesson follows

These are the rules lessons 01 and 02 established. Keep them consistent.

**Folder layout**

```txt
NN-topic-year/
├── README.md            ← what it is, structure, quick start, what you'll see, reading order
├── <model>.py           ← the algorithm, heavily commented, readable top to bottom
├── train_*.py / *.py    ← runnable experiments with argparse options (--seed, --lr, --epochs ...)
├── data/                ← training data (or a download script if it's too big)
└── docs/
    ├── HISTORY.md       ← the human story: who, when, why it mattered, timeline
    └── HOW_IT_WORKS.md  ← step-by-step explanation, worked example, key terms, exercises
```

**Code**
- Write from scratch so the learning is visible. Lessons 01–02 (and Lesson 03's
  core `softmax_mlp.py`) use pure Python. Lesson 03 introduces **numpy** side-by-side
  with plain loops, and Lesson 04+ use numpy (and later PyTorch) for speed.
- Fixed random seeds, so every run is reproducible and matches the docs.
- Scripts print what's happening: loss per epoch, accuracy on a held-out test
  set, and a look inside the model (weights, hidden features).
- Keep terminal visualisations (ASCII plots and heatmaps) so results are
  visible without extra tools.

**Docs**
- Beginner-friendly: explain every term, with no unexplained math.
- **Diagrams are Mermaid code blocks**, never ASCII art. Validate them with
  Mermaid's parser before finishing. (Terminal output samples and file trees
  stay as plain ` ```txt ` blocks.)
- **Equations are LaTeX math**, rendered by KaTeX in the web app and by
  GitHub. Inline formulas go between single dollar signs; display formulas go
  in a fenced block with the language `math`:

  ````md
  The slope is $s(1 - s)$, steepest at $z = 0$.

  ```math
  \text{sigmoid}(z) = \frac{1}{1 + e^{-z}}
  ```
  ````

  GitHub runs markdown before its math renderer, so a few rules keep both
  renderers in agreement (`npm test` in `webapp/frontend` checks all of them):
  - Anything with `\\` line breaks, `\,` spacing or `\_` belongs in a `math`
    fence, which GitHub leaves untouched. In inline math GitHub drops a
    backslash before punctuation, so use `\lbrace`/`\rbrace`, `\lt`/`\gt`,
    `\text{fan-in}` and no thin spaces.
  - No inline math inside *italic* text or as `(` + formula ending in `)` + `)`;
    GitHub leaves those as raw text. Bold is fine.
  - Plain ASCII LaTeX (`-`, `\times`, `\sqrt{}`, `\lVert x \rVert`), never `|`
    inside math in a table (it splits the cell), and no math in headings (it
    changes their link anchors).
  - Value readouts (`w1 = 1`), shapes (`(6, 24, 24)`), variable names and lines
    that mirror the Python stay as `code`, so readers can match them to the
    scripts.
- **Every number in the docs comes from an actual run** of the lesson's code.
  Include a worked example that matches a `--trace`-style output exactly.
- Link back to the previous lesson and forward to the next one, and update the
  progress table above.

**Web app** (see [webapp/README.md](webapp/README.md) for the step-by-step guide)
- Set the lesson's entry in `curriculum.json` to `"status": "done"`, with its
  `folder` and a `demo` key. The History and How it works tabs then come
  straight from the lesson's markdown, including its Mermaid diagrams and images.
- Add a trace builder in `webapp/backend/app/demos/` that **imports the
  lesson's own Python file** (via `lesson_loader.load`) and records the weights
  at every iteration. Never re-implement the algorithm in the web app.
- Add a demo page in `webapp/frontend/src/demos/` built from the shared
  components in `src/viz` (playback, plane plot, network diagram, weight table,
  charts) and register it in `src/demos/registry.ts`.
- Add backend tests that reproduce the numbers in the lesson's docs.
- Lessons whose training takes longer than a few seconds (04 onwards) use
  background training jobs with progress updates, and cached results on a
  Docker volume.

**Definition of done (every lesson)**
- [ ] All scripts run with default options on a fresh checkout
- [ ] README, HISTORY.md and HOW_IT_WORKS.md written, with Mermaid diagrams validated
- [ ] All numbers in the docs verified against real output
- [ ] Exercises at the end of HOW_IT_WORKS.md, each one tested
- [ ] Previous lesson links forward to this one; progress table updated
- [ ] Web app: curriculum entry, trace builder + tests, demo page; checked in the browser in light and dark mode

---

## Lesson 03: Multi-class networks, softmax & mini-batches (1987–1990)

**Folder:** `03-multiclass-softmax-1989`

### The story
Lesson 01 had to leave out the third species of Ronald Fisher's Iris dataset
(*virginica*) because a single neuron only answers yes/no. And when researchers
in the late 1980s tried scaling Lesson 02's backpropagation to speech and
multi-class pattern recognition, squared error on sigmoid outputs stalled
whenever a neuron started confidently wrong. Between 1987 and 1990, researchers
including Richard Baum & Frank Wilczek, Sara Solla, and **John S. Bridle**
(who coined **softmax** in 1989) paired normalised exponential probabilities
with **cross-entropy loss**, making multi-class training fast and clean.

### Learning goals
- **Multi-class outputs & Softmax:** turn $K$ raw scores (logits) into positive
  probabilities that add up to `1.0`, while keeping 2 inputs so all 3 class
  territories can still be drawn on a 2D plane.
- **Cross-entropy loss ($-\log p$) & why blame becomes $\text{prob} - \text{target}$:** see why
  Lesson 02's sigmoid + squared error stalls on flat tails, and verify both
  step-by-step and numerically why softmax + cross-entropy cancels the flat
  slope out completely.
- **Mini-batch gradient descent:** average blame across a small batch (`B = 4`
  or `16`) instead of over-reacting to 1 example or waiting for the whole dataset.
- **Loops → Matrices (`@` and `.T`):** run plain-Python `for` loops and NumPy
  matrix multiplications side-by-side on the exact same 39-weight network and
  confirm `< 1e-12` parity.
- **Scaled ($1/\sqrt{n}$) starting weights:** watch weighted sums saturate sigmoids as
  inputs grow from `2` to `784`, and see $1/\sqrt{n}$ keep neurons in their active zone.
- **From 2D coordinates to unrolled pixel grids:** step gently from `2` Iris
  inputs → `4` Iris inputs → a `3 × 5` (`15`-pixel) ASCII digit grid (`0, 1, 2`)
  so unrolling $28 \times 28 = 784$ MNIST pixels in Lesson 04 is immediately familiar.

---

## Lesson 04: Handwritten digit recognition (1989–1998)

**Folder:** `04-handwritten-digits-1998`

### The story
In 1989 Yann LeCun's team at Bell Labs used backpropagation to read
handwritten **zip codes** for the US Postal Service. In 1998 LeCun, Corinna
Cortes and Christopher Burges published **MNIST**, 70,000 handwritten digits.
It became the "hello world" of machine learning and a benchmark for 20 years.

### Learning goals
- Scale Lesson 03's exact softmax + cross-entropy + mini-batch matrix network
  from `15` pixels and `3` classes to **28 × 28 = 784 pixels** and **10 digits**.
- **Linear templates vs hidden stroke detectors:** why no hidden layer reaches
  ~92.5% (one blurry template per digit) while 100 hidden neurons reach ~97.9%
  by sharing reusable stroke detectors.
- **Overfitting:** training accuracy vs test accuracy (`500` vs `60,000` images),
  and why we hold data back.
- **Confusion matrix at scale:** which digits get mixed up (`4` vs `9`, `3` vs `5` ...).
- **The pixel-shift blind spot:** why shifting a drawn digit by 2 rows fools a
  plain MLP, motivating Lesson 05's convolutional networks.

---

## Lesson 05: Convolutional neural networks (1989–1998)

**Folder:** `05-convolutional-networks-1998`

### The story
- 1959–62: David Hubel & Torsten Wiesel discover that neurons in a cat's visual
  cortex respond to **edges at specific angles** in small patches of the visual
  field (Nobel Prize 1981).
- 1980: Kunihiko Fukushima's **Neocognitron** copies this layered structure.
- 1989–1998: LeCun's **LeNet** combines it with backpropagation. LeNet-5 was used
  commercially to read handwritten bank cheques.
- 2012: **AlexNet**, a much bigger CNN trained on GPUs, wins the ImageNet
  competition by a huge margin and starts the deep learning boom.

### Learning goals
- **Convolution:** a small filter (e.g. 5 × 5) slides across the image and
  produces a **feature map**.
- **Weight sharing:** the same filter is used everywhere, so a stroke is
  detected wherever it appears, with far fewer weights than lesson 04.
- **Pooling:** shrink feature maps and tolerate small shifts.
- **ReLU:** the modern activation that avoids the sigmoid's flat ends (links
  to the saturation problem in lessons 02–03).
- Stacking: edges → strokes → digit parts → digits.

### Approach (decide at build time)

| Option | Pros | Cons |
|--------|------|------|
| **A. numpy from scratch** (recommended for the core) | You see convolution and its backprop | Slow; train on a subset (e.g. 10,000 images) for a few epochs |
| **B. PyTorch** | Fast, full LeNet-5 on all of MNIST | Backprop becomes invisible (autograd) |
| **A + B** (recommended overall) | Build a small CNN by hand, then a PyTorch LeNet-5 to compare | Two implementations to maintain |

### Dataset
- Reuse MNIST from lesson 04 (share the download script, or point to `../04-handwritten-digits-1998/data`).

### Planned experiments
1. **Hand-designed filters:** apply a vertical-edge and a horizontal-edge filter
   to a digit and print the feature maps as ASCII art. No learning yet.
2. **Learned filters:** train the CNN, then display the filters it learned. Do they look like edge detectors?
3. **The shift test:** move every test digit 3 pixels sideways. Compare the
   lesson 04 MLP (expected to drop a lot) with the CNN (expected to stay high).
4. **Parameter count:** MLP vs CNN, showing how weight sharing saves memory.

Expected accuracy: ~98–99% (verify when built).

---

## Lesson 06: Language, from sequences to Transformers

Language needs ideas images don't: **order**, **memory** and **meaning**.
This lesson is split into three sub-projects, each one fixing the previous one's weakness.

```mermaid
flowchart LR
    A["06a RNN / LSTM<br/>reads text one character<br/>at a time, with memory"] --> B["06b Word embeddings<br/>each word becomes a vector<br/>that captures meaning"]
    B --> C["06c Transformer<br/>attention: every token<br/>looks at every other token"]
    C --> D(["the architecture behind<br/>ChatGPT and Claude"])
```

**Shared dataset for 06a and 06c:** one small public-domain text (about 100 KB to
1 MB, e.g. a Project Gutenberg book). Pick it at build time and include it or
a download script. Using the **same text** lets you compare how well the RNN
and the Transformer write.

### 06a: Recurrent networks (1990–1997)

**Folder:** `06a-recurrent-networks-1997`

- **Story:** Jeffrey Elman's simple recurrent network (1990). The
  **vanishing gradient** problem (Sepp Hochreiter, 1991). **LSTM**
  (Hochreiter & Schmidhuber, 1997), which powered speech recognition and
  translation in the 2010s.
- **Learning goals:** sequences; a hidden state as memory; **backpropagation
  through time**; why gradients vanish over long sequences (links back to
  lesson 02's sigmoid slope); LSTM gates (forget, input, output) as
  "learned switches".
- **Build:** a character-level RNN in numpy (in the spirit of Karpathy's
  "min-char-rnn"), plus an LSTM version. Train it to predict the next character,
  then generate text.
- **Experiments:** print sample text every N iterations and watch gibberish
  turn into word-like text; compare the RNN and LSTM on long-range structure.
- **Dependencies:** numpy.

### 06b: Word embeddings (2013)

**Folder:** `06b-word-embeddings-2013`

- **Story:** "You shall know a word by the company it keeps" (linguist J. R.
  Firth, 1957). **word2vec** (Tomas Mikolov et al., Google, 2013) made word
  vectors cheap to train and famous for analogies like *king − man + woman ≈ queen*.
- **Learning goals:** one-hot vectors vs dense vectors; the skip-gram idea
  (predict neighbouring words); cosine similarity; analogies as vector arithmetic.
- **Build:** skip-gram with negative sampling in numpy, trained on a small corpus.
- **Be honest about scale:** a small corpus gives rough results ("nearest
  neighbours" will work, but grand analogies may not). The docs should explain
  why the famous examples needed billions of words.
- **Experiments:** nearest words to a query word; a 2-D projection of word
  vectors as an ASCII scatter plot; simple analogies; where the vectors come
  from (random start, the same vectors by counting + SVD, a shuffled-book
  control) and how the number of dimensions is chosen.
- **Dependencies:** numpy.

### 06c: Attention and the Transformer (2017)

**Folder:** `06c-transformer-2017`

- **Story:** attention for translation (Bahdanau, Cho & Bengio, 2014).
  *"Attention Is All You Need"* (Vaswani et al., Google, 2017) drops recurrence
  entirely. Then GPT (2018), and scaling up leads to ChatGPT (2022) and Claude.
- **Learning goals:** tokens; embeddings (from 06b); **self-attention** (query,
  key, value) with a worked example on a 3-word sentence; positional encoding;
  causal masking (no peeking at the future); next-token prediction; how a tiny
  model relates to a large language model (same architecture, much more
  scale and data).
- **Build:** a tiny GPT-style character-level model (in the spirit of Karpathy's
  "nanoGPT" / "makemore"), trained on the same text as 06a.
- **Introduce PyTorch here.** Its **autograd** does automatically the
  backpropagation you did by hand in lesson 02. Explaining that connection is
  part of the lesson. Optionally show a numpy forward pass of one attention head
  so nothing is magic.
- **Experiments:** generated text vs 06a's RNN; visualise attention weights
  (which characters look at which) as an ASCII heatmap; vary layers and heads.
- **Dependencies:** PyTorch (CPU is fine for a tiny model).

---

## Lesson 07: Learning from a score: evolution strategies (1964–2017)

**Folder:** `07-evolution-strategies-2001`

- **Story:** Rechenberg and Schwefel evolve a jointed plate in a Berlin wind
  tunnel (1964); the 1/5 success rule (1973); neuroevolution of pole balancers
  (Wieland, 1991); CMA-ES (Hansen & Ostermeier, 2001); separable CMA-ES (Ros &
  Hansen, 2008); OpenAI shows ES rivals reinforcement learning (2017).
- **Learning goals:** score vs label, and why on/off controls and crashes leave
  no gradient; mutation and selection; log-rank weights; mirrored sampling;
  step-size adaptation (1/5 rule, evolution path); per-weight sensitivities;
  neuroevolution (a network's weights as one flat vector); when to prefer
  backpropagation (cost grows with the number of weights) and why a score
  must be graded.
- **Build:** `(1+1)-ES`, rank-weighted ES and sep-CMA-ES in numpy; the 1983
  cart-pole; a `4 → 8 → 1` tanh policy; Lesson 02's XOR network trained by
  evolution.
- **Why it's here:** it is the training method of the first practical example,
  and none of lessons 01–06c covers learning without labels.

---

## Practical examples

Bigger projects that put several lessons to work on one problem. They live in
`practical/pN-topic/` and appear in the web app's sidebar under **Practical
examples**, with Overview, How it works and an interactive **Lab**.

| # | Example | Built on | Folder |
|---|---------|----------|--------|
| P1 | Self-driving race car: a `23 → 16 → 8 → 2` network learns to race with sep-CMA-ES | 01, 02, 03, 07 | [practical/p1-racing-neuroevolution](practical/p1-racing-neuroevolution/README.md) |
| P2 | Meaning map: word2vec learns word vectors from any text while every word moves on a live 2D map; then search, analogies and hot-or-cold | 02, 03, 06b | [practical/p2-meaning-map](practical/p2-meaning-map/README.md) |

**Conventions for a practical example**
- `README.md` with a **Built on these modules** table, and
  `docs/HOW_IT_WORKS.md` (same writing, math and Mermaid rules as the lessons,
  numbers from real runs, exercises at the end).
- **Every concept it uses must be explained by a module.** If one isn't, add the
  module first (that is how Lesson 07 came about).
- Its entry in `curriculum.json` goes under `practicals`, with a `builtOn`
  list of `{ "id", "why" }`. The web app shows these as "Built on" cards on the
  example and "Used in practice" links on each module.
- The code may be in any language that suits the project. P1 and P2 are plain
  JavaScript (no dependencies) so the same engine runs in the terminal
  (`npm run train`, `npm test`) and in the browser, where the web app imports
  it unchanged through the `@practical` alias.
- A practical example may re-implement a module's algorithm in its own language
  (P2's `word2vec.js` is Lesson 06b's `word2vec.py` in JavaScript), as long as
  its docs compare the two and its numbers come from its own runs.

---

## Open decisions (settle when starting each lesson)

| Lesson | Decision | Recommendation |
|--------|----------|----------------|
| 05 | numpy-only vs PyTorch vs both | Both: small numpy CNN + PyTorch LeNet-5 |
| 06a/06c | Which public-domain text | Something short and recognisable, the same for both |
| 06c | Introduce PyTorch, or stay numpy-only | PyTorch, framed as "automatic backprop" (done: plus a NumPy attention head checked against it; CPU PyTorch in the web app) |
| all | Python environment for numpy/PyTorch | A virtual environment (`python3 -m venv .venv`) at the project root, with a `requirements.txt` per lesson |

## Possible side quests (after the main path)

These are not in the main path, but they're part of the history and fun to build the same way:
- **k-means clustering** (1957/1967): learning without labels.
- **Decision trees** (ID3, 1986): a completely different, non-neural way to learn rules.
- **Reinforcement learning:** TD-Gammon (1992) and Q-learning; teach an agent to play a tiny game.
  Lesson 07 covers the other score-only approach (evolution); this would add
  the one that assigns credit to individual actions.
- **Autoencoders / GANs** (2014): networks that *generate* images.
