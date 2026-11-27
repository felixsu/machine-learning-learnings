# Learning Plan: How Machine Learning Was Invented

A hands-on path through the history of machine learning. Each lesson is a
self-contained sub-project with **code, a training dataset and markdown docs**.
Each one rebuilds a historical breakthrough from scratch and fixes the
weakness of the lesson before it.

> **To continue:** ask Claude *"build lesson 03 following LEARNING_PLAN.md"*
> (or 04, 05a ...). The details for each lesson are below. When a lesson is
> finished, update its row in the progress table.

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
| 03 | Handwritten digit recognition | 1989–1998 | ✅ done | [03-handwritten-digits-1998](03-handwritten-digits-1998/README.md) |
| 04 | Convolutional neural networks | 1989–1998 | ⬜ planned | `04-convolutional-networks-1998` |
| 05a | Recurrent networks: learning sequences | 1990–1997 | ⬜ planned | `05a-recurrent-networks-1997` |
| 05b | Word embeddings: words as numbers | 2013 | ⬜ planned | `05b-word-embeddings-2013` |
| 05c | Attention & the Transformer | 2017 | ⬜ planned | `05c-transformer-2017` |

```mermaid
flowchart LR
    L01["01 Perceptron<br/>1958<br/>one line"] --> L02["02 Backprop<br/>1986<br/>hidden layers"]
    L02 --> L03["03 Digits<br/>1998<br/>real images"]
    L03 --> L04["04 CNN<br/>1998<br/>seeing shapes"]
    L02 --> L05a["05a RNN / LSTM<br/>1997<br/>memory"]
    L05a --> L05b["05b Embeddings<br/>2013<br/>word meaning"]
    L05b --> L05c["05c Transformer<br/>2017<br/>attention"]
    L04 --> L05c
    L05c --> NOW(["Modern AI:<br/>ChatGPT, Claude"])

    classDef done fill:#2e7d32,color:#ffffff,stroke:#1b5e20
    classDef todo fill:#eceff1,color:#263238,stroke:#90a4ae
    class L01,L02,L03 done
    class L04,L05a,L05b,L05c todo
```

What each lesson fixes:

| Lesson | Weakness of the previous step | Fix introduced |
|--------|-------------------------------|----------------|
| 01 | Computers needed hand-written rules | Learn weights from examples |
| 02 | One perceptron = one straight line (no XOR) | Hidden layers + backpropagation |
| 03 | Only toy problems so far | Real images, 10 classes, thousands of examples |
| 04 | A plain network ignores that nearby pixels belong together | Convolution: small filters that scan the image |
| 05a | Networks have no memory of what came before | Recurrent loops that carry a hidden state |
| 05b | Words are just IDs with no meaning | Vectors where similar words sit close together |
| 05c | RNNs forget long-range context and are slow to train | Attention: every word looks at every other word |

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
- Write from scratch so the learning is visible. Lessons 01–02 use pure
  Python. From lesson 03 on, **numpy** is allowed for speed (see each lesson).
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
- Lessons whose training takes longer than a few seconds (03 onwards) need
  background training jobs with progress updates, and cached results on a
  Docker volume. Design this when building lesson 03.

**Definition of done (every lesson)**
- [ ] All scripts run with default options on a fresh checkout
- [ ] README, HISTORY.md and HOW_IT_WORKS.md written, with Mermaid diagrams validated
- [ ] All numbers in the docs verified against real output
- [ ] Exercises at the end of HOW_IT_WORKS.md, each one tested
- [ ] Previous lesson links forward to this one; progress table updated
- [ ] Web app: curriculum entry, trace builder + tests, demo page; checked in the browser in light and dark mode

---

## Lesson 03: Handwritten digit recognition (1989–1998)

**Folder:** `03-handwritten-digits-1998`

### The story
In 1989 Yann LeCun's team at Bell Labs used backpropagation to read
handwritten **zip codes** for the US Postal Service. In 1998 LeCun, Corinna
Cortes and Christopher Burges published **MNIST**, 70,000 handwritten digits.
It became the "hello world" of machine learning and a benchmark for 20 years.

### Learning goals
- An image is just a grid of numbers: 28 × 28 = 784 pixel brightness values.
- **Multi-class output:** 10 output neurons, one per digit, instead of one yes/no.
- **Softmax** (turn 10 scores into probabilities) and **cross-entropy loss**
  (the standard replacement for squared error).
- **Vectorisation:** lesson 02's loops rewritten as matrix multiplications with numpy.
- **Mini-batches:** update after a small group of examples, not one at a time.
- **Overfitting:** training accuracy vs test accuracy, and why we hold data back.
- **Confusion matrix:** which digits get mixed up (4 vs 9, 3 vs 5 ...).
- **Looking inside:** draw each hidden neuron's 784 weights as a 28 × 28 picture
  to see the strokes it detects.

### Dataset
- **MNIST**: 60,000 training + 10,000 test images, 28 × 28 grayscale, about 11 MB compressed.
- Too big to write by hand, so add `download_mnist.py`, which downloads into
  `data/` and checks file sizes. Candidate mirrors (**check they're still up
  at build time**): the original `yann.lecun.com/exdb/mnist/` (often
  unavailable), `ossci-datasets.s3.amazonaws.com/mnist/` (used by PyTorch),
  `storage.googleapis.com/cvdf-datasets/mnist/` (used by TensorFlow).
- Fallback if downloading is a problem: the **UCI Optical Recognition of
  Handwritten Digits** set (1,797 images of 8 × 8), small enough to keep in the repo.

### Dependencies
- **numpy** (first lesson that needs it: `pip install numpy`). In pure Python,
  one epoch would take hours: 60,000 images × 784 inputs × 100 hidden neurons
  is about 4.7 billion multiplications.

### Planned files

| File | Purpose |
|------|---------|
| `download_mnist.py` | Fetch and unpack MNIST into `data/` |
| `mnist_loader.py` | Read the IDX binary format into numpy arrays (small, readable) |
| `network.py` | The lesson 02 network in matrix form: 784 → hidden → 10, softmax, cross-entropy, mini-batch backprop |
| `train_baseline.py` | No hidden layer (one layer of 10 neurons), to show what a "lesson 01-style" linear model reaches |
| `train_digits.py` | The main experiment, with options `--hidden`, `--lr`, `--epochs`, `--batch-size`, `--seed` |
| `show_digits.py` | Print digits as ASCII art with the model's guess; show the most confused examples |
| `inspect_weights.py` | Render hidden-neuron weights as ASCII heatmaps |
| `my_digit.txt` + `predict_my_digit.py` | Draw your own digit in a text file (28 × 28 characters) and let the model read it |

### Experiments and expected results (verify when built)

| Model | Expected test accuracy |
|-------|------------------------|
| Guess randomly | 10% |
| No hidden layer (linear, softmax) | ~92% |
| 1 hidden layer, ~100 neurons | ~97–98% |

### Docs outline
- HISTORY: zip codes in 1989, NIST, MNIST in 1998, why a shared benchmark mattered.
- HOW_IT_WORKS: image → numbers (diagram), network shape (diagram), softmax
  with a worked example, cross-entropy vs squared error, mini-batch training
  loop (diagram), confusion matrix from a real run, what hidden neurons learned,
  overfitting.
- Exercises: fewer or more hidden neurons, a tiny training set (overfitting),
  your own handwritten digit, which digit pairs are hardest.

---

## Lesson 04: Convolutional neural networks (1989–1998)

**Folder:** `04-convolutional-networks-1998`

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
  detected wherever it appears, with far fewer weights than lesson 03.
- **Pooling:** shrink feature maps and tolerate small shifts.
- **ReLU:** the modern activation that avoids the sigmoid's flat ends (links
  to the saturation problem in lesson 02).
- Stacking: edges → strokes → digit parts → digits.

### Approach (decide at build time)

| Option | Pros | Cons |
|--------|------|------|
| **A. numpy from scratch** (recommended for the core) | You see convolution and its backprop | Slow; train on a subset (e.g. 10,000 images) for a few epochs |
| **B. PyTorch** | Fast, full LeNet-5 on all of MNIST | Backprop becomes invisible (autograd) |
| **A + B** (recommended overall) | Build a small CNN by hand, then a PyTorch LeNet-5 to compare | Two implementations to maintain |

### Dataset
- Reuse MNIST from lesson 03 (share the download script, or point to `../03-.../data`).

### Planned experiments
1. **Hand-designed filters:** apply a vertical-edge and a horizontal-edge filter
   to a digit and print the feature maps as ASCII art. No learning yet.
2. **Learned filters:** train the CNN, then display the filters it learned. Do they look like edge detectors?
3. **The shift test:** move every test digit 3 pixels sideways. Compare the
   lesson 03 MLP (expected to drop a lot) with the CNN (expected to stay high).
4. **Parameter count:** MLP vs CNN, showing how weight sharing saves memory.

Expected accuracy: ~98–99% (verify when built).

---

## Lesson 05: Language, from sequences to Transformers

Language needs ideas images don't: **order**, **memory** and **meaning**.
This lesson is split into three sub-projects, each one fixing the previous one's weakness.

```mermaid
flowchart LR
    A["05a RNN / LSTM<br/>reads text one character<br/>at a time, with memory"] --> B["05b Word embeddings<br/>each word becomes a vector<br/>that captures meaning"]
    B --> C["05c Transformer<br/>attention: every token<br/>looks at every other token"]
    C --> D(["the architecture behind<br/>ChatGPT and Claude"])
```

**Shared dataset for 05a and 05c:** one small public-domain text (about 100 KB to
1 MB, e.g. a Project Gutenberg book). Pick it at build time and include it or
a download script. Using the **same text** lets you compare how well the RNN
and the Transformer write.

### 05a: Recurrent networks (1990–1997)

**Folder:** `05a-recurrent-networks-1997`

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

### 05b: Word embeddings (2013)

**Folder:** `05b-word-embeddings-2013`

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
  vectors as an ASCII scatter plot; simple analogies.
- **Dependencies:** numpy.

### 05c: Attention and the Transformer (2017)

**Folder:** `05c-transformer-2017`

- **Story:** attention for translation (Bahdanau, Cho & Bengio, 2014).
  *"Attention Is All You Need"* (Vaswani et al., Google, 2017) drops recurrence
  entirely. Then GPT (2018), and scaling up leads to ChatGPT (2022) and Claude.
- **Learning goals:** tokens; embeddings (from 05b); **self-attention** (query,
  key, value) with a worked example on a 3-word sentence; positional encoding;
  causal masking (no peeking at the future); next-token prediction; how a tiny
  model relates to a large language model (same architecture, much more
  scale and data).
- **Build:** a tiny GPT-style character-level model (in the spirit of Karpathy's
  "nanoGPT" / "makemore"), trained on the same text as 05a.
- **Introduce PyTorch here.** Its **autograd** does automatically the
  backpropagation you did by hand in lesson 02. Explaining that connection is
  part of the lesson. Optionally show a numpy forward pass of one attention head
  so nothing is magic.
- **Experiments:** generated text vs 05a's RNN; visualise attention weights
  (which characters look at which) as an ASCII heatmap; vary layers and heads.
- **Dependencies:** PyTorch (CPU is fine for a tiny model).

---

## Open decisions (settle when starting each lesson)

| Lesson | Decision | Recommendation |
|--------|----------|----------------|
| 03 | MNIST download mirror vs small UCI digits in the repo | MNIST with a download script; UCI as fallback |
| 04 | numpy-only vs PyTorch vs both | Both: small numpy CNN + PyTorch LeNet-5 |
| 05a/05c | Which public-domain text | Something short and recognisable, the same for both |
| 05c | Introduce PyTorch, or stay numpy-only | PyTorch, framed as "automatic backprop" |
| all | Python environment for numpy/PyTorch | A virtual environment (`python3 -m venv .venv`) at the project root, with a `requirements.txt` per lesson |

## Possible side quests (after the main path)

These are not in the main path, but they're part of the history and fun to build the same way:
- **k-means clustering** (1957/1967): learning without labels.
- **Decision trees** (ID3, 1986): a completely different, non-neural way to learn rules.
- **Reinforcement learning:** TD-Gammon (1992) and Q-learning; teach an agent to play a tiny game.
- **Autoencoders / GANs** (2014): networks that *generate* images.
