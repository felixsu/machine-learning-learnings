# Giving Neural Networks a Memory: RNNs & LSTM (1990–1997)

[Lesson 02](../../02-multilayer-backprop-1986/docs/HISTORY.md) showed how hidden
layers invent features, and
[Lesson 03](../../03-multiclass-softmax-1989/docs/HISTORY.md) paired softmax with
cross-entropy so multi-class networks could train cleanly.

Yet every network from 1958 to 1989 shared one glaring limitation: **it lived
entirely in the eternal present**. Show it an image or a flower, read its answer,
and its hidden neurons immediately forgot everything before the next example
arrived.

How could a machine ever understand **speech, music, DNA, or English sentences**,
where the meaning of the tenth word depends on the first?

---

## Finding structure in time (Elman, 1990)

In **1990**, cognitive scientist **Jeffrey L. Elman** at UC San Diego published a
deceptively simple paper titled *"Finding Structure in Time"*. Instead of feeding
the hidden layer *only* the current input `x[t]`, Elman copied the hidden layer's
activations `h[t − 1]` from one tick ago and fed them **right back into the
hidden layer alongside `x[t]`**:

```mermaid
flowchart LR
    X["Current character x[t]"] --> H(("Hidden state h[t]<br/>= tanh(W_xh x[t] + W_hh h[t-1])"))
    H --> Y["Predicted next character p[t]"]
    H -- "copied 1 step into the future" --> H
```

Even better: researchers realised you didn't need a brand-new learning algorithm!
Paul Werbos (1988/1990), Ronald Williams, and David Zipser showed that if a
sentence has `T = 40` characters, you can **unroll** that loop into a 40-layer-deep
chain sharing the exact same weights `(W_xh, W_hh, W_hy)` at every step, and run
Lesson 02's backpropagation backwards from `t = 39` down to `t = 0`:
**Backpropagation Through Time (BPTT)**.

On short sequences (3–5 words), Elman's network looked magical: without ever
being taught grammar, its hidden neurons separated nouns from verbs, singulars
from plurals, and vowels from consonants purely by predicting what came next.

Then researchers tried longer sentences — and hit a brick wall.

---

## Timeline

```mermaid
timeline
    title From Elman's recurrent loop to LSTM and modern sequence models
    section Early recurrence
        1986 : Michael Jordan feeds output states back as context; Rumelhart, Hinton & Williams sketch unrolled backprop
        1990 : Jeffrey Elman's "Finding Structure in Time" introduces the Simple Recurrent Network (SRN)
    section The vanishing gradient wall
        1991 : Sepp Hochreiter's diploma thesis proves recurrent gradients either vanish or explode exponentially
        1994 : Yoshua Bengio, Patrice Simard & Paolo Frasconi prove learning long-term dependencies with standard RNNs is fundamentally hard
    section The Constant Error Carousel
        1997 : Sepp Hochreiter & Juergen Schmidhuber publish Long Short-Term Memory (LSTM)
        2000 : Felix Gers, Schmidhuber & Cummins add the learnable Forget Gate so cells can reset old memories
    section Industrial triumph
        2013 : Alex Graves uses deep bidirectional LSTMs for handwriting & speech recognition
        2014 : Sutskever, Vinyals & Le (Seq2Seq) and Cho et al. (GRU) launch neural machine translation
        2015 : Andrej Karpathy's "Unreasonable Effectiveness of RNNs" inspires character-level code & book generation
        2016 : Google Translate switches to an 8-layer LSTM, cutting translation errors by ~60% overnight
```

| Year | Who | What happened |
|------|-----|---------------|
| 1990 | **Jeffrey L. Elman** (UC San Diego) | Introduces the **Simple Recurrent Network**: hidden vector `h[t]` acts as a running summary of everything read so far. |
| 1991 | **Sepp Hochreiter** (TU Munich, supervised by **Jürgen Schmidhuber**) | In his undergraduate diploma thesis, proves mathematically why BPTT fails past ~10 steps: multiplying by `W_hh` and squashing slopes `< 1` twenty times shrinks gradients exponentially toward zero (**vanishing gradient**) — or blows them up to `NaN` (**exploding gradient**). |
| 1994 | **Yoshua Bengio, Patrice Simard & Paolo Frasconi** | Formalise the trade-off: any weight small enough to store a memory stably against noise simultaneously makes gradients vanish exponentially. |
| 1997 | **Sepp Hochreiter & Jürgen Schmidhuber** | After an initial rejection from NeurIPS, publish **Long Short-Term Memory (LSTM)** in *Neural Computation*. Core insight: build a linear **Constant Error Carousel** ($c[t] = c[t-1] + \dots$) whose derivative backwards in time is **`1.0`**, protected by multiplicative input and output gates. |
| 2000 | **Felix Gers, Jürgen Schmidhuber & Fred Cummins** | Realise an infinite `1.0` memory eventually clogs up when one sentence ends and a new one starts. Add the **Forget Gate** $f[t] \in (0, 1)$ ($c[t] = f[t] \cdot c[t-1] + i[t] \cdot g[t]$), completing the modern 4-gate LSTM used everywhere today. |
| 2012–16 | **Alex Graves, Ilya Sutskever, Google Brain** | Trained on GPUs, LSTMs power Siri/Android voice dictation, handwriting recognition, and **Google Neural Machine Translation (2016)**. |
| 2015 | **Andrej Karpathy** | Publishes `char-rnn`: a tiny character-level LSTM trained on Shakespeare, Jane Austen, Wikipedia, and Linux C source code generates shockingly plausible dialogue, indentation, and balanced brackets. |

---

## Why Hochreiter's 1991 discovery echoed Lesson 02

Remember [Lesson 02](../../02-multilayer-backprop-1986/docs/HOW_IT_WORKS.md)? A
single sigmoid neuron has maximum slope `0.25`. Passing blame back through **two**
layers multiplied by `0.25` once — annoying, not fatal.

Now unroll an RNN across a 30-character phrase:

> `"The keys to the rusty garden cabinet ___"` → `"are"` (plural, matching `"keys"` 31 characters earlier!)

Unrolling 30 time steps creates a **30-layer-deep network**! Even switching from
`sigmoid` (max slope `0.25`) to `tanh` (max slope `1.0`, typical slope `~0.5`
once neurons store information) and stable recurrent weights (`~0.7`), walking 22
steps backwards multiplies the blame by `~0.68` twenty-two times:
$\mathbf{0.68^{22} \approx 0.0002}$. By the time the error on `"are"` reaches `"keys"`,
`99.98%` of the learning signal has evaporated!

Hochreiter & Schmidhuber's 1997 insight was wonderfully physical: **stop forcing
long-term memory through matrix multiplications and squashing curves at every
tick!** Instead, lay down a straight **conveyor belt** (`c[t]`) that simply
**adds** new notes onto old notes ($c[t] = f[t] \cdot c[t-1] + i[t] \cdot g[t]$). Whenever
the forget switch `f[t]` stays near `1.0`, an error at `t = 30` rides that belt
all the way back to `t = 0` almost untouched.

---

## What LSTM still couldn't fix (setting up 06b and 06c)

Even with LSTM's conveyor belt, two bottlenecks remained:
1. **Characters/words entered as meaningless IDs:** `'rabbit'` and `'hare'` shared
   zero structure at the input — solved by **Word Embeddings (`word2vec`)** in
   [Lesson 06b](../../06b-word-embeddings-2013/docs/HISTORY.md).
2. **Sequential bottleneck:** step `t = 40` cannot even *start* computing until
   steps `0 .. 39` finish one by one, and cramming an entire book chapter into one
   fixed-size vector `c[t]` eventually blurs details — solved in 2017 when the
   **Transformer** ([Lesson 06c](../../06c-transformer-2017/docs/HISTORY.md)) replaced recurrence
   with **Attention**.

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) unpacks every equation in [`rnn.py`](../rnn.py) step by step.
