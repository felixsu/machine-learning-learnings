# How Recurrent Networks & LSTMs Read Sequences

This guide explains everything in [`rnn.py`](../rnn.py),
[`vanishing_gradient_demo.py`](../vanishing_gradient_demo.py), and
[`train_char_rnn.py`](../train_char_rnn.py). It builds directly on
[Lesson 02](../../02-multilayer-backprop-1986/docs/HOW_IT_WORKS.md) (chain-rule
backpropagation) and
[Lesson 03](../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md) (softmax,
$\text{prob} - \text{target}$ cross-entropy blame, $1/\sqrt{n}$ scaling, and NumPy matrices).

---

## 1. Characters as numbers — and the next-character game

Cleaned [`data/alice.txt`](../data/alice.txt) (*Alice's Adventures in Wonderland*)
is `144,470` characters long and uses exactly **`V = 71` unique printable ASCII
characters** (newline, space, punctuation, digits, `A–Z`, `a–z`).

`CharVocab` gives each character an integer ID `0 .. 70` (`'\n' = 0`, `' ' = 1`,
`'A' = 25`, `'c' = 51`, `'e' = 53`, `'i' = 57`, `'l' = 60`, …). Training needs
**zero human labels** — the text labels itself! At every position `t`, the target
`y[t]` is simply **the very next character** `x[t + 1]`:

```txt
Step t      :    0       1       2       3
Input  x[t] :   'A'     'l'     'i'     'c'
Target y[t] :   'l'     'i'     'c'     'e'
```

---

## 2. Unrolling Elman's Simple RNN across time

A feed-forward network computes $h = \tanh(x W_{xh} + b_h)$. If it sees `'c'`, it
has no idea whether `'A', 'l', 'i'` came before `'c'` or `'c', 'l', 'o'` did!

**`SimpleRNN`** adds one term — $h[t-1] W_{hh}$ — mixing the **previous step's
hidden vector** right into the current step:

```math
\begin{aligned}
a[t] &= W_{xh}[x[t]] + h[t-1]\, W_{hh} + b_h && \text{today's letter + yesterday's memory} \\
h[t] &= \tanh(a[t]) && \text{squash into } -1 \dots +1 \\
\text{probs}[t] &= \text{softmax}(h[t]\, W_{hy} + b_y) && \text{71 next-character probabilities}
\end{aligned}
```

(In [`rnn.py`](../rnn.py) the matrix products are written `h_prev @ self.W_hh`, and so on.)

(Why `tanh` instead of Lesson 02's `sigmoid`? `sigmoid` outputs `0 .. +1`, which
is always positive — adding positive numbers step after step pushes sums upward.
`tanh` is symmetric around zero (`−1 .. +1`) and has slope $1 - h^2$, peaking at
`1.0` instead of `0.25`!)

Unrolling that loop across `T = 4` letters turns one recurrent cell into a
4-step chain sharing the **exact same weights** `(W_xh, W_hh, W_hy)` at every tick:

```mermaid
flowchart LR
    H0(["h[-1] = 0"]) --> S0["t=0: 'A'<br/>h[0] = tanh(...)"]
    S0 --> S1["t=1: 'l'<br/>h[1] = tanh(...)"]
    S1 --> S2["t=2: 'i'<br/>h[2] = tanh(...)"]
    S2 --> S3["t=3: 'c'<br/>h[3] = tanh(...)"]
    S0 --> P0["p[0] → want 'l'"]
    S1 --> P1["p[1] → want 'i'"]
    S2 --> P2["p[2] → want 'c'"]
    S3 --> P3["p[3] → want 'e'"]
```

---

## 3. Worked example & Backpropagation Through Time (`--trace`)

Run `python3 train_char_rnn.py --trace` (`V = 71`, `H = 16`, `SGD lr = 0.5`,
`seed = 1`) on `"Alic" → "lice"`. Before training, all 71 characters get roughly
$1 / 71 \approx 0.0141$ (`1.4%`), giving cross-entropy $-\ln(1/71) \approx 4.2627$:

| Step `t` | `x[t] → y[t]` | `h[t][0..2]` (`tanh` memory) | `p(true)` before → after | $-\log p$ | Output blame ($p - 1$) | $\lVert \partial L / \partial h[t] \rVert$ |
|:--------:|:-------------:|-----------------------------:|-------------------------:|---------:|-----------------------:|-------------:|
| `0` | `'A' → 'l'` | `[−0.103, +0.009, +0.053]` | `0.0147 → 0.0225` | `4.2168` | `−0.9853` | `1.4350` |
| `1` | `'l' → 'i'` | `[−0.022, −0.150, +0.156]` | `0.0125 → 0.0230` | `4.3850` | `−0.9875` | `1.3315` |
| `2` | `'i' → 'c'` | `[−0.094, −0.217, −0.180]` | `0.0146 → 0.0256` | `4.2260` | `−0.9854` | `1.3409` |
| `3` | `'c' → 'e'` | `[+0.245, +0.286, −0.112]` | `0.0136 → 0.0299` | `4.2996` | `−0.9864` | `0.9587` |

Look at the rightmost column ($\lVert \partial L / \partial h[t] \rVert$)! Why does `h[0]` receive **more**
total blame (`1.4350`) than `h[3]` (`0.9587`)? Because in **Backpropagation
Through Time (BPTT)**, we walk **backwards** from `t = 3` down to `t = 0`, and at
each step `h[t]` gets blamed from **two places**:

1. Its **own immediate prediction** $\text{probs}[t] - \text{target}[t]$ (`delta_out[t] @ W_hy.T`), **plus**
2. **How `h[t]` influenced every future step `t+1 .. 3`** (`dh_next @ W_hh.T`)!

```python
for t in reversed(range(T)):
    dh      = delta_out[t] @ W_hy.T + dh_next     # immediate blame + future memory blame!
    da      = dh * (1.0 - h[t] ** 2)              # pass through tanh slope
    dh_next = da @ W_hh.T                         # send blame 1 tick earlier in time
```

One SGD step drops sequence loss from **`4.2819` → `3.6868`**, and analytical BPTT
matches finite-difference slopes to $\mathbf{5.73 \times 10^{-11}}$.

---

## 4. The vanishing (and exploding) gradient wall

Wait: if `h[0]` gets blamed by future steps, why did Elman's RNN fail on long
sentences?

Look closely at the line `dh_next = (dh * (1 - h[t]**2)) @ W_hh.T`. Suppose there
is **no clue** in the middle of a sequence — for example,
`"[badcbdabcdbadcbdabcdba]"` where only `x[0] = '['` tells you the 23rd character
must be `']'` (not `')'` or `'}'`). To carry blame from `t = 22` back to `t = 0`,
BPTT multiplies `22` times in a row by $(1 - h^2) \times W_{hh}^{\top}$:

- If the effective factor per step is **`> 1.0`** (say `1.3`), $1.3^{22} = 321$ (and
  $1.3^{100} = 2.4 \times 10^{11}$!) → **exploding gradients** (fixed in `rnn.py` by
  `clip_gradients(..., max_norm=5.0)`).
- If the effective factor per step is **`< 1.0`** (say `0.68`, so forward activations
  stay stable), $0.68^{22} = 0.0002$ → **vanishing gradients**!

Here are the exact numbers from `python3 vanishing_gradient_demo.py`:

| Steps backwards from end | `SimpleRNN` $\lVert \partial L / \partial h[t] \rVert$ (rel.) | `CharLSTM` $\lVert \partial L / \partial c[t] \rVert$ (rel.) |
|-------------------------:|--------------------------------:|-------------------------------:|
| `0` (final step) | `1.000000` (100%) | `1.000000` (100%) |
| `4` steps earlier | `0.149978` (15.0%) | `0.698090` (69.8%) |
| `8` steps earlier | `0.022653` (2.3%) | `0.627108` (62.7%) |
| `12` steps earlier | `0.005724` (0.57%) | `0.652376` (65.2%) |
| `22` steps earlier (`t = 0`) | **`0.000230` (0.023%!)** | **`1.219871` (122%!)** |

When trained to close `(`, `[`, or `{` across noise gaps:
- At **`gap = 4`**: both `SimpleRNN` (**100.0%**) and `CharLSTM` (**100.0%**) ace it.
- At **`gap = 22`**: `SimpleRNN` drops to **65.3%** (struggling to tell two of
  the brackets apart), while `CharLSTM` still scores **100.0%**!

![Backward gradient survival and closing-bracket accuracy for Simple RNN versus LSTM](images/vanishing_gradients.svg)

---

## 5. Inside the LSTM: 4 learned switches and a cell conveyor belt

How did Hochreiter & Schmidhuber (1997) and Gers (2000) keep gradients alive
across 22+ steps? By splitting memory into **two** vectors:
- **`c[t]` (the cell state / conveyor belt):** long-term notepad updated by
  **element-wise addition**, never multiplied by `W_h` or squashed!
- **`h[t]` (the hidden state):** short-term working summary shown to the next
  layer.

Three **`0..1` sigmoid switches** (gates) and one **`−1..+1` `tanh` candidate**
control the belt at every character `t`:

```mermaid
flowchart LR
    CP(["Old belt c[t-1]"]) --> MULF(("×"))
    F["Forget gate f[t]<br/>sigmoid (0..1)"] --> MULF
    I["Input gate i[t]<br/>sigmoid (0..1)"] --> MULI(("×"))
    G["Candidate g[t]<br/>tanh (-1..+1)"] --> MULI
    MULF --> ADD(("#43;"))
    MULI --> ADD
    ADD --> CN(["New belt c[t]"])
    CN --> TC["tanh(c[t])"]
    O["Output gate o[t]<br/>sigmoid (0..1)"] --> MULO(("×"))
    TC --> MULO
    MULO --> HN(["Exposed h[t]"])
```

| Gate / Vector | Formula | Plain-English job |
|---------------|---------|-------------------|
| **Forget gate `f[t]`** | $\text{sigmoid}(z_f) \in (0, 1)$ | *"How much of `c[t−1]` should stay on the belt?"* (`1.0` = keep verbatim; `0.0` = erase — e.g. when a quote closes!). Biased to `+2.0` at start ($\text{sigmoid}(2) \approx 0.88$) so the belt remembers by default! |
| **Input gate `i[t]`** | $\text{sigmoid}(z_i) \in (0, 1)$ | *"Is `x[t]` worth writing onto the belt right now?"* |
| **Candidate `g[t]`** | $\tanh(z_g) \in (-1, +1)$ | *"What new `+` or `−` note could we write if `i[t]` opens?"* |
| **Cell belt `c[t]`** | $f[t] \cdot c[t-1] + i[t] \cdot g[t]$ | **Erase irrelevant old bits + add new bits.** |
| **Output gate `o[t]`** | $\text{sigmoid}(z_o) \in (0, 1)$ | *"Which stored notes matter for predicting the **immediate** next character?"* |

And look at the backward pass along the belt in [`rnn.py`](../rnn.py):

```python
dc_prev = dc * f[t]     # <-- NO W_h matrix multiply, NO (1 - tanh^2) squashing!
```

Whenever a cell sets $f[t] \approx 0.98$, error rides straight back through 30 steps
($0.98^{30} = 0.55$ instead of $0.0002$!).

![LSTM cell state and gate activations across a quoted Wonderland sentence](images/lstm_gate_heatmap.svg)

---

## 6. Generating Wonderland text & softmax temperature

Once trained on *Alice's Adventures in Wonderland* (`1.6408` test nats = `2.37`
bits/char vs `SimpleRNN`'s `1.8212` nats = `2.63` bits/char), [`generate.py`](../generate.py)
writes new text one character at a time: feed `"Alice "`, compute `71` softmax
probabilities, **sample** one character, and feed that character right back in as
`x[t + 1]`!

Dividing raw logits by **`temperature`** ($T$) before $\text{softmax}(\text{logits} / T)$ tunes
how bold the choices are:

- **`T = 0.35` (cold / conservative):** sharpens the biggest logit (`"the"`,
  `"and"`, `"little"` win almost every time — grammatical, safe, repetitive).
- **`T = 0.75` (balanced):** natural Wonderland rhythm (*"`Alice went!' they lings... the Mock, told the Gryphon.'`"*).
- **`T = 1.15` (hot / adventurous):** flattens probabilities so rarer letters fire,
  coining playful Lewis Carroll-style nonsense words!

---

## 7. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Hidden state (`h[t]`)** | A vector carried forward from step `t − 1` to step `t`, acting as the network's running short-term memory. |
| **Unrolling** | Drawing a `T`-step recurrent loop as `T` copies of the same layer side by side through time, all sharing the same weights. |
| **BPTT (Backpropagation Through Time)** | Running the chain rule backwards from $t = T - 1$ to $t = 0$ and summing weight gradients across all `T` steps. |
| **Vanishing / exploding gradients** | Multiplying by `< 1` (or `> 1`) at every backward step shrinks early-step gradients to `0` (or blows them up, cured by **gradient clipping**). |
| **Cell state (`c[t]`)** | LSTM's additive long-term conveyor belt ($f \cdot c[t-1] + i \cdot g$) where gradients travel backwards via $dc \cdot f$ without squashing. |
| **Gate (`f, i, o`)** | A `sigmoid` layer outputting numbers in `0 .. 1` that multiplies another vector element-by-element like a dimmer switch. |
| **Bits per character (`bpc`)** | Cross-entropy loss divided by `ln(2)` — how many yes/no questions the model needs on average to guess the next character (`6.15` random → `2.37` trained). |
| **Temperature (`T`)** | Dividing logits by `T` before softmax to trade diversity (`T > 1`) against safety (`T < 1`) during generation. |

---

## 8. Exercises

1. **Test an even longer memory gap:** run
   `python3 vanishing_gradient_demo.py --gaps 4 16 28 --no-svg`. Does `CharLSTM`
   still beat `SimpleRNN` when 28 random characters separate `(` from `)`?
2. **Break LSTM's forget-gate bias on purpose:** inspect `self.b_gates[0:H] = 2.0`
   in [`rnn.py`](../rnn.py). Using section 5's rule that the belt carries blame
   back by multiplying by `f[t]` at every step, compare 22 steps with the default
   `b_f = +2.0` ($\text{sigmoid}(2) \approx 0.88$, $0.88^{22} \approx 0.06$) against `b_f = 0.0`
   ($\text{sigmoid}(0) = 0.5$, $0.5^{22} \approx 0.0000002$). Why does a zero forget bias make
   even an LSTM forget everything at iteration 1, until it slowly learns to
   open `f[t]`?
3. **Compare model capacity on *Alice*:** run
   `python3 train_char_rnn.py --hidden 24 --steps 800 --no-svg` vs
   `--hidden 96 --steps 800 --no-svg`. How much does unseen Chapter XII `bpc` drop
   when the network has 4× more memory cells?
4. **Explore softmax temperatures:** run
   `python3 generate.py --prompt "The Queen " --temperature 0.25` vs
   `--temperature 1.25`. At `0.25`, which three words repeat most often?
5. **See the one-hot blind spot (preview of Lesson 06b):** run
   `python3 train_char_rnn.py --trace` and note that `'A'` and `'a'` enter as
   completely orthogonal 71-zero vectors (`dot = 0`). How can we represent whole
   **words** as dense vectors that capture meaning directly?

Continue to [Lesson 06b: Word embeddings (`word2vec`)](../../06b-word-embeddings-2013/docs/HOW_IT_WORKS.md)!
