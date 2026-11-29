# How a Neural Network Reads Handwritten Digits

This guide explains everything in [`mnist_loader.py`](../mnist_loader.py) and
[`network.py`](../network.py). It builds directly on
[Lesson 03](../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md): the **exact
same** softmax probabilities, $\text{prob} - \text{target}$ cross-entropy blame, $1/\sqrt{n}$
weight scaling, and NumPy mini-batch matrices you used on 3 Iris species and
`3 × 5` grids — now scaled up to **784 pixel inputs and 10 digit outputs** on
60,000 real handwriting images.

---

## 1. An image is just a grid of 784 numbers

To a computer, a 28 × 28 grayscale picture of a handwritten digit is simply a
table of **784 brightness numbers**. In MNIST, `0` means blank background and
`255` means solid dark ink. Dividing by `255` puts every pixel neatly between
`0.0` and `1.0`:

```mermaid
flowchart LR
    IMG["28 × 28 image<br/>0..255"] --> DIV["÷ 255<br/>0.0 .. 1.0"]
    DIV --> FLAT["Unroll to 784 numbers<br/>[x0, x1, ..., x783]"]
    FLAT --> NET["784 input<br/>neurons"]
```

For example, training image `#45002` (a handwritten `1`, shown by
`python3 train_digits.py --trace`) is 90% blank zeros (`708` zeros and `76`
non-zero ink pixels) running down the middle columns of the 28 × 28 grid.

> **Important blind spot (fixed in Lesson 05):** unrolling 28 × 28 into a flat
> list of 784 numbers throws away which pixels sit next to which! As far as this
> network knows, pixel `#0` (top-left) and pixel `#28` (one row below it) are no
> more related than pixel `#0` and pixel `#783` (bottom-right). It has to
> discover spatial patterns purely from the 60,000 examples.

---

## 2. Network shape — and why starting weights must shrink

```mermaid
flowchart LR
    X(["784 inputs<br/>pixels x0 .. x783"]) -- "78,400 weights<br/>+ 100 biases" --> H(("100 hidden neurons<br/>h = sigmoid(...)"))
    H -- "1,000 weights<br/>+ 10 biases" --> O(("10 output neurons<br/>p = softmax(...)"))
    O --> P["Probabilities for<br/>0, 1, 2, 3, 4, 5, 6, 7, 8, 9"]
```

Total learnable numbers: $784 \times 100 + 100 + 100 \times 10 + 10 = 79{,}510$ parameters.

### Why we can't pick random weights between −1 and +1 any more

In Lesson 02 (`2` inputs), starting weights in `−1 .. +1` gave weighted sums
around `−1` to `+1`, right in the steep middle of the sigmoid curve.

With **784 inputs**, summing hundreds of random numbers in `−1 .. +1` produces
sums as wild as `−15` or `+15` on the very first step! At $z = +15$,
$\text{sigmoid}(15) = 0.9999997$ and its slope $s \times (1 - s)$ is **`0.0000003`**. Every
hidden neuron would start **saturated** on its flat shelf and barely learn at all.

The fix in [`network.py`](../network.py) is one line (**scaled initialisation**,
later formalised by Xavier Glorot & Yoshua Bengio):

```math
\text{starting weight standard deviation} = \frac{1}{\sqrt{\text{number of incoming connections}}}
```

For 784 inputs, $1 / \sqrt{784} = 1 / 28 \approx 0.0357$. In our `--trace` run, all 100
hidden neurons start between **0.3918 and 0.6232** — right in the steep,
responsive middle of the S-curve!

---

## 3. Ten outputs and Softmax: turning scores into probabilities

Lesson 02 had **one** output neuron (`0` = outside, `1` = inside). For digits
`0` through `9`, we use **10 output neurons**. Each neuron `d` computes a raw
weighted sum `z[d]` (called a **logit**): positive means "looks like digit `d`",
negative means "doesn't look like digit `d`".

How do we turn 10 arbitrary positive and negative scores into clean
**probabilities** that are all positive and add up to **1.0 (100%)**?

**Softmax** does it in two steps:
1. Raise $e \approx 2.718$ to each score ($e^z$ is always positive, and bigger scores
   get amplified). (In code we subtract $\max(z)$ first so $e^z$ can never
   overflow — dividing afterwards cancels the constant out identically.)
2. Divide each one by the sum of all ten so they add up to `1.0`.

```math
\text{probability}[d] = \frac{e^{\,z[d] - \max z}}{\sum_{k=0}^{9} e^{\,z[k] - \max z}}
```

Here are the real numbers from `python3 train_digits.py --trace` on image
`#45002` (true digit `1`, `max_z = +0.7896`, $\sum e^{z - \max z} = 4.0566$):

| Digit `d` | Raw score `z[d]` | $e^{z[d] - 0.7896}$ | `probability[d]` | Target (`one_hot`) |
|:---------:|-----------------:|--------------------:|-----------------:|:------------------:|
| 0 | −0.0545 | 0.4300 | 0.1060 (10.6%) | 0 |
| **1** | **+0.7896** | **1.0000** | **0.2465 (24.7%)** | **1** |
| 2 | +0.1197 | 0.5118 | 0.1262 (12.6%) | 0 |
| 3 | −0.1951 | 0.3735 | 0.0921 (9.2%) | 0 |
| 4 | −0.8951 | 0.1855 | 0.0457 (4.6%) | 0 |
| 5 | −0.5481 | 0.2625 | 0.0647 (6.5%) | 0 |
| 6 | +0.1399 | 0.5222 | 0.1287 (12.9%) | 0 |
| 7 | −0.2798 | 0.3432 | 0.0846 (8.5%) | 0 |
| 8 | −0.8797 | 0.1884 | 0.0464 (4.6%) | 0 |
| 9 | −0.6393 | 0.2396 | 0.0591 (5.9%) | 0 |
| **Total** | | **4.0566** | **1.0000 (100%)** | **1** |

---

## 4. Cross-entropy loss — and why squared error retired

Once the network outputs a probability `p` for the true digit, how should we
measure its mistake?

**Cross-entropy loss** looks only at the probability `p` assigned to the **true
digit** and takes its negative natural logarithm:

```math
\text{loss} = -\log(\text{probability of the true digit})
```

| Probability on true digit | $-\log p$ | Meaning |
|--------------------------:|----------:|---------|
| `0.99` | `0.010` | Confident and right — tiny loss |
| `0.2465` *(trace above)* | `1.400` | Leaning right, still unsure |
| `0.10` | `2.303` | Blind 1-in-10 guess (typical before training!) |
| `0.01` | `4.605` | Confidently wrong — heavy penalty |
| `0.0001` | `9.210` | Completely sure of the wrong answer — huge alarm! |

### The real magic: look what happens to the output blame!

Remember Lesson 02's output blame with sigmoid + squared error?

Lesson 02 (sigmoid + squared error):

```math
\delta_{\text{out}} = (\text{out} - \text{target}) \times \text{out} \times (1 - \text{out})
```

If Lesson 02's neuron was **confidently wrong** (`target = 1`, `out = 0.001`),
its sigmoid slope $0.001 \times 0.999 = 0.001$ choked the blame down to almost zero,
so it stalled right when it needed to change most!

When you pair **softmax** with **cross-entropy** and work through the calculus,
the exponential and logarithm slopes **cancel each other out completely**:

Lessons 03–04 (softmax + cross-entropy):

```math
\delta_{\text{out}}[d] = \text{probability}[d] - \text{target}[d]
```

Look at the table in section 3 again:
- For wrong digit `0` (`target = 0`, `prob = 0.1060`): blame is **`+0.1060`** → push `0`'s score down.
- For true digit `1` (`target = 1`, `prob = 0.2465`): blame is **`−0.7535`** → push `1`'s score up strongly.
- And if the model gave `0.001` to the true digit, the blame is **`−0.999`** — maximum urgency, zero flat-slope slowdown!

---

## 5. Vectorisation & mini-batches: 4.7 billion multiplications made fast

```mermaid
flowchart LR
    SHUF["Shuffle 60,000 training images<br/>at the start of each epoch"] --> CHOP["Slice into 938 mini-batches<br/>of 64 images each"]
    CHOP --> MAT["Matrix forward + backward pass<br/>on X_batch of shape (64, 784)"]
    MAT --> UPD["Average blame across the 64 images<br/>and update weights once"]
    UPD --> NEXT{"More batches<br/>in epoch?"}
    NEXT -- "yes (938×)" --> MAT
    NEXT -- "no" --> EP["Next epoch"]
```

Two engineering ideas turn hours into seconds:

1. **Vectorisation (matrices instead of Python `for` loops).**
   Stacking 64 images into a `(64, 784)` table `X_batch` lets `X_batch @ w_hidden`
   compute all $64 \times 784 \times 100 = 5{,}017{,}600$ multiplications inside compiled C
   code in a fraction of a millisecond. Every formula from Lesson 02 stays the
   same — just written for whole tables at once:
   - Forward: `H = sigmoid(X @ w_hidden + b_hidden)`, `P = softmax(H @ w_out + b_out)`
   - Output blame: `delta_out = (P − targets) / 64`
   - Hidden blame: `delta_hidden = (delta_out @ w_out.T) * H * (1 − H)`
   - Weight nudge: `w_out −= lr * (H.T @ delta_out)` and `w_hidden −= lr * (X.T @ delta_hidden)`

2. **Mini-batches (64 images per weight update).**
   - Updating after **1 image** (`batch_size = 1`, as in Lesson 02) is noisy and
     can over-react to a single weird digit, and does 60,000 tiny matrix calls.
   - Updating after **all 60,000 images** (`batch_size = 60000`) computes 60,000
     forward passes before taking a *single* step downhill — painfully slow.
   - **Mini-batches of 64** get the best of both worlds: 938 crisp steps per
     epoch, fast matrix math, and averaged gradients that balance competing
     digits. In `--trace`, mini-batch `#1` immediately lowers the batch's
     average loss from **`2.4125` to `2.2066`** on step 1! *(Notice too that on
     step 1, image `#45002` was a `1`, and random starting weights happened to
     give `1` a high positive bias across all images — so the ~57 non-`1` images
     in batch `#1` outvoted it first to correct that global bias before carving
     out pixel-specific strokes over the next few hundred batches.)*

---

## 6. Linear templates vs. hidden stroke detectors

### Step A: No hidden layer (`python3 train_baseline.py`)

With no hidden layer (`784 → 10`, `7,850` parameters), each output neuron has
one weight per pixel. After 15 epochs it reaches **92.50% test accuracy** (`750`
mistakes). Drawing each neuron's 784 weights as a 28 × 28 image shows why:

![Ten learned linear templates for digits 0 to 9](images/linear_templates.svg)

Each neuron learned **one average template** (blue = ink must be here, red = ink
must *not* be here). Digit `0` is a blue ring with a red hole; digit `1` is a
narrow vertical bar. Whenever a test digit matches that single average pose it
scores ~92%, and whenever someone slants or shifts a digit it misses.

### Step B: Adding 100 hidden neurons (`python3 train_digits.py`)

Now train `784 → 100 → 10` (`79,510` parameters, 20 epochs, seed 1):

```mermaid
xychart-beta
    title "Test accuracy (%) across 20 epochs (784 -> 100 -> 10, seed 1)"
    x-axis "epoch" ["0", "1", "2", "3", "5", "8", "10", "14", "17", "20"]
    y-axis "test accuracy (%)" 10 --> 100
    line [11.35, 92.56, 94.08, 95.43, 96.09, 97.12, 97.29, 97.73, 97.77, 97.87]
```

| Epoch | Train loss | Test loss | Train accuracy | Test accuracy |
|------:|-----------:|----------:|---------------:|--------------:|
| 0 *(random)* | 2.3906 | 2.3896 | 11.24% | 11.35% |
| 1 | 0.4247 | 0.2533 | 92.42% | 92.56% |
| 5 | 0.1221 | 0.1286 | 96.70% | 96.09% |
| 10 | 0.0672 | 0.0857 | 98.18% | 97.29% |
| 15 | 0.0434 | 0.0746 | 99.05% | 97.63% |
| **20** | **0.0299** | **0.0679** | **99.45%** | **97.87%** |

After just **1 epoch** (938 mini-batches, < 1 second), the hidden-layer network
already matches 15 epochs of the linear model (`92.56%`), and by epoch 20 it
reaches **97.87%** — only **213 mistakes out of 10,000 unseen digits**!

### Looking inside (`python3 inspect_weights.py`)

Why did accuracy jump from 92.50% to 97.87%? Reshape each hidden neuron's 784
weights into a 28 × 28 picture:

![Twelve learned hidden-neuron stroke detectors](images/hidden_strokes.svg)

Instead of whole digits, the hidden neurons invented **reusable part detectors**
and share them across all 10 classes via `w_out`:
- **`h23`** looks for a bright **horizontal top cap** with blank space directly
  under it → votes **`+2.72` for `5`** and **`−1.83` against `2`**.
- **`h26`** detects a **closed upper loop with no bottom-left belly** → votes
  **`+2.06` for `9`** and **`+1.89` for `4`**, while voting **`−2.76` against `8`**.
- **`h89`** fires on a **diagonal sweep + bottom bar** → votes **`+2.23` for `2`**
  and **`+1.46` for `7`**, while voting **`−2.31` against `8`**.
- **`h73`** detects a **curved lower bowl with an open top-right** → votes
  **`+2.36` for `6`** and **`−1.99` against `8`**.

Because 100 stroke detectors can be combined in millions of ways, the network
handles slanted `7`s, open or closed `4`s, and thick or thin `8`s without
needing one rigid template per style.

---

## 7. Confusion matrix: which digits still fool the model?

Accuracy (`97.87%`) is a single summary number. A **confusion matrix** breaks
all 10,000 test predictions into a 10 × 10 grid (`row = true digit`,
`column = model's prediction`):

![Confusion matrix on 10,000 unseen MNIST test digits](images/confusion_matrix.svg)

- **Diagonal cells (blue):** correct answers (`9,787` total). Digits `1`
  (`99.0%`) and `0` (`98.9%`) are easiest because their shapes are distinctive.
- **Off-diagonal cells (red):** the `213` mistakes, concentrated in classic
  look-alike pairs:
  - **`4` ↔ `9`** (`9` `4`s called `9`, `9` `9`s called `4`): a `4` whose top
    nearly touches looks identical to a `9`!
  - **`7` → `9` (`9` times) and `7` → `2` (`8` times)**: hooked or crossed `7`s.
  - **`3` → `9` (`8` times) and `8` → `5` (`7` times)**: faint or broken loops.

Run `python3 show_digits.py --mistakes` (or look at
[`mnist_samples.svg`](images/mnist_samples.svg)) and you'll see that several of
those 213 errors would stump a human reader too!

---

## 8. Overfitting: memorising vs. understanding

Our network has **79,510 weights**. When trained on all **60,000** images, it
has to find general stroke rules that work across 60,000 different drawings.

What happens if we give the exact same 79,510-weight network only **500** or
**1,000** training images (`python3 train_digits.py --train-size 500 --epochs 30`)?

```mermaid
xychart-beta
    title "Training accuracy vs Test accuracy by dataset size"
    x-axis "training set size" ["500 images", "1,000 images", "60,000 images (full MNIST)"]
    y-axis "accuracy (%)" 75 --> 100
    bar [98.80, 98.00, 99.45]
    line [83.59, 87.24, 97.87]
```

| Training images | Epochs | Training accuracy | Test accuracy (10,000 unseen) | Gap |
|----------------:|-------:|------------------:|------------------------------:|----:|
| 500 | 30 | **98.80%** | **83.59%** (`1,641` errors) | **15.2%** |
| 1,000 | 30 | **98.00%** | **87.24%** (`1,276` errors) | **10.8%** |
| 60,000 | 20 | **99.45%** | **97.87%** (`213` errors) | **1.6%** |

With only 500 examples and 79,510 weights, the network can **memorise** the exact
pixels of those 500 images (`98.80%` on training data!) without learning general
digit shapes, so it drops to **`83.59%`** on new handwriting. That gap between
training performance and unseen test performance is **overfitting** — the #1
reason we *always* hold back a test set the model never trains on.

---

## 9. Why Lesson 05 is needed: the shift blind spot

Open [`my_digit.txt`](../my_digit.txt) and run both commands:

```bash
python3 predict_my_digit.py               # predicts 7 (98.92% confidence)
python3 predict_my_digit.py --no-center   # predicts 2 (97.14% confidence!)
```

Both commands feed the **exact same drawing of a `7`** into the network! The
only difference is that `--no-center` skips centering the digit inside the
28 × 28 frame, leaving its top bar **2 rows higher** than usual.

Because every hidden neuron has fixed weights tied to exact pixel coordinates
(`row 4` vs `row 6`), moving a stroke by just 2 or 3 pixels lands on *different*
weights! MNIST hid this weakness slightly by pre-centering every digit, but real
photos don't come pre-centered. Fixing this — by sliding small shared filters
across the image so a stroke is recognised **wherever** it sits — is how Yann
LeCun invented **Convolutional Neural Networks (Lesson 05)**.

---

## 10. Key terms you just learned

| Term | Meaning |
|------|---------|
| **MNIST** | 60,000 training + 10,000 test 28 × 28 grayscale handwritten digits (LeCun, Cortes & Burges, 1998). |
| **Logits** | The raw, unnormalised output sums `z` of the final layer before softmax. |
| **Softmax** | Converts a vector of raw scores into positive probabilities (`0..1`) that sum to `1.0`. |
| **One-hot vector** | Representing class `d` as a vector of zeros with a single `1` at index `d`. |
| **Cross-entropy loss** | $-\log(\text{probability of the true class})$; punishes confident wrong answers heavily and pairs cleanly with softmax. |
| **Vectorisation** | Expressing neuron loops as matrix multiplications (`X @ W`) so hardware computes thousands of values at once. |
| **Mini-batch** | Updating weights using the average gradient of a small slice of examples (e.g. 64) rather than 1 or all 60,000. |
| **Scaled (Xavier) initialisation** | Scaling random starting weights by $1 / \sqrt{n_{\text{inputs}}}$ so neurons don't start saturated on flat sigmoid tails. |
| **Overfitting** | Memorising quirks of the training set so training accuracy is high while unseen test accuracy lags behind. |
| **Confusion matrix** | A table of `true class × predicted class` counts showing exactly which classes get mixed up. |

---

## 11. Exercises

1. **Draw your own digits:** edit [`my_digit.txt`](../my_digit.txt) to draw a
   `3`, a `4`, and an `8`, and test each with `python3 predict_my_digit.py`. Can
   you draw an ambiguous `4`/`9` where the model splits its probability ~50/50?
2. **Shift sensitivity:** draw a clean `1` near the **left edge** of
   `my_digit.txt` (columns `3..5`). Compare `python3 predict_my_digit.py`
   (auto-centered) with `python3 predict_my_digit.py --no-center`. What digit
   does the uncentered `1` get mistaken for, and why?
3. **Hidden layer size:** run `python3 train_digits.py --hidden 8 --no-save --no-svg`,
   then `--hidden 32`, `--hidden 100`, and `--hidden 200`. Where do diminishing
   returns kick in? *(Check whether `--hidden 8` even beats the 92.50% linear
   baseline — remember bottlenecking 784 pixels through 8 numbers!)*
4. **Mini-batch size vs speed:** compare `--batch-size 16`, `--batch-size 64`,
   and `--batch-size 512` for 10 epochs (`--epochs 10 --no-save --no-svg`). Which
   runs fastest in wall-clock seconds, and which reaches higher accuracy after
   10 epochs? Why does `--batch-size 512` take fewer steps per epoch?
5. **Trigger and cure overfitting:** run
   `python3 train_digits.py --train-size 500 --epochs 30 --no-save --no-svg`
   (`83.59%` test), then increase `--train-size` to `2000` and `10000`. How many
   examples does a 100-neuron network need to cross 95% test accuracy?
6. **Hardest digit pairs:** run `python3 show_digits.py --digit 9 --mistakes --count 6`.
   Looking at the ASCII drawings, how many of those misread `9`s look genuinely
   like `4`s or `7`s to your own eyes?
7. **Challenge — weight saturation experiment:** in [`network.py`](../network.py),
   temporarily change `1.0 / np.sqrt(n_inputs)` in `DigitNetwork.__init__` to
   `1.0` (unscaled `normal(0, 1)` weights) and run
   `python3 train_digits.py --trace --epochs 5 --no-save --no-svg`. Look at the
   hidden activations in `--trace` (`0.0000` and `1.0000`!) and see how much
   slower epoch 1 learns before changing it back.

Continue to [Lesson 05: Convolutional neural networks](../../05-convolutional-networks-1998/README.md) (or view the full [learning plan](../../LEARNING_PLAN.md)).
