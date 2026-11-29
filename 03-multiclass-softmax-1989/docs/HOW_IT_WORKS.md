# How Multi-Class Softmax, Mini-Batches & Matrices Work

This guide explains everything in [`softmax_mlp.py`](../softmax_mlp.py) (plain
Python loops) and [`matrix_mlp.py`](../matrix_mlp.py) (NumPy matrices). It
bridges [Lesson 02](../../02-multilayer-backprop-1986/docs/HOW_IT_WORKS.md) and
[Lesson 04 (MNIST digits)](../../04-handwritten-digits-1998/docs/HOW_IT_WORKS.md)
so you meet **one new idea at a time** on tiny 2D datasets you can still see!

---

## 1. Where Lesson 02 left off — and the missing 3rd Iris species

In Lesson 01 you classified two kinds of iris flowers (*setosa* vs *versicolor*).
Ronald Fisher's original 1936 dataset actually has **150 flowers across three
species**:

| Class ID | Species | Typical petal length | Typical petal width | One-hot target |
|:--------:|---------|:--------------------:|:-------------------:|:--------------:|
| `0` | *setosa* | 1.0 – 1.9 cm | 0.1 – 0.6 cm | `[1, 0, 0]` |
| `1` | *versicolor* | 3.0 – 5.1 cm | 1.0 – 1.8 cm | `[0, 1, 0]` |
| `2` | *virginica* | 4.5 – 6.9 cm | 1.4 – 2.5 cm | `[0, 0, 1]` |

Lesson 02's network had **one** output neuron (`0` = outside, `1` = inside). You
*cannot* represent three unordered species with a single `0 / 0.5 / 1` output,
because *versicolor* is not "halfway between setosa and virginica" on every
problem (think of `0`, `1`, `2` or *cat*, *dog*, *frog*!).

Instead, we give **each class its own output neuron** and encode the true answer
as a **one-hot vector** (`1` on the true species, `0` on the other two):

```mermaid
flowchart LR
    X(["2 inputs<br/>petal L, W"]) -- "12w + 6b" --> H(["6 hidden<br/>sigmoid"])
    H -- "18w + 3b" --> Z["3 logits<br/>z0, z1, z2"]
    Z --> S["Softmax<br/>p0+p1+p2 = 1"]
```

Total learnable numbers: $2 \times 6 + 6 + 6 \times 3 + 3 = 39$ weights — small enough to
inspect every single one!

---

## 2. Softmax: turning raw scores into competing probabilities

Each output neuron `c` computes a raw weighted sum `z[c]` (called a **logit**):
- Big positive `z[c]` → strong vote *for* class `c`
- Big negative `z[c]` → strong vote *against* class `c`

Why not pass each `z[c]` through Lesson 02's `sigmoid` independently? Because
three independent sigmoids don't talk to each other — they could output
`[0.80, 0.70, 0.60]` (adding up to `210%`!) or `[0.01, 0.01, 0.01]` (`3%`!).

**Softmax** (John S. Bridle, 1989) makes the classes **compete** for a single
`1.0` (`100%`) budget in two steps:

1. **Make every score positive with $e^z$** ($e \approx 2.718$). Raising $e$ to a
   negative number gives a small positive number ($e^{-2} = 0.135$), while bigger
   scores get amplified ($e^{+2} = 7.389$).
   (Code trick: we subtract $\max(z)$ from every score before `exp()`. Because
   $e^{a - m} / \sum e^{b - m}$ divides top and bottom by the exact same $e^m$, the
   probabilities do not change at all, and `math.exp()` can never overflow!)
2. **Divide each $e^z$ by their sum** so they add up to `1.0`.

```math
\text{probability}[c] = \frac{e^{\,z[c] - \max z}}{\sum_{k \,\in\, \text{all classes}} e^{\,z[k] - \max z}}
```

Here are the exact numbers from `python3 train_iris.py --trace` on flower `#20`
(a *setosa* with `petal_length = 1.5 cm, petal_width = 0.3 cm`, where
`max_z = +0.5392` and the sum of shifted exponentials is `2.5078`):

| Class `c` | Raw score `z[c]` | $e^{z[c] - 0.5392}$ | `probability[c]` | `one_hot` target |
|:---------:|-----------------:|---------------------:|-----------------:|:----------------:|
| **`0` (*setosa*)** | **`+0.5392`** | **`1.0000`** | **`0.3987` (`39.9%`)** | **`1`** |
| `1` (*versicolor*) | `+0.2975` | `0.7853` | `0.3132` (`31.3%`) | `0` |
| `2` (*virginica*) | `+0.2141` | `0.7225` | `0.2881` (`28.8%`) | `0` |
| **Total** | | **`2.5078`** | **`1.0000` (`100.0%`)** | **`1`** |

---

## 3. Cross-entropy loss — and why output blame simplifies to `prob − target`

### What cross-entropy measures

Cross-entropy looks at the probability `p` the network gave to the **true class**
and takes its negative natural logarithm:

```math
\text{loss} = -\log(\text{probability of the true class})
```

| `p` on true class | $-\log p$ | What it means |
|------------------:|----------:|---------------|
| `0.99` | `0.010` | Confident and right → tiny loss |
| `0.3987` *(trace above)* | `0.919` | Leaning right on step 1 |
| `0.3333` | `1.099` | Blind 1-in-3 guess: $-\log(1/3)$ |
| `0.05` | `2.996` | Pretty sure of the wrong species |
| `0.001` | `6.908` | 99.9% sure of the wrong answer → **huge alarm!** |

### Why Lesson 02's squared error stalls when confidently wrong

Remember Lesson 02's output blame formula?

Lesson 02 (sigmoid + squared error):

```math
\delta_{\text{out}} = \underbrace{(\text{out} - \text{target})}_{\text{error}} \times \underbrace{\text{out} \times (1 - \text{out})}_{\text{sigmoid slope}}
```

Suppose $\text{target} = 1$, and bad starting weights gave $z = -4.5$, so
$\text{out} = \text{sigmoid}(-4.5) = 0.0110$. The neuron is **98.9% wrong**, yet its sigmoid
slope is $0.0110 \times 0.9890 = 0.0109$ — shrinking the blame by **90×** because the
S-curve is flat at its ends!

When you pair **softmax** ($e^z / \sum e^z$) with **cross-entropy** ($-\log p$), the
$\log$ undoes the $\exp$, and the flat-tail slowdown **cancels out completely**:

Lesson 03 (softmax + cross-entropy):

```math
\delta_{\text{out}}[c] = \text{probability}[c] - \text{target}[c]
```

### Don't take calculus on faith — check the slope directly!

Remember what a "gradient" (slope) actually means: *"if I nudge raw score `z[c]`
up by `+0.000001`, how fast does the loss go up or down?"*

`python3 train_iris.py --trace` runs that exact nudge test on flower `#20`
(`probs = [0.398748, 0.313151, 0.288101]`, `target = [1, 0, 0]`):

| Class `c` | Measured $\dfrac{\text{loss}(z + \varepsilon) - \text{loss}(z)}{\varepsilon}$ | Formula $\text{prob}[c] - \text{target}[c]$ | Direction of weight update |
|:---------:|---------------------------------------:|------------------------------:|----------------------------|
| **`0` (*setosa*, true)** | **`−0.601251`** | **`−0.601252`** ($0.3987 - 1$) | Negative blame → **boost** *setosa*'s score! |
| `1` (*versicolor*) | **`+0.313151`** | **`+0.313151`** ($0.3132 - 0$) | Positive blame → **push down** *versicolor*! |
| `2` (*virginica*) | **`+0.288101`** | **`+0.288101`** ($0.2881 - 0$) | Positive blame → **push down** *virginica*! |

Notice three lovely properties of $\delta_{\text{out}}[c] = \text{prob}[c] - \text{target}[c]$:
1. The three blames always **add up to `0.0`** ($-0.6013 + 0.3132 + 0.2881 = 0$):
   every bit of probability pulled away from wrong classes flows to the true class.
2. If the network is `99.9%` wrong (`prob = 0.001` on `target = 1`), the blame is
   **`−0.999`** — maximum urgency, zero flat-tail stall!
3. Run `python3 train_iris.py --compare-losses` to see the difference live from a
   confident-wrong start (`b_out = [+4.5, −4.5, −4.5]`):

![Softmax cross-entropy vs sigmoid squared error recovery curve](images/softmax_vs_mse.svg)

| Epoch | Softmax + Cross-Entropy | Sigmoid + Squared Error |
|------:|------------------------:|------------------------:|
| 0 | 36.7% | 36.7% |
| 5 | **63.3%** | 36.7% *(stalled on flat tail)* |
| 40 | **90.0%** | 36.7% *(still stalled!)* |
| 120 | **93.3%** | 66.7% |

---

## 4. Mini-batches: why we average blame over `B` examples

In Lesson 02 we updated weights after **every single example** (`batch_size = 1`).
What are the three options when we have `120` training flowers (or `60,000`
digits in Lesson 04)?

```mermaid
flowchart LR
    SHUF["Shuffle 120<br/>flowers"] --> CHOP["8 batches<br/>of B = 16"]
    CHOP --> LOOP["Blame per flower:<br/>prob − target"]
    LOOP --> AVG["Average across 16<br/>(divide sum by 16)"]
    AVG --> STEP["Update weights<br/>once per batch"]
```

| Strategy | `batch_size` | Updates per epoch (120 flowers) | Loss after 200 epochs | Time (NumPy) | Trade-off |
|----------|:------------:|--------------------------------:|----------------------:|-------------:|-----------|
| **Online (1 by 1)** | `1` | `120` | `0.1328` | `410.6 ms` | Jittery: each flower yanks weights its own way; 120 tiny Python calls |
| **Mini-batch** | **`16`** | **`8`** | **`0.1259`** | **`31.1 ms`** | **Sweet spot:** 13× faster *and* lower loss — outliers cancel out! |
| **Full batch** | `120` | `1` | `0.5214` | `7.4 ms` | Too sluggish: computes all 120 flowers before taking *1* step downhill |

### Why do we divide by `B`?

Suppose 16 flowers all agree a weight's slope is `+0.20`. Summing them gives
`+3.20` — **16× bigger** than for 1 flower! If we didn't divide by `B = 16`,
changing `--batch-size` from `1` to `64` would secretly multiply your learning
rate by `64×` and blow the weights up.

Dividing by `B` computes the **average slope per example**, so `--lr 0.1` takes a
sensible step size whether `B = 1`, `B = 16`, or `B = 64`.

> **Subtle insight from `--trace`:** on step 1, flower `#20` was a *setosa*, yet
> after batch `#1`'s update, flower `#20`'s setosa probability dipped slightly
> from `0.3987` to `0.3605` while the **whole batch's loss improved from `1.3171`
> to `1.2416`**. Why? Because random starting weights initially favoured *setosa*
> on *every* flower, and ~11 of the 16 flowers in batch `#1` were *versicolor* or
> *virginica* — so the mini-batch democratically corrected that global *setosa*
> bias first!

---

## 5. Rosetta Stone: translating Python `for` loops into NumPy matrices (`@` and `.T`)

In [`softmax_mlp.py`](../softmax_mlp.py), every calculation is a plain `for`
loop. In [`matrix_mlp.py`](../matrix_mlp.py) (and Lesson 04's `network.py`),
we stack a mini-batch of `B = 4` flowers into a single table `X` of shape
`(4, 2)` and let NumPy multiply whole tables at once in compiled C code.

### The golden rule of matrix multiplication `A @ B`

`(rows, INNER) @ (INNER, cols)  -->  (rows, cols)`: the two **inner** numbers
must match, and they get summed away!

Here is the 1-to-1 translation verified by `python3 compare_loops_and_matrices.py`
(`B = 4` flowers, `D = 2` inputs, `H = 4` hidden neurons, `K = 3` classes):

| Step | Plain Python loop (`softmax_mlp.py`) | Matrix line (`matrix_mlp.py`) | Matrix shapes |
|------|--------------------------------------|-------------------------------|---------------|
| **1. Hidden layer** | `for b in B: for j in H: sum_i X[b][i] * w_h[i][j] + b_h[j]` | `H = sigmoid(X @ w_hidden + b_hidden)` | `(4, 2) @ (2, 4) → (4, 4)` |
| **2. Class probabilities** | `for b in B: softmax(for c in K: sum_j H[b][j] * w_o[j][c] + b_o[c])` | `P = softmax(H @ w_out + b_out)` | `(4, 4) @ (4, 3) → (4, 3)` |
| **3. Output blame** | `for b in B: for c in K: (P[b][c] - T[b][c]) / B` | `delta_out = (P - targets) / B` | `(4, 3)` |
| **4. Hidden blame** | `for b in B: for j in H: (sum_c delta_out[b][c] * w_o[j][c]) * slope` | `delta_hidden = (delta_out @ w_out.T) * H * (1 - H)` | `(4, 3) @ (3, 4) → (4, 4)` |
| **5. Output weight step** | `for j in H: for c in K: sum_b H[b][j] * delta_out[b][c]` | `w_out -= lr * (H.T @ delta_out)` | `(4, 4).T @ (4, 3) → (4, 3)` |
| **6. Hidden weight step** | `for i in D: for j in H: sum_b X[b][i] * delta_hidden[b][j]` | `w_hidden -= lr * (X.T @ delta_hidden)` | `(2, 4) @ (4, 4) → (2, 4)` |

### Why does `.T` (transpose — flipping rows & columns) show up twice?

1. **Passing blame backward (`delta_out @ w_out.T`):**
   Forward went from `4` hidden neurons → `3` classes (`w_out` is `4 × 3`).
   Going **backward** goes from `3` classes → `4` hidden neurons, so we flip
   `w_out` into `w_out.T` (`3 × 4`) so the `3` classes line up in the middle:
   `(4, 3) @ (3, 4) → (4, 4)`!
2. **Adding nudges across the batch (`X.T @ delta_hidden`):**
   `X` is `(4 flowers, 2 inputs)` and `delta_hidden` is `(4 flowers, 4 hidden)`.
   We want a gradient table matching `w_hidden` (`2 inputs × 4 hidden`), summed
   over the `4 flowers`. Flipping `X` to `X.T` (`2 × 4`) puts the `4 flowers` in
   the middle (`(2, 4) @ (4, 4) → (2, 4)`), summing all 4 flowers automatically!

Running `python3 compare_loops_and_matrices.py` confirms that plain Python loops
and NumPy matrices agree to $\mathbf{5.55 \times 10^{-17}}$ (floating-point machine precision).

---

## 6. Why starting weights scale by `1 / √n_inputs`

In Lesson 02 (`2` inputs), random weights between `−1` and `+1` gave sums around
`−0.4` to `+0.4`, right in the steep middle of the sigmoid ($\text{slope} \approx 0.24$).

What happens if we keep picking weights in `−1 .. +1` when a neuron receives
**`784` pixel inputs** (Lesson 04)? Summing hundreds of random numbers acts like
a random walk whose spread grows with $\boldsymbol{\sqrt{n_{\text{inputs}}}}$. Run
`python3 weight_scaling_demo.py`:

![Average step-1 sigmoid slope for unscaled vs 1/sqrt(n) scaled weights](images/weight_scaling.svg)

| Inputs $n$ | Unscaled $\text{uniform}(-1, +1)$ saturated % | Unscaled avg slope | $1 / \sqrt{n}$ scale | Scaled $\text{normal}(0, 1/\sqrt{n})$ saturated % | Scaled avg slope |
|-----------:|---------------------------------------:|-------------------:|---------------:|-------------------------------------:|-----------------:|
| `2` *(2D Iris)* | `0.0%` | `0.2380` | `0.7071` | `0.0%` | `0.2333` |
| `4` *(4D Iris)* | `0.0%` | `0.2261` | `0.5000` | `0.0%` | `0.2341` |
| `15` *(`3×5` grid)* | `0.4%` | `0.1897` | `0.2582` | `0.0%` | `0.2310` |
| `100` *(hidden)* | `24.5%` | `0.1063` | `0.1000` | `0.0%` | `0.2323` |
| **`784` *(MNIST)*** | **`67.1%`** | **`0.0428`** | **`0.0357`** | **`0.0%`** | **`0.2324`** |

Dividing starting weights by $\boldsymbol{\sqrt{n_{\text{inputs}}}}$ (later named **Xavier / Glorot
initialisation**) keeps every hidden neuron's starting slope right around
`0.23` whether the network has `2` inputs or `784`!

---

## 7. Linear wedges vs. hidden-layer territories

On Iris petals (`train_iris.py`), *setosa*, *versicolor*, and *virginica* sit
mostly in order along petal size, so even a linear `2 → 3` model reaches `93.3%`.

To see why hidden layers are essential for general multi-class shapes, run
`python3 train_zones.py` on three concentric bullseye zones (`core`, `ring`,
`outer`):

![Linear wedges vs hidden-layer rings on three concentric zones](images/zones_territories.svg)

- **No hidden layer (`2 → 3`, `9` weights):** each class only has one straight
  score plane, slicing the square into pie wedges → **`29.2%` test accuracy**.
- **8 hidden neurons (`2 → 8 → 3`, `51` weights):** the hidden lines surround
  both circular boundaries, carving out all three nested zones → **`91.7%` test
  accuracy** (`44 / 48` unseen points).

---

## 8. The Mental Flip: from 2D lines to pixel stencils (`tiny_grid_bridge.py`)

Here is the biggest question people ask before starting Lesson 04:
> *"With 2 inputs I could see each neuron as a dividing line on a 2D chart. At
> 15 inputs — or 784 pixels in MNIST — nobody can picture a 784-dimensional room!
> Do I just have to accept high-dimensional inputs on blind mathematical faith?"*

**No!** Trying to picture a dividing line in 784D space is what makes it feel
abstract. Once you pass 2 or 3 inputs, **swap the mental picture** from a
*dividing line* to a **transparent stencil (scorecard)**:

```mermaid
flowchart LR
    L2D["2 inputs (x, y)<br/>Picture: dividing line<br/>on a 2D map"] --> FLIP["Same formula:<br/>z = sum(w[i] * x[i]) + b"]
    FLIP --> STEN["15 or 784 inputs<br/>Picture: weight stencil<br/>laid over the input!"]
```

Because a neuron has **one weight per input**, you arrange its weights in the
**exact same shape** as the input (`3 × 5` here, `28 × 28` in Lesson 04), lay
that stencil on top of the drawing, and multiply overlapping squares!

### Three gentle steps from 2 inputs to images

1. **`2` inputs (`train_iris.py`):** `[petal_length, petal_width]` → plotted on
   a flat 2D chart (`39` weights).
2. **`4` inputs (`train_iris.py --all-features`):** all 4 flower measurements →
   zero lines of `SoftmaxNetwork` change, training accuracy rises to **`98.3%`**
   (`51` weights), and the `3 × 3` confusion matrix still summarises everything.
3. **`15` inputs (`python3 tiny_grid_bridge.py`):** a `3 × 5` picture of digits
   `0`, `1`, or `2` is **unrolled row by row** into 15 input numbers `x[0..14]`:

```txt
      |######|   -->   x[ 0.. 2] = [1, 1, 1]
      |    ##|   -->   x[ 3.. 5] = [0, 0, 1]
      |######|   -->   x[ 6.. 8] = [1, 1, 1]
      |##    |   -->   x[ 9..11] = [1, 0, 0]
      |######|   -->   x[12..14] = [1, 1, 1]
```

Feeding 180 smudged `3 × 5` grids into `MatrixSoftmaxNetwork(15, 6, 3)` (`117`
weights) reaches **`99.4%` train / `98.3%` unseen test accuracy** (`59 / 60`).
Reshaping each hidden neuron's 15 weights back into a `3 × 5` card shows the 6
stencils it invented:

![Six 3x5 hidden stroke detectors learned by tiny_grid_bridge.py](images/tiny_grid_strokes.svg)

- **`h6`** puts positive blue weights on the left and right edges and negative
  red weight in the middle (a hollow centre!) → votes **`+4.74` for `"0"`** and
  **`−4.67` against `"2"`**.
- **`h4`** looks for top-right + middle + bottom-left ink → votes **`+2.86` for
  `"2"`** and **`−3.10` against `"1"`**.

### Watch one stencil score digit `"2"` cell by cell (`--trace`)

Run `python3 tiny_grid_bridge.py --trace` (or open **Part 2** of Module 03's
interactive Demo) to watch neuron `h4` score digit `"2"` with **zero 15D
geometry** — just 15 tiny multiplications:

```txt
   Row |  Input pixel x[r,c]   x   Neuron h4 weight w[r,c]   =   Cell score w*x
   ----+--------------------+-----------------------------+------------------------
    0  |  [   1     1     1]    x   [ +0.71   -0.01   +0.94]   =   [ +0.71   -0.01   +0.94]
    1  |  [   0     0     1]    x   [ -1.38   -1.14   +1.24]   =   [ -0.00   -0.00   +1.24]
    2  |  [   1     1     1]    x   [ +1.12   -0.11   +0.70]   =   [ +1.12   -0.11   +0.70]
    3  |  [   1     0     0]    x   [ +1.02   -1.33   -0.12]   =   [ +1.02   -0.00   -0.00]
    4  |  [   1     1     1]    x   [ +0.04   -0.06   -0.31]   =   [ +0.04   -0.06   -0.31]
```

Look at **Row 1** and **Row 3**:
- On **Row 1**, `"2"` is blank on the left (`0, 0`) and inked on the right (`1`).
  Had you drawn a `"0"`, its left-edge ink would have hit `−1.38` (a penalty!).
  `"2"` dodges the `−1.38` trap ($0 \times (-1.38) = 0$) and collects **`+1.24`** on the right!
- On **Row 3**, `"2"`'s bottom-left stroke hits **`+1.02`** while dodging `"1"`'s
  centre-column penalty (`−1.33`).
- Adding all 15 squares gives **`+5.2778`**, plus bias `−0.2452` = **`+5.0327`**,
  so $\text{sigmoid}(+5.0327) = 0.9935$ (`h4` fires strongly!) and softmax predicts
  **digit `2` with `99.98%` confidence**!

### Bonus preview of Lesson 04: overfitting when weights outnumber examples

What if we train all **`117` weights** on only **`6` smudged grids** (`2` per
digit: `python3 tiny_grid_bridge.py --train-size 6 --no-svg`)?
- Training accuracy hits **`100.0%`** (`6 / 6`), while unseen test accuracy drops
  from `98.3%` to **`93.3%`**! With more weights (`117`) than examples (`6`), the
  stencils memorise random smudges of those 6 drawings — a miniature preview of
  **overfitting** in [Lesson 04 (MNIST)](../../04-handwritten-digits-1998/docs/HOW_IT_WORKS.md),
  where `79,510` weights meet `28 × 28` handwriting!

---

## 9. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Logits (`z`)** | Raw, unnormalised weighted sums at the output layer before softmax. |
| **One-hot target** | Encoding true class `c` out of `K` classes as `K` zeros with a single `1` at index `c`. |
| **Softmax** | $e^{z[c]} / \sum_k e^{z[k]}$; turns `K` raw scores into positive probabilities that sum to `1.0`. |
| **Cross-entropy loss** | $-\log(\text{probability of the true class})$; pairs with softmax so output blame simplifies to $\text{prob} - \text{target}$. |
| **Mini-batch (`B`)** | Averaging gradients across a small slice of examples (e.g. `16`) before each weight update. |
| **Transpose (`.T`)** | Flipping a matrix's rows and columns so inner dimensions line up during backward blame and batch summing. |
| **Scaled ($1/\sqrt{n}$) initialisation** | Shrinking random starting weights by $1 / \sqrt{n_{\text{inputs}}}$ so sums stay near `0` and sigmoids don't start saturated. |
| **Confusion matrix** | A `K × K` grid (`row = true class`, `col = predicted class`) showing which classes get mixed up. |

---

## 10. Exercises

1. **Try harder Iris feature pairs:** run
   `python3 train_iris.py --features sepal_length sepal_width --no-svg`. Compare
   its `3 × 3` confusion matrix with the default `petal_length petal_width` run.
   Why do sepals confuse *versicolor* and *virginica* much more than petals?
2. **Watch `batch_size` extremes:** run `python3 train_iris.py --batch-size 1 --no-svg`,
   then `--batch-size 16 --no-svg`, then `--batch-size 120 --no-svg`. Why does
   `--batch-size 120` reach a worse loss after 400 epochs unless you raise `--lr`
   or `--epochs`?
3. **Count the lines needed for concentric rings:** run
   `python3 train_zones.py --hidden 2 --no-svg`, `--hidden 4 --no-svg`, and
   `--hidden 8 --no-svg`. Why can't 2 hidden lines enclose a bullseye core *and*
   a surrounding ring?
4. **Verify the $\text{prob} - \text{target}$ cancellation on another seed:** run
   `python3 train_iris.py --trace --seed 7` and compare the finite-difference
   slope column against $\text{prob}[c] - \text{target}[c]$. Do the three blames still add up
   to `0.0`?
5. **Break weight scaling on purpose:** in `tiny_grid_bridge.py`, pass a larger
   hidden layer or inspect `python3 weight_scaling_demo.py`. At what input count
   does more than a quarter of unscaled neurons start saturated?

Ready for real handwriting? Continue to
[Lesson 04: Handwritten digit recognition](../../04-handwritten-digits-1998/docs/HOW_IT_WORKS.md)!
