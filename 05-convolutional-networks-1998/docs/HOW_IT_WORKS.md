# How Convolutional Neural Networks Work

In [Lesson 04](../../04-handwritten-digits-1998/docs/HOW_IT_WORKS.md), we
flattened every `28 × 28` image into a 1D row of `784` numbers and connected
every pixel to every hidden neuron (`79,510` weights). That reached `97.87%` on
centered MNIST digits — but fell apart whenever a digit shifted a few pixels.

This guide explains how **Convolutional Neural Networks (CNNs)** fix both the
shift blind spot *and* the parameter bloat, using the exact code in
[`cnn.py`](../cnn.py) and real numbers from actual runs.

---

## 1. Why Lesson 04's plain MLP struggles with images

A fully connected layer has two structural weaknesses when reading pictures:

1. **No sense of neighbourhood:** pixel `(row 5, col 10)` and its neighbour
   `(row 5, col 11)` are treated no differently from pixel `(row 27, col 27)` in
   the opposite corner.
2. **Zero weight sharing:** if hidden neuron #17 learns to recognise a vertical
   stroke in column `12`, that knowledge is completely useless if someone writes
   the same stroke in column `15`. The network has to re-learn the same stroke
   at every position, spending **`79,510` weights** to memorise fixed
   coordinates.

Watch what happens when we slide every MNIST test digit just **3 pixels to the
right**: Lesson 04's `79,510`-weight MLP drops from `97.87%` all the way down to
**`57.74%`**!

CNNs solve this with three building blocks: **convolution**, **ReLU**, and
**max-pooling**.

---

## 2. Convolution: one small filter scanning the whole image

Instead of giving a neuron `784` weights (one for every pixel in the frame),
give it a tiny **`5 × 5` filter** (also called a **kernel**) — just **`25`
weights plus `1` bias**.

Place that `5 × 5` window over the top-left corner of the `28 × 28` image
(rows `0..4`, cols `0..4`). Multiply each of the `25` pixels by the matching
weight, add them up, and add the bias:

```math
z[\text{row}, \text{col}] = \sum_{i=0}^{4} \sum_{j=0}^{4} \text{image}[\text{row} + i,\ \text{col} + j] \times \text{filter}[i, j] + \text{bias}
```

In NumPy that is `np.sum(image[row:row+5, col:col+5] * filter) + bias`.

Then slide the **exact same `5 × 5` filter** one pixel to the right (`col = 1`),
compute the next sum, and keep sliding across every row and column until you
reach the bottom-right (`row = 23, col = 23`).

- A `5 × 5` window fits across $28 - 5 + 1 = 24$ rows and `24` columns.
- The resulting `24 × 24` grid of numbers is called a **feature map**: it tells
  you *how strongly that pattern appeared at every location in the image*.
- Because the **exact same 25 weights** are reused at all $24 \times 24 = 576$
  positions (**weight sharing**), the filter automatically detects its stroke
  **wherever** it sits!

### Experiment 1: seeing edges *before* any learning

Run `python3 hand_filters.py` to slide four hand-written `5 × 5` edge filters
across MNIST test digit `#4` (a handwritten `4`) with **zero training**:

![Hand-designed 5x5 convolution filters applied to a handwritten 4](images/hand_filters.svg)

| Filter | `5 × 5` pattern | Raw conv range | Positive cells (kept by ReLU) | What lights up on the `4` |
|--------|-----------------|---------------:|------------------------------:|---------------------------|
| **Vertical edge** | dark left (`−`), bright right (`+`) | `[−7.42, +7.39]` | `29.5%` | Both upright stems of the `4` |
| **Horizontal edge** | dark top (`−`), bright bottom (`+`) | `[−5.67, +6.07]` | `29.0%` | The crossbar cutting across the middle |
| **Diagonal `/`** | positive along the `/` ridge | `[−1.93, +6.74]` | `35.8%` | The slanted left stroke |
| **Diagonal `\`** | positive along the `\` ridge | `[−1.67, +6.38]` | `47.2%` | Corners and junctions sloping `\` |

In the 1990s–2000s, engineers spent careers hand-designing filters like these.
A CNN's breakthrough is letting **backpropagation learn the `5 × 5` numbers
automatically** from training examples!

---

## 3. ReLU & He initialisation: escaping flat sigmoids

In Lessons 02–04, hidden neurons used the sigmoid $1 / (1 + e^{-z})$. Remember
its weakness: when $z$ is large ($+5$) or very negative ($-5$), the sigmoid
flattens out and its slope $s(1 - s)$ shrinks toward `0`, starving earlier
layers of gradient. When you stack *multiple* convolutional layers, multiplying
several tiny sigmoid slopes together makes the first layer barely move
(**vanishing gradients**).

Modern CNNs (since AlexNet in 2012) replace sigmoid with **ReLU** (*Rectified
Linear Unit*):

```math
\text{relu}(z) = \max(0, z) \qquad
\text{relu\_slope}(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{otherwise} \end{cases}
```

- **When a filter matches a stroke ($z \gt 0$):** the signal passes straight
  through with slope **`1`** — no saturation, no shrinking gradients!
- **When a filter sees the wrong edge ($z \le 0$):** ReLU clamps it cleanly to
  **`0`**, keeping feature maps sparse and easy to read (for example, in
  `hand_filters.py`, ReLU zeroes out ~70% of the vertical-edge map, leaving only
  bright strokes).

### Why He initialisation uses `√(2 / fan_in)`

In Lessons 03 and 04, we scaled random starting weights by $1 / \sqrt{\text{fan-in}}$ so the
weighted sum stayed near standard deviation `1`. With ReLU, roughly **half** of
all activations are clamped to `0`, which cuts the signal variance in half at
every layer. Multiplying the starting variance by `2` — **He (Kaiming)
initialisation**:

```math
\text{std} = \sqrt{\frac{2}{\text{fan\_in}}}
```

restores unit variance through ReLU! For Conv1 ($1 \times 5 \times 5 = 25$ inputs per
filter), $\text{std} = \sqrt{2 / 25} = 0.2828$. For Conv2 ($6 \times 5 \times 5 = 150$ inputs per
filter), $\text{std} = \sqrt{2 / 150} = 0.1155$.

---

## 4. Max-pooling (`2 × 2`): shrinking maps & tolerating shifts

After Conv1 + ReLU produces a `24 × 24` feature map, **2 × 2 max-pooling**
(stride `2`) splits the map into non-overlapping `2 × 2` squares and keeps only
the **largest number** in each square:

```math
\begin{bmatrix} 0.0668 & 0.7324 \\ 0.0000 & 0.8409 \end{bmatrix} \longrightarrow \max = 0.8409 \quad (\text{winner: bottom-right})
```

Why is max-pooling so effective?
1. **Local shift tolerance:** whether the edge peak lands in the top-left,
   top-right, bottom-left, or bottom-right of that `2 × 2` box, the pooled
   output is still `0.8409`! Stack two `2 × 2` pooling stages and the network
   absorbs shifts of several pixels.
2. **4× less computation & memory:** `24 × 24` shrinks to `12 × 12` (`576 → 144`
   cells) with **zero learnable parameters**.
3. **Wider view for the next layer:** a `5 × 5` Conv2 filter sitting on top of
   `12 × 12` pooled pixels now spans a `14 × 14` region of the original digit!

### How backpropagation goes through Max-Pooling

During `maxpool2d_forward`, we remember **which corner won** (`argmax`). During
backpropagation (`maxpool2d_backward`), `max` acts like a **router switch**:
- The winning pixel receives **100%** of the upstream blame (`dout`).
- The other 3 losing pixels had no effect on the max, so they receive **`0`**.

---

## 5. Stacking layers: edges → strokes → digits (`TinyLeNet`)

[`cnn.py`](../cnn.py) builds **TinyLeNet**, a 2-conv LeNet-style network with
just **`5,142` weights**:

```mermaid
flowchart LR
    IN["Input<br/>(1, 28, 28)"] --> C1["Conv1: 6 × (1×5×5)<br/>+ ReLU<br/>(6, 24, 24)"]
    C1 --> P1["MaxPool 2×2<br/>(6, 12, 12)"]
    P1 --> C2["Conv2: 16 × (6×5×5)<br/>+ ReLU<br/>(16, 8, 8)"]
    C2 --> P2["MaxPool 2×2<br/>(16, 4, 4)"]
    P2 --> FL["Flatten<br/>(256,)"]
    FL --> FC["FC 256 → 10<br/>+ Softmax<br/>(10,)"]
```

| Stage | Output shape | Learnable weights | Biases | Stage params | What it sees |
|-------|--------------|------------------:|-------:|-------------:|--------------|
| Input | `(1, 28, 28)` | 0 | 0 | 0 | Raw pixel brightnesses |
| **Conv1 + ReLU** | `(6, 24, 24)` | $6 \times 1 \times 5 \times 5 = 150$ | `6` | **`156`** | Simple oriented edges (5×5 patch) |
| **MaxPool 1** | `(6, 12, 12)` | 0 | 0 | `0` | Edges, invariant to 1–2 px wobble |
| **Conv2 + ReLU** | `(16, 8, 8)` | $16 \times 6 \times 5 \times 5 = 2{,}400$ | `16` | **`2,416`** | Combinations of edges: hooks, loops, corners (14×14 view) |
| **MaxPool 2** | `(16, 4, 4)` | 0 | 0 | `0` | Coarse `4 × 4` map of digit parts |
| **FC + Softmax** | `(10,)` | $256 \times 10 = 2{,}560$ | `10` | **`2,570`** | Votes from parts to digits `0..9` |
| **Total** | | `5,110` | `32` | **`5,142`** | **`15.5×` fewer weights than Lesson 04's MLP (`79,510`)!** |

Look closely at **Conv2**: each of its 16 filters has shape `(6, 5, 5)` — it
looks at a `5 × 5` patch across **all 6** edge maps from Pool1 at once! That's
how a single Conv2 filter can detect *"a horizontal bar right above a diagonal
stem"* (the top corner of a `7`) or *"a curved bowl meeting a vertical stem"*
(part of a `6` or `9`).

---

## 6. Inside `cnn.py`: how `im2col` turns convolution into `X @ W`

Writing 6 nested Python `for` loops to slide a filter over 60,000 images would
take hours. Instead, [`cnn.py`](../cnn.py) uses the classic **`im2col`** trick
via NumPy's `sliding_window_view`:

1. Extract every `5 × 5` patch from the batch and lay them out as rows of a 2D
   matrix `cols` of shape `(B × out_h × out_w, C_in × 25)`.
2. Reshape the filters into columns of `W_col` of shape `(C_in × 25, C_out)`.
3. Compute **one single matrix multiply**: `out = cols @ W_col + b`!

That means convolution backpropagation is the **exact same matrix math** we
already learned in Lessons 03 and 04:
- **Filter gradient (`dW`):** `cols.T @ dout_flat` — automatically **sums** the
  blame across every spatial position where the shared filter was applied!
- **Input gradient (`dX`):** `dcols = dout_flat @ W_col.T`, then scatter-add
  each `5 × 5` patch's blame back into the pixels it touched (`col2im`).

### Proving our hand-coded backprop is exact

Whenever you write backpropagation by hand, you should verify it with **finite
differences**: nudge one weight by $+\varepsilon$ and $-\varepsilon$ ($\varepsilon = 10^{-6}$), measure
$\dfrac{\text{loss}(w + \varepsilon) - \text{loss}(w - \varepsilon)}{2\varepsilon}$, and check that it agrees with our
analytical gradient. Running `python3 train_cnn.py --check-grad` confirms every
single tensor matches to **10 significant digits**:

```txt
   conv1_w    : max relative error = 6.53e-10  [PASS]
   conv1_b    : max relative error = 6.05e-10  [PASS]
   conv2_w    : max relative error = 4.15e-10  [PASS]
   conv2_b    : max relative error = 3.53e-10  [PASS]
   fc_w       : max relative error = 3.42e-10  [PASS]
   fc_b       : max relative error = 5.14e-10  [PASS]
```

---

## 7. Worked example: mini-batch #1 (`--trace`)

Run `python3 train_cnn.py --trace` with default settings (`60,000` train images,
`batch_size = 64`, `lr = 0.05`, `seed = 1`). Because we use the exact same seed
and dataset order as Lesson 04, mini-batch #1's first image is the **very same
handwritten `1`** (image `#45002`, `76` ink pixels):

1. **One `5 × 5` Conv1 patch (Filter `#1` at output cell `row=11, col=13`):**
   - Multiplying the `5 × 5` patch of ink pixels (`rows 11..15, cols 13..17`) by
     Filter `#1`'s 25 He-initialised weights (`std = 0.2828`) gives:
     `sum = +0.8409`, `bias = +0.0000` → `z = +0.8409`.
   - $\text{ReLU}(+0.8409) = 0.8409$. Across all $6 \times 24 \times 24 = 3{,}456$ Conv1 outputs on
     this sparse `1`, `14.6%` stay positive after ReLU.
2. **`2 × 2` Max-Pooling at Pool1 cell `(row=5, col=6)`:**
   - The `2 × 2` ReLU window is `[[0.0668, 0.7324], [0.0000, 0.8409]]` →
     `max = 0.8409`.
3. **Conv2 + Pool2:** `16` filters of shape `(6, 5, 5)` produce `16 × 8 × 8`
   maps (`46.8%` positive after ReLU), pooled down to $16 \times 4 \times 4 = 256$ numbers.
4. **FC + Softmax + Cross-Entropy blame:**
   - The true digit `1` starts with raw score `z = −0.1210` → probability
     **`0.1013`** (essentially random guessing across 10 classes) → blame
     $0.1013 - 1 = -0.8987$.
   - The highest initial guess is digit `4` (`z = +0.1365`, prob `0.1311`, blame
     `+0.1311`).
5. **After 1 mini-batch update (`64` images, `lr = 0.05`):**
   - Image `#45002`'s loss drops **`2.2894 → 2.1638`** (`P(digit 1)` rises
     `0.1013 → 0.1149`).
   - Mini-batch `#1` average loss drops **`2.3396 → 2.2379`**.

---

## 8. Real training results on MNIST

Training `TinyLeNet` (`5,142` weights) on all `60,000` MNIST images for just
**6 epochs** (`lr = 0.05`, `batch_size = 64`, `seed = 1`) takes ~76 seconds in
pure NumPy:

```mermaid
xychart-beta
    title "TinyLeNet accuracy across 6 epochs (60,000 train, 10,000 test)"
    x-axis "epoch" ["0", "1", "2", "3", "4", "5", "6"]
    y-axis "accuracy (%)" 0 --> 100
    line [9.21, 96.46, 97.56, 97.51, 98.33, 98.28, 98.65]
    line [9.21, 96.85, 97.81, 97.71, 98.38, 98.23, 98.52]
```

| Epoch | Train loss | Test loss | Train acc | Test acc (10,000 unseen) |
|------:|-----------:|----------:|----------:|-------------------------:|
| 0 | — | 2.3387 | — | 9.21% |
| 1 | 0.3192 | 0.1050 | 96.46% | 96.85% |
| 2 | 0.1041 | 0.0748 | 97.56% | 97.81% |
| 3 | 0.0790 | 0.0705 | 97.51% | 97.71% |
| 4 | 0.0664 | 0.0527 | 98.33% | 98.38% |
| 5 | 0.0590 | 0.0539 | 98.28% | 98.23% |
| **6** | **0.0527** | **0.0462** | **98.65%** | **98.52%** (`148` errors) |

Notice two huge wins over Lesson 04:
1. **Faster convergence per epoch:** after **epoch 1 alone**, the CNN already
   hits **`96.85%`** test accuracy (Lesson 04's MLP needed ~10 epochs to get
   there!).
2. **Fewer mistakes with `15.5×` fewer weights:** **`148` errors** (`98.52%`) vs.
   Lesson 04's `213` errors (`97.87%`) — using **`5,142`** weights instead of
   `79,510`!

### Looking inside the learned filters & hierarchy

![Six learned 5x5 Conv1 filters and their ReLU feature maps](images/learned_filters.svg)

Every `5 × 5` Conv1 filter started as Gaussian noise and specialised on its own
into oriented edge and corner detectors (for example, Filter 3 responds to top
horizontal bars, Filter 4 responds to left/right vertical stems, Filter 5 fires
strongly along slanted stems). Pass test digit `#0` (a `7`) all the way through
with `python3 inspect_maps.py`:

![Hierarchical vision inside TinyLeNet from pixels through Pool1 and Pool2 to softmax](images/feature_hierarchy.svg)

In Pool2, just a handful of `4 × 4` part-detectors (like `m9` lighting up on the
horizontal top bar, peak `12.59`, and `m8` firing at the top-right corner, peak
`6.36`) vote decisively for **`7` (`99.99%` confidence)**.

### Confusion matrix (`148` mistakes out of `10,000`)

![CNN confusion matrix on 10,000 unseen MNIST test digits](images/confusion_matrix.svg)

Every single digit from `0` to `3` exceeds **`99.1%`** accuracy (`0`: `99.4%`,
`1`: `99.3%`, `2`: `99.1%`, `3`: `99.1%`). The remaining `148` mistakes are
mostly genuinely ambiguous strokes (`7 → 2`: 12, `7 → 9`: 9, `4 ↔ 9`: 8 each).

---

## 9. The Shift Test: Lesson 04 MLP vs. Lesson 05 CNN

Now for the decisive experiment (`python3 shift_test.py`). Both models were
trained **only on standard centered MNIST** — neither ever saw shifted training
digits. We then slide all `10,000` test digits sideways from `−4` to `+4` pixels
and measure accuracy:

![Lesson 05 CNN vs Lesson 04 MLP accuracy across horizontal pixel shifts](images/shift_comparison.svg)

| Shift | Lesson 04 MLP (`79,510` params) | Lesson 05 CNN (`5,142` params) | CNN advantage |
|------:|--------------------------------:|-------------------------------:|--------------:|
| `−4 px` | 39.75% | **66.66%** | `+26.91 pts` |
| **`−3 px`** | **57.92%** | **83.23%** | **`+25.31 pts`** |
| `−2 px` | 80.57% | **94.19%** | `+13.62 pts` |
| `−1 px` | 95.34% | **97.78%** | `+2.44 pts` |
| `0 px` | 97.87% | **98.52%** | `+0.65 pts` |
| `+1 px` | 95.99% | **98.20%** | `+2.21 pts` |
| `+2 px` | 82.44% | **95.78%** | `+13.34 pts` |
| **`+3 px`** | **57.74%** | **88.56%** | **`+30.82 pts`** |
| `+4 px` | 35.54% | **69.25%** | `+33.71 pts` |
| Vertical `−2 rows` | 80.05% | **90.09%** | `+10.04 pts` |

At `±3` pixels, the plain MLP loses **40 percentage points** of accuracy, while
the CNN holds **`83–89%`**!

> **Honest caveat — why isn't the CNN still `98.5%` at `±4 px`?**
> Even though Conv1 and Conv2 share weights everywhere, our final classifier
> flattens the `16 × 4 × 4` Pool2 grid into `256` positional slots (`FC 256 → 10`).
> A `4`-pixel shift moves activations by a whole column in that `4 × 4` grid!
> Modern CNNs fix even that remaining sensitivity using **data augmentation**
> (randomly jittering training images by `±2` pixels) and **Global Average
> Pooling** (averaging each final feature map into a single position-free score).

---

## 10. Optional comparison: PyTorch LeNet-5 & automatic backprop

Writing `conv2d_backward` and `maxpool2d_backward` by hand in [`cnn.py`](../cnn.py)
shows you that there is **zero magic** inside deep learning frameworks. Once
you understand how the gradients work, libraries like **PyTorch** automate the
exact same calculus with **autograd** (`loss.backward()`).

[`train_lenet_pytorch.py`](../train_lenet_pytorch.py) implements both classic
**LeNet-5** (`44,426` parameters: adding `120` and `84`-neuron hidden FC layers)
and `--arch tiny` (matching `TinyLeNet` layer-for-layer). Install PyTorch
(`pip install torch`) and run it on the exact same MNIST files with default
settings (`10` epochs, `lr = 0.05`, `batch_size = 64`, `seed = 1`, on a laptop CPU):

| Model | Parameters | Best epoch test acc | Epoch 10 test acc | `−3 px` | `+3 px` | Time |
|-------|-----------:|--------------------:|------------------:|--------:|--------:|-----:|
| PyTorch LeNet-5 (`python3 train_lenet_pytorch.py`) | `44,426` | `98.94%` (epoch 10) | **`98.94%`** | `83.92%` | `84.44%` | ~47s |
| PyTorch `TinyLeNet` (`--arch tiny`) | `5,142` | `98.82%` (epoch 9) | **`98.46%`** | `87.03%` | `85.82%` | ~47s |
| Our NumPy `TinyLeNet` (`train_cnn.py`, 6 epochs) | `5,142` | `98.52%` (epoch 6) | — | `83.23%` | `88.56%` | ~76s |

Three things to notice:
1. **Same architecture, same ballpark:** PyTorch's `TinyLeNet` lands within a few
   tenths of a percent of our hand-written one. `loss.backward()` computes the
   same gradients our `conv2d_backward` does; the small differences come from
   PyTorch's own random initialisation and its 10 epochs instead of our 6.
2. **`8.6×` more weights buy only ~0.4 points:** LeNet-5's extra `120 → 84`
   hidden layers lift test accuracy to `98.94%`, but don't make shifts any
   easier (`±3 px` stays at `84%`). Shift tolerance comes from convolution and
   pooling, not from size.
3. **Test accuracy wobbles between epochs** (e.g. `98.82% → 98.46%` for tiny),
   so a single final number is noisy at this scale.

*(PyTorch picks its exact numbers from its own random number generator, so a
different PyTorch version may give slightly different figures; these come from
PyTorch 2.15.)*

---

## 11. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Convolution** | Sliding a small weight grid (filter/kernel) across every patch of an image, taking a dot product at each position. |
| **Filter / Kernel** | A small learnable weight window (e.g. `5 × 5`) that detects one local pattern such as an edge or corner. |
| **Feature map** | The 2D grid of activations produced by sliding one filter across an image. |
| **Weight sharing** | Reusing the exact same filter weights at every `(row, col)` position — drastically cutting parameters and detecting strokes anywhere. |
| **Receptive field** | The patch of input pixels that affects one neuron in a feature map (grows deeper in the network: `5×5` in Conv1 → `14×14` in Conv2). |
| **ReLU** | $\max(0, z)$: passes positive activations with slope `1` and zeroes negatives, preventing flat-sigmoid vanishing gradients. |
| **He initialisation** | Scaling starting weights by $\sqrt{2 / \text{fan-in}}$ so activations stay well-scaled when ReLU zeroes half of them. |
| **Max-pooling** | Replacing each `2 × 2` block with its maximum value, shrinking spatial size and absorbing small pixel shifts. |
| **`im2col`** | Unfolding every sliding patch into matrix rows so convolution runs as one fast matrix multiply (`cols @ W_col`). |
| **Finite-difference gradient check** | Nudging weights by $\pm\varepsilon$ to numerically verify that hand-coded backpropagation is bug-free. |

---

## 12. Exercises

1. **Try other digits with hand-designed filters:** run
   `python3 hand_filters.py --index 0 --no-svg` (a `7`) and `--index 1 --no-svg`
   (a `2`). Which of the four hand-crafted filters lights up strongest on the
   top bar of the `7` vs. its diagonal stem?
2. **Verify your own backprop intuition:** run
   `python3 train_cnn.py --check-grad --train-size 2000 --epochs 1 --no-save --no-svg`.
   Every tensor's max relative error should stay below `1e-9`. What happens if
   you temporarily forget to multiply by `relu_slope` in `cnn.py` and re-run
   `--check-grad`? *(Remember to put it back!)*
3. **Small-data generalisation (CNN vs. Lesson 04 MLP):** run
   `python3 train_cnn.py --train-size 500 --epochs 20 --no-save --no-svg`.
   Compare its train/test gap (`94.80%` train vs. `84.45%` test, `10.4%` gap)
   against Lesson 04's `79,510`-weight MLP on `500` images (`98.80%` train vs.
   `83.59%` test, `15.2%` gap). Why does weight sharing reduce overfitting?
4. **Inspect a different digit's feature hierarchy:** run
   `python3 inspect_maps.py --index 4 --no-svg` (a `4`) and `--index 3 --no-svg`
   (a `0`). Notice how the *same* 6 Conv1 filters highlight totally different
   parts of the `0`'s closed loop vs. the `7`'s sharp corner!
5. **Learning rate sensitivity:** compare
   `python3 train_cnn.py --train-size 10000 --epochs 8 --lr 0.01 --no-save --no-svg`,
   `--lr 0.05`, and `--lr 0.1`. Which learning rate converges smoothest without
   bouncing?
6. **Challenge — add `±1 px` shift augmentation:** in `train_cnn.py`, try
   randomly shifting each training mini-batch by $dx, dy \in \lbrace -1, 0, +1 \rbrace$ using
   `shift_images` from `mnist_data.py`, then re-run `shift_test.py`. How much
   higher does the CNN climb at `±3 px` and `±4 px`?

Continue to [Lesson 06a: Recurrent networks](../../06a-recurrent-networks-1997/docs/HOW_IT_WORKS.md) (or view the full [learning plan](../../LEARNING_PLAN.md)).
