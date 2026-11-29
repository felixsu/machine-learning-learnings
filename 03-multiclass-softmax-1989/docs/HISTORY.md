# From Yes/No to Probabilities: Softmax, Cross-Entropy & Mini-Batches (1987–1990)

[Lesson 01](../../01-perceptron-1958/docs/HISTORY.md) ended with two pieces of
unfinished business. You met the famous XOR puzzle in
[Lesson 02](../../02-multilayer-backprop-1986/docs/HISTORY.md), where hidden
layers and backpropagation finally let a network bend its decision boundary.

The *other* loose end sat quietly at the bottom of Lesson 01's README: Ronald
Fisher's 1936 Iris flower table actually contained **three** species (*setosa*,
*versicolor*, and *virginica*), and Lesson 01 had to throw the 50 *virginica*
flowers away because a single neuron only answers yes or no (`0` or `1`).

When researchers in the late 1980s tried scaling 1986 backpropagation to real
multi-class problems — spoken vowels, printed letters, medical diagnoses — three
practical walls stood in the way:

1. **How should a network output probabilities across 3, 10, or 1,000 classes** so
   they are always positive and add up to 100%?
2. **Why did Lesson 02's squared-error loss suddenly stall** when an output
   neuron started confidently wrong?
3. **How do you train on thousands of high-dimensional examples** without
   saturating every sigmoid neuron on step 1 or waiting hours for Python loops?

Solving those three puzzles between **1987 and 1990** turned backpropagation from
a fragile lab curiosity into the engine that read US mail in
[Lesson 04](../../04-handwritten-digits-1998/docs/HISTORY.md) — and still sits
at the output layer of ChatGPT and Claude today.

---

## Why 1986 squared error stalled on real tasks

In Rumelhart, Hinton and Williams's 1986 *Nature* paper, output neurons used the
smooth **sigmoid** curve paired with **squared error** $\tfrac{1}{2}(\text{out} - \text{target})^2$.

Look at what happened when speech and character-recognition labs trained networks
with 10 or 26 output classes:

- For any given letter (say `"A"`), 1 output target is `1` and the other 25
  targets are `0`.
- Early in training, weights often push an output score strongly negative (say
  $z = -5$, so $\text{out} = \text{sigmoid}(-5) = 0.0067$).
- When an `"A"` arrives (`target = 1`), the network is **99.3% wrong** — it
  should sound an alarm! Instead, Lesson 02's blame rule multiplies by the
  sigmoid's local slope $\text{out} \times (1 - \text{out}) = 0.0067 \times 0.9933 \approx 0.0066$. Because
  the S-curve is nearly flat at its ends, the neuron barely moves!

In **1987–1988**, physicists and Bell Labs researchers — including **Eric Baum &
Frank Wilczek** (1987) and **Sara Solla, Esther Levin & Michael Fleisher** (1988)
— replaced squared error with **cross-entropy** (also called *relative entropy*
or *negative log-likelihood*, rooted in Claude Shannon's 1948 information
theory):

```math
\text{loss} = -\log(\text{probability assigned to the true class})
```

Because $-\log p$ climbs steeply toward infinity as $p \to 0$, its steepness
**cancels out** the flat tail of the exponential curve completely. A network that
is 99.3% wrong gets a `0.993` wake-up nudge instead of `0.0066`.

---

## John S. Bridle coins "Softmax" (1989)

Meanwhile, at the **Royal Signals and Radar Establishment** in Malvern, England,
speech researcher **John S. Bridle** wanted multi-class neural network outputs to
behave like genuine **probabilities** — non-negative numbers that compete with
one another and sum to `1.0`.

If you give each class `c` its own independent sigmoid (`0..1`), nothing stops
the network from saying *"80% setosa, 70% versicolor, 60% virginica"* (210%
total!) or *"1% for all three"*.

Bridle borrowed the **Boltzmann / Gibbs distribution** from 19th-century
statistical physics ($e^z / \sum e^z$, also known in statistics as multinomial
logistic regression) and, in his **1989 NIPS paper**, gave it the name every
machine-learning engineer uses today: **softmax** — a *soft*, differentiable
version of `argmax`:

- If one class's score is much higher than the rest, softmax gives it nearly
  `1.0` (`100%`) and the others nearly `0.0` (just like `max`).
- When scores are close, softmax splits the probability smoothly so gradients can
  flow to *every* class at once.

---

## Timeline

```mermaid
flowchart LR
    F1936["1936: Ronald Fisher publishes 3-species Iris table"] --> S1948["1948: Claude Shannon defines entropy & cross-entropy"]
    S1948 --> R1986["1986: Rumelhart, Hinton & Williams popularise backprop (MSE)"]
    R1986 --> B1987["1987-88: Baum & Wilczek; Solla et al. fix flat-tail stalls with cross-entropy"]
    B1987 --> B1989["1989: John S. Bridle coins Softmax for multi-class probabilities"]
    B1989 --> L1998["1990s-2010: Mini-batch SGD (Bottou) & 1/sqrt(n) Xavier scaling"]
```

| Year | Who | What happened |
|------|-----|---------------|
| 1936 | **Ronald Fisher & Edgar Anderson** | Anderson measures 150 wild irises on Quebec's Gaspé Peninsula across *setosa*, *versicolor*, and *virginica*; Fisher uses them to launch multi-class statistical classification. |
| 1948 | **Claude Shannon** | *"A Mathematical Theory of Communication"* defines information surprise as $-\log p$ — the exact formula behind cross-entropy loss. |
| 1987–88 | **Eric Baum & Frank Wilczek; Sara Solla, Esther Levin & Michael Fleisher** | Show that training neural classifiers by minimising **cross-entropy** instead of squared error eliminates the flat-sigmoid learning stall and gives outputs a rigorous probabilistic meaning. |
| 1989 | **John S. Bridle** | Publishes *"Training Stochastic Model Recognition Algorithms as Networks..."* at NIPS 1989 (and his 1990 NATO paper), naming the normalised exponential layer **softmax**. |
| 1989–98 | **Yann LeCun & Léon Bottou** (Bell Labs) | Combine stochastic / **mini-batch** updates, empirical **$1/\sqrt{\text{fan-in}}$ weight scaling**, and matrix vectorisation to train networks on tens of thousands of handwritten digits ([Lesson 04](../../04-handwritten-digits-1998/docs/HISTORY.md)). |
| 2010 | **Xavier Glorot & Yoshua Bengio** | Publish *"Understanding the difficulty of training deep feedforward neural networks"*, proving mathematically why scaling starting weights by $1/\sqrt{n}$ keeps activations and gradients alive across layers. |
| 2017–today | **Vaswani et al. (Transformers)** | Softmax becomes doubly central to modern AI: once inside **every attention head**, and again at the final output layer picking the next token out of ~100,000 vocabulary choices! |

---

## Why mini-batches and matrices changed the game

Early backprop code updated weights either:
- **Online (`batch_size = 1`):** nudge weights after every single flower. Fast to
  start, but each step lurches toward whichever single example came last — and in
  Python or C, handling one vector at a time leaves modern CPU/GPU vector units
  95% idle.
- **Full batch (`batch_size = N`):** read the entire dataset before taking *one*
  step downhill. Smooth, but if you have 60,000 images (Lesson 04), the first 100
  images already tell you which direction is downhill — computing the other 59,900
  before moving a millimetre wastes 99% of your time!

Grouping examples into **mini-batches** (say 16 flowers or 64 digit images) hit
the sweet spot: averaging 16 or 64 gradients cancels out individual noise *and*
packs the work into dense **matrix multiplications (`X @ W`)** that hardware can
crunch in parallel.

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) walks through softmax, cross-entropy's
$\text{prob} - \text{target}$ cancellation, mini-batches, NumPy matrices, $1/\sqrt{n}$ scaling, and
unrolling tiny pixel grids with real numbers from this folder's code.
