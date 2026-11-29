# How a Multi-Layer Network Learns: Backpropagation

This guide explains everything in [`mlp.py`](../mlp.py). It builds on
[lesson 01](../../01-perceptron-1958/docs/HOW_IT_WORKS.md), so make sure the
perceptron's learning rule makes sense first. You only need multiplying,
adding, and the idea of a "slope".

---

## 1. Where lesson 01 left us

A single perceptron draws **one straight line**. XOR's 1s sit on opposite
corners, so no single line can separate them, and the perceptron never stops
making mistakes.

```mermaid
flowchart LR
    P["Lesson 01:<br/>one perceptron"] --> L["can draw<br/>ONE straight line"] --> F["AND ✔  OR ✔<br/>XOR ✘"]
```

Lesson 02 fixes this with three ideas: **layers**, **smooth neurons**, and
**backpropagation**.

---

## 2. Idea 1: layers

Put a **hidden layer** of neurons between the inputs and the output. Each
hidden neuron draws its own line, and the output neuron **combines** them.

```mermaid
flowchart LR
    X1(["x1"]) --> A(("hidden A<br/>OR"))
    X1 --> B(("hidden B<br/>NAND"))
    X2(["x2"]) --> A
    X2 --> B
    A --> OUT(("output<br/>AND"))
    B --> OUT
    OUT --> Y["XOR"]

    subgraph input ["Input layer"]
        X1
        X2
    end
    subgraph hidden ["Hidden layer"]
        A
        B
    end
    subgraph output ["Output layer"]
        OUT
    end
```

The logic: XOR = "at least one input is 1" (**OR**) **AND** "not both are 1"
(**NAND**). Here are hand-picked weights using lesson 01's step neurons
(`python3 hand_built_xor.py`):

| Neuron | Weights | Bias | Fires when |
|--------|---------|------|-----------|
| A (OR) | 1, 1 | −1 | x1 + x2 − 1 ≥ 0 → at least one is 1 |
| B (NAND) | −1, −1 | +1.5 | −x1 − x2 + 1.5 ≥ 0 → not both are 1 |
| Output (AND) | 1, 1 | −2 | A + B − 2 ≥ 0 → both A and B fire |

| x1 | x2 | A (OR) | B (NAND) | output | XOR |
|----|----|--------|----------|--------|-----|
| 0 | 0 | 0 | 1 | 0 | 0 ✔ |
| 0 | 1 | 1 | 1 | 1 | 1 ✔ |
| 1 | 0 | 1 | 1 | 1 | 1 ✔ |
| 1 | 1 | 1 | 0 | 0 | 0 ✔ |

**So layers can represent XOR.** But a human chose those 9 numbers. How does
the network **learn** them by itself?

---

## 3. The problem: who is to blame?

Lesson 01's rule needs to know each neuron's correct output. For the output
neuron that's fine, because the dataset tells us. For a hidden neuron, nobody
knows what it "should" output.

```mermaid
flowchart LR
    X(["inputs"]) --> H(("hidden<br/>neurons")) --> O(("output")) --> E["error<br/>KNOWN<br/>(the dataset has the answer)"]
    H -.- Q["what should the hidden<br/>neurons have said?<br/>UNKNOWN"]
```

This is the **credit assignment problem**. Solving it needs two more ideas.

---

## 4. Idea 2: a smooth neuron (the sigmoid)

The step function jumps straight from 0 to 1. Change a weight a little and the
output usually doesn't change at all, so there's no clue which way to move.

The **sigmoid** is an S-shaped curve that goes **smoothly** from 0 to 1:

```math
\text{sigmoid}(z) = \frac{1}{1 + e^{-z}}
```

```mermaid
xychart-beta
    title "Step function (bars) vs sigmoid (line)"
    x-axis "z = weighted sum" [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    y-axis "output" 0 --> 1
    bar [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    line [0.002, 0.007, 0.018, 0.047, 0.119, 0.269, 0.5, 0.731, 0.881, 0.953, 0.982, 0.993, 0.998]
```

| z | −6 | −4 | −2 | −1 | 0 | 1 | 2 | 4 | 6 |
|---|----|----|----|----|---|---|---|---|---|
| $\text{step}(z)$ | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 |
| $\text{sigmoid}(z)$ | 0.002 | 0.018 | 0.119 | 0.269 | **0.5** | 0.731 | 0.881 | 0.982 | 0.998 |
| $\text{slope} = s \times (1 - s)$ | 0.002 | 0.018 | 0.105 | 0.197 | **0.25** | 0.197 | 0.105 | 0.018 | 0.002 |

Two things make it useful:

- The output is a **degree of confidence**. 0.73 means "probably 1". Now we can
  measure **how wrong** we are, not just whether we're wrong.
- Its **slope** has a very simple formula: $\text{slope} = s \times (1 - s)$, where $s$ is
  the sigmoid's output. The slope says how much the output moves when the sum
  moves a little. It's steepest in the middle (0.25) and flat at the ends. In
  the code this is `sigmoid_slope()`.

> **Smoothness alone does not fix XOR.** `train_xor.py` part A trains a single
> sigmoid neuron. After 5000 epochs it outputs 0.533, 0.500, 0.467 and 0.434,
> which means "I don't know" for everything. It's still only one line. You need
> both the layers and the smoothness.

---

## 5. Idea 3: measure how wrong (the loss)

```math
\text{loss} = \tfrac{1}{2} \times (\text{output} - \text{target})^2
```

| output | target | loss | meaning |
|--------|--------|------|---------|
| 0.98 | 1 | 0.0002 | almost perfect |
| 0.73 | 1 | 0.036 | right side, not confident |
| 0.50 | 1 | 0.125 | no idea |
| 0.10 | 1 | 0.405 | confidently wrong |

Squaring makes the loss always positive, and it punishes big mistakes much
more than small ones. Training means **making the average loss as small as
possible**. (The ½ is there only to make the slope formula tidier.)

---

## 6. Idea 4: gradient descent (walk downhill)

Picture the loss as a **hilly landscape**. Every possible combination of
weights is a spot on the map, and the height is the loss. We want to reach the
lowest valley, but it's foggy and we can only feel the slope under our feet.

```mermaid
flowchart TD
    S(["Start at a random spot<br/>(random weights)"]) --> F["Feel the slope under your feet:<br/>for each weight, if I increase it,<br/>does the loss go up or down?"]
    F --> STEP["Take a small step downhill:<br/>weight = weight − learning_rate × slope"]
    STEP --> Q{"Is the loss<br/>small enough?"}
    Q -- no --> F
    Q -- yes --> D(["Done:<br/>a good set of weights"])
```

The rule for every weight:

```math
\text{weight} \leftarrow \text{weight} - \text{learning\_rate} \times (\text{slope of the loss for this weight})
```

- Slope **positive**: increasing the weight would make the loss *worse*, so **decrease** it.
- Slope **negative**: increasing the weight would make the loss *better*, so **increase** it.
- Slope **near zero**: this weight barely matters right now, so it hardly changes.

The "slope of the loss for one weight" is called the **gradient**. The only
remaining question is how to calculate it for weights deep inside the network.
That's backpropagation.

---

## 7. Backpropagation: forward, then backward

Every learning step has two passes:

```mermaid
flowchart LR
    X(["inputs<br/>x1, x2"]) -- "forward" --> H(("hidden<br/>h1, h2"))
    H -- "forward" --> O(("output"))
    O -- "forward" --> L{{"loss<br/>½ (out − target)²"}}
    L -. "backward:<br/>delta_out" .-> O
    O -. "backward:<br/>delta_out × w_out" .-> H
```

1. **Forward pass:** compute the hidden outputs, then the final output, then the loss.
2. **Backward pass:** start at the output and work out each neuron's share of
   the blame (its **delta**). Pass the blame back along the same connections,
   in proportion to each connection's weight.

### The three formulas

This is everything `train_step()` in [`mlp.py`](../mlp.py) does:

**a) Blame at the output neuron**

```math
\delta_{\text{out}} = \underbrace{(\text{out} - \text{target})}_{\text{how wrong}} \times \underbrace{\text{out} \times (1 - \text{out})}_{\text{sigmoid slope}}
```

(In [`mlp.py`](../mlp.py) this is `delta_out`; the hidden blames below are `delta_h[j]`.)

**b) Blame passed back to each hidden neuron j**

```math
\delta_h[j] = \underbrace{\delta_{\text{out}}}_{\text{blame}} \times \underbrace{w_{\text{out}}[j]}_{\substack{\text{how strongly } j \\ \text{feeds the output}}} \times \underbrace{h[j] \times (1 - h[j])}_{\text{its own slope}}
```

**c) Update every weight**

```math
\text{weight} \leftarrow \text{weight} - \text{learning\_rate} \times (\delta \text{ of the neuron it feeds INTO}) \times (\text{signal coming IN through it})
```

| Weight | delta used | incoming signal |
|--------|------------|-----------------|
| hidden j → output | delta_out | h[j] |
| output bias | delta_out | 1 |
| input i → hidden j | delta_h[j] | x[i] |
| hidden j's bias | delta_h[j] | 1 |

### It's the perceptron rule, plus a way to pass blame back

Compare it with lesson 01:

| | Update for one weight |
|---|---|
| Lesson 01 perceptron | $w \leftarrow w + \text{lr} \times (\text{target} - \text{out}) \times \text{input}$ |
| Backprop, output layer | $w \leftarrow w + \text{lr} \times (\text{target} - \text{out}) \times \text{slope} \times \text{input}$ |

($-(\text{out} - \text{target})$ is the same as $+(\text{target} - \text{out})$.)

The output layer uses **the same rule** as Rosenblatt's perceptron, scaled by
the sigmoid's slope. What backprop adds is formula **b**: a fair way to share
the blame with the hidden neurons.

### When does a weight go up or down?

Like lesson 01, the direction comes from signs:

| Situation | delta | Weights with a positive incoming signal... |
|-----------|-------|----------------------------------------|
| Output too **high** (out > target) | delta_out **positive** | go **down** |
| Output too **low** (out < target) | delta_out **negative** | go **up** |
| Hidden neuron connected to output by a **positive** weight | delta_h has the **same** sign as delta_out | follows the output's correction |
| Hidden neuron connected by a **negative** weight | delta_h has the **opposite** sign | corrects the other way, because it pushes the output the other way |
| Incoming signal is 0 | anything | **no change** (it didn't contribute) |

### For the curious: where formula b comes from (the chain rule)

To find how the loss reacts to a hidden weight, follow the chain from that
weight to the loss and **multiply the local slopes** along the way:

```mermaid
flowchart LR
    W["hidden weight<br/>w_h[j][i]"] -- "× x[i]" --> ZH["hidden sum"]
    ZH -- "× h(1 − h)" --> H["hidden output h[j]"]
    H -- "× w_out[j]" --> ZO["output sum"]
    ZO -- "× out(1 − out)" --> O["output"]
    O -- "× (out − target)" --> L["loss"]
```

```math
\text{slope of loss for } w_h[j][i] = \underbrace{\underbrace{(\text{out} - \text{target}) \times \text{out}\,(1 - \text{out})}_{\delta_{\text{out}}} \times w_{\text{out}}[j] \times h\,(1 - h)}_{\delta_h[j]} \times x[i]
```

"Backpropagation" means computing these products **from the output
backwards**, reusing `delta_out` for every hidden neuron instead of
recomputing it. That reuse is what makes it fast enough for networks with
millions of weights.

---

## 8. Worked example: one real learning step

These are the exact numbers from `python3 train_xor.py --trace` (2 hidden
neurons, seed 1, learning rate 1). The first training example is input
`[0, 0]` with target `0`.

**Starting weights (random):**

| | weight from x1 | weight from x2 | bias |
|---|---|---|---|
| hidden h1 | −0.7313 | +0.6949 | −0.0091 |
| hidden h2 | +0.5275 | −0.4899 | −0.1010 |

| | weight from h1 | weight from h2 | bias |
|---|---|---|---|
| output | +0.3032 | +0.5774 | −0.8123 |

```mermaid
sequenceDiagram
    participant I as Input [0, 0]
    participant H as Hidden layer
    participant O as Output neuron
    participant L as Loss
    Note over I,L: FORWARD PASS
    I->>H: x1 = 0, x2 = 0
    Note over H: h1 = sigmoid(−0.0091) = 0.4977<br/>h2 = sigmoid(−0.1010) = 0.4748
    H->>O: 0.4977, 0.4748
    Note over O: sum = 0.3032×0.4977 + 0.5774×0.4748 − 0.8123 = −0.3872<br/>out = sigmoid(−0.3872) = 0.4044
    O->>L: out = 0.4044, target = 0
    Note over L: loss = ½ × 0.4044² = 0.0818
    Note over I,L: BACKWARD PASS
    L->>O: too high by 0.4044
    Note over O: delta_out = 0.4044 × 0.4044 × 0.5956 = +0.0974
    O->>H: blame through w_out1 = 0.3032 and w_out2 = 0.5774
    Note over H: delta_h1 = 0.0974 × 0.3032 × 0.4977 × 0.5023 = +0.0074<br/>delta_h2 = 0.0974 × 0.5774 × 0.4748 × 0.5252 = +0.0140
```

**Updates** ($\text{new} = \text{old} - 1 \times \delta \times \text{incoming signal}$):

| Weight | old | $-\text{lr} \times \delta \times \text{signal}$ | new |
|--------|-----|----------------------|-----|
| w_out1 (h1 → out) | +0.3032 | $-0.0974 \times 0.4977$ | **+0.2547** |
| w_out2 (h2 → out) | +0.5774 | $-0.0974 \times 0.4748$ | **+0.5312** |
| b_out | −0.8123 | $-0.0974 \times 1$ | **−0.9097** |
| h1 weights from x1, x2 | −0.7313, +0.6949 | $-0.0074 \times \mathbf{0}$ | unchanged |
| b_h1 | −0.0091 | $-0.0074 \times 1$ | **−0.0165** |
| h2 weights from x1, x2 | +0.5275, −0.4899 | $-0.0140 \times \mathbf{0}$ | unchanged |
| b_h2 | −0.1010 | $-0.0140 \times 1$ | **−0.1150** |

**Result:** for the same input, the output moved from **0.4044 to 0.3698**,
closer to the target 0.

The output was too high, so delta_out is positive and every weight with a
positive incoming signal went **down**. The input weights didn't move because
both inputs were 0, the same "no signal, no blame" rule as lesson 01.

---

## 9. Training XOR: what happens over time

One step is a tiny nudge. Repeat it for all 4 examples, 5000 times
(`python3 train_xor.py`, seed 1):

```mermaid
xychart-beta
    title "Average loss per epoch, XOR, 2 hidden neurons, seed 1 (epochs not to scale)"
    x-axis "epoch" ["1", "10", "100", "250", "500", "750", "1000", "1500", "2000", "3000", "4000", "5000"]
    y-axis "loss" 0 --> 0.15
    line [0.1404, 0.1375, 0.1332, 0.0407, 0.0037, 0.0017, 0.0011, 0.0006, 0.0004, 0.0003, 0.0002, 0.0001]
```

For the first ~100 epochs the loss barely moves, because the network is on a
nearly flat plateau. Then it finds the downhill direction and drops quickly.
After training:

| input | output | rounded | XOR |
|-------|--------|---------|-----|
| [0,0] | 0.018 | 0 | 0 ✔ |
| [0,1] | 0.984 | 1 | 1 ✔ |
| [1,0] | 0.984 | 1 | 1 ✔ |
| [1,1] | 0.016 | 0 | 0 ✔ |

### What did the hidden neurons invent?

This is the exciting part. Nobody told the hidden neurons what to do. Here's
what they taught themselves (seed 1):

| input | h1 | h2 |
|-------|----|----|
| [0,0] | 0.036 | 0.038 |
| [0,1] | **0.933** | 0.000 |
| [1,0] | 0.000 | **0.930** |
| [1,1] | 0.030 | 0.031 |
| behaves like | **x2 AND NOT x1** | **x1 AND NOT x2** |

The output neuron then acts like **OR** of the two, giving "only x2, or only x1",
which is exactly XOR. The final weights:

```math
\begin{aligned}
h_1 &= \text{sigmoid}(-6.11\,x_1 + 5.93\,x_2 - 3.30) && \rightarrow \text{on only for } [0,1] \\
h_2 &= \text{sigmoid}(\phantom{-}5.84\,x_1 - 6.04\,x_2 - 3.24) && \rightarrow \text{on only for } [1,0] \\
\text{out} &= \text{sigmoid}(\phantom{-}9.42\,h_1 + 9.44\,h_2 - 4.66) && \rightarrow \text{on if either one is on}
\end{aligned}
```

That's a **different solution from the hand-built OR + NAND network** in
section 2, and it's just as correct. Different random starts find different
solutions:

| seed | h1 learned | h2 learned |
|------|-----------|-----------|
| 1 | x2 AND NOT x1 | x1 AND NOT x2 |
| 2 | AND | NOR |
| 4 | NAND | NOR |

Run `python3 train_xor.py --seed 2` and look at part C. The network
**discovers its own features**. This is what Rumelhart, Hinton and Williams
meant by "learning representations", and it's why deep learning works: in
image networks, hidden neurons teach themselves to detect edges, curves and
eventually faces.

---

## 10. Things that go wrong: getting stuck

Gradient descent only feels the **local** slope. Sometimes it walks into a
small valley that isn't the deepest one (a **local minimum**) or onto a flat
plateau, and it stays there.

```mermaid
flowchart LR
    S(["random start"]) --> D{"which valley<br/>does it roll into?"}
    D -- "most starts" --> G["deep valley:<br/>loss ≈ 0, XOR solved"]
    D -- "some starts" --> B["shallow valley:<br/>stuck, one input<br/>stays wrong"]
    B --> F["Fixes: try another<br/>random start, or add<br/>more hidden neurons"]
```

A real stuck run: `python3 train_xor.py --seed 3`. The loss flattens at
**0.0668** and never improves. Input `[1,0]` outputs 0.483, so the network can't
decide, and accuracy is 75%. The same seed with `--hidden 3` solves it.

How often does this happen? `python3 train_xor.py --survey` tries 50 random
starts for each size (learning rate 1, 5000 epochs):

```mermaid
xychart-beta
    title "XOR solved out of 50 random starts"
    x-axis "hidden neurons" ["2", "3", "4"]
    y-axis "runs solved" 0 --> 50
    bar [39, 50, 50]
```

With only 2 hidden neurons (the bare minimum), 11 of 50 runs get stuck. Adding
**spare neurons** gives gradient descent more routes downhill, so it almost
never gets stuck. Modern networks are much bigger than strictly necessary
partly for this reason.

Other things to watch:

| Problem | Symptom | Try |
|---------|---------|-----|
| Learning rate too **small** | loss falls painfully slowly | increase `--lr` |
| Learning rate too **big** | loss jumps around or gets worse | decrease `--lr` |
| Sigmoid **saturation** | a neuron's sum is huge, slope ≈ 0, so it stops learning | (a preview of the "vanishing gradient" problem in deep networks) |

---

## 11. Beyond XOR: learning a circle

`python3 train_circle.py` uses 300 random points labelled **inside** or
**outside** a circle of radius 0.7 (`data/circle.csv`). 240 are for training
and 60 for testing.

| Model | Test accuracy |
|-------|---------------|
| Always answer "outside" (lazy baseline) | 55% |
| One sigmoid neuron (one straight line) | 38% |
| Network, 3 hidden neurons | 93% |
| Network, 6 hidden neurons | **97%** |

The 6-neuron network's only two test mistakes are points at distance 0.695
and 0.690 from the centre, right on the edge of the circle (0.700).

```mermaid
flowchart LR
    subgraph few ["3 hidden neurons"]
        T["3 lines →<br/>rounded triangle<br/>93%"]
    end
    subgraph more ["6 hidden neurons"]
        C["6 lines →<br/>roundish shape<br/>97%"]
    end
    subgraph many ["many hidden neurons"]
        S["many lines →<br/>smooth circle"]
    end
    few --> more --> many
```

Each hidden neuron contributes one soft "line", and the output neuron combines
them into a closed region. With enough hidden neurons, a network can carve out
**any** shape. That's the **universal approximation theorem** (1989).

### Seeing the hidden lines

With only 2 inputs we can **draw** what every hidden neuron does. Run:

```bash
python3 plot_hidden_lines.py                 # circle: terminal plot + pictures in docs/images/
python3 plot_hidden_lines.py --dataset xor   # the same for XOR
```

**How the inputs connect.** The circle network has just 2 inputs, x and y. The
radius 0.7 is never given to it; it was only used to create the labels. Every
input connects to **every** hidden neuron, each connection with its own weight
("fully connected"):

```mermaid
flowchart LR
    X(["x"]) --> H1(("h1")) & H2(("h2")) & H3(("h3")) & H4(("h4")) & H5(("h5")) & H6(("h6"))
    Y(["y"]) --> H1 & H2 & H3 & H4 & H5 & H6
    H1 & H2 & H3 & H4 & H5 & H6 --> OUT(("output"))
```

That's $2 \times 6 = 12$ input weights + 6 hidden biases + 6 output weights + 1
output bias = **25 numbers** in total. You choose only *how many* hidden
neurons there are. Training chooses every weight.

**Why each hidden neuron is a line.** Hidden neuron j computes

```math
z = w_x\, x + w_y\, y + b \qquad h = \text{sigmoid}(z)
```

The points where $z = 0$ (so $h = 0.5$) form a **straight line**. On one side
$z \gt 0$ and the neuron fires, and on the other side it stays quiet. The
weights `(w_x, w_y)` point towards the firing side, and the bigger they are,
the sharper the switch from quiet to firing.

![Each hidden neuron of the circle network drawn as a line with its firing side tinted](images/circle_each_neuron.svg)

The same six neurons as numbers (`plot_hidden_lines.py` prints this table):

| Neuron | Line (z = 0) | Fires on the side facing | Distance from centre | Weight to output |
|--------|--------------|--------------------------|----------------------|------------------|
| h1 | −8.86·x + 1.22·y − 5.06 = 0 | left | 0.57 | −8.95, votes outside |
| h2 | +8.37·x − 2.06·y − 4.21 = 0 | right | 0.49 | −19.28, votes outside |
| h3 | −4.77·x − 6.05·y − 3.66 = 0 | lower left | 0.47 | −24.80, votes outside |
| h4 | +6.30·x + 7.53·y − 5.20 = 0 | upper right | 0.53 | −16.79, votes outside |
| h5 | +3.58·x − 7.41·y + 3.67 = 0 | lower right | 0.45 | **+22.22, votes inside** |
| h6 | +5.79·x − 7.63·y − 5.08 = 0 | lower right | 0.53 | −9.42, votes outside |

Five neurons are **"edge detectors"**. Each fires when a point is past one side
of the circle and votes "outside". h5 is the opposite: it's on for most of the
square and votes "inside", unless a point is past its upper-left line. Nobody
assigned these jobs. Backpropagation found them.

**All lines together.** The gray area is where the whole network answers
"inside":

![All six hidden lines over the data, with the network's inside region shaded](images/circle_all_lines.svg)

The six lines fence off a roughly **hexagon-shaped** region, and the gray
area follows the true circle closely. But notice the gray edge is **not**
exactly on the lines. The lines sit 0.45–0.57 from the centre, while the
circle's radius is 0.7. That's because the neurons are **soft**: right on its
line a neuron is only half on (0.5), and it takes several "outside" votes
adding up to outweigh h5's "inside" vote. The final boundary is wherever the
votes balance, which is a little beyond the lines.

**Watching the lines move during training.** Before training the lines are
random. Backpropagation turns and slides them until they surround the circle:

![Snapshots of the hidden lines before training and after epochs 10, 50, 200 and 1000](images/circle_training.svg)

**XOR, drawn the same way.** Two hidden neurons give two parallel lines. The
band between them gets "0" and each outer side gets "1". This is the picture
behind section 9's table (h1 = "x2 AND NOT x1", h2 = "x1 AND NOT x2"):

![The two hidden lines of the XOR network and the regions where it answers 1](images/xor_all_lines.svg)

---

## 12. Why this matters for the next lessons

So far our network answers a single yes/no question (`0` or `1`) one example at
a time in plain Python loops. Scaling up to real images takes two gentle steps:

| | This lesson (02) | Lesson 03 (Softmax & mini-batches) | Lesson 04 (Handwritten digits) |
|---|---|---|---|
| Inputs | 2 numbers (x1, x2) | 2–4 flower traits, then 15-pixel grids | 784 numbers (28 × 28 pixel brightness) |
| Hidden neurons | 2 to 6 | 6 | 100 |
| Outputs | 1 (yes/no sigmoid) | 3 (softmax probabilities) | 10 (digits 0–9 via softmax) |
| Algorithm | backprop (1 example, loops) | **same backprop** + cross-entropy, mini-batches & matrices | **exact same matrix backprop** at 60,000-image scale |

Continue to [lesson 03: Multi-class networks, softmax & mini-batches](../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md), or see the [learning plan](../../LEARNING_PLAN.md).

---

## 13. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Hidden layer** | Neurons between input and output. Nobody tells them their correct output. |
| **Multi-layer perceptron (MLP)** | A network with one or more hidden layers. |
| **Sigmoid** | Smooth S-shaped activation, output between 0 and 1. |
| **Loss** | A number measuring how wrong the network is. Lower is better. |
| **Gradient** | The slope of the loss with respect to one weight: which way is downhill. |
| **Gradient descent** | Repeatedly nudging every weight a little downhill. |
| **Forward pass** | Computing the output from the inputs, layer by layer. |
| **Backward pass / backpropagation** | Sending the blame (deltas) from the output back through the network. |
| **Delta** | A neuron's share of the blame for the error. |
| **Chain rule** | Multiplying local slopes along a path to get the overall slope. |
| **Credit assignment problem** | Working out which hidden weights caused an error. |
| **Local minimum** | A valley in the loss landscape that isn't the deepest one. Training can get stuck there. |
| **Feature / representation** | What a hidden neuron has learned to detect (e.g. "x1 AND NOT x2"). |
| **Universal approximation** | With enough hidden neurons, a network can approximate any continuous function. |

---

## 14. Exercises

1. Run `python3 train_xor.py --seed N` for several values of N. Write down what
   each hidden neuron learned. How many different solutions can you find?
2. Find a stuck seed (try 3, 7 or 11). Does `--hidden 3` fix it? Does a different
   `--lr` fix it?
3. Try `--lr 0.1` and `--lr 5`. How many epochs until the loss is below 0.01?
4. `python3 train_circle.py --hidden 1`. What shape can one hidden neuron make?
   Then try 2, 3 and 12.
5. Edit `make_circle_data.py` to make a **ring** (label 1 if 0.4 < distance < 0.8)
   and regenerate the data. How many hidden neurons does it need?
6. Run `python3 plot_hidden_lines.py --hidden 3`, then `--hidden 12`. How do
   3 lines make a "circle"? With 12, do all the lines get a useful job?
   (New pictures are saved with the settings in the file name, e.g.
   `docs/images/circle_h3_s1_all_lines.svg`.)
7. Feature engineering: give a **single neuron** a third input you calculate
   yourself, $x^2 + y^2$ (the squared distance from the centre). How accurate is
   it now? Its weights reveal a radius. Can you work it out? (Hint: it fires
   when $w_3 (x^2 + y^2) + b \gt 0$, ignoring the small x and y weights.)
8. Challenge: in `mlp.py`, change `NeuralNetwork` so it has **two** outputs
   (e.g. "inside" and "outside"). This is the first step towards lesson 03's
   multi-class softmax outputs (and lesson 04's 10 digit outputs).
