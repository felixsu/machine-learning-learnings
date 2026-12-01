# How the Perceptron Works

This guide explains everything in [`perceptron.py`](../perceptron.py). No
prior math needed beyond multiplying and adding.

---

## 1. The idea: an artificial neuron

A real brain neuron receives signals from other neurons. Some connections are
strong and some are weak. If the total signal is strong enough, the neuron
**fires**.

The perceptron copies this:

```mermaid
flowchart LR
    X1(["x1 (input)"]) -- "× w1" --> SUM
    X2(["x2 (input)"]) -- "× w2" --> SUM
    B(["bias b"]) -- "#43; b" --> SUM
    SUM(("Σ<br/>weighted<br/>sum")) --> STEP{"step function:<br/>sum ≥ 0 ?"}
    STEP -- yes --> FIRE["output 1<br/>(neuron fires)"]
    STEP -- no --> SILENT["output 0<br/>(stays silent)"]
```

- **Inputs (x)**: the facts we give it, e.g. the petal length of a flower.
- **Weights (w)**: how important each input is. **This is where knowledge is
  stored.** Learning = finding good weights.
- **Bias (b)**: a "baseline" that makes the neuron fire more easily or less
  easily.
- **Step function**: output `1` if the sum is ≥ 0, otherwise `0`. Fire or
  don't fire.

In code:

```python
def predict(self, x):
    total = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
    return 1 if total >= 0 else 0
```

---

## 2. The learning rule (Rosenblatt's big idea)

Show the perceptron an example. Compare its answer to the correct answer:

```math
\text{error} = \text{target} - \text{prediction}
```

| target | prediction | error | meaning | what to do |
|--------|-----------|-------|---------|------------|
| 1 | 1 | 0 | correct | nothing |
| 0 | 0 | 0 | correct | nothing |
| 1 | 0 | +1 | it should have fired | **increase** weights of the active inputs |
| 0 | 1 | −1 | it fired by mistake | **decrease** weights of the active inputs |

### One learning step, from guess to correction

Here is a single real step from the AND experiment (epoch 2, input `[0, 1]`,
learning rate 1). The perceptron's weights before this step are `w1 = 1`,
`w2 = 1`, `b = −1`:

```mermaid
sequenceDiagram
    participant D as Training data
    participant P as Perceptron
    participant T as Correct answer (label)
    D->>P: input x1 = 0, x2 = 1
    Note over P: 1. weighted sum<br/>1×0 + 1×1 + (−1) = 0
    Note over P: 2. step function<br/>0 ≥ 0, so guess = 1
    P->>T: my guess is 1
    T->>P: wrong, the answer is 0
    Note over P: 3. error = target − guess<br/>0 − 1 = −1 (guess was too HIGH)
    Note over P: 4. change = lr × error × input<br/>w1: 1 × (−1) × 0 = 0, stays 1<br/>w2: 1 × (−1) × 1 = −1, becomes 0<br/>b:  1 × (−1) × 1 = −1, becomes −2
    Note over P: 5. same input again<br/>1×0 + 0×1 + (−2) = −2, so guess = 0 ✔
```

### The rule

The whole correction is one formula, applied to every weight:

```math
\begin{aligned}
\text{change in } w_i &= \text{learning\_rate} \times \text{error} \times x_i \\
w_i &\leftarrow w_i + \text{change in } w_i \\[6pt]
\text{bias} &\leftarrow \text{bias} + \text{learning\_rate} \times \text{error}
\end{aligned}
```

(The bias acts like an input that is always $1$.)

Each of the three parts has a job:

| Part | Its job | Example |
|------|---------|---------|
| **error** (+1, −1 or 0) | **Direction**: was the guess too low, too high or right? | guessed 1, answer 0 → error = −1 → push the sum **down** |
| **$x_i$** (the input) | **Blame**: how much did this input contribute to the wrong sum? | input = 0 → it added nothing → its weight is not touched |
| **learning_rate** | **Step size**: how big is each correction? | 0.1 = small careful steps, 1 = big steps |

### When does a weight go up, down, or stay the same?

Follow this for **each weight separately**:

```mermaid
flowchart TD
    E{"error = target − guess"}
    E -- "error = 0<br/>(guess was right)" --> NONE["No weight changes"]
    E -- "error = +1<br/>guessed 0, should be 1<br/>sum was TOO LOW" --> PX{"What is this<br/>weight's input x?"}
    E -- "error = −1<br/>guessed 1, should be 0<br/>sum was TOO HIGH" --> MX{"What is this<br/>weight's input x?"}
    PX -- "positive" --> UP1["INCREASE the weight<br/>by lr × x"]
    PX -- "zero" --> SAME1["No change<br/>(input was not involved)"]
    PX -- "negative" --> DOWN1["DECREASE the weight<br/>by lr × size of x"]
    MX -- "positive" --> DOWN2["DECREASE the weight<br/>by lr × x"]
    MX -- "zero" --> SAME2["No change<br/>(input was not involved)"]
    MX -- "negative" --> UP2["INCREASE the weight<br/>by lr × size of x"]
```

The same rule as a table. The sign of $\text{error} \times x$ decides the direction:

| error | input $x$ | $\text{change} = \text{lr} \times \text{error} \times x$ | the weight... |
|-------|---------|------------------------|---------------|
| 0 | anything | 0 | stays the same |
| +1 (too low) | positive | positive | **goes UP** |
| +1 (too low) | 0 | 0 | stays the same |
| +1 (too low) | negative | negative | goes DOWN |
| −1 (too high) | positive | negative | **goes DOWN** |
| −1 (too high) | 0 | 0 | stays the same |
| −1 (too high) | negative | positive | goes UP |
| +1 / −1 | bias (always 1) | +lr / −lr | bias goes UP / DOWN |

**In this project every input is positive or zero** (flower sizes in cm, or
0/1 for the gates), so it simplifies to:

> **Guessed too low (error +1)?** Raise the weights of the active inputs.
> **Guessed too high (error −1)?** Lower them.
> **Input was 0?** Leave that weight alone.

Notice the $\times x_i$ in the formula. If an input was `0`, it didn't contribute to the mistake,
so its weight isn't changed. And a **bigger input gets a bigger correction**,
because it pushed the sum further in the wrong direction. This echoes Hebb's
idea that connections change when they're active.

### Real updates from the iris experiment

These are the first two mistakes in a default run of `python3 train_iris.py`
(learning rate 0.1).

**Mistake 1: weights go DOWN.** A setosa flower (sepal 4.5 cm, petal 1.3 cm)
was called versicolor. The sum was `+0.0099`, which is ≥ 0, so guess = 1, but the
answer is 0. **error = −1**: the sum was too high.

| | input $x$ | before | $\text{change} = 0.1 \times (-1) \times x$ | after |
|---|---|---|---|---|
| w1 (sepal) | 4.5 | +0.1394 | **−0.45** | −0.3106 |
| w2 (petal) | 1.3 | −0.4750 | **−0.13** | −0.6050 |
| bias | 1 | 0.0000 | **−0.10** | −0.1000 |

The sepal weight dropped more than the petal weight because the sepal input
was bigger (4.5 vs 1.3). It took more of the blame.

**Mistake 2: weights go UP.** A versicolor flower (sepal 6.1 cm, petal 4.6 cm)
was called setosa. The sum was `−4.7774`, so guess = 0, but the answer is 1.
**error = +1**: the sum was too low.

| | input $x$ | before | $\text{change} = 0.1 \times (+1) \times x$ | after |
|---|---|---|---|---|
| w1 (sepal) | 6.1 | −0.3106 | **+0.61** | +0.2994 |
| w2 (petal) | 4.6 | −0.6050 | **+0.46** | −0.1450 |
| bias | 1 | −0.1000 | **+0.10** | 0.0000 |

Note that w2 went **up** but is still negative. "Increase" means "move up the
number line", not "become positive".

### Why the correction always moves in the right direction

After an update, the sum for that same example changes by exactly:

```math
\text{new sum} - \text{old sum} = \text{learning\_rate} \times \text{error} \times (x_1^2 + x_2^2 + 1)
```

The bracket is a sum of squares, so it is **always positive**. That means the
sum always moves **the same way as the error**: down when the guess was too
high, up when it was too low.

```mermaid
flowchart LR
    W["Wrong guess"] --> HI{"Which way<br/>was it wrong?"}
    HI -- "too high<br/>error = −1" --> D["Active weights go down"] --> DS["Sum for this example<br/>drops by lr × (x1² + x2² + 1)"] --> F["Moves toward<br/>output 0 ✔"]
    HI -- "too low<br/>error = +1" --> U["Active weights go up"] --> US["Sum for this example<br/>rises by lr × (x1² + x2² + 1)"] --> G["Moves toward<br/>output 1 ✔"]
```

Checked against the real updates above:

| Example | old sum | $\text{lr} \times \text{error} \times (x_1^2 + x_2^2 + 1)$ | new sum | fixed? |
|---------|---------|------------------------------|---------|--------|
| Iris mistake 1 | +0.0099 | $0.1 \times (-1) \times (4.5^2 + 1.3^2 + 1) = -2.294$ | −2.2841 | ✔ now setosa |
| Iris mistake 2 | −4.7774 | $0.1 \times (+1) \times (6.1^2 + 4.6^2 + 1) = +5.937$ | +1.1596 | ✔ now versicolor |
| AND, input [0,1] | 0 | $1 \times (-1) \times (0^2 + 1^2 + 1) = -2$ | −2 | ✔ now 0 |

Two caveats:

1. With a small learning rate, one step may not be enough to cross zero. It
   still moves the right way, and the next pass continues the push.
2. Fixing one example can **break another one**. You can see the weights swing
   back and forth in the AND trace in section 3. That's why training needs several
   epochs. The Perceptron Convergence Theorem (1962) guarantees the swinging
   stops **if** a straight line can separate the data. For XOR it never stops.

### Training loop

Each full pass over the training data is called an **epoch**. This is what
`Perceptron.train()` in [`perceptron.py`](../perceptron.py) does:

```mermaid
flowchart TD
    START(["Start with random weights"]) --> EPOCH["Begin a new epoch<br/>mistakes = 0"]
    EPOCH --> PICK["Take the next training example"]
    PICK --> PREDICT["Predict:<br/>weighted sum, then step function"]
    PREDICT --> CHECK{"Is the guess<br/>correct?"}
    CHECK -- yes --> MORE
    CHECK -- no --> UPDATE["Update the weights:<br/>w = w + lr × error × x<br/>mistakes = mistakes + 1"]
    UPDATE --> MORE{"More examples<br/>left in this epoch?"}
    MORE -- yes --> PICK
    MORE -- no --> DONE{"mistakes = 0, or<br/>epoch limit reached?"}
    DONE -- no --> EPOCH
    DONE -- yes --> STOP(["Stop: training finished"])
```

---

## 3. Worked example by hand: learning AND

The AND gate outputs 1 only when **both** inputs are 1. We start with all
weights = 0 and learning rate = 1 (so every number stays a whole number). You
can reproduce this exact trace with `python3 logic_gates.py --trace`.

**Epoch 1**

| input | $\text{sum} = w_1 x_1 + w_2 x_2 + b$ | guess | target | action | new w1, w2, b |
|-------|-------------------------|-------|--------|--------|---------------|
| [0,0] | 0 + 0 + 0 = 0 → ≥ 0 | 1 | 0 | wrong (error −1): b −= 1 | 0, 0, −1 |
| [0,1] | 0 + 0 − 1 = −1 | 0 | 0 | ok | 0, 0, −1 |
| [1,0] | 0 + 0 − 1 = −1 | 0 | 0 | ok | 0, 0, −1 |
| [1,1] | 0 + 0 − 1 = −1 | 0 | 1 | wrong (error +1): w1 += 1, w2 += 1, b += 1 | 1, 1, 0 |

**Epoch 2**

| input | sum | guess | target | action | new w1, w2, b |
|-------|-----|-------|--------|--------|---------------|
| [0,0] | 0 + 0 + 0 = 0 | 1 | 0 | wrong: b −= 1 | 1, 1, −1 |
| [0,1] | 0 + 1 − 1 = 0 | 1 | 0 | wrong: w2 −= 1, b −= 1 | 1, 0, −2 |
| [1,0] | 1 + 0 − 2 = −1 | 0 | 0 | ok | 1, 0, −2 |
| [1,1] | 1 + 0 − 2 = −1 | 0 | 1 | wrong: w1 += 1, w2 += 1, b += 1 | 2, 1, −1 |

Notice how the weights **swing back and forth**: one mistake pushes the line
one way, and the next pushes it back. Each swing gets it a little closer.
Epochs 3, 4 and 5 still have mistakes (3, 2, 1). **Epoch 6 has zero
mistakes**, so training stops.

Final: `w1 = 2, w2 = 1, b = −3`

Check it:

| $x_1$ | $x_2$ | $2 x_1 + 1 x_2 - 3$ | output |
|----|----|-----------------|--------|
| 0 | 0 | −3 | 0 ✔ |
| 0 | 1 | −2 | 0 ✔ |
| 1 | 0 | −1 | 0 ✔ |
| 1 | 1 | 0 (≥ 0, so it fires) | 1 ✔ |

**Nobody programmed "output 1 only if both are 1". The perceptron discovered
weights that do it.**

Also note the weights are **not symmetric** (w1 = 2, w2 = 1), even though AND
treats both inputs equally. The perceptron doesn't look for the "nicest"
answer. It stops at the **first** answer that makes zero mistakes.

---

## 4. What the perceptron is really doing: drawing a line

With two inputs, the rule $w_1 x_1 + w_2 x_2 + b = 0$ is the equation of a
**straight line**. Everything on one side gets `1`, everything on the other
side gets `0`.

So **training = moving and rotating a line until it separates the two
groups.** Each mistake pushes the line a bit towards the misclassified point.

When you run `python3 train_iris.py`, the ASCII plot shows exactly this line:
the `.` region (setosa) and the blank region (versicolor), with the actual
flowers `S` and `V` drawn on top. Here is the line from one run:

```math
\text{petal\_length} = 0.464 \times \text{sepal\_length} + 0.265
```

A flower above that line is called versicolor, and one below it is called setosa.

With 3 inputs it's a flat plane, and with more it's a "hyperplane". The idea is
the same.

---

## 5. The Iris experiment in this project

[`train_iris.py`](../train_iris.py) does what an ML engineer does today, just
smaller:

```mermaid
flowchart LR
    DATA[("iris CSV<br/>100 flowers")] --> FEAT["Pick 2 features"]
    FEAT --> SPLIT["Shuffle and split"]
    SPLIT -- "80 flowers" --> TRAIN["Train the<br/>perceptron"]
    SPLIT -- "20 flowers" --> TEST["Test set<br/>(kept hidden)"]
    TRAIN --> MODEL["Learned model:<br/>w1, w2, bias"]
    MODEL --> EVAL["Evaluate"]
    TEST --> EVAL
    EVAL --> ACC["Accuracy on<br/>unseen flowers"]
```

1. **Load data**: 100 flowers, 4 measurements each, plus the true species.
2. **Pick features**: 2 measurements (by default sepal length and petal
   length).
3. **Split the data**: 80 flowers for **training**, 20 hidden for **testing**.
   The test set checks whether it really learned the pattern instead of just
   memorising the examples.
4. **Train**: run the perceptron learning rule until zero mistakes.
5. **Evaluate**: measure accuracy on the 20 unseen flowers.
6. **Inspect**: print the weights. The **entire "brain"** is just 3 numbers.

Typical result: it converges in ~2 epochs and gets **100%** on the test set,
because setosa and versicolor are linearly separable.

---

## 6. The limitation: XOR

XOR outputs 1 when the inputs are **different**:

```mermaid
quadrantChart
    title XOR: the four possible inputs
    x-axis "x1 = 0" --> "x1 = 1"
    y-axis "x2 = 0" --> "x2 = 1"
    quadrant-1 "output 0"
    quadrant-2 "output 1"
    quadrant-3 "output 0"
    quadrant-4 "output 1"
    "input 0,0": [0.25, 0.25]
    "input 0,1": [0.25, 0.75]
    "input 1,0": [0.75, 0.25]
    "input 1,1": [0.75, 0.75]
```

The 1s sit on opposite corners, like a checkerboard. **No single straight line** can put both 1s on
one side and both 0s on the other. Try drawing it! So the perceptron's
mistakes go on forever. Run `python3 logic_gates.py` to see it fail.

This is exactly what Minsky & Papert pointed out in 1969.

### The solution (for later)

Use **two layers**. One neuron learns OR, another learns AND, and a third
combines them: "OR but not AND" = XOR. Two lines together can carve out the
right region:

```mermaid
flowchart LR
    X1(["x1"]) --> OR(("OR<br/>neuron"))
    X1 --> AND(("AND<br/>neuron"))
    X2(["x2"]) --> OR
    X2 --> AND
    OR -- "pushes towards 1" --> OUT(("output<br/>neuron"))
    AND -- "pushes towards 0" --> OUT
    OUT --> Y["XOR result"]

    subgraph hidden ["Hidden layer: 2 lines"]
        OR
        AND
    end
```

The output neuron answers "OR is true **but** AND is false", which is exactly
XOR. Training such hidden layers needed a new algorithm,
**backpropagation** (1986), plus a smooth activation function instead of the
hard step. That is the next chapter of the story, and the foundation of deep
learning. **Continue with [lesson 02](../../02-multilayer-backprop-1986/README.md).**

---

## 7. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Model** | The thing that makes predictions (here: the weights + bias + rule). |
| **Feature** | One input measurement (e.g. petal length). |
| **Label / target** | The correct answer for an example. |
| **Weight** | A number saying how much an input matters. Learned automatically. |
| **Bias** | A learned offset that shifts the decision line. |
| **Activation function** | Turns the sum into an output. Here it's the step function. |
| **Learning rate** | How big each correction is. |
| **Epoch** | One full pass over the training data. |
| **Training set / test set** | Data to learn from / data held back to check honestly. |
| **Convergence** | Training reached a point with no more mistakes. |
| **Linearly separable** | Two groups can be split by one straight line (or plane). |
| **Decision boundary** | The line the model uses to separate classes. |

---

## 8. Exercises to try

1. `python3 train_iris.py --features sepal_length sepal_width`. Is it still
   easy? Look at the plot.
2. Change the learning rate: `--lr 0.001` and `--lr 10`. Does the number of
   epochs change? Does the *accuracy*? (Bonus: in `logic_gates.py` the weights
   start at 0. There, changing the learning rate just multiplies every weight
   by the same number and the line stays in the same place. Why?)
3. Try different `--seed` values. The split and starting weights change. Is the
   learned line always the same?
4. Create `data/nand.csv` (NAND = NOT AND) and add it to `logic_gates.py`. Can
   the perceptron learn it?
5. Challenge: build XOR from three perceptrons by hand-picking weights
   (OR + NAND → AND). This is a 2-layer network!
