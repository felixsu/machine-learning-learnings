# How Evolution Strategies Work (Learning from a Score)

Every number on this page comes from running this lesson's scripts with their
default options. You can reproduce all of them.

---

## 1. A score, not a label

Run `python3 train_cartpole.py --trace`. A network whose 49 weights are all 0
controls the cart. Its output is $\tanh(0) = 0$, which `decide()` turns into
"push right", every single step:

```txt
 step 1: state  x +0.2502  x_dot +0.3972  angle +0.0551  spin -0.2748
         scaled inputs [+0.1042 +0.1986 +0.2631 -0.1374]
         network output tanh(0) = +0.0000  ->  push RIGHT (10 N)
         next   x +0.2581  x_dot +0.5915  angle +0.0496  spin -0.5496
 ...
 The pole passes 12 degrees after 10 steps (0.20 s): score 10/1000.
```

Compare that with Lesson 02. There, every example came with the right answer
(`target = 1`), so the network could compute its error at once
($\text{out} - \text{target}$) and backpropagate it. Here we only learn, at the
very end, that the run lasted **10 steps**. Which of the 10 pushes was the
mistake? All of them? Only the last? Nobody can say. There is no label for any
single step.

Two more things block backpropagation here:

- **On/off controls.** The network's smooth output becomes a push left or
  right. Nudging a weight by 0.0001 almost never flips a push, so the score
  doesn't change at all: the slope is 0 almost everywhere.
- **Cliffs.** When the pole passes 12 degrees, the run stops. The score jumps
  instead of sloping.

The racing car has exactly the same three problems: a score at the end of the
lap, four on/off pedals, and walls that end the run.

---

## 2. The idea: mutate, score, select

If we can't compute which way is downhill, we can **try** some directions and
see. That's all evolution strategies do:

```mermaid
flowchart LR
    M["current weights<br/>(the mean)"] -->|"add random noise<br/>of size sigma"| C["a population of<br/>noisy copies"]
    C -->|"run each one"| S["one score each<br/>(steps balanced,<br/>lap time ...)"]
    S -->|"rank them,<br/>best first"| R["the best few"]
    R -->|"average them<br/>(rank-weighted)"| M
    R -.->|"learn the step size and<br/>shape of the noise"| C
```

Each pass around the loop is a **generation**. The noise is Gaussian: most
changes are small and a few are bigger, with $\sigma$ (sigma) setting the
typical size. In `es.py`, every optimiser has the same two methods:

```python
candidates = es.ask()            # rows = weight vectors to try
es.tell(candidates, scores)      # higher score = better
```

The optimiser never sees the problem itself, only the scores. The same code
trains a 2D point, a pole balancer and (in the practical example) a racing car.

---

## 3. Version 1: one parent, one child, the 1/5 rule (1964–1973)

`OnePlusOneES` is Rechenberg's original: one parent, one mutated child per
generation, and the better of the two survives (that's the "1 + 1").

```math
\text{child} = \text{parent} + \sigma z, \qquad z \sim \mathcal{N}(0, I)
```

$z$ is a vector of random numbers from a bell curve with mean 0 and spread 1.

How big should $\sigma$ be? Rechenberg worked it out for simple landscapes:
progress is fastest when **about 1 child in 5** beats its parent. If more
children win, the steps are too timid. If fewer win, they overshoot. So every
10 children the code checks the success rate:

```math
\sigma \leftarrow \begin{cases} \sigma / 0.82 & \text{more than 1 in 5 won} \\ 0.82 \, \sigma & \text{fewer than 1 in 5 won} \end{cases}
```

Close to the target, almost every big step overshoots, so $\sigma$ keeps
shrinking and the parent closes in. **Weakness:** one child at a time. A
generation can't start until the previous one is scored, so it can't use
many computers at once, and one lucky or unlucky child decides everything.

---

## 4. Version 2: a ranked population (1970s onwards)

`RankES` makes $\lambda$ children per generation (`popsize`, 8 on the valley)
and averages the best $\mu$ of them (half of them) into the new mean.

**Rank weights.** The best child should count more than the fourth best, but
how much more? Evolution strategies use the **rank only**, never the size of
the score:

```math
w_i = \frac{\ln(\mu + 0.5) - \ln i}{\sum_{j=1}^{\mu} \left( \ln(\mu + 0.5) - \ln j \right)}, \qquad i = 1, \dots, \mu
```

For $\mu = 4$ that gives `0.5299, 0.2857, 0.1429, 0.0415`. The new mean is the
weighted average:

```math
\text{mean}_{\text{new}} = \sum_{i=1}^{\mu} w_i \, x_{i:\lambda}
```

where $x_{i:\lambda}$ means "the child ranked $i$ out of $\lambda$".

Using only ranks is a big deal. Beating the others by 1 ms or by 10 seconds
earns the same weight, so the score can be on any scale. You can rank "finished
the lap" above "crashed at 99.9%" without inventing a formula that adds the two
together (section 9).

**Mirrored pairs.** Children come in pairs $+z$ and $-z$ (`mirrored_noise()`).
If one side is better and the other worse, the direction is clearly uphill.
Pairing cancels some of the luck of the draw.

**Weakness:** $\sigma$ is fixed. The cloud of children is always about
$\sigma = 0.5$ wide, so near the bottom of the valley most children overshoot
and the mean jitters. `python3 train_valley.py --show rank` shows the cloud
never shrinking.

---

## 5. Version 3: sep-CMA-ES learns the shape of its steps (2001, 2008)

`SepCMAES` adds two things to Version 2, both learned from the steps that
worked:

```math
x_k = \text{mean} + \sigma \, (d \odot z_k)
```

$\odot$ means "multiply element by element": every weight gets its own
**sensitivity** $d_j$ on top of the overall step size $\sigma$.

**The step size $\sigma$, from the evolution path.** Keep a running sum of
recent moves of the mean, $p_\sigma$. If the mean keeps moving the same way,
the path grows long: the steps are too short, so grow $\sigma$. If its moves
cancel out (one way, then back), the path stays short: the steps overshoot, so
shrink $\sigma$. "Long" and "short" are compared with $\chi_n$, the typical
length of a random walk:

```math
\sigma \leftarrow \sigma \cdot \exp\left( \frac{c_\sigma}{d_\sigma} \left( \frac{\lVert p_\sigma \rVert}{\chi_n} - 1 \right) \right)
```

**The sensitivities $d$, from the covariance.** $C$ (the covariance) records,
for every weight, how far the **selected** children had moved along it.
Weights where good children spread widely get a wider search, and weights
where only tiny changes survive get a narrow one. With $y_i$ the selected
steps divided by $\sigma$:

```math
C \leftarrow (1 - c_1 - c_\mu) \, C + c_1 \, p_c^2 + c_\mu \sum_{i=1}^{\mu} w_i \, y_i^2, \qquad d = \sqrt{C}
```

Squares here are element by element. $p_c$ is a second evolution path, the
same idea as $p_\sigma$ but for the shape. The learning rates $c_\sigma$,
$d_\sigma$, $c_1$, $c_\mu$ are Hansen's published defaults, which depend only on
the number of weights and $\mu$, so there is nothing to tune.

Full CMA-ES (2001) learns a complete $D \times D$ matrix $C$, so it can also
stretch the cloud along a *diagonal* valley. The **separable** version (2008)
keeps only the diagonal: $D$ numbers instead of $D \times D$. For the racing
car's 538 weights that's 538 numbers instead of 289,444.

---

## 6. Worked example: one real generation

`python3 train_valley.py --trace` follows sep-CMA-ES through its first
generation on the stretched valley:

```math
\text{height}(x, y) = (x - 1)^2 + 20 (y - 1)^2, \qquad \text{score} = -\text{height}
```

The lowest point is `(1, 1)`. The mean starts at `(-3, -1.5)`, height `141`.

**1. Ask.** 8 children $\text{mean} + \sigma (d \odot z)$ with $\sigma = 0.5$
and $d = (1, 1)$. Children 5–8 are the mirror images of 1–4:

```txt
    child 1: z = (+0.1257, -0.1321)  ->  (-2.9371, -1.5661)   height 147.1935
    child 2: z = (+0.6404, +0.1049)  ->  (-2.6798, -1.4475)   height 133.3509
    child 3: z = (-0.5357, +0.3616)  ->  (-3.2678, -1.3192)   height 125.7884
    child 4: z = (+1.3040, +0.9471)  ->  (-2.3480, -1.0265)   height  93.3399
    child 5: z = (-0.1257, +0.1321)  ->  (-3.0629, -1.4339)   height 134.9889
    child 6: z = (-0.6404, -0.1049)  ->  (-3.3202, -1.5525)   height 148.9643
    child 7: z = (+0.5357, -0.3616)  ->  (-2.7322, -1.6808)   height 157.6626
    child 8: z = (-1.3040, -0.9471)  ->  (-3.6520, -1.9735)   height 198.4800
```

Child 4 checks out: $-3 + 0.5 \times 1.3040 = -2.3480$, and
$(-2.348 - 1)^2 + 20 \times (-1.0265 - 1)^2 = 11.209 + 82.13 = 93.34$.
Look at the mirror pairs: child 4 (the best) and child 8 (the worst) are
$+z$ and $-z$ of the same draw. That pair alone says "up and to the right is
downhill".

**2. Rank** and give the best $\mu = 4$ the log-rank weights:

```txt
    rank 1: child 4  height  93.3399  weight 0.5299
    rank 2: child 3  height 125.7884  weight 0.2857
    rank 3: child 2  height 133.3509  weight 0.1429
    rank 4: child 5  height 134.9889  weight 0.0415
    mu_eff = 1 / sum(w^2) = 2.6002
```

$\mu_{\text{eff}} = 2.6$ says these four unequal weights are worth about 2.6
equally weighted parents.

**3. Move the mean** to the weighted average of those four:

```txt
    (-3.0000, -1.5000)  ->  (-2.6879, -1.1872)   height 109.2743
```

For x: $0.5299 \times (-2.3480) + 0.2857 \times (-3.2678) + 0.1429 \times (-2.6798) + 0.0415 \times (-3.0629) = -2.6879$.
The new mean is lower than every child except child 4. Averaging smooths out
the luck of single children.

**4. Learn** from the move:

```txt
    evolution path p_sigma = (+0.8593, +0.8613), length 1.2166 vs random-walk length 1.2543
    sigma 0.5000 -> 0.4952
    sensitivities d = (0.9895, 0.9515)
```

After only one move the path is a bit shorter than a random walk's, so
$\sigma$ shrinks slightly. Over the next generations the mean keeps heading
the same way, the path grows, and $\sigma$ grows to about `1.1` by generation
6 (`--show sep_cma`). Near the bottom the moves start cancelling out and
$\sigma$ collapses.

---

## 7. The three versions on the valley

`python3 train_valley.py` gives each version the same budget of 480 scores:

```txt
  method             generations  scores  best height      final step x, y
  --------------------------------------------------------------------------
  (1+1)-ES                   480     481     1.12e-07    0.00048, 0.00048
  rank-weighted ES            60     480     2.49e-03        0.5, 0.5
  sep-CMA-ES                  60     480     1.25e-13    4.9e-07, 7.9e-08
```

- **(1+1)-ES** does well in 2D, but it needed 480 generations one after
  another.
- **Rank ES** could score its 8 children at the same time, but with a fixed
  $\sigma = 0.5$ it stalls a few thousandths above the bottom.
- **sep-CMA-ES** gets the best of both. Its final steps are about **6 times
  narrower in y than in x**. Nobody told it that the valley is steeper in y
  ($\sqrt{20} \approx 4.5$ times); it learned that from which children
  survived.

---

## 8. Neuroevolution: the weights of a network are just numbers

To evolve a network, put **all its weights in one flat vector** (`policy.py`).
The pole balancer is `4 → 8 → 1` with tanh:

```math
4 \times 8 + 8 + 8 \times 1 + 1 = 49 \text{ weights}
```

The optimiser doesn't know or care that weight 17 is "hidden neuron 5's
weight on the pole angle". It adds noise to 49 numbers and keeps what balances
better. `unpack()` turns the vector back into layers to run the network. The
inputs are scaled to roughly $-1$ to $+1$ first (`OBS_SCALE`), so no input
drowns out the others. The racing car does the same with its 23 features.

The score is the fraction of the 1,000 steps (20 seconds) the pole stays up,
averaged over 8 fixed start states (`data/cartpole_starts.csv`). Fixed starts
make the score reproducible: the same weights always get the same score.
`python3 train_cartpole.py`:

```txt
 gen | champion | gen best | gen median | balanced | sigma  | scores
-----+----------+----------+------------+----------+--------+-------
   1 |   0.032  |   0.032  |    0.009   |   0/8    | 0.466  |    16
   2 |   0.249  |   0.249  |    0.009   |   0/8    | 0.448  |    32
   6 |   0.348  |   0.348  |    0.019   |   1/8    | 0.403  |    96
  13 |   0.348  |   0.243  |    0.114   |   1/8    | 0.365  |   208
  14 |   1.000  |   1.000  |    0.126   |   8/8    | 0.360  |   224
  17 |   1.000  |   1.000  |    0.503   |   8/8    | 0.360  |   272
  23 |   1.000  |   1.000  |    1.000   |   8/8    | 0.364  |   368
```

- The **champion** (the best network seen so far) jumps from 1 to 8 balanced
  starts in generation 14. Generations 7–13 show no new record, but the
  **median** creeps up from `0.012` to `0.114`. The whole population is moving
  into the good region, and then one child crosses the line.
- From generation 23 the median network balances from every start. The mean
  of the search cloud has itself become a good controller.
- Random weights are much worse than this: 200 random networks score `0.023` on
  average and none balances from all 8 starts.

`python3 train_cartpole.py --compare` runs all three versions on 5 seeds and
counts the scores used until the champion first balances from all 8 starts:

```txt
  method              seed 0  seed 1  seed 2  seed 3  seed 4   time
  (1+1)-ES               404     36     57     50      -   33.5 s
  rank-weighted ES       192    240     48    128     64    3.9 s
  sep-CMA-ES             224    224     48     96    112    3.9 s
```

Counted in scores, the lone (1+1)-ES is often quickest, but it's a gamble: seed 0
needs 404 and seed 4 never gets there within 480. The population methods solve
every seed, and they score 16 networks at once (one numpy batch here, 48 cars
side by side in the racing example), so they finish about **9 times sooner on
the clock** (timings vary by computer). On this small problem rank ES and
sep-CMA-ES are about equal. The adaptation pays off when weights need very
different step sizes, like the valley's x and y.

---

## 9. Evolution vs backpropagation

`python3 xor_by_evolution.py` takes **Lesson 02's own network class** and
trains its 9 XOR weights both ways, from the same starting weights:

```txt
1. Backpropagation (lr 1.0)
   loss < 0.01 after 346 epochs = 1384 forward + 1384 backward passes
2. sep-CMA-ES on the same loss (12 copies per generation)
   loss < 0.01 after 432 scores = 1728 forward passes, no backward passes
3. sep-CMA-ES on ACCURACY instead of loss (1,200 scores)
   starting accuracy 50%, best accuracy found 75%
```

**On 9 weights, the two cost about the same.** But that changes with size.
`python3 train_valley.py --scaling` runs sep-CMA-ES on a round bowl with more and
more weights:

```txt
      D  popsize   scores   scores per weight
      2        6      156         78
      8       10      580         72
     32       14     2128         66
    128       18     9054         71
```

The cost grows in proportion to the number of weights: about 70 scores per
weight. Each score only says "how good", so ES has to discover the direction
for every weight from samples. A backward pass delivers the exact direction for
**all** weights at once, at the cost of about one forward pass. For Lesson 04's
79,510-weight digit network, ES would need millions of scores where backprop
needs a few passes per image. **Use gradients when you have them, and evolution
when all you have is a score.**

**A score must be able to say "a little better".** Accuracy on 4 examples can
only be 0, 25, 50, 75 or 100%. Most noisy copies get exactly the same accuracy
as the mean, so the ranking is a coin toss and ES drifts on a flat plateau. It
gets stuck at 75% for every seed. Loss changes smoothly, so even a tiny
improvement shows up in the ranking.

This is the reason behind the racing car's two-tier score. A car that hasn't
finished is ranked by **how far it got** around the lap (plus a tiny bonus for
speed), so "crashed at 47.6%" beats "crashed at 40.9%". Once cars finish, they're
ranked by lap time. A pass/fail score ("finished or not") would leave all 48 cars
tied at "not finished" in generation 1, with nothing to learn from. Exercise 4
shows the same with the pole.

---

## 10. From here to the racing car

The practical example [P1 Self-driving race car](../../practical/p1-racing-neuroevolution/docs/HOW_IT_WORKS.md)
uses exactly this lesson's sep-CMA-ES on a `23 → 16 → 8 → 2` network (538
weights), with 48 cars per generation. It adds a few practical tweaks, each of
which you can now read in `engine/ai/trainer.js`:

| Racing trainer | Idea from this lesson | Why it's there |
|----------------|------------------------|----------------|
| Slot 0 is the unchanged champion | elitism (the "+" in (1+1)) | the best lap time can never get worse |
| Slots 2–13: small mirrored steps around the champion | mirrored pairs, several step sizes | polish the best line by a few pixels |
| Slots 14–47: mirrored pairs around the mean | `mirrored_noise()` | explore with `sigma * d` |
| Two-tier ranking: finished by time, otherwise by progress | rank weights, a graded score | completion beats everything, no reward formula to tune |
| Only finished cars become parents once any car finishes | the best $\mu$ | crashed cars never pull the mean back |
| $\sigma$ kept within set limits before and after the first finish | the evolution path | explore boldly at first, then fine-tune |
| `diagD` = $d$, kept between 0.3 and 2.8 | sensitivities | some weights need millimetre precision, others don't |

---

## 11. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Score (fitness)** | One number that says how well a whole run went. Higher is better. No per-step label. |
| **Black-box optimisation** | Improving something you can only measure, not differentiate. |
| **Evolution strategy (ES)** | Optimise by adding Gaussian noise to a vector and keeping what scores better. |
| **Mutation, step size $\sigma$** | The random change to the weights, and how big it typically is. |
| **(1+1)-ES** | One parent, one child per generation; the better survives. |
| **1/5 success rule** | Grow $\sigma$ if more than 1 child in 5 beats its parent, shrink it if fewer. |
| **Population, $\lambda$ and $\mu$** | $\lambda$ children per generation; the best $\mu$ of them become parents. |
| **Log-rank weights** | How much each of the best $\mu$ counts, from its rank only. |
| **$\mu_{\text{eff}}$** | $1 / \sum w_i^2$: how many equal parents the weights are worth. |
| **Mirrored (antithetic) sampling** | Test $+z$ and $-z$ together to cancel luck. |
| **Evolution path** | A running sum of recent mean moves: long means "go bigger", short means "go smaller". |
| **Covariance matrix adaptation (CMA)** | Learning the shape of the search cloud from successful steps. |
| **sep-CMA-ES, sensitivities $d$** | CMA with a diagonal covariance: one step size per weight. |
| **Elitism, champion** | Always keeping the best solution found so far. |
| **Neuroevolution** | Evolving a neural network's weights (or wiring) instead of backpropagating. |
| **Policy (controller)** | A network that maps what the agent senses to what it does. |

---

## 12. Exercises

1. **Watch a fixed step size fail.** Run `python3 train_valley.py --show rank`
   and then `--show sep_cma`. In which generation does the rank-ES cloud stop
   getting smaller? Why can its mean never settle exactly on `*`?
2. **A steeper valley.** Run `python3 train_valley.py --stretch 200`. The
   (1+1)-ES drops from `1.12e-07` to `2.31e-05`, while sep-CMA-ES still reaches
   `1.03e-09`. Its final steps are now `4.7e-05` in x and `2.4e-06` in y, about
   20 times narrower in y. Why does one shared $\sigma$ hurt the (1+1)-ES more
   when the two directions differ more? (Hint: which direction sets how big
   $\sigma$ can be?)
3. **Small or big populations.** Run `python3 train_cartpole.py --popsize 4` and
   `--popsize 64`. The champion first balances all 8 starts after `72` scores
   (generation 18) and `384` scores (generation 6). Which needs fewer scores, and
   which needs fewer generations? Which would you pick with 64 computers?
4. **A pass/fail score.** Run `python3 train_cartpole.py --score pass_fail`. The
   optimiser now only sees 1 (balanced from all 8 starts) or 0. After 30
   generations the champion still balances 0/8 starts. Why does the very first
   generation already doom it? Compare with section 9.
5. **Different luck.** Run `python3 train_cartpole.py --seed 2` and
   `--method one_plus_one --generations 480 --seed 4`. Seed 2 solves in
   generation 3, while the (1+1)-ES with seed 4 never does. What does that say
   about judging a method from a single run?
6. **Read the racing trainer.** Open `practical/p1-racing-neuroevolution/engine/ai/trainer.js`
   and find `_buildLogRankWeights`, the `pSigma` update and the `diagD` update.
   Match each to its formula in section 5. What does the trainer do that
   `SepCMAES.tell()` doesn't?

Next up: put it to work in the practical example
[P1 Self-driving race car](../../practical/p1-racing-neuroevolution/README.md),
where you can watch 48 cars learn to race, live in the browser.
