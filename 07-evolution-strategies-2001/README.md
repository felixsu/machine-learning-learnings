# 07 — Learning from a Score: Evolution Strategies & Neuroevolution (1964–2017)

Every lesson so far learned from **labels**. Lesson 02's network was told the
right XOR answer, and Lesson 06c's Transformer was shown the real next character.
Backpropagation turned "output minus label" into a gradient and walked every
weight downhill.

Many problems have no labels. A cart balancing a pole, or a car racing around a
track, only gets **one number at the end of a run**: "you stayed up for 212
steps", "you finished the lap in 6.29 s". Nobody can say which push or which
turn of the wheel was the right one.

In June 1964, in a wind tunnel at the Technical University of Berlin, **Ingo
Rechenberg** and **Hans-Paul Schwefel** found a way to learn from that one
number: make a small random change, keep it if the result got better. Their
**evolution strategies** grew into **CMA-ES** (Hansen & Ostermeier, 2001),
which still sets the standard for this kind of search. Pointed at a neural
network's weights, the method is called **neuroevolution**. In 2017 OpenAI
showed it could train walking robots as well as reinforcement learning could.

This lesson builds three evolution strategies from scratch in numpy. You use them
on a valley you can see, then on a neural network that learns to balance a
pole, and finally on Lesson 02's XOR network, to see when evolution beats
backpropagation and when it doesn't.

## Project structure

```txt
07-evolution-strategies-2001/
├── README.md                ← you are here
├── es.py                    ← the three optimisers: (1+1)-ES, rank-weighted ES, sep-CMA-ES
├── policy.py                ← a 4 → 8 → 1 tanh network stored as one flat vector of 49 weights
├── cartpole.py              ← the 1983 cart-pole physics, one run at a time or a whole population at once
├── train_valley.py          ← step 1: find the bottom of a stretched 2D valley from scores alone
├── train_cartpole.py        ← step 2: neuroevolution, a network learns to balance the pole
├── xor_by_evolution.py      ← step 3: Lesson 02's XOR network, trained by evolution instead of backprop
├── make_cartpole_starts.py  ← script that generated data/cartpole_starts.csv
├── requirements.txt         ← numpy
├── data/
│   └── cartpole_starts.csv  ← 8 fixed start states every controller is scored on
└── docs/
    ├── HISTORY.md           ← from a wind tunnel in 1964 to OpenAI in 2017
    └── HOW_IT_WORKS.md      ← mutate, score, rank, adapt: step by step, with a worked example
```

## Requirements

Python 3 and **numpy** (`pip install -r requirements.txt`, or the repository's
shared `.venv`). Lesson 02 must be next to this folder, because
`xor_by_evolution.py` imports its network.

## Quick start

```bash
cd 07-evolution-strategies-2001

python3 train_valley.py              # three ES versions on the same budget of 480 scores
python3 train_valley.py --show sep_cma   # watch the search cloud close in (ASCII)
python3 train_valley.py --trace      # every number in sep-CMA-ES's first generation
python3 train_cartpole.py --watch    # evolve a pole balancer, then watch it (~1 s)
python3 xor_by_evolution.py          # backprop vs evolution on Lesson 02's XOR network
```

More experiments:

```bash
python3 train_valley.py --scaling    # the cost grows with the number of weights
python3 train_cartpole.py --trace    # the physics and the network, step by step
python3 train_cartpole.py --compare  # the three versions on 5 seeds (~40 s)
python3 train_cartpole.py --method rank --popsize 32 --seed 3
```

## What you'll see

**`train_valley.py`**: on the stretched valley, with 480 scores each:

```txt
  method             generations  scores  best height      final step x, y
  --------------------------------------------------------------------------
  (1+1)-ES                   480     481     1.12e-07    0.00048, 0.00048
  rank-weighted ES            60     480     2.49e-03        0.5, 0.5
  sep-CMA-ES                  60     480     1.25e-13    4.9e-07, 7.9e-08
```

The rank-weighted ES stalls because its step size is fixed. sep-CMA-ES shrinks
its steps as it closes in, and it learns on its own that the steep y direction
needs steps about 6 times smaller than x.

**`train_cartpole.py`**: all 49 weights start at 0, so the network always pushes
right and the pole falls after about 10 steps. sep-CMA-ES tries 16 networks per
generation:

```txt
 gen | champion | gen best | gen median | balanced | sigma  | scores
-----+----------+----------+------------+----------+--------+-------
   1 |   0.032  |   0.032  |    0.009   |   0/8    | 0.466  |    16
   6 |   0.348  |   0.348  |    0.019   |   1/8    | 0.403  |    96
  14 |   1.000  |   1.000  |    0.126   |   8/8    | 0.360  |   224
  23 |   1.000  |   1.000  |    1.000   |   8/8    | 0.364  |   368
```

By generation 14 one network balances the pole for 20 seconds from all 8
starts. By generation 23 the typical network in the population can too.

**`xor_by_evolution.py`**: on 9 weights, evolution reaches Lesson 02's loss
about as cheaply as backprop (1,728 forward passes against 1,384 forward plus
1,384 backward passes). When the score is plain **accuracy**, evolution gets
stuck at 75%. A score has to be able to say "a little better".

## Reading order

1. [docs/HISTORY.md](docs/HISTORY.md): a jointed plate in a wind tunnel, a
   pole on a cart, and why evolution came back in 2017.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): score vs label, mutation and
   selection, rank weights, step-size and sensitivity adaptation, with a worked
   example of one real generation.
3. [es.py](es.py): the code. `SepCMAES.tell()` is the whole algorithm in about 25 lines.
4. Run the experiments, then try the exercises at the end of `HOW_IT_WORKS.md`.

## The whole algorithm in 5 lines

```txt
ask:     x_k = mean + sigma * d * z_k          z_k random, in mirrored pairs (+z, -z)
score:   run every x_k, keep only the ranking (best first)
move:    mean = sum of w_i * x_i over the best mu    (w_i = log-rank weights)
learn:   d grows along weights the good steps used; sigma grows if the mean keeps
         moving the same way, shrinks if its moves cancel out
```

## Previous and next

- Previous: [06c Attention & the Transformer (2017)](../06c-transformer-2017/README.md).
  This lesson leaves the main path, which was all about gradients, to show the
  other way to learn.
- Next: put it to work in the practical example
  [P1 Self-driving race car](../practical/p1-racing-neuroevolution/README.md),
  where a `23 → 16 → 8 → 2` network learns to race, trained by the same
  sep-CMA-ES with 48 cars per generation.
