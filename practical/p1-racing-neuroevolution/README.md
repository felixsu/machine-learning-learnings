# P1 — Self-Driving Race Car: Neuroevolution on a Race Track

A practical example: put the ideas from the modules together into something
you can play with. A 2D top-down race car learns to drive a circuit **by
itself**. It starts as a network that floors the throttle and drives straight
into the first wall. About 20 generations later it brakes before corners,
takes racing lines through the S-bends, and laps faster than a hand-written
driver.

Nobody shows it how to drive. There are no labels, only the result of each
run: **how far around the lap did the car get, and if it finished, how long
did it take?**

In the web app's **Lab** tab you can:

- **Drive** the car yourself with `W A S D` or the arrow keys (or touch pads)
  and set a lap record.
- **Train** the AI and watch all 48 cars of a generation race at once, see the
  best car's racing line coloured by pedal (green accelerate, amber coast,
  red brake), and replay any generation from the chart.
- Open the **Brain** to see the network's 23 inputs, its neurons and its two
  outputs live as the car drives, and click any neuron for its math.

## Built on these modules

Nothing here is new. Every piece comes from a module:

| Module | What this example uses from it |
|--------|--------------------------------|
| [01 The Perceptron](../../01-perceptron-1958/README.md) | Every neuron computes the perceptron's weighted sum plus bias, $z = w \cdot x + b$. The pedal decision is a threshold, like the perceptron's step. |
| [02 Backpropagation](../../02-multilayer-backprop-1986/README.md) | Hidden layers with a squashing activation: a `23 → 16 → 8 → 2` network with tanh. |
| [03 Softmax & matrices](../../03-multiclass-softmax-1989/README.md) | Weights as matrices, packed into one flat vector of 538 numbers; inputs scaled to $-1 \ldots +1$ so none drowns out the others. |
| [07 Evolution strategies](../../07-evolution-strategies-2001/README.md) | The training: **sep-CMA-ES** evolves the 538 weights from lap scores alone. No backpropagation. |

The one thing that changes from the main path is **how the weights are found**.
Module 07 explains why backpropagation can't work here, and builds the same
optimiser on a pole-balancing cart first.

## Project structure

```txt
practical/p1-racing-neuroevolution/
├── README.md              ← you are here
├── package.json           ← no dependencies; `npm run train`, `npm test` (Node.js 20+)
├── train.js               ← train in the terminal and print one row per generation
├── engine/                ← the game: plain JavaScript shared by the terminal and the browser
│   ├── car.js             ← 60 Hz car physics: throttle, brakes, steering, tyre grip, 8-point hitbox
│   ├── tracks.js          ← three circuits built from smooth spline curves
│   ├── sensors.js         ← 9 laser rays that measure the distance to the walls
│   ├── simulation.js      ← one race: reset, step 1/60 s, laps, crashes, sub-frame lap timing
│   └── ai/
│       ├── features.js    ← the 23 numbers the network sees
│       ├── mlp.js         ← the 23 → 16 → 8 → 2 tanh network (538 weights) and the pedal deadzones
│       └── trainer.js     ← sep-CMA-ES with 48 cars per generation, and the live swarm for the browser
├── tests/                 ← physics, determinism, sensor and training tests (`npm test`)
└── docs/
    └── HOW_IT_WORKS.md    ← inputs, network, pedals, the training loop and the scoring rules
```

The web app imports `engine/` directly (`webapp/frontend/src/demos/racing/`),
so the browser runs exactly the code the terminal runs. The physics is
deterministic: the same weights always drive the same lap, to the millisecond.

## Quick start

In the web app: open **Practical examples → P1 Self-driving race car → Lab**.

In the terminal (Node.js 20 or newer, nothing to install):

```bash
cd practical/p1-racing-neuroevolution

npm run train                                   # Grand Prix Circuit, 25 generations (~3 s)
npm run train -- --track oval --iterations 25   # the other circuits: oval, circle
npm run train -- --seed 1                       # different random noise
npm test                                        # physics + training tests (~3 s)
```

## What you'll see

`npm run train` on the Grand Prix Circuit (seed `20261128`):

```txt
Iter | Status      | Progress | Best Time | Improvement | Solved  | Avg Speed | Sigma
-----+-------------+----------+-----------+-------------+---------+-----------+-------
   1 | CRASHED     |    17.2% |       --  |    baseline |    0/48 | 138.6 km/h |  0.280
   3 | CRASHED     |    40.9% |       --  |      +22.4% |    0/48 | 184.5 km/h |  0.321
  10 | CRASHED     |    50.3% |       --  |       +0.7% |    0/48 | 170.1 km/h |  0.380
  11 | SOLVED ★    |   100.0% |   7.085s |  FIRST SOLVE |    1/48 | 192.7 km/h |  0.192
  16 | SOLVED ★    |   100.0% |   6.755s |     -0.169s |    9/48 | 193.2 km/h |  0.106
  22 | SOLVED ★    |   100.0% |   6.293s |     -0.120s |   25/48 | 198.6 km/h |  0.070
```

- **Generations 1–10:** every car crashes. They are ranked by how far they got,
  so each generation pushes a bit further: 17% of the lap, then 41%, then 50%.
- **Generation 11:** one car out of 48 finishes the lap. From now on only
  cars that finished become parents.
- **Generations 12–22:** the lap time drops from 7.085 s to **6.293 s** while
  sigma (the size of the random changes) shrinks to fine-tune the line. The
  simple hand-written driver in `tests/engine.test.js` needs 8.912 s for the
  same lap.

## Reading order

1. [Module 07](../../07-evolution-strategies-2001/README.md) if you haven't yet:
   it explains learning from a score with a 2D valley and a pole-balancing cart.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): what the car senses, how the
   network turns that into pedals, and how 48 cars a generation train it.
3. [engine/ai/trainer.js](engine/ai/trainer.js): `commitCohort()` is one
   generation of sep-CMA-ES, the same steps as `SepCMAES.tell()` in Module 07.
4. Train it in the Lab, then try the exercises at the end of `HOW_IT_WORKS.md`.
