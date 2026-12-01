# How the Self-Driving Race Car Learns

The whole system is one loop. The physics runs a lap, the network decides the
pedals 60 times a second, and at the end of the lap the trainer sees one
result per car and evolves the weights:

```mermaid
flowchart LR
    Sim["60 Hz physics<br/>(car.js, tracks.js)"] -->|"speed, slip, 9 wall rays,<br/>6 look-aheads"| Feat["23 inputs<br/>(features.js)"]
    Feat -->|"x[0..22], each -1 to +1"| MLP["network 23 → 16 → 8 → 2<br/>538 weights (mlp.js)"]
    MLP -->|"deadzones →<br/>accelerate, brake, left, right"| Sim
    Sim -->|"end of lap: progress %<br/>and lap time"| CMA["sep-CMA-ES, 48 cars<br/>per generation (trainer.js)"]
    CMA -->|"new weights for<br/>the next 48 cars"| MLP
```

Every number on this page comes from running the code in this folder.

---

## 1. Why not backpropagation?

Lessons 02 to 06c trained every network with backpropagation, which needs a
**label** for every output: the right answer to compare against. Racing
breaks that in three ways, the same three as Module 07's pole balancer:

1. **No label for any moment.** 2.4 seconds into the lap, approaching an
   S-bend at 240 km/h, what is the "correct" pedal? Braking now loses time
   now, but may save half a second later by avoiding a crash. Nobody knows the
   right answer for one frame.
2. **On/off controls and walls.** The car has four switches (`accelerate`,
   `brake`, `turnLeft`, `turnRight`), and touching a wall with any of its 8
   hitbox points ends the run. A tiny change to a weight almost never flips a
   switch, so the slope is 0 almost everywhere, and the wall is a cliff.
3. **One result per lap.** What we care about is a single number after 400 to
   800 physics steps: did the car finish, and how fast?

So the network is trained by **evolution** instead: try 48 slightly different
networks, keep what laps best. See
[Module 07](../../../07-evolution-strategies-2001/docs/HOW_IT_WORKS.md) for
why that works and how it compares to backprop.

---

## 2. What the car senses: 23 inputs (`features.js`)

Every 1/60 s, `extractPolicyFeatures(sim)` turns the car's situation into 23
numbers, each scaled to between $-1$ and $+1$. Scaling matters for the same
reason as in [Module 03](../../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md):
if one input were in the hundreds and another below 1, the big one would
drown out the small one in every weighted sum.

**Group A: the car's own motion and position, `x[0..7]`**

| Index | Name | Formula | What it tells the network |
|---:|---|---|---|
| `x[0]` | `v_fwd` | $v_{\text{fwd}} / 400$ | Forward speed (`400 px/s` = 240 km/h). |
| `x[1]` | `v_fwd²` | $(v_{\text{fwd}} / 400)^2$ | Speed squared. Braking distance and the sideways force in a corner both grow with $v^2$, so a single neuron can use this directly. |
| `x[2]` | `v_lat` | $v_{\text{lat}} / 100$, clamped | Sideways slip: the car starting to drift. |
| `x[3]` | `yaw_rate` | $\omega / 3.15$, clamped | How fast the car is turning. |
| `x[4]` | `offset` | $d_{\text{center}} / w_{\text{half}}$, clamped | Position across the track: `-1` inner curb, `0` centre, `+1` outer curb. |
| `x[5]` | `v_radial` | sideways speed / 200, clamped | How fast the car is moving toward the outer (`+`) or inner (`-`) wall. |
| `x[6]` | `sin(θ_e)` | $\sin(\theta_{\text{car}} - \theta_{\text{track}})$ | Heading error: pointing left or right of the track direction. |
| `x[7]` | `cos(θ_e)` | $\cos(\theta_{\text{car}} - \theta_{\text{track}})$ | `+1` facing along the track, `-1` facing backwards. |

**Group B: 9 wall rays, `x[8..16]`.** Rays at `-90°, -60°, -40°, -20°, 0°,
+20°, +40°, +60°, +90°` from the car's nose measure the distance to the
nearest wall, up to `320 px`:

```math
x_{8+r} = 1 - \frac{\text{distance}_r}{320}
```

This is **closeness**, not distance: open road reads `0.0` and a wall right
next to the car reads close to `1.0`. An input of 0 adds nothing to a
weighted sum, so on a clear straight the rays stay quiet.

**Group C: 6 look-aheads, `x[17..22]`.** Rays only see the first wall. In an
S-bend, the wall of the first turn hides the second. So the car also reads
the track's direction at 6 distances ahead along the centreline,
$\Delta s \in$ `{45, 95, 160, 240, 340, 460}` px, relative to where it's
pointing:

```math
x_{17+k} = \text{clamp}\left( \frac{\theta_{\text{track}}(s + \Delta s_k) - \theta_{\text{car}}}{\pi / 2}, -1, 1 \right)
```

Negative means the track turns left ahead, positive means right. At full
speed, `460 px` is 1.15 seconds ahead: enough warning to brake for a hairpin.

The web app's **Brain** tab shows all 23 bars live while the car drives.

---

## 3. The network and the pedals (`mlp.js`)

The policy is a plain feed-forward network, exactly the kind built in
[Module 02](../../../02-multilayer-backprop-1986/docs/HOW_IT_WORKS.md), with
tanh instead of sigmoid so every neuron's output is centred on 0:

```math
\begin{aligned}
h^{(1)} &= \tanh\left( W^{(1)} x + b^{(1)} \right) && 16 \text{ neurons} \\
h^{(2)} &= \tanh\left( W^{(2)} h^{(1)} + b^{(2)} \right) && 8 \text{ neurons} \\
(u_{\text{long}}, u_{\text{steer}}) &= \tanh\left( W^{(3)} h^{(2)} + b^{(3)} \right) && 2 \text{ outputs}
\end{aligned}
```

Each neuron is the [Module 01](../../../01-perceptron-1958/docs/HOW_IT_WORKS.md)
perceptron's weighted sum plus bias, squashed by tanh. Counting the weights:

```math
\underbrace{23 \times 16 + 16}_{384} + \underbrace{16 \times 8 + 8}_{136} + \underbrace{8 \times 2 + 2}_{18} = 538
```

All 538 live in one flat array, in that order. To the trainer they are just
538 numbers to add noise to, as in Module 07's `policy.py`.

**From two smooth outputs to four switches.** One output is the pedal axis,
the other the steering axis. Deadzones turn each into on/off switches:

| Output | Rule | Controls sent to the physics |
|---|---|---|
| $u_{\text{long}}$ | above `+0.10` | accelerate |
| $u_{\text{long}}$ | between `-0.20` and `+0.10` | coast (no pedal) |
| $u_{\text{long}}$ | below `-0.20` | brake |
| $u_{\text{steer}}$ | below `-0.12` | turn left |
| $u_{\text{steer}}$ | between `-0.12` and `+0.12` | straight |
| $u_{\text{steer}}$ | above `+0.12` | turn right |

With one axis per pedal pair, the network can never press accelerate and brake
at the same time, or left and right. Those combinations are useless, and
evolution would waste time on them.

**Generation 0 can already drive off.** All 538 weights start at 0 except the
pedal output's bias, set to `0.13`. Every neuron then outputs $\tanh(0) = 0$,
and the pedal output is $\tanh(0.13) = 0.129$, just above `0.10`, so the car
accelerates straight ahead and hits the first wall. That's the "17.2%" of
generation 1. Being only 0.029 above the threshold means the first random
changes can already discover coasting and braking.

---

## 4. One generation of training (`trainer.js`)

The trainer is [Module 07's sep-CMA-ES](../../../07-evolution-strategies-2001/docs/HOW_IT_WORKS.md)
with 48 cars per generation. It keeps a mean vector $\mu$ (the centre of the
search), a step size $\sigma$, and a sensitivity $d_j$ for each of the 538
weights. One generation:

```txt
1. Make 48 candidate weight vectors:
     slot 0        the champion (best car so far), unchanged, so the record can never get worse
     slot 1        the mean itself
     slots 2-13    small mirrored changes around the champion, at 0.18, 0.35 and 0.6 x sigma
     slots 14-47   mirrored pairs mean + sigma * d * z and mean - sigma * d * z
2. Drive all 48 laps in the deterministic physics (cars that stall or reverse stop early).
3. Rank the 48 cars (section 5).
4. If the best car beat the champion, it becomes the new champion.
5. Parents: the best mu cars. Once any car finishes, ONLY finishers can be parents.
6. New mean = log-rank weighted average of the parents' weights.
7. Update the evolution paths and the 538 sensitivities d.
8. Adapt sigma: keep it large (0.24-0.38) until the first finish, then shrink it to fine-tune.
```

Steps 6 and 7 are the same formulas as `SepCMAES.tell()` in Module 07. The
rest are practical tweaks for racing (Module 07, section 10 lists them side by
side). Rule 5 matters a lot: if crashed cars were averaged in after the first
finish, they'd pull the mean back toward crashing.

In the web app you can **watch** steps 1–2: all 48 cars drive at once (`4x`
or `1x` speed), or run in the background at full speed (`Turbo`, in a Web
Worker).

---

## 5. Scoring: completion first, then the stopwatch

Evolution strategies only use the **ranking** of the cars, never the size of
their scores. That makes the scoring rules simple and honest
(`compareEvaluations()`):

1. **A car that finished beats every car that didn't.** Between two finishers,
   the faster lap time wins.
2. **Between two crashed cars, the one that got further wins:** progress
   around the lap, plus a tiny bonus for average speed
   ($\text{progress} + 0.008 \times \text{speed}$) to break ties.

There is no reward formula like "speed times $a$ plus progress times $b$ minus
crash penalty $c$" to tune. Such formulas often teach agents the wrong thing,
such as crawling around a hairpin to avoid the crash penalty.

Rule 2 is what makes the first 10 generations work. Before any car finishes,
"crashed at 47.6%" still beats "crashed at 40.9%", so there is always a
"slightly better" to select. Module 07 shows what happens without that: with
a pass/fail score the pole balancer never learns
([exercise 4](../../../07-evolution-strategies-2001/docs/HOW_IT_WORKS.md#12-exercises)).

---

## 6. The training run, generation by generation

`npm run train` (Grand Prix Circuit, 1 lap, 48 cars, seed `20261128`) takes
about 3 seconds:

| Gen | Status | Progress | Best time | Change | Finished | Avg speed | $\sigma$ | What changed |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | crashed | 17.2% | – | – | 0/48 | 138.6 km/h | 0.280 | Full throttle into the first corner's wall |
| 3 | crashed | 40.9% | – | +22.4% | 0/48 | 184.5 km/h | 0.321 | Steers through the first left-hander |
| 7 | crashed | 47.6% | – | +4.8% | 0/48 | 140.0 km/h | 0.380 | Slower, but further: braking has appeared |
| 10 | crashed | 50.3% | – | +0.7% | 0/48 | 170.1 km/h | 0.380 | Stuck at the infield S-bend; $\sigma$ at its maximum |
| 11 | **finished** | 100% | 7.085 s | first finish | 1/48 | 192.7 km/h | 0.192 | One car makes it through the S-bend |
| 12 | **finished** | 100% | 6.934 s | -0.150 s | 7/48 | 197.1 km/h | 0.174 | Only finishers are parents: 7 cars finish |
| 16 | **finished** | 100% | 6.755 s | -0.169 s | 9/48 | 193.2 km/h | 0.106 | |
| 19 | **finished** | 100% | 6.431 s | -0.156 s | 17/48 | 197.2 km/h | 0.087 | |
| 22 | **finished** | 100% | 6.293 s | -0.120 s | 25/48 | 198.6 km/h | 0.070 | Champion: 29% faster than the hand-written driver (8.912 s) |

The other circuits, also 25 generations:

- **Speedway Oval** (`--track oval`): 16.6% in generation 1, first finish in
  generation 9 (6.651 s), champion **6.369 s**.
- **Circular Ring** (`--track circle`): 12.2% in generation 1, first finish in
  generation 3 (4.792 s), champion **4.310 s**.

Three things to notice:

- **$\sigma$ tells the story.** It grows to its cap of `0.38` while every car
  crashes (search wide), halves at the first finish, and keeps shrinking as the
  line is polished. That's Module 07's step-size adaptation at work.
- **Progress can stall for a while and then jump** (50.3% in generation 10,
  100% in 11). The whole population moves toward the S-bend, and one car gets
  through.
- **Slower can be better.** Generation 7's best car is slower than
  generation 3's but gets further, because it learned to brake.

---

## 7. Key terms

| Term | Meaning |
|------|---------|
| **Policy** | The network that maps what the car senses to the controls. |
| **Feature (input)** | One of the 23 numbers the network sees, scaled to $-1 \ldots +1$. |
| **Deadzone** | A range of a smooth output that means "do nothing"; outside it a switch turns on. |
| **Rollout (episode)** | One car driving one lap (or until it crashes) with fixed weights. |
| **Generation (iteration)** | 48 rollouts, then one update of the mean, $\sigma$ and $d$. |
| **Champion** | The best car seen so far; it is always re-entered unchanged in slot 0. |
| **Lexicographic ranking** | Sort by the first rule (finished?), then by the second (time or progress) only to break ties. |
| **Deterministic simulation** | The same weights always produce exactly the same lap, so scores are fair to compare. |

---

## 8. Exercises

1. **Beat the AI.** In the Lab's Drive view, try to beat `6.293 s` on the Grand
   Prix Circuit. Turn on the sensor rays (`V`). Which rays light up before you
   need to brake?
2. **Another circuit.** Run `npm run train -- --track circle` and
   `-- --track oval`. Why does the circle get its first finish in generation 3
   but the Grand Prix Circuit only in generation 11? (Think about what the
   look-ahead inputs read on a circle.)
3. **Population size.** Run `npm run train -- --pop 16` and `-- --pop 96`. With 16
   cars nobody finishes in 25 generations (best 53.8%). With 96, the first
   finish comes in generation 21 and the champion is 6.925 s. Module 07 found
   small populations *cheaper* on the pole balancer. Why might racing need
   more cars per generation? (Hint: count the weights.)
4. **Luck of the draw.** Run `npm run train -- --seed 1` and `-- --seed 2`. The
   first finish comes in generation 6 and 21, and the champions are 6.359 s and
   6.583 s. What would you need to do before claiming one setting is better than
   another?
5. **Read the brain.** In the Brain view, click **Freeze** as a trained car
   approaches a hairpin. Which inputs are large? Click the pedal output neuron
   and find the hidden neurons that push it below `-0.20` (braking).
6. **Match the code to Module 07.** In `engine/ai/trainer.js`, find
   `_buildLogRankWeights`, the `pSigma` update and the `diagD` update in
   `commitCohort()`. Which lines are the same as `SepCMAES.tell()` in
   `07-evolution-strategies-2001/es.py`, and which are racing-specific tweaks?
