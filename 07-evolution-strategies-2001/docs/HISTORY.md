# Learning Without a Teacher's Answer: Evolution Strategies (1964–2017)

Lessons 01 to 06c follow one family tree. Every network there learned from
**labelled examples** ("this is a 7"), and from Lesson 02 on, the learning was
done by **gradients**: backpropagation works out exactly which way to nudge each
weight.

Running alongside that story, often ignored by it, is a second family. It
learns from nothing but a **score**, by copying what nature does: random
variation plus selection. This page tells its story.

---

## A plate in a wind tunnel (Berlin, 1964)

In the early 1960s, three students at the Technical University of Berlin's
Hermann Föttinger Institute for fluid mechanics, **Ingo Rechenberg**, **Hans-Paul
Schwefel** and Peter Bienert, had a practical problem. They wanted the shape of
a **jointed plate** (a flat plate made of hinged segments) that gives the least
drag in a wind tunnel.

There was no formula for the drag of a given shape. All they had was a
**measurement**: set the joints, switch on the wind, read the drag. That is a
score and nothing else, so there was no gradient to follow.

They first tried the systematic approaches engineers used then: change one joint
at a time, or estimate a slope from small test changes. Both got stuck in an
S-shaped bend that was clearly not the best shape.

Rechenberg's idea was borrowed from biology. **Change all the joints a little,
at random, and keep the new shape only if the drag went down.** The random
changes came from dice and, later, from a Galton board (a board of pins that
scatters falling balls into a bell curve). On **12 June 1964** this
"evolution strategy" found a much better plate, close to the flat shape theory
predicted. Schwefel used the same method to design a supersonic nozzle that
beat the designs of human engineers.

This is the **(1+1)-ES** in `es.py`: one parent, one mutated child, the better
one survives.

---

## Timeline

```mermaid
timeline
    title Evolution strategies and neuroevolution
    section Beginnings
        1964 : Rechenberg and Schwefel evolve a jointed plate in a wind tunnel
        1973 : Rechenberg's book Evolutionsstrategie and the 1/5 success rule
        1975 : Schwefel adds populations and self-adapting step sizes
        1975 : Holland's genetic algorithms
    section Evolving neural networks
        1983 : Barto, Sutton and Anderson pose the cart-pole problem
        1989 : Montana and Davis train a neural network with a genetic algorithm
        1991 : Wieland evolves neural pole balancers
        2002 : NEAT evolves the network's wiring too
        2005 : Togelius and Lucas evolve car-racing controllers
    section Learning the shape of the search
        1996 : Hansen and Ostermeier introduce CMA-ES
        2001 : CMA-ES in its standard form
        2008 : sep-CMA-ES scales to hundreds of weights
    section Comeback
        2017 : OpenAI shows ES rivals reinforcement learning
        2017 : Uber trains deep networks with a genetic algorithm
```

| Year | Who | What happened |
|------|-----|---------------|
| 1964 | Ingo Rechenberg, Hans-Paul Schwefel (TU Berlin) | The jointed-plate experiment above: random mutation plus selection, measured in a wind tunnel. The start of **evolution strategies**. |
| 1966 | Lawrence Fogel | **Evolutionary programming** in the USA: evolving small state machines to predict sequences. A separate invention of the same core idea. |
| 1973 | Ingo Rechenberg | His book *Evolutionsstrategie* analyses why the method works and gives the **1/5 success rule**: if more than one child in five beats its parent, take bigger steps, and if fewer, take smaller ones. That's `OnePlusOneES` in `es.py`. |
| 1975 | Hans-Paul Schwefel | **Populations**: many parents and many children per generation, the $(\mu, \lambda)$ and $(\mu + \lambda)$ strategies. Each individual also carries its own step sizes, which evolve too (**self-adaptation**). |
| 1975 | John Holland | *Adaptation in Natural and Artificial Systems* launches **genetic algorithms**: bit-string "genes" with crossover (mixing two parents) as well as mutation. |
| 1983 | Andrew Barto, Richard Sutton & Charles Anderson | *Neuronlike adaptive elements that can solve difficult learning control problems*. Their **cart-pole** task, with the physics used in `cartpole.py`, becomes the standard test for learning from delayed success or failure. Sutton and Barto go on to found modern **reinforcement learning** (Turing Award 2024). |
| 1989 | David Montana & Lawrence Davis | Train the weights of a feed-forward neural network with a genetic algorithm instead of backpropagation, one of the first demonstrations of **neuroevolution**. |
| 1991 | Alexis Wieland | *Evolving neural network controllers for unstable systems*: evolved networks balance one and two poles, setting up the benchmark neuroevolution research used for the next 20 years. |
| 1996 / 2001 | Nikolaus Hansen & Andreas Ostermeier | **CMA-ES** (Covariance Matrix Adaptation): instead of one step size, learn the whole *shape* of the search cloud from the steps that worked, so the cloud stretches along valleys. The 2001 journal paper is the standard reference. It becomes the default choice for hard black-box optimisation. |
| 2002 | Kenneth Stanley & Risto Miikkulainen | **NEAT** evolves the network's *wiring* (which neurons exist and how they connect) as well as its weights, starting small and growing. |
| 2005 | Julian Togelius & Simon Lucas | *Evolving controllers for simulated car racing*: of five controller designs for a simulated car, only a neural network fed by sensors on the car learned to drive well. It is an early ancestor of this repository's racing example, and simulated-car racing competitions followed. |
| 2008 | Raymond Ros & Nikolaus Hansen | **Separable CMA-ES**: keep only the diagonal of the covariance matrix. It needs $D$ numbers instead of $D \times D$, so it scales to the hundreds of weights of a neural network. That is `SepCMAES` in `es.py` and the racing car's trainer. |
| 2010 | Dimo Brockhoff, Anne Auger, Nikolaus Hansen et al. | **Mirrored sampling**: test each random change together with its exact opposite, which makes the comparison less of a lucky draw. |
| 2017 | Tim Salimans, Jonathan Ho, Xi Chen, Szymon Sidor & Ilya Sutskever (OpenAI) | *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*. ES matched reinforcement learning on Atari games and simulated robots, and because each copy only reports one number, it spreads over many computers. With 1,440 CPU cores on 80 machines it taught a 3D humanoid to walk in **10 minutes**. |
| 2017 | Felipe Petroski Such, Jeff Clune et al. (Uber AI Labs) | *Deep Neuroevolution*: a plain genetic algorithm trains networks with **over 4 million weights** to play Atari games, competitively with gradient-based reinforcement learning. |

---

## Two families, one goal

```mermaid
flowchart TB
    Q{"What do you get<br/>back from a try?"}
    Q -->|"the right answer<br/>for every example"| G["GRADIENT LEARNING<br/>backpropagation<br/>lessons 01-06c"]
    Q -->|"one score for<br/>a whole run"| S["SCORE-ONLY LEARNING"]
    S --> ES["EVOLUTION<br/>try noisy copies, keep the best<br/>this lesson"]
    S --> RL["REINFORCEMENT LEARNING<br/>estimate which actions led<br/>to reward (Q-learning, policy gradients)"]
    G --> P1["image and language models"]
    ES --> P2["controllers, robot gaits,<br/>racing cars, design shapes"]
    RL --> P3["game players, robot control,<br/>fine-tuning chatbots"]
```

Gradient learning is far more efficient **when you have labels**, because one
backward pass gives the exact direction for every weight. That is why it won
for images and language, the main path of this repository.

Evolution wins on the problems gradient learning can't touch:

- **No labels, only a score.** The score can come from a wind tunnel, a race
  timer or a physics simulator. Evolution doesn't need to know how it was made.
- **On/off controls and hard walls.** A car that crashes gets an instant
  "game over". The score jumps rather than slopes, so there is no useful
  gradient, but there is still a ranking.
- **Massive parallelism.** Every candidate is scored independently and reports
  a single number. Forty-eight racing cars, or 1,440 CPU cores, can all run at
  once.

Reinforcement learning, the other branch in the diagram, tries to work out
*which* actions during a run earned the reward. It is more sample-efficient
than evolution on many problems, but harder to get right. This repository
doesn't cover it yet (see the side quests in
[LEARNING_PLAN.md](../../LEARNING_PLAN.md#possible-side-quests-after-the-main-path)).

---

## Why it matters

- **It's the oldest way to learn.** Biological evolution designed brains long
  before brains learned anything, using only "did it survive?" as the score.
- **It's honest about what's measured.** Because ES only uses the *ranking*,
  you can score with the thing you actually care about (did the car finish?
  how fast?) instead of a hand-tuned formula.
- **It's alive and well.** CMA-ES tunes engineering designs and the settings of
  other machine-learning systems. Neuroevolution trains game and robot
  controllers, and the 2017 papers showed it scales to deep networks.

**Next:** [HOW_IT_WORKS.md](HOW_IT_WORKS.md) builds all three strategies step
by step and follows one real generation of sep-CMA-ES number by number.
