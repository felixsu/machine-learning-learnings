# 01 — The Perceptron (1958): The First Machine That Learned

Before the late 1950s, a computer could only follow rules that a human wrote
down. In 1958, psychologist **Frank Rosenblatt** built the **Perceptron**, a
simple model of a brain neuron that **learned the rules by itself from
examples**. Every modern AI system, including ChatGPT and Claude, is built from
millions or billions of descendants of this one idea.

This sub-project rebuilds the perceptron **from scratch in plain Python** (no
libraries), trains it on a real dataset, and shows both its success and its
famous failure.

## Project structure

```txt
01-perceptron-1958/
├── README.md                       ← you are here
├── perceptron.py                   ← the Perceptron itself (~60 lines of real logic)
├── train_iris.py                   ← experiment 1: learn to classify iris flowers
├── logic_gates.py                  ← experiment 2: learn AND / OR, fail at XOR
├── data/
│   ├── iris_setosa_versicolor.csv  ← 100 real flowers (Fisher's Iris dataset, 1936)
│   ├── and.csv                     ← AND truth table
│   ├── or.csv                      ← OR truth table
│   └── xor.csv                     ← XOR truth table (the "impossible" one)
└── docs/
    ├── HISTORY.md                  ← how humans got here: 1943 → 1958 → 1969 → today
    └── HOW_IT_WORKS.md             ← the algorithm explained step by step, with a hand-worked example
```

## Requirements

Just **Python 3**. No `pip install` needed: everything uses the standard library,
so you can read every line that does the "learning".

## Quick start

```bash
cd 01-perceptron-1958

# Experiment 1: tell setosa from versicolor using two measurements
python3 train_iris.py

# Try other measurements, learning rates or random seeds
python3 train_iris.py --features petal_length petal_width
python3 train_iris.py --lr 0.001 --seed 7

# Experiment 2: logic gates, and watch every learning step for AND
python3 logic_gates.py --trace
```

## What you'll see

**`train_iris.py`**: the perceptron starts with random weights and gets most
flowers wrong (about 15% test accuracy). After 2 passes over the data it makes
zero mistakes and scores **100% on 20 flowers it has never seen**. It then
draws the line it learned in your terminal:

```txt
       |                            V V V V   V V                       |
       |                   V          V V                               |
       |                 V V                                  ..........|
       |                    V                       ....................|
       |             ...................................................|
       |...............S....S.....S.....S...............................|
       |.......S.S.S.S.S.S.SS.S...S.S.....S.............................|
```

**`logic_gates.py`**: AND and OR are learned in a few epochs. XOR is **never**
learned, because no single straight line can separate its outputs. This is the
limitation that Minsky & Papert proved in 1969, which helped trigger the first
"AI winter".

## Reading order

1. [docs/HISTORY.md](docs/HISTORY.md): the story, and why it mattered.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): the math, with a worked example
   you can follow on paper.
3. [perceptron.py](perceptron.py): the code, heavily commented. It matches the docs
   line for line.
4. Run the experiments, then try the exercises at the end of `HOW_IT_WORKS.md`.

## The whole algorithm in 3 lines

```
sum        = w1*x1 + w2*x2 + ... + bias
prediction = 1 if sum >= 0 else 0
if wrong:    w_i += learning_rate * (target - prediction) * x_i
```

## Dataset credit

The Iris data comes from R. A. Fisher, *"The use of multiple measurements in
taxonomic problems"* (1936). The measurements were collected by Edgar Anderson.
Only the first two species (setosa and versicolor, 50 flowers each) are
included here — the third species (*virginica*) returns in
[Lesson 03](../03-multiclass-softmax-1989/README.md) once networks learn to
choose among multiple classes. Columns are in centimetres.

## Next lesson

[02: Multi-layer networks & backpropagation (1986)](../02-multilayer-backprop-1986/README.md): how hidden layers finally solve XOR.
