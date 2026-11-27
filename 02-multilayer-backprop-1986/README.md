# 02 — Multi-Layer Networks & Backpropagation (1986): Solving XOR

[Lesson 01](../01-perceptron-1958/README.md) ended with a failure. A single
perceptron can only draw one straight line, so it can't learn XOR. That
limitation, proven in 1969, froze neural network research for over a decade.

In 1986, **Rumelhart, Hinton and Williams** showed how to train networks with
**hidden layers** using **backpropagation**. The network sends the blame for
each mistake backwards through every connection. This is still how almost
every AI model learns today, ChatGPT and Claude included.

This sub-project builds a multi-layer network **from scratch in plain Python**,
watches it learn XOR, and looks inside to see what its hidden neurons taught
themselves.

## Project structure

```txt
02-multilayer-backprop-1986/
├── README.md               ← you are here
├── mlp.py                  ← the network: sigmoid, forward pass, backpropagation
├── hand_built_xor.py       ← step 1: XOR from 3 neurons with hand-picked weights
├── train_xor.py            ← step 2: the network LEARNS XOR by itself
├── train_circle.py         ← step 3: learn a curved boundary (inside/outside a circle)
├── plot_hidden_lines.py    ← step 4: draw every hidden neuron as a line (terminal + SVG)
├── make_circle_data.py     ← script that generated data/circle.csv
├── data/
│   ├── xor.csv             ← XOR truth table (same as lesson 01)
│   └── circle.csv          ← 300 points, labelled inside (1) or outside (0) a circle
└── docs/
    ├── HISTORY.md          ← the AI winter, and how backprop brought neural networks back
    ├── HOW_IT_WORKS.md     ← layers, sigmoid, loss, gradient descent, backprop, step by step
    └── images/             ← SVG pictures made by plot_hidden_lines.py
```

## Requirements

Just **Python 3**, with no installs. Every multiplication in the learning
algorithm is visible in `mlp.py`.

## Quick start

```bash
cd 02-multilayer-backprop-1986

python3 hand_built_xor.py          # layers CAN do XOR, if a human picks the weights
python3 train_xor.py               # ...and backprop finds weights by itself
python3 train_xor.py --trace       # every number in the first learning step
python3 train_circle.py            # a curved boundary no straight line can make
python3 plot_hidden_lines.py       # see each hidden neuron as a straight line
```

More experiments:

```bash
python3 train_xor.py --seed 2      # different random start, different solution
python3 train_xor.py --seed 3      # this one gets stuck (local minimum)
python3 train_xor.py --survey      # 50 random starts for 2, 3 and 4 hidden neurons (~15 s)
python3 train_circle.py --hidden 3 # fewer neurons, more angular boundary
```

## What you'll see

**`train_xor.py`**
- **Part A:** a single smooth neuron gives up and outputs about 0.5 for every input (50% accuracy).
- **Part B:** the network with 2 hidden neurons drives the loss from 0.14 to 0.0001 and gets all four inputs right.
- **Part C:** looks inside. With the default seed, the hidden neurons taught themselves "x2 AND NOT x1" and "x1 AND NOT x2", and the output combines them with OR. Nobody told them to.

**`train_circle.py`**
- The single neuron scores **38%**, worse than always guessing "outside" (55%).
- The network scores **97%** on test points it never saw. Its only mistakes are points sitting right on the circle's edge.
- The terminal plot shows the round region it learned:

```txt
        |o        o         ..::::::::::....  o    o                 |
        |        ooo    oo::X####X##XX##XX#####X####X.   oo      o   |
        |         o  .:####X#####X########X#########XX##X   ooo      |
        |  o      .####X#######X####X###X#######X###X####:           |
        |  o    o .##########X######X######XX#X#######XXX#:.  o  o   |
        |     o    o .X#########X#XX#########X####X#X##X.      o     |
        |  o            ..:#X#X###X####X###XX##XX##X:.   o    o      |
        |  ooo     o     o         ......o.o..        o         o    |
```

**`plot_hidden_lines.py`**: with only 2 inputs, every hidden neuron is a
straight line on the plane. This draws all six lines of the circle network and
shows how they fence off the circle together:

![The six hidden lines of the circle network](docs/images/circle_all_lines.svg)

## Reading order

1. [docs/HISTORY.md](docs/HISTORY.md): why it took 17 years to get from the
   1969 critique to the 1986 breakthrough.
2. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): the four ideas (layers,
   sigmoid, loss, gradient descent) and how backprop combines them, with a
   worked example of one real step.
3. [mlp.py](mlp.py): the code. `train_step()` is the whole algorithm in about 25 lines.
4. Run the experiments, then try the exercises at the end of `HOW_IT_WORKS.md`.

## The whole algorithm in 5 lines

```
forward:   h = sigmoid(w_hidden · x + b_hidden)           out = sigmoid(w_out · h + b_out)
blame:     delta_out = (out − target) × out × (1 − out)
pass back: delta_h[j] = delta_out × w_out[j] × h[j] × (1 − h[j])
update:    w_out[j]    −= lr × delta_out  × h[j]
           w_h[j][i]   −= lr × delta_h[j] × x[i]
```

## Next lesson

[03: Multi-class networks, softmax & mini-batches (1987–1990)](../03-multiclass-softmax-1989/README.md): all three Iris species at once, softmax probabilities, cross-entropy blame, mini-batches, and rewriting loops as fast matrices.
