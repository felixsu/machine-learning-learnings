# How Humans Invented Machine Learning: The Early Story

Before machine learning, the only way to make a computer do something was to
**write down every rule yourself**. If you wanted a program to recognise a
letter "A", you had to describe what an "A" looks like in exact steps. That is
very hard, and for most real-world things (faces, voices, handwriting) nobody
knows how to write the rules.

The breakthrough idea was:

> **Don't give the machine the rules. Give it examples, and let it find the
> rules itself.**

This page tells the story of how that idea was born. It came from people trying
to copy **how the brain works**.

---

## Timeline

```mermaid
timeline
    title From a model of one neuron to deep learning
    section Foundations
        1936 : Fisher publishes the Iris dataset
        1943 : McCulloch and Pitts model a neuron (it cannot learn)
        1949 : Hebb says the brain learns by strengthening connections
        1950 : Turing asks "Can machines think?"
    section The perceptron era
        1956 : Dartmouth workshop names the field Artificial Intelligence
        1958 : Rosenblatt's Perceptron learns from its mistakes
        1959 : Samuel coins the term "machine learning"
        1960 : Mark I Perceptron hardware and Widrow-Hoff ADALINE
        1962 : Convergence theorem proves it always finds a line if one exists
    section Winter and revival
        1969 : Minsky and Papert show it cannot learn XOR
        1970s : First AI winter
        1986 : Backpropagation trains multi-layer networks
        2012 onwards : Deep learning era
```

The table below has the details:

| Year | Who | What happened |
|------|-----|---------------|
| 1936 | Ronald Fisher | Publishes the **Iris flower dataset** (measured by botanist Edgar Anderson) for a statistics paper. It is still used to teach ML today, including in this project. |
| 1943 | Warren McCulloch & Walter Pitts | Describe the first **mathematical model of a neuron**: it adds up its inputs and "fires" if the total passes a threshold. Networks of these could compute logic. But **it could not learn**: a human had to set every connection by hand. |
| 1949 | Donald Hebb | In *The Organization of Behavior* he suggests that the brain **learns by strengthening connections** between neurons that are active together. This is often summarised as "neurons that fire together, wire together". |
| 1950 | Alan Turing | *Computing Machinery and Intelligence* asks "Can machines think?" and suggests building a "child machine" that **learns** instead of being fully programmed. |
| 1956 | McCarthy, Minsky, Shannon, Rochester | The **Dartmouth workshop**. The term **"Artificial Intelligence"** comes from its 1955 proposal. |
| 1957–58 | **Frank Rosenblatt** | Invents the **Perceptron** at the Cornell Aeronautical Laboratory. It is the McCulloch-Pitts neuron **plus a learning rule**: when it makes a mistake, it adjusts its connection strengths (weights) by itself. First simulated on an IBM 704 computer. |
| 1959 | Arthur Samuel | Coins the term **"machine learning"** while building a checkers program that improved by playing against itself. |
| 1960 | Rosenblatt | The **Mark I Perceptron** hardware is demonstrated: a 20×20 grid of 400 light sensors acted as an "eye", and the weights were real **potentiometers turned by electric motors**. It learned to recognise simple shapes and letters. |
| 1960 | Bernard Widrow & Ted Hoff | **ADALINE**, a close cousin of the perceptron with a smoother learning rule (the ancestor of today's gradient descent). |
| 1962 | Albert Novikoff (and Rosenblatt) | Prove the **Perceptron Convergence Theorem**: if a straight line *can* separate the two classes, the perceptron is **guaranteed** to find one in a limited number of steps. |
| 1969 | Marvin Minsky & Seymour Papert | Their book ***Perceptrons*** proves that a single-layer perceptron **cannot learn XOR**, or any problem that a straight line can't split. Enthusiasm and funding collapse. |
| 1970s | | The **first "AI winter"**: research on neural networks almost stops. (Rosenblatt died in a boating accident in 1971.) |
| 1986 | Rumelhart, Hinton & Williams | Popularise **backpropagation**, a way to train **multi-layer** perceptrons. Hidden layers solve XOR, and neural networks come back. |
| 2012 → today | | **Deep learning**: networks with many layers, lots of data and fast GPUs. ChatGPT, Claude, image recognition and self-driving research all descend from Rosenblatt's perceptron. |

---

## The hype of 1958

On 8 July 1958, the US Navy (which funded Rosenblatt) held a press
conference. The next day *The New York Times* reported that the Navy expected
the perceptron to eventually "walk, talk, see, write, reproduce itself and be
conscious of its existence".

At the time, the real machine could learn to tell left from right after about 50
examples. The gap between the hype and reality was huge. That gap is part of
why the 1969 criticism hit so hard. (Sound familiar?)

---

## Why the perceptron was such a big deal

Before Rosenblatt, a "neuron model" was a fixed circuit. A human chose every
weight.

The perceptron added one small but revolutionary thing:

```
if the answer is wrong:
    nudge each weight a little in the direction that would have made it right
```

That is **learning from mistakes**. It is the same core idea that, scaled up
billions of times, trains modern AI systems.

How the ideas built on each other:

```mermaid
flowchart TD
    MP["1943 McCulloch and Pitts<br/>a neuron as a math formula<br/>(weights set by hand)"] --> P
    HEBB["1949 Hebb<br/>learning = changing<br/>connection strengths"] --> P
    P["1958 Rosenblatt's Perceptron<br/>neuron + automatic learning rule"] --> LIMIT
    LIMIT["1969 Minsky and Papert<br/>one perceptron = one straight line<br/>so it cannot learn XOR"] --> WINTER["1970s AI winter"]
    WINTER --> BP["1986 Backpropagation<br/>train many layers of<br/>perceptron-like neurons"]
    BP --> DL["2012 onwards: Deep learning<br/>image recognition, ChatGPT, Claude"]
```

---

## Why it "failed", and why it didn't really

Minsky and Papert were mathematically correct. A **single** perceptron can only
draw **one straight line** (or a flat plane in higher dimensions). Some problems,
like XOR, need more than one line.

What they didn't stress enough: **stack perceptrons in layers** and the network
*can* draw curved and complex boundaries. The missing piece was a way to
**train** the hidden layers. Backpropagation provided that in the 1980s.

So the perceptron is the **single brick** that every modern neural network is
built from. Run `python3 logic_gates.py` to watch the XOR failure for yourself.

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains the algorithm step by step.
