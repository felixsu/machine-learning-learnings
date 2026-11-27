# How Neural Networks Came Back: Backpropagation (1986)

[Lesson 01](../../01-perceptron-1958/docs/HISTORY.md) ended in 1969 with bad
news. Minsky and Papert proved that a single perceptron can only draw **one
straight line**, so it can't even learn XOR. Funding for neural networks
dried up, and the field went quiet for more than a decade.

This page tells how it came back.

---

## Everyone knew layers were the answer

People already knew that **several layers** of neurons could compute XOR or
almost anything else. You can wire one by hand (`python3 hand_built_xor.py`).
Minsky and Papert knew it too.

The problem was **learning**. Rosenblatt's rule says "if the output is wrong,
nudge the weights". That works for the output neuron, because we know what it
should have said. But a **hidden** neuron sits in the middle. Nobody tells us
what *it* should have output, so we can't tell whether it was "wrong".

This puzzle is called the **credit assignment problem**: when the network makes
a mistake, *which* of the hidden weights deserve the blame, and how much?

Minsky and Papert doubted that a learning rule for multi-layer networks would
ever be found. In their book they called it an open research problem, but their
intuition was pessimistic. It took about 17 years to prove them wrong.

---

## Timeline

```mermaid
timeline
    title From the AI winter to the backpropagation revival
    section Ingredients
        1960 : Widrow and Hoff train ADALINE with gradient descent (one neuron)
        1969 : Minsky and Papert show the single-layer limit
        1970 : Linnainmaa invents reverse-mode automatic differentiation
        1974 : Werbos describes backpropagation for neural networks (largely ignored)
    section Revival
        1982 : Hopfield networks make neural networks exciting again
        1986 : Rumelhart, Hinton and Williams publish backpropagation in Nature
        1987 : NETtalk learns to pronounce English text
    section Consequences
        1989 : Universal approximation theorem
        1989 : LeCun reads handwritten zip codes with backprop
        2018 : Turing Award for Hinton, LeCun and Bengio
        2024 : Nobel Prize in Physics for Hopfield and Hinton
```

| Year | Who | What happened |
|------|-----|---------------|
| 1960 | Bernard Widrow & Ted Hoff | **ADALINE** learns with a *continuous* error ("how wrong") instead of right/wrong, and corrects weights by **gradient descent**. One neuron only, but it's half of the recipe. |
| 1969 | Marvin Minsky & Seymour Papert | *Perceptrons* proves the single-layer limits. Neural network research collapses into the **first AI winter**. |
| 1970 | Seppo Linnainmaa | In his master's thesis in Finland, he describes **reverse-mode automatic differentiation**: an efficient way to compute how every input of a long calculation affects its output. This is the mathematical engine of backprop, though he didn't apply it to neural networks. |
| 1974 | Paul Werbos | His Harvard PhD thesis proposes training multi-layer neural networks this way. Almost nobody noticed. |
| 1982 | John Hopfield | A physicist shows that networks of neurons can store memories (**Hopfield networks**). Neural networks became respectable again. |
| 1986 | **David Rumelhart, Geoffrey Hinton & Ronald Williams** | *"Learning representations by back-propagating errors"* in **Nature**. They showed clearly that backprop works, and that **hidden neurons invent useful features on their own**. The same year, the *Parallel Distributed Processing* books spread the idea widely. |
| 1987 | Terry Sejnowski & Charles Rosenberg | **NETtalk**, a backprop network, learns to read English text aloud. Recordings of it "babbling" and then improving became famous. |
| 1989 | George Cybenko; Kurt Hornik et al. | The **universal approximation theorem**: one hidden layer with enough neurons can approximate *any* continuous function. |
| 1989 | John S. Bridle; Yann LeCun et al. | Bridle introduces **softmax** for multi-class probabilities ([lesson 03](../../03-multiclass-softmax-1989/docs/HISTORY.md)), and LeCun's team reads **handwritten zip codes** for the US Postal Service ([lesson 04](../../04-handwritten-digits-1998/docs/HISTORY.md) and [lesson 05](../../LEARNING_PLAN.md)). |
| 1990s | | Networks with *many* layers are still hard to train (the "vanishing gradient" problem), and other methods become more popular. The full deep learning boom waits until 2012. |
| 2018 | Hinton, LeCun & Bengio | **Turing Award**, often called the Nobel Prize of computing, "for conceptual and engineering breakthroughs that have made deep neural networks a critical component of computing". |
| 2024 | John Hopfield & Geoffrey Hinton | **Nobel Prize in Physics** for foundational discoveries that enable machine learning with artificial neural networks. |

---

## The three ideas that had to come together

```mermaid
flowchart LR
    A["LAYERS<br/>(known since the 1940s)<br/>hidden neurons can<br/>represent XOR"] --> D
    B["SMOOTH NEURONS<br/>(sigmoid instead of step)<br/>we can measure<br/>HOW wrong, not just IF"] --> D
    C["GRADIENT DESCENT +<br/>CHAIN RULE<br/>(Widrow-Hoff 1960,<br/>Linnainmaa 1970)"] --> D
    D["BACKPROPAGATION<br/>(Werbos 1974,<br/>Rumelhart, Hinton and<br/>Williams 1986)"] --> E["Multi-layer networks<br/>that LEARN"]
```

1. **Layers.** Each hidden neuron draws one line, and the output combines them.
   This was never the problem.
2. **A smooth neuron.** Rosenblatt's step function jumps from 0 to 1. A tiny
   change to a weight usually changes *nothing*, so there's no signal to learn
   from. The S-shaped **sigmoid** changes smoothly, so every small weight change
   has a small, measurable effect on the error.
3. **Passing blame backwards.** Using the chain rule from school calculus, the
   error at the output can be split up and sent **backwards** through the
   network. Each weight learns exactly how much it contributed. That's
   backpropagation.

---

## Why 1986 and not 1974?

Werbos had the method 12 years earlier. Several things changed by 1986:

- **Computers got faster.** Training even a tiny network means millions of
  multiplications. Workstations in the 1980s made experiments practical.
- **A clear demonstration.** Rumelhart, Hinton and Williams didn't just give the
  math. They showed networks solving problems (XOR, family trees, symmetry
  detection) and **looked inside** to show the hidden neurons had learned
  meaningful features. You'll do the same in `train_xor.py` part C.
- **A community ready for it.** The "connectionist" movement (the PDP group) had
  an audience waiting for a learning rule.

---

## What it led to

Backpropagation is still **the** way neural networks learn today. The network
that reads your handwriting, recognises your face or writes text like ChatGPT
or Claude is trained by the same idea you'll run in this lesson. Today's
networks have more layers, better activation functions and much more data, but
the algorithm is the same.

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains the algorithm step by step.
