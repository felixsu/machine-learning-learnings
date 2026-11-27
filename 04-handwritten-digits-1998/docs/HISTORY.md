# From Zip Codes to "Hello, World": MNIST (1989–1998)

[Lesson 02](../../02-multilayer-backprop-1986/docs/HISTORY.md) brought neural
networks back to life in 1986, and
[Lesson 03](../../03-multiclass-softmax-1989/docs/HISTORY.md) added softmax
probabilities, cross-entropy loss and mini-batches so multi-class networks could
train reliably.

Sceptics asked a fair question: **does any of this work on messy, real-world
data at industrial scale?**

Handwritten digits gave the first undeniable "yes".

---

## Every envelope had five numbers a machine couldn't read

In the late 1980s the **US Postal Service** sorted hundreds of millions of
pieces of mail every day. Printed addresses could be read with rigid template
matching, but **handwritten zip codes** broke every hand-coded rule:

- No two people write a `4` or a `7` the same way (open top vs closed top,
  crossed crossbar vs plain).
- Pens leave thick ink, faint pencil, smudges or broken strokes.
- Digits slant left, slant right, sit high, or crowd the next digit.

At **AT&T Bell Labs** in Holmdel, New Jersey, a young French researcher named
**Yann LeCun** (who had worked on backpropagation during his PhD in Paris and
postdoc with Geoffrey Hinton in Toronto) joined **Larry Jackel's** Adaptive
Systems Research Department.

In **1989**, LeCun, Bernhard Boser, John Denker, Donnie Henderson, Richard
Howard, Wayne Hubbard and Larry Jackel trained a backpropagation network
directly on **raw pixel images** of handwritten zip code digits cut from real US
mail in Buffalo, New York. Instead of humans inventing "loop rules" and
"corner rules", the network learned its own features straight from pixels.

> By the late 1990s, descendants of Bell Labs' neural digit readers were
> processing **10% to 20% of all bank cheques written in the United States**.

---

## Timeline

```mermaid
timeline
    title From postal zip codes to the MNIST benchmark
    section Proof in the real world
        1986 : Rumelhart, Hinton and Williams popularise backpropagation
        1989 : LeCun's team at Bell Labs reads handwritten USPS zip codes from pixels
    section The benchmark trap
        1992 : NIST releases handwritten digit databases — train = Census staff, test = high schoolers
        1994 : Researchers realise the train/test split is unfair and incomparable across labs
    section A shared yardstick
        1998 : LeCun, Cortes and Burges publish MNIST (60k train + 10k test, evenly mixed)
        1998 : "Gradient-Based Learning Applied to Document Recognition" compares linear, MLP, SVM and LeNet
    section Legacy
        2006 : Hinton's deep belief nets & autoencoders tested on MNIST first
        2012 : Deep learning boom; MNIST becomes every student's first dataset
```

| Year | Who | What happened |
|------|-----|---------------|
| 1989 | **Yann LeCun** et al. (Bell Labs) | *"Backpropagation Applied to Handwritten Zip Code Recognition"*: ~9,300 real postal digits trained end-to-end from pixel brightnesses, proving backprop works outside toy labs. |
| 1990–92 | **NIST** (US National Institute of Standards and Technology) | Collects massive public handwriting sets so teams can compete fairly — **Special Database 3** (training) and **Special Database 1** (test). |
| 1992 | NIST competition teams | Shocking result: models that scored ~99% on validation suddenly dropped badly on the official test set. Why? **SD-3 was written by paid US Census Bureau employees; SD-1 was written by high-school students** who wrote much messier digits (including joke shapes!). |
| 1994–98 | **Yann LeCun, Corinna Cortes & Christopher Burges** | Mix Census workers and high-schoolers **equally** into both training (60,000) and test (10,000), size-normalise every digit to 20 × 20 and centre it by mass inside a **28 × 28** grayscale square: the **Modified NIST (MNIST)** dataset. |
| 1998 | LeCun, Bottou, Bengio & Haffner | Landmark 46-page paper comparing linear classifiers (~88–92%), multi-layer perceptrons (~95–98%), support vector machines (~98.6%), and convolutional **LeNet-5** (99.2%) on the exact same 10,000 test digits. |
| 1998–2018 | Entire ML community | MNIST becomes the universal **"drosophila" (fruit fly)** of machine learning: small enough to run on a laptop, real enough to expose bad ideas immediately. |

---

## Why NIST's mistake still teaches a golden rule

```mermaid
flowchart LR
    SD3["NIST SD-3 (Training)<br/>2,000 Census Bureau workers<br/>neat, careful handwriting"] --> SPLIT["Original NIST split:<br/>models failed on test day!"]
    SD1["NIST SD-1 (Testing)<br/>500 high-school students<br/>rushed, varied handwriting"] --> SPLIT
    SD3 --> MIX["Shuffle writers from BOTH groups<br/>(keep different writers in train vs test)"]
    SD1 --> MIX
    MIX --> TR["MNIST Train: 60,000 digits<br/>(250 writers)"]
    MIX --> TE["MNIST Test: 10,000 digits<br/>(250 DIFFERENT writers)"]
```

Two rules of modern machine learning come straight out of the NIST story:

1. **Train and test data must come from the same distribution.** If you train
   only on neat handwriting, your test accuracy on messy handwriting will crash.
2. **Test writers must never appear in the training set.** MNIST made sure the
   250 people whose digits appear in the 10,000-image test set had **zero**
   digits in the 60,000-image training set — so a model cannot win by memorising
   one person's handwriting quirks.

---

## Why a shared benchmark mattered

Before MNIST, almost every lab tested its algorithm on private data. If Paper A
reported 96% on French postal digits and Paper B reported 98% on German bank
digits, nobody knew which algorithm was actually better.

MNIST fixed the inputs (`60,000 × 28 × 28`), fixed the test set (`10,000 × 28 × 28`),
and published a **public leaderboard**. Every major family of algorithms — linear
models, k-nearest neighbours, decision trees, SVMs (invented with Corinna Cortes
and Vladimir Vapnik at the same Bell Labs corridor!), multi-layer perceptrons,
and convolutional networks — had to prove itself on the exact same 10,000 images.

In this lesson you will climb the first two rungs of that 1998 leaderboard
yourself:
- **Linear classifier (no hidden layer):** **92.50%** (`750` errors)
- **Multi-layer network (100 hidden neurons):** **97.87%** (`213` errors)

And at the end you will see the exact weakness (`predict_my_digit.py --no-center`)
that pushed LeCun to invent **Convolutional Neural Networks** in [Lesson 05](../../LEARNING_PLAN.md).

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains every piece of `network.py` step by step.
