# How Attention and the Transformer Work

This guide explains everything in [`attention_numpy.py`](../attention_numpy.py),
[`gpt.py`](../gpt.py) and [`train_gpt.py`](../train_gpt.py). It builds on
[Lesson 03](../../03-multiclass-softmax-1989/docs/HOW_IT_WORKS.md) (softmax and
cross-entropy), [Lesson 06a](../../06a-recurrent-networks-1997/docs/HOW_IT_WORKS.md)
(reading *Alice* one character at a time) and
[Lesson 06b](../../06b-word-embeddings-2013/docs/HOW_IT_WORKS.md) (tokens as
learned vectors).

---

## 1. Why recurrent networks hit a wall

Lesson 06a's LSTM reached **1.6408** nats per character (2.37 bits/char) on the
unseen end of *Alice*. To get there it read every window one character at a
time, updating a single memory vector:

```mermaid
flowchart LR
    C1["'A'"] --> M1(("memory")) --> M2(("memory")) --> M3(("memory")) --> M4(("memory"))
    C2["'l'"] --> M2
    C3["'i'"] --> M3
    C4["'c'"] --> M4
    M4 --> P["predict 'e'"]
```

That design has two weaknesses:

1. **Long-range information has to survive every step in between.** In 06a's
   bracket test, the Elman RNN fell to 65.3% at a gap of 22 characters. The LSTM
   managed 22, but section 10 shows it collapsing to 35.7% (guessing) at a gap
   of 64.
2. **The steps can't run at the same time.** Character 40 waits for character 39.

A Transformer removes the memory chain entirely. Every character looks at every
earlier character **directly**, all positions at once:

```mermaid
flowchart LR
    C1["'A'"] --> P4["position of 'c'<br/>looks at all 4<br/>and predicts 'e'"]
    C2["'l'"] --> P4
    C3["'i'"] --> P4
    C4["'c'"] --> P4
```

How does it decide *how much* to look at each one? That is attention.

---

## 2. Tokens and embeddings

A Transformer reads **tokens**. Here, as in Lesson 06a, a token is one of the
71 characters in *Alice* (`'\n'` = 0, `' '` = 1, `'A'` = 25, ...). Large
language models use sub-word tokens instead (pieces like `"Wonder"` + `"land"`,
found by an algorithm called byte-pair encoding), giving tens of thousands of
tokens. The machinery is identical.

Each token ID becomes a learned vector by **looking up a row of a table**,
exactly Lesson 06b's embedding table (`nn.Embedding(71, 64)` in
[`gpt.py`](../gpt.py)). The default model turns every character into 64 numbers.

---

## 3. Self-attention, worked by hand on "the white rabbit"

Run `python3 attention_numpy.py`. It computes one attention head in plain NumPy
on a 3-word sentence with small, hand-picked numbers, so you can check every step.

**Step 1: embeddings.** Each word gets 4 features:

| Word | article | adjective | noun | always-on |
|------|--------:|----------:|-----:|----------:|
| the | 1 | 0 | 0 | 1 |
| white | 0 | 1 | 0 | 1 |
| rabbit | 0 | 0 | 1 | 1 |

**Step 2: queries, keys and values.** Every word is multiplied by three small
weight matrices (Lesson 03's `x @ W`, three times) to give three new vectors:

- a **query** $q = x W_Q$: "what am I looking for?"
- a **key** $k = x W_K$: "what do I contain?"
- a **value** $v = x W_V$: "what do I hand over if someone picks me?"

| Word | query $q$ | key $k$ | value $v$ (colour, animal) |
|------|-----------|---------|-------------------|
| the | [0, 1] | [0, 1] | [0, 0] |
| white | [0, 1] | [2, 0] | [1, 0] |
| rabbit | [2, 1] | [0, 0] | [0, 1] |

The weights were chosen so that a **noun asks for an adjective**: "rabbit"'s query
has a 2 in the slot where "white"'s key has its 2.

**Step 3: scores.** Every query is compared with every key using a dot product
(Lesson 01's weighted sum). A big dot product means "this key is what I'm
looking for". Then everything is divided by the square root of the key size
$d_k = 2$:

```math
\text{score}(i, j) = \frac{q_i \cdot k_j}{\sqrt{d_k}}
```

| query ↓ looks at key → | the | white | rabbit |
|---|---:|---:|---:|
| the | +0.7071 | −∞ | −∞ |
| white | +0.7071 | 0.0000 | −∞ |
| rabbit | +0.7071 | **+2.8284** | 0.0000 |

"rabbit" · "white" $= 2 \times 2 + 1 \times 0 = 4$, and $4 / \sqrt{2} = 2.8284$.
The −∞ cells are the **causal mask** (section 4). Dividing by $\sqrt{d_k}$ keeps
the scores from growing with the vector size, so the softmax doesn't saturate
(the same worry as Lesson 03's $1/\sqrt{n}$ scaling).

**Step 4: softmax.** Each row goes through Lesson 03's softmax, turning scores
into **attention weights** that are positive and add up to 1:

| | the | white | rabbit |
|---|---:|---:|---:|
| the | 1.0000 | 0 | 0 |
| white | 0.6698 | 0.3302 | 0 |
| rabbit | 0.1017 | **0.8482** | 0.0501 |

**Step 5: blend the values.** Each word's output is its weighted average of
the values:

```math
\text{output}_i = \sum_j \text{weight}(i, j)\, v_j
```

"rabbit" spends **84.8%** of its attention on "white", so its output is
$0.1017 \times [0, 0] + 0.8482 \times [1, 0] + 0.0501 \times [0, 1] = [0.8482, 0.0501]$.
The noun has **picked up the colour of its adjective** in a single step, however
many words lay between them.

All five steps fit in one line, the most famous formula in modern AI:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right) V
```

where $M$ is the mask. In a real model nobody picks the weights by hand:
$W_Q$, $W_K$ and $W_V$ start random and are **learned** by backpropagation, like
every weight since Lesson 02.

---

## 4. The causal mask: no peeking at the future

A language model is trained to predict the **next** character. If position 5
could look at position 6, it could simply copy the answer. So every score where
the key comes **after** the query is set to $-\infty$ before the softmax, and
$e^{-\infty} = 0$: future positions get exactly zero attention.

```mermaid
flowchart LR
    subgraph allowed ["What each word may look at"]
        T["the → the"] ~~~ W["white → the, white"] ~~~ R["rabbit → the, white, rabbit"]
    end
```

Run `python3 attention_numpy.py --no-mask` to see what goes wrong without it:
"the" now spreads its attention over words that haven't been written yet
(0.5035 on itself, 0.2483 on "white", 0.2483 on "rabbit"). During training that
would be cheating; during writing those words don't exist yet.

The mask is also what makes training **parallel**. One pass over a 64-character
window trains all 64 "predict the next character" problems at once, each seeing
only its own past.

---

## 5. Positional encoding: where is each character?

Attention compares every query with every key, but nothing in that formula says
**where** a key sits. Shuffle the words and the weights stay the same. So the
model adds a **position vector** to each token's embedding:

```math
x_t = \text{embedding}(\text{token}_t) + \text{position}(t)
```

The 2017 paper used fixed waves of different speeds (`python3 attention_numpy.py --positions`):

```math
\text{PE}(t, 2i) = \sin\!\left(\frac{t}{10000^{2i/d}}\right) \qquad
\text{PE}(t, 2i+1) = \cos\!\left(\frac{t}{10000^{2i/d}}\right)
```

| position | sin, fast | cos, fast | sin, slow | cos, slow |
|---:|---:|---:|---:|---:|
| 0 | +0.0000 | +1.0000 | +0.0000 | +1.0000 |
| 1 | +0.8415 | +0.5403 | +0.0100 | +1.0000 |
| 2 | +0.9093 | −0.4161 | +0.0200 | +0.9998 |
| 3 | +0.1411 | −0.9900 | +0.0300 | +0.9996 |

Each position gets its own pattern, like the hands of a clock moving at different
speeds. GPT instead **learns** a position table, just like the token table
(`--pos learned`, this lesson's default). Exercise 2 compares the two.

---

## 6. Many heads, and the Transformer block

**Multi-head attention.** One head computes one pattern of "who looks at whom".
The model runs several heads side by side, each with its own $W_Q, W_K, W_V$
and a smaller size: with 4 heads and $d = 64$, each head works in 16 dimensions.
One head can track the previous letter while another looks back to the start of
the word. Their outputs are joined and mixed by one more linear layer.

**The block.** Attention gathers information; a small two-layer network (the
**MLP**, Lesson 02's hidden layer, 4 times wider than $d$) then processes it at
each position. Both are wrapped the same way:

```mermaid
flowchart TB
    IN(["x: one vector per character"]) --> LN1["LayerNorm"] --> ATT["Multi-head causal<br/>self-attention"] --> ADD1(("#43;"))
    IN --> ADD1
    ADD1 --> LN2["LayerNorm"] --> MLP["MLP: Linear → GELU → Linear"] --> ADD2(("#43;"))
    ADD1 --> ADD2
    ADD2 --> OUT(["x for the next block"])
```

- The **"+"** is a *residual connection*: each block only adds a correction to
  its input. Gradients flow straight back along that sum, like the LSTM's
  conveyor belt in 06a, so even deep stacks train.
- **LayerNorm** rescales each character's vector to mean 0 and spread 1, keeping
  the numbers in a healthy range (the job Lesson 03's $1/\sqrt{n}$ did at the start).

**The whole model** stacks these blocks:

```mermaid
flowchart LR
    T["71 char IDs"] --> E["token embedding<br/>+ position"] --> B1["Block 1"] --> B2["Block 2"] --> F["LayerNorm<br/>→ Linear"] --> S["softmax over<br/>71 characters"]
```

The default model ([`gpt.py`](../gpt.py)) has 2 blocks, 4 heads per block and
$d = 64$: **112,967** weights.

---

## 7. PyTorch and autograd: Lesson 02's backprop, done for you

In Lessons 02–06b we derived and coded every gradient by hand. For a Transformer
that would mean backprop through softmax, masking, LayerNorm and residual sums,
which is a lot of careful code. **PyTorch** removes that work. You write only the
forward pass; as it runs, PyTorch records every operation. Then:

```python
loss.backward()     # walk the recorded operations in reverse, applying the chain rule
optimizer.step()    # w = w - lr * w.grad (with AdamW's adaptive step sizes)
```

`loss.backward()` is exactly Lesson 02's backpropagation: for each operation it
multiplies the incoming blame by that operation's local slope and passes it on.
Nothing is magic, and `python3 train_gpt.py --trace` checks it the way Lesson 05
checked its CNN, by nudging weights and re-measuring the loss:

```math
\frac{\partial\, \text{loss}}{\partial w} \approx \frac{\text{loss}(w + \varepsilon) - \text{loss}(w - \varepsilon)}{2 \varepsilon}, \qquad \varepsilon = 10^{-5}
```

On a tiny float64 model (1 layer, 2 heads, $d = 16$, 5,735 weights) predicting
`'Alice wa'` → `'lice was'`:

| Step | Result |
|------|--------|
| Shapes | characters (1, 8) → embeddings (1, 8, 16) → attention (1, 2, 8, 8) → logits (1, 8, 71) |
| Gradient check | all **22** weight tensors pass; largest relative error **4.62e-08** |
| One step, $w \leftarrow w - 0.5 \times \partial \text{loss} / \partial w$ | loss **5.1429 → 2.8620** |
| PyTorch head vs [`attention_numpy.single_head()`](../attention_numpy.py) | max difference **1.1e-16** |

(The check model uses bigger random starting weights, std 0.3. A real GPT starts
from std 0.02, where attention is almost perfectly even and its gradients are too
small to measure precisely by nudging.)

---

## 8. Training on *Alice*

`python3 train_gpt.py` trains the default model with **AdamW** (gradient descent
where every weight gets its own adaptive step size, a refinement of 06a's
RMSProp) on random 64-character windows, 32 windows per step, for 2,000 steps.
It took **38 seconds** on a laptop CPU (PyTorch 2.15.0, 4 threads). It is scored
on **the same 160 unseen test windows** as Lesson 06a, via
[`alice_data.py`](../alice_data.py).

![Training loss and generated text of the tiny GPT on Alice](images/alice_progression.svg)

| Step | Train loss | Test loss | Bits/char | Sample after `"Alice "` (temperature 0.75) |
|-----:|-----------:|----------:|----------:|------------------------|
| 0 | 4.2636 | 4.2624 | 6.15 | `Alice Tw.wENnNW iVHkGP-M?CiDTyxh...` |
| 250 | 2.3095 | 2.1978 | 3.17 | `Alice ppen, aling, 'a deny to...` |
| 1000 | 1.5706 | 1.6692 | 2.41 | `Alice said not fetting the wond herself...` |
| 2000 | 1.3412 | **1.5810** | **2.28** | `Alice had, as it, 'What well, so get I'll...` |

Notice the gap opening between train (1.34) and test (1.58) after about step
1,500: the model starts memorising its one book, Lesson 04's **overfitting**.

**Compared with Lesson 06a** (`python3 train_gpt.py --compare`, 2,000 steps each,
same test windows):

| Model | Weights | Test loss | Bits/char |
|-------|--------:|----------:|----------:|
| Random guessing | 0 | 4.2627 | 6.15 |
| 06a Elman RNN (hidden 64) | 13,319 | 1.8212 | 2.63 |
| 06a LSTM (hidden 64) | 39,431 | 1.6408 | 2.37 |
| GPT, 1 layer, 4 heads, $d = 48$ (LSTM-sized) | 38,183 | 1.6631 | 2.40 |
| GPT, 1 layer, 1 head, $d = 64$ | 63,175 | 1.6368 | 2.36 |
| GPT, 1 layer, 4 heads, $d = 64$ | 63,175 | 1.6251 | 2.34 |
| GPT, 2 layers, 1 head, $d = 64$ | 112,967 | **1.5551** | **2.24** |
| GPT, 2 layers, 4 heads, $d = 64$ (default) | 112,967 | 1.5810 | 2.28 |

Be honest about what this shows. **At the same size, the LSTM is slightly
better** on this little book (1.6408 vs 1.6631). The Transformer pulls ahead
when it gets more layers and weights, and with only 144 KB of text, one wide head
even beats four narrow ones. The Transformer's real advantages are elsewhere:
reaching far back (section 10), training all positions in parallel, and
improving smoothly as models and data grow (section 11).

The writing (`python3 generate.py --vs-lstm`, same prompt, temperature 0.75 and seed):

```txt
06a LSTM : Alice tood with looked at this fice, when I don't the reable to cars, and again
           for to her again to her at this lease is the mordfene coming at the with readien ...
06c GPT  : Alice to say thinkes, and this cakes went on the could be
           there day sort last that she head she could had to the fance of the righ, and house ...
```

Both have learned spelling, spaces, punctuation and Carroll's rhythm; neither
makes sense yet. That takes far more text and far bigger models.

---

## 9. Looking inside: what the heads learned

`python3 inspect_attention.py` measures every head on the unseen test text:

| Layer | Head | Looks back (average) | On itself | On the previous character |
|------:|-----:|---------------------:|----------:|--------------------------:|
| 0 | 0 | 2.3 chars | 15% | 34% |
| 0 | 1 | 2.5 chars | 13% | 26% |
| 0 | 2 | 2.6 chars | 12% | 27% |
| 0 | 3 | 1.7 chars | 15% | **48%** |
| 1 | 0 | 7.1 chars | 14% | 13% |
| 1 | 1 | **9.4 chars** | 7% | 8% |
| 1 | 2 | 7.7 chars | 10% | 11% |
| 1 | 3 | 7.9 chars | 9% | 10% |

Nobody told the heads what to do, yet they divided the work. **Layer 0 reads
locally**: all four heads mostly look at the last one or two characters, which
is what spelling needs. **Layer 1 looks further back**, 7 to 9 characters on
average, into earlier words. It works with what layer 0 already gathered,
much as Lesson 05's second convolution layer combined the edges found by the first.

![Attention weights of every head on a Wonderland sentence](images/attention_heads.svg)

In the picture each row is a character doing the looking. The diagonal stripes in
layer 0 are "look at my neighbour"; layer 1's scattered dots reach back to
earlier words. Try `python3 inspect_attention.py --layer 1 --head 1` with your
own `--prompt`.

---

## 10. The long-range bracket test

`python3 long_range_demo.py` reruns Lesson 06a's hardest memory test, on **the
same random sequences**: `(`, `[` or `{`, then a gap of random letters a–d, then
predict the matching closer. Nothing in the gap helps; only the very first
character matters.

![Bracket-matching accuracy for RNN, LSTM and Transformer, and the Transformer's attention to the opening bracket](images/long_range.svg)

| Gap | 06a Elman RNN | 06a LSTM | Transformer (1 layer, 2 heads) | Last character's attention on the opener |
|----:|--------------:|---------:|-------------------------------:|-----------------------------------------:|
| 4 | 100.0% | 100.0% | 100.0% | 94.6% |
| 22 | 65.3% | 100.0% | 100.0% | 99.9% |
| 64 | 37.7% | **35.7%** | **100.0%** | 99.9% |

At a gap of 64 even the LSTM is back to guessing (33.3%): its memory belt fades
over that distance. The Transformer doesn't carry anything across the gap. At the
last position it puts **99.9%** of its attention directly on position 0, one step
regardless of distance. That is the core advantage of attention.

---

## 11. From a 113-thousand-weight toy to ChatGPT and Claude

The model you trained and the models behind ChatGPT and Claude share the same
blueprint: token embeddings, positions, a stack of causal self-attention and MLP
blocks, and a softmax over the next token, trained with cross-entropy. What
differs is scale. A common rule of thumb puts training compute at about
$6 \times \text{weights} \times \text{tokens}$ arithmetic operations:

| | This lesson | GPT (2018) | GPT-2 (2019) | GPT-3 (2020) |
|---|---:|---:|---:|---:|
| Weights | 112,967 | ~117 million | 1.5 billion | 175 billion |
| Layers × heads | 2 × 4 | 12 × 12 | 48 × 25 | 96 × 96 |
| Training text | 1 book (130 K chars) | ~7,000 books | ~40 GB of web text | ~300 billion tokens |
| Tokens processed | 4.1 million chars | | | ~300 billion |
| Compute (6 × weights × tokens) | ~2.8 × 10¹² | | | ~3 × 10²³ |

GPT-3 used about 100 billion times more computation than your laptop just did.
Today's frontier models are larger still (their exact sizes are not published),
and an assistant like Claude also goes through further training, with example
conversations and feedback about which answers are helpful and safe
([HISTORY.md](HISTORY.md)). But every step it takes to write an answer is the
loop in [`generate.py`](../generate.py): read the context, compute a probability
for every possible next token, pick one, repeat.

---

## 12. Key terms you just learned

| Term | Meaning |
|------|---------|
| **Token** | The unit a language model reads: here one character, in large models a word piece. |
| **Self-attention** | Every position compares its query with every position's key and takes a softmax-weighted blend of their values. |
| **Query, key, value** | Three learned projections of each token: what it looks for, what it offers to be matched on, and what it hands over. |
| **Scaled dot product** | Dividing $q \cdot k$ by $\sqrt{d_k}$ so scores don't grow with vector size and saturate the softmax. |
| **Causal mask** | Setting scores for future positions to $-\infty$, so a position can only use what came before it. |
| **Positional encoding** | A vector added to each token's embedding that says where it is (fixed sine waves, or learned). |
| **Multi-head attention** | Several smaller attention heads in parallel, each free to learn a different pattern. |
| **Residual connection** | $x + f(x)$: each block adds a correction, giving gradients a straight path back. |
| **LayerNorm** | Rescaling each position's vector to mean 0 and spread 1 (then a learned scale and shift). |
| **Autograd** | PyTorch recording the forward pass and running backpropagation automatically with `loss.backward()`. |
| **GPT / decoder-only Transformer** | A causally masked Transformer trained to predict the next token: the design behind ChatGPT and Claude. |

---

## 13. Exercises

1. **Take the mask away:** run `python3 attention_numpy.py --no-mask`. "the"
   and "white" now both put only 0.5035 on "the" and spread the rest over later
   words. Why does "rabbit" (0.1017, 0.8482, 0.0501) not change at all?
2. **Fixed or learned positions?** Run
   `python3 train_gpt.py --pos sinusoidal --no-save --no-svg`. It reaches
   1.6263, against 1.5810 for learned positions. Why might positions that are
   learned from *Alice* suit *Alice* better than fixed waves?
3. **How much context does it need?** Run
   `python3 train_gpt.py --block-size 16 --no-save --no-svg`, so each character
   can only look 15 characters back. The test loss rises to 1.7689, worse than
   06a's LSTM. What kinds of patterns in *Alice* need more than 15 characters?
4. **Even longer gaps:** run `python3 long_range_demo.py --gaps 128 --gpt-only`.
   A single attention layer still scores 100.0%, with 99.8% of the last
   character's attention on the opening bracket 128 letters back. What would an
   RNN need to survive 128 steps?
5. **One head or four?** Run `python3 train_gpt.py --heads 1 --no-save --no-svg`.
   It reaches 1.5551, better than four heads. With $d = 64$, how many dimensions
   does each head get in the default model, and why might 16 be too few here?
6. **Temperature:** run `python3 generate.py --compare-temperatures`, then
   `python3 generate.py --prompt "'Off with " --temperature 0.5`. At which
   temperature do invented words start to appear?
7. **Inspect a head:** run `python3 inspect_attention.py --layer 0 --head 3`.
   This head puts 48% of its attention on the previous character. Can you see the
   diagonal stripe in its heatmap?

---

This is the final lesson. [The README](../README.md#the-whole-journey) recaps
the path from Rosenblatt's perceptron to the architecture behind today's language
models, and lists side quests to explore next.
