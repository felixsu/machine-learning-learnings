# History: How Machines Learned to See Shapes (1959–2012)

In [Lesson 04](../../04-handwritten-digits-1998/docs/HISTORY.md), Yann LeCun's
team at Bell Labs showed that backpropagation could read handwritten digits —
but a plain fully connected network treated a `28 × 28` picture as a flat bag of
`784` unrelated numbers. Scramble the pixels in the same random order for every
image, and a plain MLP gets the **exact same accuracy**!

Real vision doesn't work like that. Nearby pixels form **edges**, edges combine
into **strokes and corners**, and a vertical line is still a vertical line
whether it sits three pixels to the left or three pixels to the right. The idea
of wiring that geometry straight into a neural network took **fifty years** —
starting inside a neuroscience lab at Johns Hopkins.

```mermaid
flowchart LR
    H["1959–1962<br/>Hubel & Wiesel<br/>simple & complex<br/>cortex cells"] --> F["1980<br/>Fukushima<br/>Neocognitron<br/>layered maps"]
    F --> L1["1989<br/>LeCun (Bell Labs)<br/>LeNet-1<br/>backprop + conv"]
    L1 --> L5["1998<br/>LeCun et al.<br/>LeNet-5<br/>reading bank cheques"]
    L5 --> A["2012<br/>AlexNet<br/>GPUs + ReLU<br/>ImageNet boom"]
```

---

## 1959–1962: Edges in a cat's visual cortex

In 1958, neurophysiologists **David Hubel** and **Torsten Wiesel** were trying
to discover what made single neurons in a cat's primary visual cortex (area V1)
fire. For hours they projected bright and dark dots onto a screen in front of
the anaesthetised cat — and the neuron barely reacted.

Then, while sliding a glass microscope slide into the projector, the **faint
straight shadow of the slide's edge** swept across the screen — and the
oscilloscope speaker erupted like a machine gun.

Over the next three years (work that won the **1981 Nobel Prize in Physiology
or Medicine**), Hubel and Wiesel mapped out a remarkable hierarchy in biological
vision:

1. **Local receptive fields:** each visual neuron looks only at a **tiny patch**
   of the visual field, not the whole scene at once.
2. **Simple cells:** fire strongly only for a **bar or edge at one specific
   angle** (horizontal, vertical, or diagonal) at a specific spot.
3. **Complex cells:** pool the outputs of several nearby simple cells tuned to
   the same angle — so they fire for a vertical edge **even when it shifts
   slightly**!
4. **Hierarchy:** higher visual areas combine simple edges into corners, curves,
   and eventually whole objects.

Without knowing it, Hubel and Wiesel had sketched the blueprint of every modern
Convolutional Neural Network: **local filters** (simple cells), **pooling for
shift tolerance** (complex cells), and **stacked layers**.

---

## 1980: Kunihiko Fukushima's Neocognitron

In 1980, Japanese computer scientist **Kunihiko Fukushima** at NHK Broadcasting
Science Research Laboratories built the first neural network explicitly modeled
on Hubel & Wiesel's discovery: the **Neocognitron**.

Its layers alternated between two cell types:
- **S-cells** (*simple cells*): small local feature detectors tiled across the
  image with **shared weights** — what we now call a **convolutional layer**.
- **C-cells** (*complex cells*): local averaging/pooling units that tolerated
  small shifts and distortions — what we now call a **pooling layer**.

The Neocognitron could recognise hand-drawn characters even when shifted or
slightly warped. What it *didn't* have in 1980 was **backpropagation** (which
wouldn't become famous until Rumelhart, Hinton & Williams's 1986 paper from
[Lesson 02](../../02-multilayer-backprop-1986/docs/HISTORY.md)). Fukushima had
to train it layer-by-layer with unsupervised heuristics or hand-picked patterns,
which limited how accurately it could scale.

---

## 1989–1998: Yann LeCun's LeNet at Bell Labs

When **Yann LeCun** joined Bell Labs in 1988 to read handwritten US Postal
Service zip codes, he put the two missing pieces together: **Fukushima's shared
sliding filters** + **Lesson 02's backpropagation**.

The trick was deceptively simple: if the *same* `5 × 5` weight patch is applied
at every `(row, col)` position in the image, then during backpropagation its
gradient is simply the **sum** of the gradients from every position! Instead of
learning `79,510` fragile pixel weights, the network could learn a handful of
universal stroke detectors using **an order of magnitude fewer parameters** —
reducing both overfitting and memory.

- **1989 (LeNet-1):** A 4-layer convolutional network trained end-to-end with
  backprop on handwritten zip-code digits (`16 × 16` pixels) ran on a DSP chip
  in real time at Bell Labs.
- **1998 (LeNet-5):** Published in the landmark paper *"Gradient-Based Learning
  Applied to Document Recognition"* (LeCun, Bottou, Bengio & Haffner, 1998) —
  the exact same paper that introduced MNIST. LeNet-5 stacked two `5 × 5`
  convolutional + pooling stages (`6` filters, then `16` filters) followed by
  fully connected layers, reaching **>99% accuracy** on MNIST.

LeNet-5 wasn't just an academic curiosity: NCR deployed it in cheque-reading
machines across US banks, where by the late 1990s it was reading an estimated
**10% to 20% of all handwritten cheques in the United States**.

---

## 1998–2012: The quiet decade, ReLU, and AlexNet

Despite LeNet-5's success on `28 × 28` grayscale digits, convolutional networks
mostly sat in the shadows during the 2000s. On full-colour megapixel photos
(like `224 × 224 × 3`), training a deep CNN on 2000s CPUs took weeks, and
deep stacks of `sigmoid` or `tanh` activations suffered from **vanishing
gradients** (the flat-tail saturation problem we saw in Lessons 02 and 03).
Most computer-vision researchers switched to hand-engineered features like SIFT
and HOG paired with Support Vector Machines.

Three ingredients converged in **2012**:

1. **Big labelled data:** Fei-Fei Li's **ImageNet** dataset provided 1.2 million
   labelled colour photos across 1,000 categories.
2. **GPUs:** Graphics cards designed for 3D video games turned out to be
   monstrously fast at `im2col` matrix multiplications (`cols @ W_col`).
3. **ReLU (`max(0, z)`):** Replacing saturating sigmoids with the simple
   half-rectifier `max(0, z)` (popularised by Nair & Hinton in 2010 and Glorot
   et al. in 2011) kept gradient slope equal to `1` for every active neuron,
   training **6× faster** than `tanh`.

In September 2012, **Alex Krizhevsky**, **Ilya Sutskever**, and **Geoffrey
Hinton** entered **AlexNet** — an 8-layer CNN trained on two consumer gaming
GPUs — into the ImageNet competition. It slashed the top-5 error rate from
`26.2%` down to **`15.3%`**, beating every hand-engineered vision system by
more than 10 percentage points.

Within three years, virtually the entire field of computer vision — medical
imaging, self-driving perception, face detection, satellite analysis — switched
to convolutional networks, launching the modern **deep learning** era.

---

## Timeline

| Year | Milestone | Core idea added |
|------|-----------|-----------------|
| **1959–62** | Hubel & Wiesel (Johns Hopkins) | Local receptive fields, oriented edge detectors (simple cells), shift-tolerant pooling (complex cells) |
| **1980** | Fukushima's Neocognitron | First layered neural network with shared sliding filters and pooling |
| **1989** | LeCun's LeNet-1 (Bell Labs) | Trained shared convolutional filters end-to-end with backpropagation |
| **1998** | LeNet-5 & MNIST | Commercial-grade digit reading (`6 → 16` conv hierarchy) on bank cheques |
| **2010–11** | ReLU (`max(0, z)`) | Non-saturating activation that eliminates flat-sigmoid slowdowns in deep nets |
| **2012** | AlexNet (ImageNet) | Deep CNN + ReLU + GPUs proves learned features beat hand-crafted vision rules |

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) walks through convolution, ReLU,
max-pooling, `im2col`, and backpropagation line by line with real numbers from
[`cnn.py`](../cnn.py).
