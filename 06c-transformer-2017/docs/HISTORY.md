# Attention Is All You Need: from Translation to ChatGPT and Claude (2014–today)

[Lesson 06a](../../06a-recurrent-networks-1997/docs/HISTORY.md) ended with the
LSTM, the network that read sequences for two decades: speech recognisers,
handwriting readers and, by 2016, Google Translate all ran on it.
[Lesson 06b](../../06b-word-embeddings-2013/docs/HISTORY.md) gave words meaningful
vectors. But two problems remained:

1. **Everything had to squeeze through one memory.** An LSTM reads a sentence one
   token at a time and carries what it knows in a single fixed-size vector. To
   use a word 50 steps back, that word has to survive 50 updates of the memory.
2. **It was slow to train.** Step 40 cannot start until step 39 is finished, so
   the work can't be spread across thousands of processors at once.

This lesson is the story of the idea that fixed both, and then turned out to be
the engine of modern AI.

---

## The bottleneck in machine translation (2014)

In **2014**, Ilya Sutskever, Oriol Vinyals and Quoc Le at Google trained one LSTM
to read an English sentence and a second LSTM to write it out in French
("sequence to sequence"). It worked remarkably well, with a catch: the reader had
to compress the **entire** sentence into one final hidden vector before the
writer saw anything. Long sentences came out garbled, because a whole sentence
doesn't fit in one small vector.

That same year, **Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio** in Montreal
proposed a fix in a paper titled *"Neural Machine Translation by Jointly Learning
to Align and Translate"*. Keep **every** hidden vector the reader produced, one
per input word, and let the writer **look back at all of them** each time it
writes a word, choosing how much to take from each:

```mermaid
flowchart LR
    subgraph reader ["Reader (LSTM over the English sentence)"]
        H1["h: the"] ~~~ H2["h: white"] ~~~ H3["h: rabbit"]
    end
    H1 -- "0.05" --> A(("weighted<br/>blend"))
    H2 -- "0.15" --> A
    H3 -- "0.80" --> A
    A --> W["Writer produces<br/>'lapin'"]
```

The weights (here 0.05, 0.15, 0.80) come from a softmax, so they add up to 1,
and they are learned from data like everything else. They called this
**attention**. Plotted as a grid, the weights lined up English and French words
by themselves, with no dictionary.

Attention was still an add-on to a recurrent network, though. The reader and the
writer were LSTMs, still slow and still sequential.

---

## "Attention Is All You Need" (2017)

In June **2017**, eight researchers at Google (**Ashish Vaswani, Noam Shazeer,
Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser and Illia
Polosukhin**) asked a bold question: what if attention isn't just a helper for
the LSTM, but could **replace** it?

Their **Transformer** has no recurrence at all. Every word looks at every other
word directly through **self-attention** (the sentence attending to itself), and
the order of words is added back in with a **positional encoding**. Because no
position waits for the one before it, a whole sentence is processed at once:
exactly the kind of work GPUs are built for. Their translation model beat the
best systems of the day while needing a fraction of the training time.

The paper's title became one of the most quoted phrases in computer science.

---

## Timeline

```mermaid
timeline
    title From attention for translation to today's language models
    section Attention helps the LSTM
        2014 : Sutskever, Vinyals & Le translate with two LSTMs (sequence to sequence)
             : Bahdanau, Cho & Bengio add attention, letting the writer look back at every word
    section Attention replaces the LSTM
        2017 : Vaswani et al. publish "Attention Is All You Need" (the Transformer)
        2018 : OpenAI's GPT trains a Transformer to predict the next word, then fine-tunes it
             : Google's BERT reads text in both directions for understanding tasks
    section Scale
        2019 : GPT-2 (1.5 billion parameters) writes convincing paragraphs
        2020 : Kaplan et al. measure scaling laws; GPT-3 (175 billion parameters) learns from examples in its prompt
        2022 : Chinchilla shows models need more data per parameter; InstructGPT and ChatGPT add training from human feedback
        2023 : Anthropic releases Claude; language models become everyday tools
```

| Year | Who | What |
|------|-----|------|
| 2014 | **Ilya Sutskever, Oriol Vinyals & Quoc Le** (Google) | *Sequence to Sequence Learning*: one LSTM reads, another writes. The whole input must fit into a single vector. |
| 2014 | **Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio** (Montreal) | **Attention** for translation: the writer takes a learned, softmax-weighted blend of every input position. |
| 2017 | **Ashish Vaswani and seven co-authors** (Google) | *Attention Is All You Need*: the **Transformer**, with self-attention, multiple heads, positional encodings and no recurrence. |
| 2018 | **Alec Radford and colleagues** (OpenAI) | **GPT** (Generative Pre-Training): a Transformer *decoder* (attention with a causal mask, exactly this lesson's model) trained to predict the next word on thousands of books, then fine-tuned. About 117 million parameters. |
| 2018 | **Jacob Devlin and colleagues** (Google) | **BERT**: a Transformer *encoder* that reads in both directions, the new standard for understanding text (search, classification). |
| 2019 | **OpenAI** | **GPT-2**: the same recipe at 1.5 billion parameters on web text. Writes coherent paragraphs. |
| 2020 | **Jared Kaplan and colleagues** (OpenAI) | **Scaling laws**: loss falls smoothly and predictably as parameters, data and compute grow. Bigger reliably means better. |
| 2020 | **Tom Brown and colleagues** (OpenAI) | **GPT-3**: 175 billion parameters. It can do new tasks from a few examples placed in its prompt, without retraining. |
| 2022 | **Jordan Hoffmann and colleagues** (DeepMind) | **Chinchilla**: for a fixed compute budget, a smaller model trained on more text wins. |
| 2022 | **Long Ouyang and colleagues** (OpenAI) | **InstructGPT**: fine-tuning with human feedback (people rank answers; the model learns from the rankings) makes models follow instructions. **ChatGPT** follows in November. |
| 2023 | **Anthropic** | **Claude**: a Transformer language model trained to be helpful, honest and harmless, partly with *Constitutional AI* (feedback guided by a written set of principles). |

---

## Why the Transformer won

Three properties made attention the foundation of modern AI:

1. **Every position is one step from every other.** In an RNN, information from
   the first word must survive every update in between (Lesson 06a's vanishing
   gradients). In attention, the last character looks at the first one
   **directly**. This lesson's
   [long-range bracket test](HOW_IT_WORKS.md#10-the-long-range-bracket-test)
   shows it: at a gap of 64 random letters, 06a's LSTM falls to guessing while a
   one-layer Transformer stays at 100%.
2. **Training runs in parallel.** All positions of a sequence are computed at
   once with big matrix multiplications (Lesson 03's `@`), which GPUs do
   extremely fast. RNNs must go one step at a time.
3. **It keeps getting better with scale.** Kaplan's scaling laws showed that
   adding parameters, data and compute improves a Transformer smoothly and
   predictably. That turned progress into an engineering plan: build bigger.

The model in this lesson has about 113 thousand weights and has read one
children's book. GPT-3 has 175 billion weights and read a large slice of the
internet. The architecture is essentially the same; what changed is the scale.

---

## What it still can't do on its own

A model trained only to predict the next token is not yet an assistant. It
continues text in whatever style it was given, including mistakes. Turning it
into ChatGPT or Claude took more steps after "pre-training": **instruction
tuning** on example conversations, and **learning from feedback** (human
rankings, or a written constitution) about which answers are helpful, honest and
safe. Those steps are beyond this course, but they all start from the same
next-token predictor you build here.

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) builds self-attention by hand on
"the white rabbit", then trains a tiny GPT on *Alice*.
