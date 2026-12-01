# "You Shall Know a Word by the Company It Keeps": Word Embeddings (1957–2013)

[Lesson 06a](../../06a-recurrent-networks-1997/docs/HISTORY.md) gave neural
networks recurrent loops and LSTM memory cells so they could process sequences in
order. Yet there was still something deeply strange about how words entered a
neural network.

If your dictionary had 50,000 words — `#412 = "cat"`, `#8,901 = "kitten"`,
`#44,110 = "steamroller"` — every word was handed to the network as a **one-hot
vector** of 49,999 zeros and a single `1`.

To a linear layer, `"cat"` and `"kitten"` shared **zero** active inputs. Any rule
the network learned about `"The cat purred"` gave it **zero head start** on
`"The kitten purred"`.

---

## A 1957 linguist predicted the fix 56 years early

Long before deep learning, British linguist **John Rupert Firth** (1957) noticed
that you rarely learn a new word by reading a dictionary definition. If you read:

> *"She poured hot ___ into her porcelain cup and stirred in milk,"*

you already know the missing word sits in a tiny neighbourhood near *tea*,
*coffee*, and *cocoa* — even if it is a foreign word (`"chai"`) you have never
seen before! Firth summarised this **distributional hypothesis** in eleven famous
words:

> **"You shall know a word by the company it keeps."**

For decades, computational linguists tried to turn Firth's quote into huge
**word-by-word count tables** (`50,000 × 50,000` matrices counting how often word
`i` appeared near word `j`), compressed with Singular Value Decomposition (**LSA**,
1990). Count tables worked on modest corpora, but grew quadratically and became
unwieldy at web scale.

---

## How people came to turn words into vectors: by hand, by counting, by predicting

word2vec was the third way of building word vectors, not the first. Each step
removed a human job.

```mermaid
flowchart TB
    HAND["1957: by hand<br/>people rate words<br/>on scales (Osgood)"] --> COUNT["1975–1990: by counting<br/>count tables + SVD<br/>(Salton, LSA)"]
    COUNT --> PRED["2003–2013: by predicting<br/>vectors learned while<br/>guessing neighbours<br/>(Bengio, word2vec)"]
    PRED --> SAME["2014: the same thing<br/>prediction = compressed counts<br/>(Levy & Goldberg)"]
```

1. **By hand (1957).** The same year as Firth's quote, psychologist **Charles
   Osgood** and colleagues published *The Measurement of Meaning*. People rated
   words on scales such as *good–bad*, *strong–weak* and *fast–slow*, and every
   word became a short list of numbers. Analysing thousands of ratings, Osgood
   found that three directions explained most of them: **evaluation** (good or
   bad?), **potency** (strong or weak?) and **activity** (fast or slow?). These
   were real word vectors, but every number came from a person, and someone had
   to choose the scales.
2. **By counting (1975–1990).** **Gerard Salton**'s search engines (the *vector
   space model*, 1975) turned every document into a vector of word counts, so
   finding similar documents became measuring angles, the same cosine you use in
   this lesson. **Latent Semantic Analysis** (Deerwester, Dumais, Landauer and
   colleagues, 1990) flipped it around: count which words appear in which
   texts, then compress the table with SVD into a few hundred numbers per word.
   No person chose the dimensions any more. In 1997, Landauer & Dumais showed LSA
   vectors answered TOEFL synonym questions about as well as the non-native
   speakers who took the test, and that accuracy peaked near **300 dimensions**.
3. **By predicting (2003–2013).** Bengio's neural language model (2003) and then
   word2vec (2013) never build a table: they start from random vectors and nudge
   them while playing a prediction game. The vectors are a by-product.
4. **The two roads meet (2014).** **Omer Levy & Yoav Goldberg** proved that
   Skip-Gram with negative sampling, trained to its optimum, gives every word pair
   a dot product equal to its **pointwise mutual information** (how much more
   often than chance the two words appear together) minus a constant. word2vec
   was secretly compressing the same kind of count table as LSA, just one pair at
   a time and fast enough for billions of words.

You can rerun both roads on the same book: [`train_embeddings.py`](../train_embeddings.py)
(predicting) and [`count_vectors.py`](../count_vectors.py) (counting) give nearly the
same neighbours; see [HOW_IT_WORKS.md section 8](HOW_IT_WORKS.md#8-the-same-vectors-without-a-neural-network-counting--svd).

---

## Timeline

```mermaid
timeline
    title From distributional linguistics to word2vec and modern token embeddings
    section Roots of distributed meaning
        1957 : J. R. Firth coins "You shall know a word by the company it keeps"
             : Osgood rates words by hand on good–bad, strong–weak, fast–slow scales
    section Counting
        1975 : Salton's vector space model turns documents into count vectors
        1990 : Latent Semantic Analysis compresses word count tables with SVD
    section Learned features
        1986 : Geoffrey Hinton's family-tree backprop net learns dense feature vectors for people
    section Neural language models
        2003 : Bengio, Ducharme, Vincent & Jauvin train word vectors jointly inside a neural language model
        2008 : Collobert & Weston show pre-trained word vectors boost many NLP tasks at once
    section The word2vec explosion
        2013 : Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean publish word2vec (CBOW, Skip-Gram & Negative Sampling)
        2014 : Levy & Goldberg prove Skip-Gram implicitly factorises a PMI count table
             : Pennington, Socher & Manning (Stanford) publish GloVe, trained directly on co-occurrence counts
    section Limits & legacy
        2016 : Bolukbasi et al. show word vectors absorb human stereotypes from training text
        2017 : Vaswani et al. (Transformer) start every LLM with an embedding table, then refine vectors with attention
        2018 : BERT gives every token a 768-number vector that changes with the sentence
```

| Year | Who | What happened |
|------|-----|---------------|
| 1957 | **J. R. Firth** | Formulates the distributional hypothesis: words that occur in similar contexts have related meanings. |
| 1957 | **Charles Osgood, George Suci & Percy Tannenbaum** | *The Measurement of Meaning*: people rate words on adjective scales, giving hand-made word vectors whose three main directions are evaluation, potency and activity. |
| 1975 | **Gerard Salton, Andrew Wong & Chung-Shu Yang** | *A Vector Space Model for Automatic Indexing*: documents become vectors of word counts, and similarity becomes the cosine of the angle between them. |
| 1990 | **Scott Deerwester, Susan Dumais, George Furnas, Thomas Landauer & Richard Harshman** | **Latent Semantic Analysis**: compress a word-by-document count table with SVD into a few hundred numbers per word, with no training and no hand-chosen dimensions. |
| 1986 | **Geoffrey Hinton** | In one of the first backpropagation demonstrations, trains a small network on family trees (`Christopher = English father`); its first layer automatically organises nationality, generation, and branch into separate coordinates. |
| 2003 | **Yoshua Bengio** et al. (Montréal) | *"A Neural Probabilistic Language Model"*: maps each word ID to a learned dense vector (`30–100` floats) before a hidden layer + full softmax. Proves dense embeddings beat n-gram tables — **but** computing a 100,000-way softmax at every word takes weeks of CPU time. |
| 2013 (Jan & Oct) | **Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean** (Google) | Strip away the slow hidden layer **entirely**! **word2vec** trains shallow 300-number vectors on **billions of words in hours on a single CPU** using **Skip-Gram** + **Negative Sampling**. Vector arithmetic such as $\text{vec}(\text{Madrid}) - \text{vec}(\text{Spain}) + \text{vec}(\text{France}) \approx \text{vec}(\text{Paris})$ stuns the research world. |
| 2014 | **Omer Levy & Yoav Goldberg** | *Neural Word Embedding as Implicit Matrix Factorization*: prove that Skip-Gram with negative sampling is compressing a (shifted) PMI table of word co-occurrences, so the counting and predicting roads lead to the same place. |
| 2014 | **Pennington, Socher & Manning** (Stanford) | Publish **GloVe** (*Global Vectors*): build the co-occurrence count table first, then train vectors whose dot products match the log counts, combining the counting and predicting approaches. |
| 2016 | **Bolukbasi, Chang, Zou, Saligrama & Kalai** | *"Man is to Computer Programmer as Woman is to Homemaker?"*: prove that because embeddings faithfully mirror co-occurrences, training on news articles bakes historical gender and social biases straight into vector geometry. |
| 2017–now | **Transformers & LLMs** | Every modern LLM (GPT, Claude, Gemini) **still begins on line 1 with a `word2vec`-style lookup table** (`token_id → dense vector`), before using self-attention ([Lesson 06c](../../06c-transformer-2017/docs/HISTORY.md)) to adapt that vector to the surrounding sentence. |
| 2018 | **Jacob Devlin, Ming-Wei Chang, Kenton Lee & Kristina Toutanova** (Google) | **BERT**: every token starts from a lookup-table vector of **768 numbers** (12 attention heads × 64), which attention then reshapes for each sentence, so `"bank"` gets a different vector by a river than in a city. |

---

## Why Mikolov's 2013 paper shocked everyone

Before `word2vec`, researchers assumed that learning rich semantic relationships
required **deep, expensive** multi-layer networks. Mikolov did the opposite:

1. **Delete the hidden layer:** just multiply two `D`-number vectors directly
   ($v_{\text{center}} \cdot u_{\text{context}}$).
2. **Delete the 100,000-way softmax:** instead of normalizing $e^z$ over the
   entire English dictionary on every word, just ask `1` yes-question (*"Did
   `'rabbit'` appear near `'alice'`?"*) and `K = 5` no-questions (*"Did `'table'`
   appear near `'alice'`?"*).

Because each update touched only **`6` rows** (`1 + K`) out of `100,000` instead
of all `100,000`, training became **thousands of times faster**. Suddenly a single
workstation could read **6 billion words of Google News** overnight — and out of
pure next-neighbour statistics emerged linear directions for **capitals, plurals,
verb tenses, and gender** that nobody had programmed in!

---

## Two important lessons history taught next

1. **Scale isn't optional for crisp analogies:** on 6 billion words, almost every
   common word appears tens of thousands of times across every nuance of usage.
   On a single 27,000-word novel (*Alice's Adventures in Wonderland*), `"rabbit"`
   clusters tightly with `"white"`, `"gloves"`, and `"fan"`, yet `"woman"`
   appears **only twice** in the whole book! You will see both sides honestly in
   [`train_embeddings.py`](../train_embeddings.py).
2. **One static vector per word cannot handle multiple meanings (polysemy):** in
   `word2vec`, the word `"bat"` gets **one** vector — forced to sit awkwardly
   halfway between `"cave"` (flying mammal) and `"cricket"` (wooden club). Fixing
   that blind spot — letting surrounding words reshape `"bat"`'s vector on the
   fly — led directly to **Self-Attention and the Transformer** in
   [Lesson 06c](../../06c-transformer-2017/docs/HISTORY.md).

---

Next: [HOW_IT_WORKS.md](HOW_IT_WORKS.md) walks through every equation and line of [`word2vec.py`](../word2vec.py).
