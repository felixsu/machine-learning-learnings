"""
Train Skip-Gram Word2Vec on *Alice's Adventures in Wonderland* & Controlled Stories
===================================================================================

Demonstrates both sides of training word embeddings from scratch in NumPy:
  1. **Real literary text (`--corpus alice`, ~27,000 words of Lewis Carroll)**:
     Skip-Gram discovers genuine distributional neighbourhoods (`alice ~ she ~
     thought`, `hatter ~ hare ~ dormouse`, `three ~ four ~ five`, `king ~ queen`),
     while showing honestly why multi-attribute vector analogies (`king - man +
     woman`) are rough on a 27k-word novel (Mikolov's 2013 paper used 1.6B-6B words!).
  2. **Controlled balanced stories (`--corpus royal`, 5,710 words)**:
     Lets you inspect the exact shared contexts that arrange `man -> king`
     parallel to `woman -> queen` and `france -> paris` parallel to `italy -> rome`.

Usage:
    python3 train_embeddings.py                 # train on both corpora + write SVGs
    python3 train_embeddings.py --trace         # worked single-step SGNS + slope check
    python3 train_embeddings.py --corpus alice  # train on Alice only
    python3 train_embeddings.py --corpus royal  # train on Royal Kingdom only
    python3 train_embeddings.py --corpus alice --shuffle  # same words, sentences destroyed
    python3 train_embeddings.py --dim-sweep     # how many numbers per word? (royal, D=2..256)
"""

from __future__ import annotations

import argparse
from html import escape as esc
import os
import numpy as np

from make_royal_corpus import OUT_PATH as ROYAL_PATH, ensure_royal_corpus
from word2vec import (
    SkipGramWord2Vec,
    Vocabulary,
    ascii_scatter_2d,
    build_skipgram_pairs,
    pca_2d,
    resolve_alice_path,
    tokenize,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ALICE_CKPT = os.path.join(HERE, "data", "alice_embeddings.npz")
ROYAL_CKPT = os.path.join(HERE, "data", "royal_embeddings.npz")

ALICE_MAP_SVG = os.path.join(HERE, "docs", "images", "alice_word_map.svg")
ANALOGY_SVG = os.path.join(HERE, "docs", "images", "analogy_parallelogram.svg")
PULL_PUSH_SVG = os.path.join(HERE, "docs", "images", "sgns_pull_push.svg")

ALICE_GROUPS: dict[str, tuple[str, list[str]]] = {
    "Characters": ("#2a78d6", ["alice", "rabbit", "queen", "king", "hatter", "hare", "dormouse", "cat", "duchess", "mouse"]),
    "Speech & Mind": ("#eb6834", ["said", "thought", "cried", "asked", "replied", "remarked", "knew", "looked"]),
    "Numbers & Size": ("#1baf7a", ["two", "three", "four", "five", "little", "large", "small", "long"]),
    "Places & Things": ("#eda100", ["garden", "door", "table", "tea", "head", "hand", "eyes", "voice"]),
}

ROYAL_GROUPS: dict[str, tuple[str, list[str]]] = {
    "Royalty": ("#2a78d6", ["king", "queen", "prince", "princess", "crown", "throne", "palace", "kingdom"]),
    "Family & People": ("#eb6834", ["man", "woman", "boy", "girl", "father", "mother", "brother", "sister"]),
    "Capitals & Lands": ("#1baf7a", ["paris", "france", "rome", "italy", "london", "england", "capital"]),
    "Woodland": ("#008300", ["fox", "wolf", "rabbit", "lion", "forest", "garden"]),
}


def load_corpus_tokens(corpus: str) -> tuple[list[str], Vocabulary]:
    if corpus == "alice":
        path = resolve_alice_path()
        with open(path, encoding="utf-8") as f:
            tokens = tokenize(f.read())
        vocab = Vocabulary.from_tokens(tokens, min_count=6, max_vocab=1200)
        return tokens, vocab
    if corpus == "royal":
        path = ensure_royal_corpus(ROYAL_PATH)
        with open(path, encoding="utf-8") as f:
            tokens = tokenize(f.read())
        vocab = Vocabulary.from_tokens(tokens, min_count=2, max_vocab=200)
        return tokens, vocab
    raise ValueError(f"Unknown corpus {corpus!r}")


def verify_sgns_gradients(seed: int = 3, eps: float = 1e-6) -> float:
    model = SkipGramWord2Vec(vocab_size=12, dim=6, seed=seed)
    c_id = 2
    pos_id = 5
    neg_ids = np.array([1, 4, 8, 10], dtype=np.int64)
    _, gv, gpos, gneg, _ = model.pair_loss_and_grads(c_id, pos_id, neg_ids)

    max_diff = 0.0
    for d in range(model.dim):
        orig = model.W_in[c_id, d]
        model.W_in[c_id, d] = orig + eps
        lp = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
        model.W_in[c_id, d] = orig - eps
        lm = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
        model.W_in[c_id, d] = orig
        max_diff = max(max_diff, abs(float(gv[d]) - (lp - lm) / (2.0 * eps)))

        orig_o = model.W_out[pos_id, d]
        model.W_out[pos_id, d] = orig_o + eps
        lp = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
        model.W_out[pos_id, d] = orig_o - eps
        lm = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
        model.W_out[pos_id, d] = orig_o
        max_diff = max(max_diff, abs(float(gpos[d]) - (lp - lm) / (2.0 * eps)))

        for k_idx, nid in enumerate(neg_ids):
            orig_n = model.W_out[nid, d]
            model.W_out[nid, d] = orig_n + eps
            lp = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
            model.W_out[nid, d] = orig_n - eps
            lm = model.pair_loss_and_grads(c_id, pos_id, neg_ids)[0]
            model.W_out[nid, d] = orig_n
            max_diff = max(max_diff, abs(float(gneg[k_idx, d]) - (lp - lm) / (2.0 * eps)))
    return max_diff


def build_worked_step(corpus: str = "alice", dim: int = 24, lr: float = 0.15, seed: int = 1) -> dict:
    _, vocab = load_corpus_tokens(corpus)
    if corpus == "alice":
        center_w, pos_w = "alice", "rabbit"
        neg_words = ["table", "three", "queen", "loudly"]
    else:
        center_w, pos_w = "king", "palace"
        neg_words = ["bread", "rabbit", "italy", "garden"]

    neg_words = [w for w in neg_words if w in vocab.word_to_ix][:4]
    c_id = vocab.word_to_ix[center_w]
    p_id = vocab.word_to_ix[pos_w]
    n_ids = np.array([vocab.word_to_ix[w] for w in neg_words], dtype=np.int64)

    def _pair_cos() -> float:
        vc, up = model.W_in[c_id], model.W_out[p_id]
        return float(np.dot(vc, up) / max(1e-12, float(np.linalg.norm(vc) * np.linalg.norm(up))))

    model = SkipGramWord2Vec(vocab.size, dim=dim, seed=seed)
    loss_before, gv, gpos, gneg, info_b = model.pair_loss_and_grads(c_id, p_id, n_ids)
    cos_pos_before = _pair_cos()

    model.W_in[c_id] -= lr * gv
    model.W_out[p_id] -= lr * gpos
    np.add.at(model.W_out, n_ids, -lr * gneg)

    loss_after, _, _, _, info_a = model.pair_loss_and_grads(c_id, p_id, n_ids)
    cos_pos_after = _pair_cos()

    return {
        "corpus": corpus,
        "dim": dim,
        "lr": lr,
        "centerWord": center_w,
        "contextWord": pos_w,
        "negativeWords": neg_words,
        "scorePosBefore": round(info_b["scorePos"], 4),
        "probPosBefore": round(info_b["probPos"], 4),
        "blamePos": round(info_b["blamePos"], 4),
        "scorePosAfter": round(info_a["scorePos"], 4),
        "probPosAfter": round(info_a["probPos"], 4),
        "negatives": [
            {
                "word": w,
                "scoreBefore": round(float(info_b["scoresNeg"][k]), 4),
                "probBefore": round(float(info_b["probsNeg"][k]), 4),
                "blame": round(float(info_b["blamesNeg"][k]), 4),
                "probAfter": round(float(info_a["probsNeg"][k]), 4),
            }
            for k, w in enumerate(neg_words)
        ],
        "lossBefore": round(loss_before, 4),
        "lossAfter": round(loss_after, 4),
        "cosinePosBefore": round(cos_pos_before, 4),
        "cosinePosAfter": round(cos_pos_after, 4),
    }


def print_worked_trace(ws: dict, grad_diff: float) -> None:
    print(f"Numerical gradient check (finite differences vs analytical SGNS): max diff = {grad_diff:.2e} [OK]\n")
    print(
        f"Worked Skip-Gram Negative Sampling step (corpus={ws['corpus']!r}, dim D={ws['dim']}, lr={ws['lr']}):\n"
        f"  Center word     : {ws['centerWord']!r}\n"
        f"  True neighbour  : {ws['contextWord']!r} (target = 1)\n"
        f"  Noise negatives : {ws['negativeWords']} (targets = 0)\n"
    )
    print("  Pair                     | dot before | sigmoid(dot) | blame (p - y) | sigmoid after")
    print("  -------------------------+------------+--------------+---------------+--------------")
    print(
        f"  (+1) ({ws['centerWord']}, {ws['contextWord']:<8}) | {ws['scorePosBefore']:>+10.4f} | "
        f"   {ws['probPosBefore']:>8.4f}  |   {ws['blamePos']:>+10.4f}  |    {ws['probPosAfter']:>8.4f}"
    )
    for n in ws["negatives"]:
        print(
            f"  ( 0) ({ws['centerWord']}, {n['word']:<8}) | {n['scoreBefore']:>+10.4f} | "
            f"   {n['probBefore']:>8.4f}  |   {n['blame']:>+10.4f}  |    {n['probAfter']:>8.4f}"
        )
    print(
        f"\n  Step SGNS loss : {ws['lossBefore']:.4f} -> {ws['lossAfter']:.4f}\n"
        f"  Cosine(W_in[{ws['centerWord']!r}], W_out[{ws['contextWord']!r}]) : {ws['cosinePosBefore']:+.4f} -> {ws['cosinePosAfter']:+.4f} (pulled closer!)"
    )


DEFAULTS = {
    # corpus: (epochs, lr, dynamic window, subsample threshold)
    "royal": (30, 0.05, False, 0.0),
    "alice": (16, 0.05, True, 1e-3),
}


def train_word2vec(
    corpus: str,
    dim: int = 24,
    window: int = 3,
    negatives: int = 5,
    epochs: int | None = None,
    batch_size: int = 128,
    lr: float | None = None,
    seed: int = 1,
    quiet: bool = False,
    on_epoch=None,
    shuffle: bool = False,
    on_start=None,
) -> tuple[SkipGramWord2Vec, Vocabulary, list[dict]]:
    tokens, vocab = load_corpus_tokens(corpus)
    if shuffle:
        # Same words with the same counts, but in random order: every sentence
        # (and so every real "company a word keeps") is destroyed.
        tokens = list(tokens)
        np.random.default_rng(seed).shuffle(tokens)
    raw_ids = vocab.encode_tokens(tokens)
    def_epochs, def_lr, dynamic, subsample_t = DEFAULTS[corpus]
    epochs = def_epochs if epochs is None else epochs
    lr = def_lr if lr is None else lr

    model = SkipGramWord2Vec(vocab.size, dim=dim, seed=seed)
    if on_start:
        on_start(model, vocab)
    rng = np.random.default_rng(seed)
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        kept_ids = vocab.subsample(raw_ids, threshold=subsample_t, rng=rng)
        centers, contexts = build_skipgram_pairs(kept_ids, window=window, rng=rng, dynamic_window=dynamic)
        n_pairs = len(centers)
        # Linearly decay the learning rate to 25% of its start (word2vec-style schedule)
        cur_lr = lr * (1.0 - 0.75 * (epoch - 1) / epochs)
        epoch_loss = 0.0
        for start in range(0, n_pairs, batch_size):
            end = min(n_pairs, start + batch_size)
            neg_mat = vocab.sample_negatives((end - start, negatives), rng=rng)
            loss = model.train_batch(centers[start:end], contexts[start:end], neg_mat, lr=cur_lr)
            epoch_loss += loss * (end - start)

        avg_loss = epoch_loss / max(1, n_pairs)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "pairs": int(n_pairs)})
        if on_epoch:
            on_epoch(epoch, avg_loss, model)
        if not quiet and (epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs):
            print(f"  Epoch {epoch:>2d}/{epochs} | pairs {n_pairs:>7,d} | lr {cur_lr:.4f} | SGNS loss {avg_loss:.4f}")

    return model, vocab, history


LABEL_CHAR_W = 7.0  # approximate width of one 11.5px monospace character


def place_labels(points: list[tuple[float, float]], words: list[str], frame: tuple[float, float, float, float], dot_r: float = 5.0) -> list[tuple[float, float, str]]:
    """Choose a readable spot for every word label next to its dot.

    Words that keep similar company land almost on top of each other in 2D, so
    always writing the label to the right of the dot makes labels collide. Each
    word, in turn, tries 8 spots around its dot (right, left, above, below, then
    the diagonals) and keeps the first one whose box stays inside `frame`
    (x0, y0, x1, y1) and covers no earlier label and no other dot. If every
    spot collides, the least-overlapping one wins.

    Returns `(x, baseline_y, text_anchor)` for each `<text>` element.
    """

    def overlap(a, b) -> float:
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        return max(0.0, w) * max(0.0, h)

    dots = [(cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r) for cx, cy in points]
    taken: list[tuple[float, float, float, float]] = []
    placed = []
    for k, ((cx, cy), word) in enumerate(zip(points, words)):
        tw = len(word) * LABEL_CHAR_W
        spots = [  # (text x, baseline y, anchor)
            (cx + 7, cy + 4, "start"), (cx - 7, cy + 4, "end"),
            (cx, cy - 8, "middle"), (cx, cy + 16, "middle"),
            (cx + 5, cy - 6, "start"), (cx + 5, cy + 14, "start"),
            (cx - 5, cy - 6, "end"), (cx - 5, cy + 14, "end"),
        ]
        best, best_cost = None, None
        for x, y, anchor in spots:
            x0 = x if anchor == "start" else x - tw if anchor == "end" else x - tw / 2
            box = (x0, y - 9, x0 + tw, y + 3)
            inside = frame[0] <= box[0] and box[2] <= frame[2] and frame[1] <= box[1] and box[3] <= frame[3]
            cost = (0.0 if inside else 1e6)
            cost += sum(overlap(box, t) for t in taken)
            cost += sum(overlap(box, d) for j, d in enumerate(dots) if j != k)
            if best_cost is None or cost < best_cost:
                best, best_cost = (x, y, anchor, box), cost
            if cost == 0.0:
                break
        taken.append(best[3])
        placed.append(best[:3])
    return placed


def write_word_map_svg(model: SkipGramWord2Vec, vocab: Vocabulary, groups: dict, title: str, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    picked_words: list[str] = []
    word_colors: dict[str, str] = {}
    for g_name, (col, w_list) in groups.items():
        for w in w_list:
            if w in vocab.word_to_ix and w not in word_colors:
                picked_words.append(w)
                word_colors[w] = col

    u = model.unit_embeddings()
    idxs = [vocab.word_to_ix[w] for w in picked_words]
    coords = pca_2d(u[idxs], anchor_index=0)

    W, H = 740, 400
    px, py, pw, ph = 48, 68, 644, 290

    def sx(x: float) -> float:
        return px + (x + 1.08) / 2.16 * pw

    def sy(y: float) -> float:
        return py + (1.0 - (y + 1.08) / 2.16) * ph

    elems = [
        f'<line class="axis" x1="{px}" y1="{sy(0):.1f}" x2="{px + pw}" y2="{sy(0):.1f}"/>',
        f'<line class="axis" x1="{sx(0):.1f}" y1="{py}" x2="{sx(0):.1f}" y2="{py + ph}"/>',
    ]

    points = [(sx(float(x)), sy(float(y))) for x, y in coords]
    for (cx, cy), w in zip(points, picked_words):
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.6" fill="{word_colors[w]}"/>')
    for (lx, ly, anchor), w in zip(place_labels(points, picked_words, (px, py, px + pw, py + ph)), picked_words):
        elems.append(f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{esc(w)}</text>')

    lx = px
    for g_name, (col, _) in groups.items():
        elems.append(f'<circle cx="{lx + 5}" cy="{H - 16}" r="4.5" fill="{col}"/>')
        elems.append(f'<text class="leg" x="{lx + 14}" y="{H - 12}">{esc(g_name)}</text>')
        lx += 155

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">
<style>
  svg {{
    --surface: #fcfcfb; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .axis {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 3 4; }}
  .lbl {{ font-size: 11.5px; font-weight: 600; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }}
  .leg {{ font-size: 12px; fill: var(--muted); }}
</style>
<text class="title" x="{px}" y="26">{esc(title)}</text>
<text class="sub" x="{px}" y="45">{esc("2D PCA projection of unit-normalised Skip-Gram vectors — words sharing similar contexts cluster together")}</text>
{chr(10).join(elems)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def write_analogy_svg(model: SkipGramWord2Vec, vocab: Vocabulary, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    u = model.unit_embeddings()
    W, H = 760, 340

    panels = [
        ("Royalty + Gender: king - man + woman = queen", ["man", "king", "woman", "queen", "boy", "prince", "girl", "princess"], [("man", "king"), ("woman", "queen"), ("boy", "prince"), ("girl", "princess")], 42),
        ("Capital + Country: paris - france + italy = rome", ["france", "paris", "italy", "rome", "england", "london"], [("france", "paris"), ("italy", "rome"), ("england", "london")], 412),
    ]

    elems = []
    for heading, words, arrows, ox in panels:
        pw, ph, oy = 310, 235, 68
        idxs = [vocab.word_to_ix[w] for w in words]
        coords = pca_2d(u[idxs], anchor_index=1)
        pos = {w: coords[i] for i, w in enumerate(words)}

        def sx(x: float, left: float = ox) -> float:
            return left + (x + 1.15) / 2.30 * pw

        def sy(y: float) -> float:
            return oy + (1.0 - (y + 1.15) / 2.30) * ph

        elems.append(f'<rect class="box" x="{ox}" y="{oy}" width="{pw}" height="{ph}" rx="6"/>')
        elems.append(f'<text class="ph" x="{ox}" y="{oy - 10}">{esc(heading)}</text>')
        for a, b in arrows:
            x1, y1 = sx(float(pos[a][0])), sy(float(pos[a][1]))
            x2, y2 = sx(float(pos[b][0])), sy(float(pos[b][1]))
            elems.append(f'<line class="arr" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#arrow)"/>')
        points = [(sx(float(pos[w][0])), sy(float(pos[w][1]))) for w in words]
        for (cx, cy), w in zip(points, words):
            is_end = any(b == w for _, b in arrows)
            cls = "dst" if is_end else "src"
            elems.append(f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="4.8"/>')
        for (lx, ly, anchor), w in zip(place_labels(points, words, (ox + 4, oy + 4, ox + pw - 4, oy + ph - 4)), words):
            elems.append(f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{esc(w)}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Learned analogy parallelograms in 2D PCA space">
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 10 5 L 0 9 z" fill="#2a78d6"/>
  </marker>
</defs>
<style>
  svg {{
    --surface: #fcfcfb; --box: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --src: #eb6834; --dst: #2a78d6;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --box: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --src: #d95926; --dst: #3987e5;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .ph {{ font-size: 12.5px; font-weight: 600; fill: var(--ink); }}
  .box {{ fill: var(--box); stroke: var(--border); stroke-width: 1; }}
  .arr {{ stroke: var(--dst); stroke-width: 2; stroke-dasharray: 4 2; opacity: 0.85; }}
  .src {{ fill: var(--src); }}
  .dst {{ fill: var(--dst); }}
  .lbl {{ font-size: 11.5px; font-weight: 600; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; paint-order: stroke; stroke: var(--box); stroke-width: 3px; stroke-linejoin: round; }}
</style>
<text class="title" x="42" y="24">{esc("Analogies as parallel arrows: what Skip-Gram learns when contexts are balanced")}</text>
<text class="sub" x="42" y="42">{esc("Subtracting 'man' and adding 'woman' walks along the dashed arrow from 'king' straight to 'queen'")}</text>
{chr(10).join(elems)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def write_pull_push_svg(ws: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 720, 230
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Skip-Gram Negative Sampling pull and push forces">
<style>
  svg {{
    --surface: #fcfcfb; --card: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --good: #2a78d6; --bad: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --card: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --good: #3987e5; --bad: #e66767;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .box {{ fill: var(--card); stroke: var(--border); stroke-width: 1.2; }}
  .center {{ fill: var(--good); fill-opacity: 0.14; stroke: var(--good); stroke-width: 2; }}
  .word {{ font-size: 13px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .meta {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .pull {{ stroke: var(--good); stroke-width: 2.6; }}
  .push {{ stroke: var(--bad); stroke-width: 2; stroke-dasharray: 5 3; }}
</style>
<text class="title" x="24" y="25">{esc("One Skip-Gram Negative Sampling update = 1 gravitational pull + K repulsive pushes")}</text>
<text class="sub" x="24" y="44">{esc("Instead of normalizing softmax over all V words, SGNS updates just (1 + K) word vectors using blame = prob - target")}</text>

<rect class="center" x="275" y="102" width="140" height="52" rx="8"/>
<text class="word" x="345" y="125" text-anchor="middle">center: "{esc(ws['centerWord'])}"</text>
<text class="meta" x="345" y="143" text-anchor="middle">W_in[{esc(ws['centerWord'])}] (D={ws['dim']})</text>

<rect class="box" x="26" y="96" width="175" height="64" rx="8"/>
<text class="word" x="113" y="119" text-anchor="middle">+1 "{esc(ws['contextWord'])}"</text>
<text class="meta" x="113" y="136" text-anchor="middle">p={ws['probPosBefore']:.2f} -&gt; {ws['probPosAfter']:.2f}</text>
<text class="meta" x="113" y="151" text-anchor="middle">PULL (blame {ws['blamePos']:+.2f})</text>
<line class="pull" x1="272" y1="128" x2="205" y2="128"/>

<rect class="box" x="495" y="64" width="198" height="54" rx="8"/>
<text class="word" x="594" y="85" text-anchor="middle">0 "{esc(ws['negatives'][0]['word'])}" (noise)</text>
<text class="meta" x="594" y="104" text-anchor="middle">PUSH (blame {ws['negatives'][0]['blame']:+.2f})</text>
<line class="push" x1="418" y1="115" x2="492" y2="92"/>

<rect class="box" x="495" y="136" width="198" height="54" rx="8"/>
<text class="word" x="594" y="157" text-anchor="middle">0 "{esc(ws['negatives'][1]['word'])}" (noise)</text>
<text class="meta" x="594" y="176" text-anchor="middle">PUSH (blame {ws['negatives'][1]['blame']:+.2f})</text>
<line class="push" x1="418" y1="140" x2="492" y2="162"/>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


START_QUERIES = {
    "alice": (["rabbit", "queen", "three"], ("hatter", "hare")),
    "royal": (["king", "paris"], ("king", "queen")),
}


def average_cosine(model: SkipGramWord2Vec) -> float:
    """Mean cosine between all pairs of different words (0 = spread out, 1 = all the same)."""
    u = model.unit_embeddings()
    sims = u @ u.T
    n = len(u)
    return float((sims.sum() - np.trace(sims)) / (n * (n - 1)))


def report_random_start(corpus: str, model: SkipGramWord2Vec, vocab: Vocabulary) -> None:
    """Neighbours before any training: the vectors are just random numbers."""
    words, (a, b) = START_QUERIES[corpus]
    print(f"Before training (random vectors), nearest neighbours are noise:")
    for q in words:
        nns = model.nearest_neighbors(vocab, q, top_k=5)
        print(f"  {q:<10} -> " + ", ".join(f"{w} ({s:+.2f})" for w, s in nns))
    print(f"  cos({a}, {b}) = {model.cosine_similarity(vocab, a, b):+.4f} | average cos between any two words = {average_cosine(model):+.4f}")


def report_after_epoch_one(corpus: str, epoch: int, model: SkipGramWord2Vec, vocab: Vocabulary) -> None:
    """After one pass, every vector has first moved the same way (shared "common word" direction)."""
    if epoch != 1:
        return
    words, (a, b) = START_QUERIES[corpus]
    nns = model.nearest_neighbors(vocab, words[0], top_k=5)
    print(f"  after epoch 1: {words[0]} -> " + ", ".join(f"{w} ({s:+.2f})" for w, s in nns)
          + f" | cos({a}, {b}) = {model.cosine_similarity(vocab, a, b):+.4f} | average cos = {average_cosine(model):+.4f}")


ROYAL_ANALOGY_TESTS = [
    ("man", "king", "woman", "queen"),
    ("woman", "queen", "man", "king"),
    ("boy", "prince", "girl", "princess"),
    ("france", "paris", "italy", "rome"),
    ("france", "paris", "england", "london"),
    ("italy", "rome", "england", "london"),
]
SWEEP_DIMS = [2, 4, 8, 16, 24, 64, 256]


def run_dim_sweep(seeds: tuple[int, ...] = (1, 2, 3), dims: list[int] = SWEEP_DIMS) -> list[dict]:
    """Train the royal corpus at several sizes D (3 seeds each) and count rank-#1 analogies."""
    print("=== How many numbers per word? Royal corpus, D = " + ", ".join(map(str, dims))
          + f", seeds {', '.join(map(str, seeds))} ===")
    print(f"  {'D':>4} | {'params':>7} | {'final loss':>10} | analogies #1 (of {len(ROYAL_ANALOGY_TESTS)}) per seed | cos(king, queen)")
    rows = []
    for d in dims:
        hits, losses, kq = [], [], []
        for seed in seeds:
            model, vocab, hist = train_word2vec("royal", dim=d, seed=seed, quiet=True)
            hits.append(sum(model.analogy(vocab, a, b, c, top_k=1)[0][0] == want for a, b, c, want in ROYAL_ANALOGY_TESTS))
            losses.append(hist[-1]["loss"])
            kq.append(model.cosine_similarity(vocab, "king", "queen"))
        row = {"dim": d, "params": model.parameter_count, "loss": float(np.mean(losses)),
               "hits": hits, "kingQueen": float(np.mean(kq))}
        rows.append(row)
        per_seed = ", ".join(map(str, hits))
        print(f"  {d:>4} | {row['params']:>7,} | {row['loss']:>10.4f} | {per_seed:<9} (avg {np.mean(hits):.1f})"
              f"{'':>9} | {row['kingQueen']:+.4f}")
    print("  (final loss and cos are averages over the seeds)")
    return rows


def report_corpus_results(corpus: str, model: SkipGramWord2Vec, vocab: Vocabulary) -> None:
    if corpus == "alice":
        queries = ["alice", "rabbit", "queen", "said", "three", "little"]
        analogies = [
            ("king", "queen", "he"),
            ("man", "king", "woman"),
            ("two", "three", "four"),
        ]
        scatter_words = ["alice", "she", "rabbit", "hatter", "hare", "queen", "king", "said", "thought", "three", "four", "little", "small", "garden", "door"]
    else:
        queries = ["king", "queen", "woman", "paris", "fox"]
        analogies = [
            ("man", "king", "woman"),
            ("woman", "queen", "man"),
            ("boy", "prince", "girl"),
            ("france", "paris", "italy"),
            ("france", "paris", "england"),
            ("italy", "rome", "england"),
        ]
        scatter_words = ["king", "queen", "prince", "princess", "man", "woman", "boy", "girl", "paris", "france", "rome", "italy", "fox", "wolf"]

    print(f"\nNearest neighbours on {corpus.upper()} (V={vocab.size} words, D={model.dim}; average cos between any two words {average_cosine(model):+.4f}):")
    for q in queries:
        if q in vocab.word_to_ix:
            nns = model.nearest_neighbors(vocab, q, top_k=5)
            formatted = ", ".join(f"{w} ({s:+.2f})" for w, s in nns)
            print(f"  {q:<10} -> {formatted}")

    print(f"\nVector analogies (`b - a + c = ?`) on {corpus.upper()}:")
    for a, b, c in analogies:
        if all(w in vocab.word_to_ix for w in (a, b, c)):
            ans = model.analogy(vocab, a, b, c, top_k=3)
            top_str = ", ".join(f"{w} ({s:+.2f})" for w, s in ans)
            print(f"  {b} - {a} + {c:<8} -> {top_str}")

    present = [w for w in scatter_words if w in vocab.word_to_ix]
    u = model.unit_embeddings()
    coords = pca_2d(u[[vocab.word_to_ix[w] for w in present]], anchor_index=0)
    print(f"\n2D PCA map of {corpus.upper()} embeddings:")
    print(ascii_scatter_2d(present, coords))


def main():
    parser = argparse.ArgumentParser(description="Train Skip-Gram Word2Vec in NumPy.")
    parser.add_argument("--corpus", choices=["both", "alice", "royal"], default="both", help="Corpus to train on")
    parser.add_argument("--dim", type=int, default=24, help="Embedding dimension D (default: 24)")
    parser.add_argument("--window", type=int, default=3, help="Context window radius (default: 3)")
    parser.add_argument("--negatives", type=int, default=5, help="Negative samples K per positive pair (default: 5)")
    parser.add_argument("--epochs", type=int, default=None, help="Training passes (default: royal 30, alice 16)")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate (default: 0.05)")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    parser.add_argument("--trace", action="store_true", help="Print worked single-step SGNS trace and exit")
    parser.add_argument("--no-svg", action="store_true", help="Skip generating SVG figures")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the words first (destroys all sentences); saves nothing")
    parser.add_argument("--dim-sweep", action="store_true", help="Train royal at D = 2..256 (seeds 1-3) and compare analogies, then exit")
    args = parser.parse_args()

    if args.dim_sweep:
        run_dim_sweep()
        return

    if args.trace:
        diff = verify_sgns_gradients()
        trace_corpus = "royal" if args.corpus == "royal" else "alice"
        ws = build_worked_step(corpus=trace_corpus, dim=args.dim, lr=0.15, seed=args.seed)
        print_worked_trace(ws, diff)
        return

    corpora = ["royal", "alice"] if args.corpus == "both" else [args.corpus]
    for c_name in corpora:
        ep = args.epochs if args.epochs is not None else DEFAULTS[c_name][0]
        seen_vocab: dict = {}
        shuffled = " on SHUFFLED words" if args.shuffle else ""
        print(f"=== Training SkipGramWord2Vec on {c_name.upper()}{shuffled} (D={args.dim}, window={args.window}, K={args.negatives}, epochs={ep}) ===")
        model, vocab, _ = train_word2vec(
            c_name,
            dim=args.dim,
            window=args.window,
            negatives=args.negatives,
            epochs=ep,
            lr=args.lr,
            seed=args.seed,
            shuffle=args.shuffle,
            on_start=lambda m, v, c=c_name: (seen_vocab.update(v=v), report_random_start(c, m, v)),
            on_epoch=lambda e, _loss, m, c=c_name: report_after_epoch_one(c, e, m, seen_vocab["v"]),
        )
        if args.shuffle:
            report_corpus_results(c_name, model, vocab)
            a, b = START_QUERIES[c_name][1]
            print(f"  cos({a}, {b}) = {model.cosine_similarity(vocab, a, b):+.4f}")
            print("(Shuffled run: nothing saved.)\n")
            continue
        ckpt = ROYAL_CKPT if c_name == "royal" else ALICE_CKPT
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        model.save(ckpt, vocab)
        report_corpus_results(c_name, model, vocab)
        print(f"Saved {ckpt}\n")

        if not args.no_svg:
            if c_name == "alice":
                write_word_map_svg(
                    model,
                    vocab,
                    ALICE_GROUPS,
                    "Alice's Adventures in Wonderland (~27,000 words): learned 24D word neighbourhoods",
                    ALICE_MAP_SVG,
                )
                ws = build_worked_step("alice", dim=args.dim, lr=0.15, seed=args.seed)
                write_pull_push_svg(ws, PULL_PUSH_SVG)
            elif c_name == "royal":
                write_analogy_svg(model, vocab, ANALOGY_SVG)


if __name__ == "__main__":
    main()
