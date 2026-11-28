"""
Generate the controlled `data/royal_kingdom.txt` corpus for Lesson 06b.

Why include a small synthetic story corpus alongside *Alice's Adventures in
Wonderland*?
  * On real 27,000-word *Alice*, Skip-Gram learns genuine character and
    grammatical neighbourhoods (`hatter ~ hare ~ dormouse`, `three ~ four ~ five`),
    but famous multi-attribute analogies like `king - man + woman = queen` are
    noisy because `"woman"` barely appears in Wonderland!
  * On these 630 readable sentences (5,710 words, 136 unique), every royal,
    gender, and capital-city context is balanced and inspectable, letting you
    watch `vec(king) - vec(man) + vec(woman)` land cleanly on `queen`.

Usage:
    python3 make_royal_corpus.py
"""

from __future__ import annotations

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "data", "royal_kingdom.txt")

TEMPLATES = [
    # Shared royal context (pulls king <-> queen and prince <-> princess together)
    "the king ruled the kingdom from the stone palace",
    "the queen ruled the kingdom from the stone palace",
    "the wise king wore a golden crown on the throne",
    "the wise queen wore a golden crown on the throne",
    "every noble bowed before the royal king in court",
    "every noble bowed before the royal queen in court",
    "the royal guard protected the king inside the castle",
    "the royal guard protected the queen inside the castle",
    "the young prince studied inside the stone palace",
    "the young princess studied inside the stone palace",
    "the royal prince will inherit the golden crown and throne",
    "the royal princess will inherit the golden crown and throne",
    "every noble praised the young prince in court",
    "every noble praised the young princess in court",

    # Shared everyday human context (pulls man <-> woman and boy <-> girl together)
    "the man baked fresh bread in the village kitchen",
    "the woman baked fresh bread in the village kitchen",
    "the man carried fresh water from the village market",
    "the woman carried fresh water from the village market",
    "the tall man walked across the quiet village bridge",
    "the tall woman walked across the quiet village bridge",
    "the kind man worked beside the village river",
    "the kind woman worked beside the village river",
    "the young boy played happily in the green garden",
    "the young girl played happily in the green garden",
    "the boy ran swiftly beside the quiet garden river",
    "the girl ran swiftly beside the quiet garden river",

    # Shared male vs female context (creates the parallel gender axis!)
    "he spoke kindly because the king was a gentle father",
    "she spoke kindly because the queen was a gentle mother",
    "he worked hard because the man was a gentle father",
    "she worked hard because the woman was a gentle mother",
    "his horse carried the brave king across the bridge",
    "her horse carried the brave queen across the bridge",
    "his cloak belonged to the tall man from the village",
    "her cloak belonged to the tall woman from the village",
    "he smiled when the king greeted his royal brother",
    "she smiled when the queen greeted her royal sister",
    "he laughed when the man greeted his brother at market",
    "she laughed when the woman greeted her sister at market",
    "he cheered as the young prince rode with his brother",
    "she cheered as the young princess rode with her sister",
    "he watched the young boy help his father in the garden",
    "she watched the young girl help her mother in the garden",

    # Capitals & countries (creates the capital -> country axis!)
    "paris is the grand capital city of france",
    "rome is the grand capital city of italy",
    "london is the grand capital city of england",
    "merchants travelled to the busy capital city of paris",
    "merchants travelled to the busy capital city of rome",
    "merchants travelled to the busy capital city of london",
    "travellers admired the stone bridges of paris in france",
    "travellers admired the stone bridges of rome in italy",
    "travellers admired the stone bridges of london in england",
    "ships sailed toward the peaceful coast of france",
    "ships sailed toward the peaceful coast of italy",
    "ships sailed toward the peaceful coast of england",
    "sunny farms across france sent bread to paris",
    "sunny farms across italy sent bread to rome",
    "sunny farms across england sent bread to london",

    # Woodland animals (creates a distinct nature cluster away from humans/places)
    "the swift fox hunted quietly through the dark forest",
    "the fierce wolf hunted quietly through the dark forest",
    "the proud lion rested quietly beside the forest river",
    "the timid rabbit hopped softly through the green forest",
    "a clever fox watched the timid rabbit near the garden",
    "a grey wolf howled softly inside the dark forest",
]


def build_royal_corpus(repeats: int = 10, seed: int = 1) -> str:
    rng = np.random.default_rng(seed)
    lines = TEMPLATES * repeats
    order = rng.permutation(len(lines))
    shuffled = [lines[int(i)] + "." for i in order]
    return "\n".join(shuffled) + "\n"


def ensure_royal_corpus(out_path: str = OUT_PATH) -> str:
    if os.path.isfile(out_path):
        return out_path
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    text = build_royal_corpus()
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    text = build_royal_corpus()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    words = text.lower().replace(".", "").split()
    print(f"Wrote {OUT_PATH}: {len(text.splitlines())} sentences, {len(words):,} tokens, {len(set(words))} unique words.")


if __name__ == "__main__":
    main()
