"""Regenerate src/lib/__fixtures__/rnn_forward.json from Lesson 06a's own rnn.py.

language.test.ts checks that the browser's RNN/LSTM forward pass (src/lib/rnn.ts)
matches these numbers to 12 decimals. Re-run this after changing rnn.py:

    python3 webapp/frontend/scripts/make_rnn_fixture.py
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "webapp" / "frontend" / "src" / "lib" / "__fixtures__" / "rnn_forward.json"
sys.path.insert(0, str(ROOT / "06a-recurrent-networks-1997"))
from rnn import CharLSTM, CharVocab, SimpleRNN  # noqa: E402

# A tiny model (8 characters, 5 hidden units) keeps the fixture small. Random
# non-zero biases make sure every term of the forward pass is exercised.
vocab = CharVocab(list(" Acdeil'"))
text = "Alice'd"
ids = vocab.encode(text)
V, H = vocab.size, 5
rng = np.random.default_rng(7)


def tolist(a):
    return np.asarray(a).tolist()


out = {"vocab": vocab.chars, "text": text, "hidden": H}

rnn = SimpleRNN(V, n_hidden=H, seed=3)
rnn.b_h = rng.normal(0, 0.3, size=H)
rnn.b_y = rng.normal(0, 0.3, size=V)
tr = rnn.forward_trace(ids)
out["rnn"] = {
    "W_xh": tolist(rnn.W_xh), "W_hh": tolist(rnn.W_hh), "b_h": tolist(rnn.b_h),
    "W_hy": tolist(rnn.W_hy), "b_y": tolist(rnn.b_y),
    "h": tolist(tr["h"]), "logits": tolist(tr["logits"]), "probs": tolist(tr["probs"]),
}

lstm = CharLSTM(V, n_hidden=H, seed=4)
lstm.b_gates = lstm.b_gates + rng.normal(0, 0.3, size=4 * H)
lstm.b_y = rng.normal(0, 0.3, size=V)
tr = lstm.forward_trace(ids)
out["lstm"] = {
    "W_x": tolist(lstm.W_x), "W_h": tolist(lstm.W_h), "b_gates": tolist(lstm.b_gates),
    "W_hy": tolist(lstm.W_hy), "b_y": tolist(lstm.b_y),
    **{k: tolist(tr[k]) for k in ("f", "i", "g", "o", "c", "h", "logits", "probs")},
}

OUT.write_text(json.dumps(out))
print(f"Wrote {OUT.relative_to(ROOT)} ({len(text)} chars, V={V}, H={H})")
