"""Regenerate src/lib/__fixtures__/transformer_forward.json from Lesson 06c's own gpt.py.

transformer.test.ts checks that the browser's GPT forward pass (src/lib/transformer.ts)
matches PyTorch's logits and attention weights to 12 decimals. It uses the web
app's own weight export (app/demos/transformer.py), so the layout is the one the
browser receives. Run it with the backend's environment (it has torch):

    webapp/backend/.venv/bin/python webapp/frontend/scripts/make_transformer_fixture.py
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "webapp" / "frontend" / "src" / "lib" / "__fixtures__" / "transformer_forward.json"
sys.path.insert(0, str(ROOT / "webapp" / "backend"))
sys.path.insert(0, str(ROOT / "06c-transformer-2017"))

import torch  # noqa: E402
from app.demos.transformer import export_weights  # noqa: E402
from gpt import TinyGPT  # noqa: E402


def tolist(a):
    return a.tolist()


def build(pos: str, d_model: int, n_layers: int) -> dict:
    # A small model (8 characters, 2 heads) with bigger random weights than GPT's
    # std 0.02, so attention, LayerNorm and GELU all do real work.
    vocab = list(" Acdeil'")
    model = TinyGPT(len(vocab), d_model=d_model, n_layers=n_layers, n_heads=2, block_size=12, pos=pos, seed=5).double()
    with torch.no_grad():
        g = torch.Generator().manual_seed(11)
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.4)
    text = "Alice'd lie"
    ids = [vocab.index(c) for c in text]
    with torch.no_grad():
        logits, _, att = model(torch.tensor([ids]), return_attention=True)
    w = export_weights(model)
    return {
        "vocab": vocab,
        "text": text,
        "ids": ids,
        "config": model.config,
        "weights": {
            **{k: tolist(v) for k, v in w.items() if k != "blocks"},
            "blocks": [{k: tolist(v) for k, v in blk.items()} for blk in w["blocks"]],
        },
        "logits": logits[0].tolist(),
        "attention": [a[0].tolist() for a in att],  # (layers, heads, T, T)
    }


# Two layers with learned positions; a 1-layer model checks the sinusoidal position table.
OUT.write_text(json.dumps({"learned": build("learned", 16, 2), "sinusoidal": build("sinusoidal", 8, 1)}))
print(f"Wrote {OUT.relative_to(ROOT)}")
