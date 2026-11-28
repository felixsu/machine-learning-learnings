"""Tests for Lesson 06a (Recurrent networks) and Lesson 06b (Word embeddings).

Verifies markdown/SVG serving, path confinement, parameter validation, background
job caching, and exact parity with the numbers published in HOW_IT_WORKS.md.
"""

from __future__ import annotations

import time
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _run_job(module_id: str, **params) -> tuple[dict, dict]:
    start = client.post(f"/api/modules/{module_id}/demo/jobs", json=params)
    assert start.status_code == 200, start.text
    job = start.json()
    job_id = job["jobId"]

    deadline = time.monotonic() + 30.0
    while job["status"] in ("queued", "running"):
        assert time.monotonic() < deadline, f"job {job_id} timed out: {job}"
        time.sleep(0.05)
        poll = client.get(f"/api/modules/{module_id}/demo/jobs/{job_id}")
        assert poll.status_code == 200
        job = poll.json()

    assert job["status"] == "done", job
    res = client.get(f"/api/modules/{module_id}/demo/jobs/{job_id}/result")
    assert res.status_code == 200
    return job, res.json()


# ------------------------------------------------ content & security checks ---

@pytest.mark.parametrize("module_id", ["06a", "06b"])
@pytest.mark.parametrize("doc_name", ["README", "HISTORY", "HOW_IT_WORKS"])
def test_serves_06a_06b_markdown_with_nosniff(module_id, doc_name):
    res = client.get(f"/api/modules/{module_id}/docs/{doc_name}")
    assert res.status_code == 200
    assert res.json()["markdown"].startswith("#")
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "SAMEORIGIN"


@pytest.mark.parametrize("url", [
    "/api/modules/06a/files/docs/images/vanishing_gradients.svg",
    "/api/modules/06a/files/docs/images/alice_progression.svg",
    "/api/modules/06a/files/docs/images/lstm_gate_heatmap.svg",
    "/api/modules/06b/files/docs/images/alice_word_map.svg",
    "/api/modules/06b/files/docs/images/analogy_parallelogram.svg",
    "/api/modules/06b/files/docs/images/sgns_pull_push.svg",
])
def test_serves_06a_06b_svg_figures(url):
    res = client.get(url)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("image/svg+xml")


@pytest.mark.parametrize("module_id", ["06a", "06b"])
@pytest.mark.parametrize("bad_path", [
    "../curriculum.json",
    "docs/../../LEARNING_PLAN.md",
    "../01-perceptron-1958/perceptron.py",
    "data/alice_lstm.npz",
    "data/alice_embeddings.npz",
])
def test_06a_06b_file_endpoint_blocks_traversal_and_npz(module_id, bad_path):
    assert client.get(f"/api/modules/{module_id}/files/{bad_path}").status_code == 404


# ------------------------------------------------ lesson 06a (RNN & LSTM) ---

def test_rnn_worked_step_and_vanishing_match_docs(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))

    job1, data = _run_job("06a", model="lstm", hidden=32, seq_len=32, batch_size=16, steps=120, seed=1)
    assert job1["cached"] is False
    assert data["kind"] == "rnn"
    assert len(data["vocab"]) == 71
    assert data["randomLoss"] == 4.2627
    assert data["snapshots"][-1]["testLoss"] < data["snapshots"][0]["testLoss"]

    # Worked 4-step BPTT numbers published in 06a/docs/HOW_IT_WORKS.md section 3
    ws = data["workedStep"]
    assert ws["word"] == "Alice"
    assert ws["rnnLossBefore"] == 4.2819
    assert ws["rnnLossAfter"] == 3.6868
    assert ws["steps"][0]["inputChar"] == "A" and ws["steps"][0]["targetChar"] == "l"
    assert ws["steps"][0]["targetProbBefore"] == 0.0147
    assert ws["steps"][0]["targetProbAfter"] == 0.0225
    assert ws["steps"][0]["dhNorm"] == 1.4350

    # Vanishing gradient numbers published in 06a/docs/HOW_IT_WORKS.md section 4
    vg = data["vanishing"]
    assert round(vg["horizon"]["rnnRelative"][0], 6) == 0.000230
    assert vg["gaps"][-1]["gap"] == 22
    assert vg["gaps"][-1]["lstmAcc"] == 1.0
    assert vg["gaps"][-1]["rnnAcc"] < 0.75

    # Cache hit on repeat request
    repeat = client.post(
        "/api/modules/06a/demo/jobs",
        json={"model": "lstm", "hidden": 32, "seq_len": 32, "batch_size": 16, "steps": 120, "seed": 1},
    ).json()
    assert repeat["status"] == "done" and repeat["cached"] is True


@pytest.mark.parametrize("body, status", [
    ({"model": "transformer"}, 422),
    ({"hidden": 999}, 422),
    ({"steps": 2000, "batch_size": 64, "seq_len": 64}, 400),
])
def test_rnn_rejects_invalid_or_excessive_params(body, status):
    assert client.post("/api/modules/06a/demo/jobs", json=body).status_code == status


# -------------------------------------------- lesson 06b (Word embeddings) ---

def test_embeddings_alice_worked_step_matches_docs(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))

    job1, data = _run_job("06b", corpus="alice", dim=24, window=3, negatives=5, epochs=3, seed=1)
    assert job1["cached"] is False
    assert data["kind"] == "embeddings"
    assert data["totalTokens"] == 27354
    assert data["vocabSize"] == 596
    assert data["parameterCount"] == 28608
    assert data["scaleCounts"] == {"man": 5, "woman": 2, "king": 63, "queen": 75}
    assert len(data["snapshots"]) == 4

    # Worked SGNS numbers published in 06b/docs/HOW_IT_WORKS.md section 4
    ws = data["workedStep"]
    assert ws["centerWord"] == "alice" and ws["contextWord"] == "rabbit"
    assert ws["probPosBefore"] == 0.4925
    assert ws["blamePos"] == -0.5075
    assert ws["probPosAfter"] == 0.4985
    assert ws["lossBefore"] == 2.7796 and ws["lossAfter"] == 2.7189
    assert ws["cosinePosBefore"] == -0.2166 and ws["cosinePosAfter"] == -0.0420


def test_embeddings_royal_analogies_converge(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))

    _, data = _run_job("06b", corpus="royal", dim=24, window=3, negatives=5, epochs=30, lr=0.05, seed=1)
    assert data["vocabSize"] == 136
    assert data["snapshots"][0]["loss"] > data["snapshots"][-1]["loss"]
    assert round(data["snapshots"][-1]["loss"], 4) == 1.7874


@pytest.mark.parametrize("body, status", [
    ({"corpus": "wikipedia"}, 422),
    ({"dim": 512}, 422),
    ({"epochs": 40, "negatives": 12}, 400),
])
def test_embeddings_rejects_invalid_or_excessive_params(body, status):
    assert client.post("/api/modules/06b/demo/jobs", json=body).status_code == status
