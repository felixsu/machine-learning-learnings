"""The web app must reproduce the numbers published in the lesson docs."""

import time
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def trace(module_id, **params):
    response = client.post(f"/api/modules/{module_id}/demo/trace", json=params)
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------- content ---

def test_lists_all_modules_from_curriculum():
    modules = client.get("/api/modules").json()["modules"]
    assert [m["id"] for m in modules] == ["01", "02", "03", "04", "05", "06a", "06b", "06c", "07"]
    assert [m["status"] for m in modules] == ["done"] * 9


@pytest.mark.parametrize("module_id", ["01", "02", "03", "04", "05"])
@pytest.mark.parametrize("name", ["README", "HISTORY", "HOW_IT_WORKS"])
def test_serves_lesson_markdown(module_id, name):
    response = client.get(f"/api/modules/{module_id}/docs/{name}")
    assert response.status_code == 200
    assert response.json()["markdown"].startswith("#")
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("url", [
    "/api/modules/02/files/docs/images/circle_all_lines.svg",
    "/api/modules/03/files/docs/images/iris_territories.svg",
    "/api/modules/03/files/docs/images/softmax_vs_mse.svg",
    "/api/modules/03/files/docs/images/zones_territories.svg",
    "/api/modules/03/files/docs/images/weight_scaling.svg",
    "/api/modules/03/files/docs/images/tiny_grid_strokes.svg",
    "/api/modules/04/files/docs/images/confusion_matrix.svg",
    "/api/modules/04/files/docs/images/hidden_strokes.svg",
    "/api/modules/05/files/docs/images/hand_filters.svg",
    "/api/modules/05/files/docs/images/learned_filters.svg",
    "/api/modules/05/files/docs/images/feature_hierarchy.svg",
    "/api/modules/05/files/docs/images/confusion_matrix.svg",
    "/api/modules/05/files/docs/images/shift_comparison.svg",
])
def test_serves_doc_images_as_svg(url):
    response = client.get(url)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")


def test_serves_lesson_04_text_canvas():
    response = client.get("/api/modules/04/files/my_digit.txt")
    assert response.status_code == 200
    assert "predict_my_digit.py" in response.text


def test_serves_learning_plan():
    assert "Learning Plan" in client.get("/api/plan").json()["markdown"]


@pytest.mark.parametrize("module_id", ["03", "04", "05"])
@pytest.mark.parametrize("path", [
    "../LEARNING_PLAN.md",
    "docs/../../curriculum.json",
    "..%2F..%2Fcurriculum.json",
    "../02-multilayer-backprop-1986/mlp.py",
    "/etc/passwd",
    "data/trained_model.npz",
    "data/trained_cnn.npz",
    "data/train-images-idx3-ubyte",
    "data/train-images-idx3-ubyte.gz",
])
def test_file_endpoint_stays_inside_the_lesson_folder_and_allowlist(module_id, path):
    assert client.get(f"/api/modules/{module_id}/files/{path}").status_code == 404


def test_unknown_module_has_no_docs_or_demo():
    assert client.get("/api/modules/99/docs/HISTORY").status_code == 404
    assert client.post("/api/modules/99/demo/trace", json={}).status_code == 404
    assert client.post("/api/modules/99/demo/jobs", json={}).status_code == 404


# ------------------------------------------------------- practical examples ---

def test_lists_practical_examples_and_their_module_links():
    curriculum = client.get("/api/modules").json()
    module_ids = {m["id"] for m in curriculum["modules"]}
    practicals = curriculum["practicals"]
    assert [p["id"] for p in practicals] == ["p1", "p2"]
    for practical in practicals:
        assert practical["builtOn"], "a practical example must say which modules it builds on"
        assert {b["id"] for b in practical["builtOn"]} <= module_ids
        assert not module_ids & {practical["id"]}, "practical ids must not clash with module ids"


@pytest.mark.parametrize("name", ["README", "HOW_IT_WORKS"])
def test_serves_practical_markdown(name):
    response = client.get(f"/api/modules/p1/docs/{name}")
    assert response.status_code == 200
    assert "sep-CMA-ES" in response.json()["markdown"]


def test_serves_practical_engine_code_as_plain_text():
    response = client.get("/api/modules/p1/files/engine/ai/trainer.js")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "class SeparableCmaTrainer" in response.text


@pytest.mark.parametrize("path", [
    "../../curriculum.json",
    "../../07-evolution-strategies-2001/es.py",
    "engine/../../../LEARNING_PLAN.md",
])
def test_practical_file_endpoint_stays_inside_its_folder(path):
    assert client.get(f"/api/modules/p1/files/{path}").status_code == 404


def test_racing_demo_runs_in_the_browser_not_the_backend():
    assert client.post("/api/modules/p1/demo/trace", json={}).status_code == 404


@pytest.mark.parametrize("name", ["README", "HOW_IT_WORKS"])
def test_serves_meaning_map_markdown(name):
    response = client.get(f"/api/modules/p2/docs/{name}")
    assert response.status_code == 200
    assert "word2vec" in response.json()["markdown"]


def test_serves_meaning_map_engine_and_corpus_as_plain_text():
    code = client.get("/api/modules/p2/files/engine/word2vec.js")
    assert code.status_code == 200
    assert "class Word2VecTrainer" in code.text
    corpus = client.get("/api/modules/p2/files/corpora/royal_kingdom.txt")
    assert corpus.status_code == 200
    assert corpus.headers["content-type"].startswith("text/plain")
    assert client.post("/api/modules/p2/demo/trace", json={}).status_code == 404


# ------------------------------------------------------------- lesson 01 ---

def test_perceptron_and_gate_matches_worked_example():
    t = trace("01", dataset="and")
    assert [e["mistakes"] for e in t["epochs"]] == [2, 3, 3, 2, 1, 0]
    assert t["converged"] is True
    final = t["steps"][-1]["after"]
    assert final == {"w": [2.0, 1.0], "b": -3.0}
    first = t["steps"][0]
    assert (first["x"], first["sum"], first["prediction"], first["error"]) == ([0.0, 0.0], 0.0, 1, -1)
    assert first["after"] == {"w": [0.0, 0.0], "b": -1.0}


def test_perceptron_xor_never_converges():
    t = trace("01", dataset="xor")
    assert t["converged"] is False
    assert len(t["epochs"]) == 20


def test_perceptron_iris_first_mistake_matches_docs():
    t = trace("01", dataset="iris")
    mistake = next(s for s in t["steps"] if s["error"] != 0)
    assert mistake["x"] == [4.5, 1.3] and mistake["error"] == -1
    assert [round(v, 4) for v in mistake["before"]["w"]] == [0.1394, -0.475]
    assert [round(v, 4) for v in mistake["after"]["w"]] == [-0.3106, -0.605]
    assert round(mistake["after"]["b"], 4) == -0.1
    assert [round(v, 2) for v in mistake["delta"]["w"]] == [-0.45, -0.13]
    assert [e["mistakes"] for e in t["epochs"]] == [12, 0]
    assert t["epochs"][-1]["testAccuracy"] == 1.0


# ------------------------------------------------------------- lesson 02 ---

def test_mlp_xor_trace_shape_and_result():
    t = trace("02", dataset="xor")
    assert t["resolution"] == "step" and t["totalSteps"] == 20000
    assert len(t["steps"]) == 20000 and len(t["epochs"]) == 5000
    assert len(t["paramNames"]) == len(t["initial"]) == 9
    assert t["epochs"][-1]["trainAccuracy"] == 1.0
    assert round(t["epochs"][0]["loss"], 4) == 0.1404
    assert round(t["epochs"][-1]["loss"], 4) == 0.0001


def test_mlp_first_step_matches_train_xor_trace():
    d = client.post("/api/modules/02/demo/step", json={"params": {"dataset": "xor"}, "i": 1}).json()
    assert [round(h, 4) for h in d["hidden"]] == [0.4977, 0.4748]
    assert round(d["out"], 4) == 0.4044
    assert round(d["deltaOut"], 4) == 0.0974
    assert [round(v, 4) for v in d["deltaHidden"]] == [0.0074, 0.0140]
    assert round(d["after"]["bOut"], 4) == -0.9097
    assert round(d["outAfter"], 4) == 0.3698


@pytest.mark.parametrize("i", [1, 2, 7, 4321, 20000])
def test_mlp_step_detail_agrees_with_trace(i):
    t = trace("02", dataset="xor")
    d = client.post("/api/modules/02/demo/step", json={"params": {"dataset": "xor"}, "i": i}).json()
    a = d["after"]
    flat = []
    for w, b in zip(a["wHidden"], a["bHidden"]):
        flat += [*w, b]
    flat += [*a["wOut"], a["bOut"]]
    assert [round(v, 6) for v in flat] == t["steps"][i - 1]["w"]
    assert (d["epoch"], d["k"]) == (t["steps"][i - 1]["epoch"], t["steps"][i - 1]["k"])


def test_mlp_stuck_seed_matches_docs():
    t = trace("02", dataset="xor", seed=3)
    assert t["epochs"][-1]["trainAccuracy"] == 0.75
    assert round(t["epochs"][-1]["loss"], 4) == 0.0668


def test_mlp_circle_matches_train_circle():
    t = trace("02", dataset="circle")
    assert t["resolution"] == "epoch" and t["steps"] == []
    assert len(t["epochs"]) == 1000 and len(t["paramNames"]) == 25
    assert round(t["epochs"][-1]["testAccuracy"], 4) == round(58 / 60, 4)


@pytest.mark.parametrize("body, status", [
    ({"dataset": "xor", "lr": 0}, 422),
    ({"dataset": "xor", "hidden": 99}, 422),
    ({"dataset": "nope"}, 422),
    ({"dataset": "circle", "epochs": 10000}, 400),
])
def test_rejects_bad_or_too_heavy_params(body, status):
    assert client.post("/api/modules/02/demo/trace", json=body).status_code == status


# ------------------------------------------------------------- lesson 03 ---

def test_softmax_iris_trace_and_worked_step_match_docs():
    t = trace("03", dataset="iris")
    assert t["kind"] == "softmax"
    assert t["resolution"] == "step"
    assert t["batchesPerEpoch"] == 8 and t["totalUpdates"] == 3200
    assert len(t["steps"]) == 3200 and len(t["epochs"]) == 400
    assert len(t["paramNames"]) == len(t["initial"]) == 39
    assert round(t["epochs"][0]["loss"], 4) == 1.1858
    assert round(t["epochs"][-1]["loss"], 4) == 0.1432
    assert round(t["epochs"][-1]["trainAccuracy"], 4) == round(116 / 120, 4)
    assert round(t["epochs"][-1]["testAccuracy"], 4) == round(28 / 30, 4)
    assert t["epochs"][-1]["confusion"] == [[11, 0, 0], [0, 10, 1], [0, 1, 7]]

    # Worked step #1 matches `python3 train_iris.py --trace`
    d = client.post("/api/modules/03/demo/step", json={"params": {"dataset": "iris"}, "i": 1}).json()
    assert d["x"] == [1.5, 0.3] and d["target"] == 0
    assert [round(v, 4) for v in d["zOut"]] == [0.5392, 0.2975, 0.2141]
    assert [round(v, 4) for v in d["probs"]] == [0.3987, 0.3132, 0.2881]
    assert round(d["exampleLoss"], 4) == 0.9194
    assert [round(v, 4) for v in d["deltaOut"]] == [-0.6013, 0.3132, 0.2881]
    assert [round(v, 4) for v in d["avgDeltaOut"]] == [0.3431, -0.0873, -0.2558]
    assert round(d["batchLossBefore"], 4) == 1.3171
    assert round(d["batchLossAfter"], 4) == 1.2416
    assert round(d["probsAfter"][0], 4) == 0.3605


@pytest.mark.parametrize("i", [1, 2, 8, 250, 3200])
def test_softmax_step_detail_agrees_with_trace(i):
    t = trace("03", dataset="iris")
    d = client.post("/api/modules/03/demo/step", json={"params": {"dataset": "iris"}, "i": i}).json()
    a = d["after"]
    flat = []
    for w, b in zip(a["wHidden"], a["bHidden"]):
        flat += [*w, b]
    for w, b in zip(a["wOut"], a["bOut"]):
        flat += [*w, b]
    assert [round(v, 6) for v in flat] == t["steps"][i - 1]["w"]
    assert (d["epoch"], d["batchIndex"]) == (t["steps"][i - 1]["epoch"], t["steps"][i - 1]["batchIndex"])


def test_softmax_zones_linear_vs_hidden_layer():
    lin = trace("03", dataset="zones", hidden=0, epochs=200)
    mlp_res = trace("03", dataset="zones", hidden=8, epochs=600)
    assert len(lin["paramNames"]) == 9
    assert lin["epochs"][-1]["testAccuracy"] < 0.50
    assert round(mlp_res["epochs"][-1]["testAccuracy"], 4) == round(44 / 48, 4)


@pytest.mark.parametrize("body, status", [
    ({"dataset": "iris", "batch_size": 7}, 422),
    ({"dataset": "iris", "loss_mode": "hinge"}, 422),
    ({"dataset": "iris", "hidden": 99}, 422),
    ({"dataset": "zones", "epochs": 2000}, 422),
    ({"dataset": "zones", "epochs": 1500, "lr": 0.5}, 400),
])
def test_softmax_validates_params(body, status):
    assert client.post("/api/modules/03/demo/trace", json=body).status_code == status


def test_softmax_tiny_grid_bridge_and_overfitting():
    res = client.post("/api/modules/03/demo/grid", json={})
    assert res.status_code == 200
    g = res.json()
    assert g["kind"] == "tiny_grid"
    assert g["parameterCount"] == 117
    assert len(g["snapshots"]) == 151
    assert round(g["snapshots"][-1]["testAccuracy"], 4) == round(59 / 60, 4)
    assert len(g["prototypes"]) == 3 and len(g["prototypes"][0]) == 15
    assert len(g["samples"]) == 12

    # Linear baseline (hidden = 0 -> 48 weights: 3 whole-digit 3x5 templates)
    lin = client.post("/api/modules/03/demo/grid", json={"hidden": 0}).json()
    assert lin["parameterCount"] == 48 and lin["snapshots"][-1]["wHidden"] == []

    # Mini-scale overfitting: 117 weights trained on just 6 grids memorise train (1.0) while test lags
    overfit = client.post("/api/modules/03/demo/grid", json={"train_size": 6, "epochs": 150}).json()
    assert overfit["snapshots"][-1]["trainAccuracy"] == 1.0
    assert overfit["snapshots"][-1]["testAccuracy"] < 0.95

    # Invalid params & non-grid modules
    assert client.post("/api/modules/03/demo/grid", json={"train_size": 999}).status_code == 422
    assert client.post("/api/modules/02/demo/grid", json={}).status_code == 404


# ------------------------------------------------------------- lesson 04 ---

def _run_job_to_completion(module_id: str, **params) -> tuple[dict, dict]:
    start = client.post(f"/api/modules/{module_id}/demo/jobs", json=params)
    assert start.status_code == 200, start.text
    job = start.json()
    job_id = job["jobId"]

    deadline = time.monotonic() + 120.0  # generous: CPUs in low-power mode train much slower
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


def test_digits_worked_step_and_background_job_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))

    # Train 1 epoch on full 60,000 MNIST so workedStep + epoch 1 match HOW_IT_WORKS.md
    job1, data = _run_job_to_completion("04", model="mlp", hidden=100, lr=0.5, epochs=1, batch_size=64, train_size=60000, seed=1)
    assert job1["cached"] is False
    assert data["kind"] == "digits"
    assert data["parameterCount"] == 79510
    assert len(data["snapshots"]) == 2

    # Epoch 0 & Epoch 1 numbers published in HOW_IT_WORKS.md section 6
    s0, s1 = data["snapshots"]
    assert round(s0["testLoss"], 4) == 2.3896
    assert round(s0["testAccuracy"], 4) == 0.1135
    assert round(s1["trainLoss"], 4) == 0.4247
    assert round(s1["testLoss"], 4) == 0.2533
    assert round(s1["trainAccuracy"], 4) == 0.9242
    assert round(s1["testAccuracy"], 4) == 0.9256

    # Worked step numbers published in HOW_IT_WORKS.md sections 3-5
    ws = data["workedStep"]
    assert ws["imageIndex"] == 45002 and ws["target"] == 1 and ws["nonZeroPixels"] == 76
    assert ws["hiddenPreview"] == [0.5320, 0.5802, 0.4967, 0.5612, 0.4453]
    assert ws["zOut"][1] == 0.7896
    assert ws["probsBefore"][1] == 0.2465
    assert ws["blame"][1] == -0.7535
    assert ws["lossBefore"] == 1.4003
    assert ws["batchLossBefore"] == 2.4125
    assert ws["batchLossAfter"] == 2.2066

    # Second submission with identical params must return immediately from persistent cache
    repeat = client.post(
        "/api/modules/04/demo/jobs",
        json={"model": "mlp", "hidden": 100, "lr": 0.5, "epochs": 1, "batch_size": 64, "train_size=60000" if False else "train_size": 60000, "seed": 1},
    ).json()
    assert repeat["status"] == "done" and repeat["cached"] is True
    assert repeat["jobId"] == job1["jobId"]


def test_digits_linear_baseline_matches_docs(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    _, data = _run_job_to_completion("04", model="linear", lr=0.5, epochs=15, batch_size=64, train_size=60000, seed=1)
    assert data["parameterCount"] == 7850
    s0 = data["snapshots"][0]
    s15 = data["snapshots"][-1]
    assert round(s0["testAccuracy"], 4) == 0.1666
    assert round(s15["trainLoss"], 4) == 0.2624
    assert round(s15["testAccuracy"], 4) == 0.9250


@pytest.mark.parametrize("bad_job_id", [
    "../curriculum",
    "0123456789abcdef/../x",
    "not-hex-16-chars",
    "0000000000000000",
])
def test_digits_job_id_rejects_traversal_and_missing(bad_job_id):
    assert client.get(f"/api/modules/04/demo/jobs/{bad_job_id}").status_code == 404
    assert client.get(f"/api/modules/04/demo/jobs/{bad_job_id}/result").status_code == 404


@pytest.mark.parametrize("body, status", [
    ({"model": "cnn"}, 422),
    ({"hidden": 999}, 422),
    ({"batch_size": 2}, 422),
    ({"epochs": 40, "train_size": 60000}, 400),
])
def test_digits_rejects_invalid_or_excessive_params(body, status):
    assert client.post("/api/modules/04/demo/jobs", json=body).status_code == status


# ------------------------------------------------------------- lesson 05 ---

def test_cnn_worked_step_epoch_1_and_cache_match_docs(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))

    # 1 epoch on full 60,000 MNIST verifies workedStep + epoch 0/1 numbers published in HOW_IT_WORKS.md
    job1, data = _run_job_to_completion("05", train_size=60000, epochs=1, lr=0.05, batch_size=64, seed=1)
    assert job1["cached"] is False
    assert data["kind"] == "cnn"
    assert data["parameterCount"] == 5142
    assert data["mlpParameterCount"] == 79510
    assert data["layerParams"] == {"conv1": 156, "conv2": 2416, "fc": 2570, "total": 5142}
    assert len(data["handFilters"]) == 4
    assert len(data["snapshots"]) == 2
    assert [pt["dx"] for pt in data["shiftCurve"]] == [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    # Epoch 0 & Epoch 1 metrics from HOW_IT_WORKS.md section 8
    s0, s1 = data["snapshots"]
    assert round(s0["testLoss"], 4) == 2.3387
    assert round(s0["testAccuracy"], 4) == 0.0921
    assert round(s1["trainLoss"], 4) == 0.3192
    assert round(s1["testLoss"], 4) == 0.1050
    assert round(s1["trainAccuracy"], 4) == 0.9646
    assert round(s1["testAccuracy"], 4) == 0.9685

    # Worked step numbers from HOW_IT_WORKS.md section 7 (`train_cnn.py --trace`)
    ws = data["workedStep"]
    assert ws["imageIndex"] == 45002 and ws["target"] == 1 and ws["nonZeroPixels"] == 76
    assert (ws["patchRow"], ws["patchCol"]) == (11, 13)
    assert ws["dotSum"] == 0.8409 and ws["reluVal"] == 0.8409
    assert (ws["poolRow"], ws["poolCol"]) == (5, 6) and ws["poolVal"] == 0.8409
    assert ws["conv1ActivePct"] == 14.6 and ws["conv2ActivePct"] == 46.8
    assert ws["zOut"][1] == -0.1210 and ws["probsBefore"][1] == 0.1013
    assert ws["blame"][1] == -0.8987
    assert ws["lossBefore"] == 2.2894 and ws["lossAfter"] == 2.1638
    assert ws["batchLossBefore"] == 2.3396 and ws["batchLossAfter"] == 2.2379

    # Repeat submission must return immediately from persistent cache
    repeat = client.post(
        "/api/modules/05/demo/jobs",
        json={"train_size": 60000, "epochs": 1, "lr": 0.05, "batch_size": 64, "seed": 1},
    ).json()
    assert repeat["status"] == "done" and repeat["cached"] is True
    assert repeat["jobId"] == job1["jobId"]


@pytest.mark.parametrize("body, status", [
    ({"train_size": 10}, 422),
    ({"epochs": 50}, 422),
    ({"lr": 0}, 422),
    ({"batch_size": 4}, 422),
    ({"epochs": 20, "train_size": 60000}, 400),
])
def test_cnn_rejects_invalid_or_excessive_params(body, status):
    assert client.post("/api/modules/05/demo/jobs", json=body).status_code == status


# ------------------------------------------------------------- lesson 07 ---

def test_evolution_valley_trace_matches_worked_example():
    t = trace("07", problem="valley")
    assert t["kind"] == "evolution_valley" and t["method"] == "sep-CMA-ES"
    assert t["startHeight"] == 141.0
    assert len(t["generations"]) == 60
    g1 = t["generations"][0]
    # docs/HOW_IT_WORKS.md section 6 (python3 train_valley.py --trace)
    assert g1["candidates"][3] == pytest.approx([-2.3480, -1.0265], abs=1e-4)
    assert g1["heights"][3] == pytest.approx(93.3399, abs=1e-4)
    assert g1["mean"] == pytest.approx([-2.6879, -1.1872], abs=1e-4)
    assert g1["meanHeight"] == pytest.approx(109.2743, abs=1e-4)
    assert g1["sigma"] == pytest.approx(0.4952, abs=1e-4)
    # section 7: best height 1.25e-13 after 480 scores
    last = t["generations"][-1]
    assert last["evaluations"] == 480
    assert last["bestHeight"] == pytest.approx(1.25e-13, rel=0.01)
    assert len(t["grid"]["log1pHeight"]) == t["grid"]["w"] * t["grid"]["h"]


@pytest.mark.parametrize("method, generations, best", [
    ("one_plus_one", 480, 1.12e-07),
    ("rank", 60, 2.49e-03),
])
def test_evolution_valley_other_methods_match_docs(method, generations, best):
    t = trace("07", problem="valley", method=method)
    assert len(t["generations"]) == generations
    assert t["generations"][-1]["bestHeight"] == pytest.approx(best, rel=0.01)


def test_evolution_cartpole_trace_matches_docs():
    t = trace("07", problem="cartpole")
    assert t["kind"] == "evolution_cartpole" and t["nParams"] == 49
    assert t["zeroSteps"] == [10, 8, 8, 10, 12, 8, 11, 9]
    gens = t["generations"]
    assert len(gens) == 30
    # docs/HOW_IT_WORKS.md section 8 table
    assert gens[0]["champion"] == pytest.approx(0.032, abs=5e-4)
    first_solved = next(g for g in gens if g["balanced"] == 8)
    assert (first_solved["generation"], first_solved["evaluations"]) == (14, 224)
    assert next(g for g in gens if g["genMedian"] == 1.0)["generation"] == 23
    # every new champion's runs are recorded, starting with the all-zero network
    assert t["runs"][0]["generation"] == 0
    assert [r["steps"] for r in t["runs"][0]["runs"]] == t["zeroSteps"]
    solved_run = t["runs"][first_solved["runIndex"]]
    assert all(r["steps"] == 1000 for r in solved_run["runs"])
    assert len(solved_run["runs"][0]["x"]) == 1001


@pytest.mark.parametrize("body", [
    {"problem": "maze"},
    {"method": "adam"},
    {"popsize": 2},
    {"generations": 5000},
    {"stretch": 0.5},
])
def test_evolution_rejects_bad_params(body):
    assert client.post("/api/modules/07/demo/trace", json=body).status_code == 422


# ------------------------------------------------------------ public mode ---

def test_public_mode_is_off_by_default():
    site = client.get("/api/modules").json()["site"]
    assert site == {"publicMode": False, "pretrained": {}}


def test_pretrained_runs_are_valid_settings_of_real_demos():
    from app import public
    from app.main import DEMOS

    for demo_key, runs in public.PRETRAINED.items():
        assert runs, demo_key
        for label, body in runs:
            DEMOS[demo_key].Params.model_validate(body)  # raises if the page's settings drifted
            assert label


def test_public_mode_serves_cached_runs_and_refuses_new_training(monkeypatch, tmp_path):
    from app import public

    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(public, "PUBLIC_MODE", True)
    site = client.get("/api/modules").json()["site"]
    assert site["publicMode"] is True
    assert site["pretrained"]["embeddings"] == ["Alice in Wonderland", "Royal & everyday stories"]

    royal = dict(public.PRETRAINED["embeddings"][1][1])
    refused = client.post("/api/modules/06b/demo/jobs", json=royal)
    assert refused.status_code == 403
    assert "turned off on the public site" in refused.json()["detail"]

    # Once the run is in the cache (as `python -m app.warm` leaves it), it is served.
    monkeypatch.setattr(public, "PUBLIC_MODE", False)
    status = client.post("/api/modules/06b/demo/jobs", json=royal).json()
    for _ in range(300):
        if status["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
        status = client.get(f"/api/modules/06b/demo/jobs/{status['jobId']}").json()
    assert status["status"] == "done"
    monkeypatch.setattr(public, "PUBLIC_MODE", True)
    served = client.post("/api/modules/06b/demo/jobs", json=royal)
    assert served.status_code == 200 and served.json()["cached"] is True

    # Light lessons stay live.
    assert client.post("/api/modules/01/demo/trace", json={"seed": 77}).status_code == 200
