"""The web app must reproduce the numbers published in the lesson docs."""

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
    assert [m["id"] for m in modules] == ["01", "02", "03", "04", "05a", "05b", "05c"]
    assert [m["status"] for m in modules[:2]] == ["done", "done"]


@pytest.mark.parametrize("name", ["README", "HISTORY", "HOW_IT_WORKS"])
def test_serves_lesson_markdown(name):
    response = client.get(f"/api/modules/02/docs/{name}")
    assert response.status_code == 200
    assert response.json()["markdown"].startswith("#")


def test_serves_doc_images_as_svg():
    response = client.get("/api/modules/02/files/docs/images/circle_all_lines.svg")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")


def test_serves_learning_plan():
    assert "Learning Plan" in client.get("/api/plan").json()["markdown"]


@pytest.mark.parametrize("path", [
    "../LEARNING_PLAN.md",
    "docs/../../curriculum.json",
    "..%2F..%2Fcurriculum.json",
    "../02-multilayer-backprop-1986/mlp.py",
    "/etc/passwd",
])
def test_file_endpoint_stays_inside_the_lesson_folder(path):
    assert client.get(f"/api/modules/01/files/{path}").status_code == 404


def test_planned_module_has_no_docs_or_demo():
    assert client.get("/api/modules/03/docs/HISTORY").status_code == 404
    assert client.post("/api/modules/03/demo/trace", json={}).status_code == 404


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
