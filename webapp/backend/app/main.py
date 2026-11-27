"""HTTP API for the learning web app.

Content (curriculum, markdown, images) is read straight from the repository,
and demos run the lessons' own Python code. No database is needed: every
demo result is a deterministic function of its parameters, so a small
in-memory cache is enough.
"""

import json
from functools import lru_cache

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError

from . import content
from .demos import mlp, perceptron

app = FastAPI(title="ML history learning modules")
app.add_middleware(GZipMiddleware, minimum_size=1000)

# demo key (curriculum.json "demo" field) -> module with Params, trace() and optionally step_detail()
DEMOS = {"perceptron": perceptron, "mlp": mlp}


def _not_found(exc):
    return HTTPException(status_code=404, detail=str(exc))


def _demo_for(module_id):
    try:
        module = content.get_module(module_id)
    except content.NotFound as exc:
        raise _not_found(exc)
    demo = DEMOS.get(module.get("demo") or "")
    if demo is None:
        raise HTTPException(status_code=404, detail=f"module {module_id!r} has no demo yet")
    return demo


def _parse(model, body):
    try:
        return model.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json(include_url=False)))


@lru_cache(maxsize=32)
def _cached_trace(demo_key, params_json):
    """Serialized once, so repeat requests skip both training and JSON encoding."""
    demo = DEMOS[demo_key]
    return json.dumps(demo.trace(demo.Params.model_validate_json(params_json)), separators=(",", ":"))


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/modules")
def list_modules():
    return content.curriculum()


@app.get("/api/modules/{module_id}")
def get_module(module_id: str):
    try:
        return content.get_module(module_id)
    except content.NotFound as exc:
        raise _not_found(exc)


@app.get("/api/modules/{module_id}/docs/{name}")
def get_doc(module_id: str, name: str):
    try:
        return {"name": name, "markdown": content.read_doc(module_id, name)}
    except content.NotFound as exc:
        raise _not_found(exc)


@app.get("/api/modules/{module_id}/files/{path:path}")
def get_file(module_id: str, path: str):
    try:
        file_path, media_type = content.resolve_file(module_id, path)
    except content.NotFound as exc:
        raise _not_found(exc)
    return FileResponse(file_path, media_type=media_type)


@app.get("/api/plan")
def get_plan():
    return {"markdown": content.read_plan()}


@app.post("/api/modules/{module_id}/demo/trace")
def demo_trace(module_id: str, body: dict = Body(default_factory=dict)):
    demo = _demo_for(module_id)
    params = _parse(demo.Params, body)
    demo_key = content.get_module(module_id)["demo"]
    try:
        return Response(_cached_trace(demo_key, params.model_dump_json()), media_type="application/json")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/modules/{module_id}/demo/step")
def demo_step(module_id: str, body: dict = Body(default_factory=dict)):
    demo = _demo_for(module_id)
    if not hasattr(demo, "step_detail"):
        raise HTTPException(status_code=404, detail="this demo includes every step in its trace")
    request = _parse(demo.StepRequest, body)
    try:
        return demo.step_detail(request.params, request.i)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
