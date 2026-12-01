"""HTTP API for the learning web app.

Content (curriculum, markdown, images) is read straight from the repository,
and demos run the lessons' own Python code. No database is needed: every
demo result is a deterministic function of its parameters, cached in memory
for tiny lessons (01-02) and on a persistent volume via `jobs.py` for heavier
lessons (03+).

TODO(security): Authentication, session cookies, CSRF tokens, and per-user
rate-limiting/RBAC are intentionally omitted because this service is a local,
stateless, read-only textbook viewer with no user accounts, secrets, or PII.
On the public site (PUBLIC_MODE=1, see public.py) heavy training is turned off
and the host's nginx rate-limits /api/ per client IP.
"""

import json
from functools import lru_cache

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError

from . import content, public
from .demos import cnn, digits, embeddings, evolution, mlp, perceptron, rnn, softmax, transformer
from .jobs import JobFailed, JobNotFound, JobNotReady, jobs

app = FastAPI(title="ML history learning modules")
app.add_middleware(GZipMiddleware, minimum_size=1000)

# demo key (curriculum.json "demo" field) -> module with Params, trace() and optionally step_detail()
DEMOS = {
    "perceptron": perceptron,
    "mlp": mlp,
    "softmax": softmax,
    "digits": digits,
    "cnn": cnn,
    "rnn": rnn,
    "embeddings": embeddings,
    "transformer": transformer,
    "evolution": evolution,
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


def _not_found(exc):
    return HTTPException(status_code=404, detail=str(exc))


def _demo_for(module_id):
    try:
        module = content.get_module(module_id)
    except content.NotFound as exc:
        raise _not_found(exc)
    demo_key = module.get("demo") or ""
    demo = DEMOS.get(demo_key)
    if demo is None:
        raise HTTPException(status_code=404, detail=f"module {module_id!r} has no demo yet")
    return demo_key, demo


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


@lru_cache(maxsize=32)
def _cached_grid_trace(demo_key, params_json):
    demo = DEMOS[demo_key]
    return json.dumps(demo.grid_trace(demo.GridParams.model_validate_json(params_json)), separators=(",", ":"))


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/modules")
def list_modules():
    # "site" tells the frontend whether this is the public site (see public.py).
    return {**content.curriculum(), "site": public.site_info()}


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
    demo_key, demo = _demo_for(module_id)
    params = _parse(demo.Params, body)
    try:
        return Response(_cached_trace(demo_key, params.model_dump_json()), media_type="application/json")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/modules/{module_id}/demo/step")
def demo_step(module_id: str, body: dict = Body(default_factory=dict)):
    _, demo = _demo_for(module_id)
    if not hasattr(demo, "step_detail"):
        raise HTTPException(status_code=404, detail="this demo includes every step in its trace")
    request = _parse(demo.StepRequest, body)
    try:
        return demo.step_detail(request.params, request.i)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/modules/{module_id}/demo/grid")
def demo_grid(module_id: str, body: dict = Body(default_factory=dict)):
    demo_key, demo = _demo_for(module_id)
    if not hasattr(demo, "grid_trace"):
        raise HTTPException(status_code=404, detail="this demo has no grid bridge mode")
    params = _parse(demo.GridParams, body)
    try:
        return Response(_cached_grid_trace(demo_key, params.model_dump_json()), media_type="application/json")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------------- #
# Background training jobs + persistent volume cache (Lesson 04+)
# ---------------------------------------------------------------------- #
@app.post("/api/modules/{module_id}/demo/jobs")
def start_demo_job(module_id: str, body: dict = Body(default_factory=dict)):
    demo_key, demo = _demo_for(module_id)
    params = _parse(demo.Params, body)
    # Run synchronous parameter bounds checks up front if the demo validates totals
    if demo_key == "digits" and params.epochs * params.train_size > digits.MAX_IMAGE_UPDATES:
        raise HTTPException(
            status_code=400,
            detail=f"epochs × train_size = {params.epochs * params.train_size:,} exceeds limit ({digits.MAX_IMAGE_UPDATES:,})",
        )
    if demo_key == "cnn" and params.epochs * params.train_size > cnn.MAX_IMAGE_UPDATES:
        raise HTTPException(
            status_code=400,
            detail=f"epochs × train_size = {params.epochs * params.train_size:,} exceeds limit ({cnn.MAX_IMAGE_UPDATES:,})",
        )
    if hasattr(demo, "validate_params"):
        try:
            demo.validate_params(params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if public.PUBLIC_MODE and not jobs.is_cached(demo_key, demo, params):
        # The public site only serves runs trained in advance (python -m app.warm).
        raise HTTPException(status_code=403, detail=public.locked_message(demo_key))
    return jobs.submit(demo_key, demo, params)


@app.get("/api/modules/{module_id}/demo/jobs/{job_id}")
def get_demo_job(module_id: str, job_id: str):
    _demo_for(module_id)
    try:
        return jobs.status(job_id)
    except JobNotFound as exc:
        raise _not_found(exc)


@app.get("/api/modules/{module_id}/demo/jobs/{job_id}/result")
def get_demo_job_result(module_id: str, job_id: str, request: Request):
    _demo_for(module_id)
    try:
        accept_enc = request.headers.get("accept-encoding", "")
        if "gzip" in accept_enc:
            gz_bytes = jobs.read_gzipped(job_id)
            return Response(
                gz_bytes,
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return Response(jobs.read_json_bytes(job_id), media_type="application/json")
    except JobNotFound as exc:
        raise _not_found(exc)
    except JobNotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except JobFailed as exc:
        raise HTTPException(status_code=400, detail=str(exc))
