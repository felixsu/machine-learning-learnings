"""Reading lesson content from the repository: curriculum, markdown, files.

The repository itself is the single source of truth. In Docker it is
bind-mounted read-only at /content; locally it's the repo root.
"""

import json
import os
from pathlib import Path

def _content_root():
    if os.environ.get("CONTENT_ROOT"):
        return Path(os.environ["CONTENT_ROOT"]).resolve()
    return Path(__file__).resolve().parents[3]   # running from a checkout: webapp/backend/app -> repo root


CONTENT_ROOT = _content_root()

DOC_PATHS = {
    "README": "README.md",
    "HISTORY": "docs/HISTORY.md",
    "HOW_IT_WORKS": "docs/HOW_IT_WORKS.md",
}

# Only these file types may be served from a lesson folder.
FILE_TYPES = {
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".py": "text/plain; charset=utf-8",
    ".js": "text/plain; charset=utf-8",      # practical examples' engine code, shown in the Code view
    ".json": "text/plain; charset=utf-8",
    ".csv": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}


class NotFound(Exception):
    pass


def curriculum():
    with open(CONTENT_ROOT / "curriculum.json", encoding="utf-8") as f:
        return json.load(f)


def get_module(module_id):
    """A history module or a practical example: they share one id space and one set of endpoints."""
    data = curriculum()
    for module in data["modules"] + data.get("practicals", []):
        if module["id"] == module_id:
            return module
    raise NotFound(f"unknown module {module_id!r}")


def module_folder(module_id):
    module = get_module(module_id)
    if not module.get("folder"):
        raise NotFound(f"module {module_id!r} has not been built yet")
    folder = (CONTENT_ROOT / module["folder"]).resolve()
    if not folder.is_dir():
        raise NotFound(f"folder for module {module_id!r} is missing")
    return folder


def read_doc(module_id, name):
    if name not in DOC_PATHS:
        raise NotFound(f"unknown document {name!r}")
    path = module_folder(module_id) / DOC_PATHS[name]
    if not path.is_file():
        raise NotFound(f"{name} not found for module {module_id!r}")
    return path.read_text(encoding="utf-8")


def read_plan():
    return (CONTENT_ROOT / "LEARNING_PLAN.md").read_text(encoding="utf-8")


def resolve_file(module_id, relative_path):
    """Return (path, media_type) for a file inside the module folder.

    Rejects anything that resolves outside the folder (e.g. '../') and any
    file type that isn't whitelisted.
    """
    folder = module_folder(module_id)
    path = (folder / relative_path).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise NotFound("file not found")
    media_type = FILE_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise NotFound("file type not served")
    return path, media_type
