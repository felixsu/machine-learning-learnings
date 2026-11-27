"""Import a lesson's own Python file (e.g. 01-perceptron-1958/perceptron.py).

Lesson folders start with digits, so they can't be imported as packages.
We load the file by path instead, so the web app runs exactly the same
code the lesson's command-line scripts run.
"""

import importlib.util
import sys
from functools import lru_cache

from .content import CONTENT_ROOT


@lru_cache(maxsize=None)
def load(folder, filename):
    path = CONTENT_ROOT / folder / filename
    name = f"lesson_{folder.replace('-', '_')}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def lesson_path(folder, *parts):
    return CONTENT_ROOT.joinpath(folder, *parts)
