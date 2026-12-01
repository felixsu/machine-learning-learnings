"""Training trace for Lesson 07 (evolution strategies & neuroevolution).

Runs the lesson's own code via `lesson_loader.load`:
  * valley:   `train_valley.run` on the stretched valley, exactly like
              `python3 train_valley.py`, recording every generation's candidates,
              scores, mean, sigma and per-axis step sizes, plus a height grid
              for the background picture.
  * cartpole: `train_cartpole.train` (neuroevolution of the 4 -> 8 -> 1 policy),
              recording per-generation champion / best / median scores, and the
              champion's run from all 8 start states each time a new champion
              appears, so the browser can animate the cart and pole.

Both finish in about a second, so they use the synchronous /demo/trace endpoint
(cached in memory by main.py).
"""

import sys
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "07-evolution-strategies-2001"
GRID_W, GRID_H = 70, 50


class Params(BaseModel):
    problem: Literal["valley", "cartpole"] = "valley"
    method: Literal["one_plus_one", "rank", "sep_cma"] = "sep_cma"
    popsize: Optional[int] = Field(default=None, ge=4, le=64)
    sigma: float = Field(default=0.5, gt=0, le=2)
    generations: Optional[int] = Field(default=None, ge=1, le=480)
    stretch: float = Field(default=20.0, ge=1, le=200)
    seed: int = Field(default=0, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        if self.popsize is None:
            self.popsize = 8 if self.problem == "valley" else 16
        if self.generations is None:
            # The lesson's budget: 480 scores. (1+1)-ES spends it one child per generation.
            per_gen = 1 if self.method == "one_plus_one" else self.popsize
            self.generations = max(1, 480 // per_gen)
        if self.problem == "cartpole" and self.method == "one_plus_one":
            self.generations = min(self.generations, 480)
        return self


def _load_lesson_modules():
    folder_dir = str(lesson_path(FOLDER))
    added = folder_dir not in sys.path
    if added:
        sys.path.insert(0, folder_dir)
    try:
        return {
            "es": load(FOLDER, "es.py"),
            "valley": load(FOLDER, "train_valley.py"),
            "cartpole": load(FOLDER, "cartpole.py"),
            "train_cartpole": load(FOLDER, "train_cartpole.py"),
            "policy": load(FOLDER, "policy.py"),
        }
    finally:
        if added and folder_dir in sys.path:
            sys.path.remove(folder_dir)


def _r(values, digits=5):
    return [round(float(v), digits) for v in np.ravel(values)]


def trace(p: Params):
    lesson = _load_lesson_modules()
    if p.problem == "valley":
        return _valley_trace(p, lesson)
    return _cartpole_trace(p, lesson)


# ---------------------------------------------------------------------- #
# Valley: the search cloud on a 2D landscape
# ---------------------------------------------------------------------- #
def _valley_trace(p, lesson):
    tv = lesson["valley"]
    generations = []
    prev_mean = [np.array(tv.START, dtype=float)]

    def record(opt, candidates, scores):
        steps = tv.step_sizes(opt)
        generations.append({
            "generation": opt.generation,
            "evaluations": opt.evaluations,
            "candidates": [_r(c) for c in candidates],
            "heights": _r(-np.asarray(scores), 6),
            "meanBefore": _r(prev_mean[0]),
            "mean": _r(opt.mean),
            "meanHeight": round(float(tv.height(opt.mean, p.stretch)[0]), 8),
            "best": _r(opt.best[0]),
            "bestHeight": float(-opt.best[1]),
            "sigma": float(opt.sigma),
            "steps": [float(s) for s in steps],
        })
        prev_mean[0] = np.array(opt.mean, dtype=float)

    opt = tv.run(p.method, p.seed, p.popsize, p.sigma, p.generations, record, stretch=p.stretch)

    xs = np.linspace(*tv.VIEW_X, GRID_W)
    ys = np.linspace(*tv.VIEW_Y, GRID_H)
    gx, gy = np.meshgrid(xs, ys)
    grid = tv.height(np.stack([gx.ravel(), gy.ravel()], axis=1), p.stretch).reshape(GRID_H, GRID_W)

    return {
        "kind": "evolution_valley",
        "params": p.model_dump(),
        "method": opt.name,
        "start": list(tv.START),
        "optimum": list(tv.OPTIMUM),
        "startHeight": float(tv.height(tv.START, p.stretch)[0]),
        "view": {"x": list(tv.VIEW_X), "y": list(tv.VIEW_Y)},
        "grid": {"w": GRID_W, "h": GRID_H, "log1pHeight": _r(np.log1p(grid), 4)},
        "generations": generations,
    }


# ---------------------------------------------------------------------- #
# Cart-pole: neuroevolution of the pole balancer
# ---------------------------------------------------------------------- #
def _cartpole_trace(p, lesson):
    cp, tc, policy = lesson["cartpole"], lesson["train_cartpole"], lesson["policy"]
    starts = cp.load_starts()
    generations = []
    runs = []                       # one entry per distinct champion
    last_champion = [None]

    def champion_runs(theta):
        out = []
        for start in starts:
            steps, states = cp.run_episode(theta, start, record=True)
            arr = np.array(states)
            out.append({"steps": int(steps), "x": _r(arr[:, 0], 4), "angle": _r(arr[:, 2], 4)})
        return out

    runs.append({"generation": 0, "runs": champion_runs(policy.initial_theta())})

    def record(opt, candidates, scores):
        theta, _ = opt.best
        champ_steps = cp.score_population(theta, starts)[1][0]
        if last_champion[0] is None or not np.array_equal(theta, last_champion[0]):
            last_champion[0] = np.array(theta)
            runs.append({"generation": opt.generation, "runs": champion_runs(theta)})
        generations.append({
            "generation": opt.generation,
            "evaluations": opt.evaluations,
            "champion": round(float(champ_steps.mean() / cp.MAX_STEPS), 5),
            "championSteps": [int(s) for s in champ_steps],
            "balanced": int((champ_steps == cp.MAX_STEPS).sum()),
            "genBest": round(float(np.max(scores)), 5),
            "genMedian": round(float(np.median(scores)), 5),
            "scores": _r(np.sort(scores)[::-1], 4),
            "sigma": float(opt.sigma),
            "runIndex": len(runs) - 1,
        })

    opt = tc.train(p.method, p.popsize, p.sigma, p.generations, p.seed, record)
    zero_steps = cp.score_population(policy.initial_theta(), starts)[1][0]
    return {
        "kind": "evolution_cartpole",
        "params": p.model_dump(),
        "method": opt.name,
        "nParams": policy.N_PARAMS,
        "hidden": policy.N_HIDDEN,
        "maxSteps": cp.MAX_STEPS,
        "dt": cp.DT,
        "xLimit": cp.X_LIMIT,
        "angleLimit": cp.ANGLE_LIMIT,
        "starts": [_r(s, 4) for s in starts],
        "zeroSteps": [int(s) for s in zero_steps],
        "generations": generations,
        "runs": runs,
    }
