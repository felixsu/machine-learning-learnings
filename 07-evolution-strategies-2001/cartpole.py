"""
The cart-pole: balance a stick on a cart by pushing left or right
=================================================================

The classic control problem of Barto, Sutton & Anderson (1983), with their
physics constants. A pole is hinged on top of a cart that rolls on a 4.8 m
track. Every 0.02 s the controller pushes the cart left or right with 10 N.
The run fails when the pole tips more than 12 degrees or the cart leaves the
track.

It is the perfect "score only" problem: there is no label telling the
controller which way to push at each moment. We only learn, at the end, how
many steps it survived. That number is the score evolution strategies use.

Two ways to run it, kept side by side so they can be checked against each
other (tests/test_lesson_07 in the web app does that):

  run_episode()     one controller, one start state, a readable for-loop
  score_population  every controller x every start state at once (numpy), fast
"""

import csv
import math
import os

import numpy as np

from policy import forward

HERE = os.path.dirname(os.path.abspath(__file__))

GRAVITY = 9.8          # m/s^2
CART_MASS = 1.0        # kg
POLE_MASS = 0.1        # kg
HALF_LENGTH = 0.5      # m, from the hinge to the pole's centre
FORCE = 10.0           # N, one push left or right
DT = 0.02              # s per step (50 steps per second)
X_LIMIT = 2.4          # m, the cart must stay on the track
ANGLE_LIMIT = 12 * math.pi / 180   # radians
MAX_STEPS = 1000       # 20 seconds counts as "balanced"

TOTAL_MASS = CART_MASS + POLE_MASS
POLE_MOMENT = POLE_MASS * HALF_LENGTH

# Inputs are scaled to roughly -1..+1 before they reach the network, like the
# racing car's 23 features. A raw velocity of 2.0 next to an angle of 0.05
# would otherwise drown the angle out.
OBS_SCALE = np.array([X_LIMIT, 2.0, ANGLE_LIMIT, 2.0])


def load_starts(path=None):
    """The fixed start states every controller is tested on (data/cartpole_starts.csv).

    Fixed starts make every score reproducible: the same weights always get
    the same score, so a better score really means a better controller.
    """
    path = path or os.path.join(HERE, "data", "cartpole_starts.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["x"]), float(r["x_dot"]), float(r["theta"]), float(r["theta_dot"])]
                     for r in rows])


def physics_step(state, push_right):
    """Advance the cart and pole by one 0.02 s step (Euler integration).

    `state` is (x, x_dot, theta, theta_dot) and may be a single state or an
    (n, 4) array of states. These are the equations of motion from Barto,
    Sutton & Anderson (1983), as used in OpenAI Gym's CartPole.
    """
    x, x_dot, theta, theta_dot = np.moveaxis(np.asarray(state, dtype=float), -1, 0)
    force = np.where(push_right, FORCE, -FORCE)
    cos, sin = np.cos(theta), np.sin(theta)
    temp = (force + POLE_MOMENT * theta_dot ** 2 * sin) / TOTAL_MASS
    theta_acc = (GRAVITY * sin - cos * temp) / (
        HALF_LENGTH * (4.0 / 3.0 - POLE_MASS * cos ** 2 / TOTAL_MASS))
    x_acc = temp - POLE_MOMENT * theta_acc * cos / TOTAL_MASS
    return np.stack([x + DT * x_dot,
                     x_dot + DT * x_acc,
                     theta + DT * theta_dot,
                     theta_dot + DT * theta_acc], axis=-1)


def failed(state):
    state = np.asarray(state)
    return (np.abs(state[..., 0]) > X_LIMIT) | (np.abs(state[..., 2]) > ANGLE_LIMIT)


def decide(output):
    """The network's one output becomes a discrete push: >= 0 means right.

    Like the racing car's pedals: the network is smooth, the controls are
    on/off. That on/off step is why there is no useful gradient here.
    """
    return output >= 0


def run_episode(theta, start, max_steps=MAX_STEPS, record=False):
    """Balance from one start state with one controller. Returns (steps, states).

    `states` is the list of (x, x_dot, angle, angle_dot) per step if `record`.
    """
    state = np.array(start, dtype=float)
    states = [state.tolist()] if record else None
    for step in range(max_steps):
        out = forward(theta, state / OBS_SCALE)
        state = physics_step(state, decide(out))
        if record:
            states.append(state.tolist())
        if failed(state):
            return step + 1, states
    return max_steps, states


def score_population(thetas, starts, max_steps=MAX_STEPS):
    """Score many controllers at once. Returns (scores, steps).

    steps[p, s] = how many steps controller p survived from start s.
    score[p]    = the average over the starts, as a fraction of MAX_STEPS
                  (1.0 = balanced for 20 s from every start).
    """
    thetas = np.atleast_2d(thetas)
    pop, n_starts = len(thetas), len(starts)
    state = np.broadcast_to(starts, (pop, n_starts, 4)).copy()
    alive = np.ones((pop, n_starts), dtype=bool)
    steps = np.zeros((pop, n_starts), dtype=int)
    for _ in range(max_steps):
        out = forward(thetas, state / OBS_SCALE)          # (pop, n_starts)
        new_state = physics_step(state, decide(out))
        state = np.where(alive[..., None], new_state, state)
        steps += alive
        alive &= ~failed(state)
        if not alive.any():
            break
    return steps.mean(axis=1) / max_steps, steps
