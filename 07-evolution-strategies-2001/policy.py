"""
The controller: a tiny tanh network stored as ONE flat vector of weights
========================================================================

It is the same kind of network as Lesson 02's: inputs -> hidden layer ->
output. Only two things change:

  * tanh instead of sigmoid, so outputs are centred on 0 (-1 = push left,
    +1 = push right), the same as the racing car's 23 -> 16 -> 8 -> 2 policy.
  * ALL weights live in one flat vector `theta`. Evolution strategies don't
    care what a number means; they only add noise to a list of numbers and
    keep what scores well. `unpack` turns the list back into layers.

    4 inputs -> 8 hidden -> 1 output:  4*8 + 8 + 8*1 + 1 = 49 weights
"""

import numpy as np

N_INPUTS = 4      # cart position, cart velocity, pole angle, pole angular velocity
N_HIDDEN = 8
N_PARAMS = N_INPUTS * N_HIDDEN + N_HIDDEN + N_HIDDEN + 1   # 49

INPUT_NAMES = ["cart position", "cart velocity", "pole angle", "pole spin"]


def unpack(theta):
    """Flat vector(s) -> (W1, b1, w2, b2). Works for one theta or a (pop, 49) batch."""
    theta = np.asarray(theta, dtype=float)
    i = N_INPUTS * N_HIDDEN
    W1 = theta[..., :i].reshape(theta.shape[:-1] + (N_HIDDEN, N_INPUTS))
    b1 = theta[..., i:i + N_HIDDEN]
    w2 = theta[..., i + N_HIDDEN:i + 2 * N_HIDDEN]
    b2 = theta[..., -1]
    return W1, b1, w2, b2


def forward(theta, obs):
    """Network output in (-1, 1) for scaled observations.

    One theta + one obs (4,)         -> a number
    thetas (pop, 49) + obs (pop, s, 4) -> (pop, s): every controller on its own states
    """
    W1, b1, w2, b2 = unpack(theta)
    if np.ndim(theta) == 1:
        h = np.tanh(W1 @ obs + b1)
        return np.tanh(w2 @ h + b2)
    # batched: h[p, s, j] = tanh(sum_i W1[p, j, i] * obs[p, s, i] + b1[p, j])
    h = np.tanh(np.einsum("pji,psi->psj", W1, obs) + b1[:, None, :])
    return np.tanh(np.einsum("pj,psj->ps", w2, h) + b2[:, None])


def initial_theta():
    """All zeros, like the racing car at iteration 0: the network outputs 0
    everywhere, so it always pushes right and the pole falls within a second."""
    return np.zeros(N_PARAMS)
