"""
Evolution Strategies: learning from a score instead of a label (1965-2008)
==========================================================================

Every lesson so far learned from LABELS: "this picture is a 7", "the next
character is 'e'". Backpropagation turned the difference between the output
and the label into a gradient, and walked every weight downhill.

Some problems have no labels. A pole-balancing cart or a racing car only gets
ONE number at the end of a run: "you balanced for 212 steps", "you finished the
lap in 6.29 s". Nobody can say which push, at which moment, was right.

Evolution strategies (ES) learn from that one number, with three ideas:

  1. MUTATE  - make a few copies of the current weights, each with a little
               random noise added (Gaussian noise of size sigma).
  2. SCORE   - run every copy and measure how well it did. Only the score is
               used: no labels, no gradient, no backpropagation.
  3. SELECT  - move the weights towards the copies that scored best.

Repeat for many generations. This file builds three versions, each fixing the
weakness of the one before:

  OnePlusOneES  (Rechenberg, 1960s-1973)  one parent, one child, the 1/5 rule
  RankES        (Schwefel, 1970s-1990s)   a population, ranked and averaged
  SepCMAES      (Hansen 2001; Ros & Hansen 2008)  also learns HOW FAR to step
                                                  in every direction

All three use the same "ask / tell" interface:

    candidates = es.ask()           # rows = weight vectors to try
    scores = [score(c) for c in candidates]
    es.tell(candidates, scores)     # higher score = better

numpy only. See docs/HOW_IT_WORKS.md for the full explanation.
"""

import math

import numpy as np


# ---------------------------------------------------------------------- #
# Version 1: the (1+1)-ES with Rechenberg's 1/5 success rule
# ---------------------------------------------------------------------- #
class OnePlusOneES:
    """One parent makes one mutated child per generation. Keep the better one.

    The step size sigma adapts with Rechenberg's 1/5 rule: look at the last
    `window` children. If more than 1 in 5 beat their parent, the steps are
    too timid, so grow sigma. If fewer, the steps overshoot, so shrink it.
    """

    name = "(1+1)-ES"

    def __init__(self, x0, sigma=0.5, seed=0, window=10, factor=0.82):
        self.rng = np.random.default_rng(seed)
        self.mean = np.array(x0, dtype=float)    # the parent ("mean" so all 3 classes match)
        self.sigma = float(sigma)
        self.window = window
        self.factor = factor                     # Schwefel's 0.82 (between 0.817 and 1)
        self.parent_score = None
        self.successes = []                      # 1 = child beat the parent, 0 = it didn't
        self.generation = 0
        self.evaluations = 0

    def ask(self):
        if self.parent_score is None:            # the very first call scores the parent itself
            return self.mean[None, :].copy()
        child = self.mean + self.sigma * self.rng.standard_normal(self.mean.size)
        return child[None, :]

    def tell(self, candidates, scores):
        self.evaluations += len(scores)
        if self.parent_score is None:
            self.parent_score = float(scores[0])
            return
        self.generation += 1
        child, score = candidates[0], float(scores[0])
        won = score >= self.parent_score
        if won:                                  # "plus" selection: the parent survives unless beaten
            self.mean, self.parent_score = child.copy(), score
        self.successes.append(1 if won else 0)
        if len(self.successes) == self.window:   # the 1/5 rule, checked every `window` children
            rate = sum(self.successes) / self.window
            if rate > 0.2:
                self.sigma /= self.factor
            elif rate < 0.2:
                self.sigma *= self.factor
            self.successes = []

    @property
    def best(self):
        return self.mean, self.parent_score


# ---------------------------------------------------------------------- #
# Shared by the population methods: rank weights and mirrored noise
# ---------------------------------------------------------------------- #
def log_rank_weights(mu):
    """Weights for the best `mu` candidates: rank 1 gets the most, rank mu the least.

        raw_i = ln(mu + 0.5) - ln(i)     for i = 1..mu,   then divide by the sum

    Only the ORDER of the scores matters, never their size. A candidate that is
    1 ms faster or 10 s faster gets the same weight if it ranks first. This
    makes ES immune to strange score scales (and to reward-tuning hacks).

    Returns (weights, mu_eff). mu_eff = 1 / sum(w^2) is the "effective number
    of parents": how many equally-weighted parents these weights are worth.
    """
    raw = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w = raw / raw.sum()
    return w, 1.0 / np.sum(w ** 2)


def mirrored_noise(rng, popsize, dim):
    """Gaussian noise in mirrored pairs: +e and -e (antithetic sampling).

    If +e helps and -e hurts, that direction is clearly uphill. Pairing them
    cancels much of the luck in the sample, so fewer candidates are needed.
    """
    half = rng.standard_normal(((popsize + 1) // 2, dim))
    return np.concatenate([half, -half])[:popsize]


class _Population:
    """Bookkeeping shared by RankES and SepCMAES (champion, counters)."""

    def _track(self, candidates, scores):
        self.generation += 1
        self.evaluations += len(scores)
        order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")   # best first
        top = int(order[0])
        if self.champion_score is None or scores[top] > self.champion_score:
            self.champion, self.champion_score = candidates[top].copy(), float(scores[top])
        return order

    @property
    def best(self):
        return self.champion, self.champion_score


# ---------------------------------------------------------------------- #
# Version 2: a rank-weighted population, (mu/mu_w, lambda)-ES
# ---------------------------------------------------------------------- #
class RankES(_Population):
    """lambda mirrored children around the mean; the new mean is the
    rank-weighted average of the best mu of them. sigma stays FIXED.

    Many children per generation give a much better sense of "which way is
    uphill" than one child. But with a fixed sigma, the cloud can never get
    smaller than sigma: near the top it keeps jumping around it.
    """

    name = "rank-weighted ES"

    def __init__(self, x0, sigma=0.5, popsize=16, seed=0, mu=None):
        self.rng = np.random.default_rng(seed)
        self.mean = np.array(x0, dtype=float)
        self.sigma = float(sigma)
        self.popsize = popsize
        self.mu = mu or popsize // 2
        self.weights, self.mu_eff = log_rank_weights(self.mu)
        self.champion, self.champion_score = None, None
        self.generation = 0
        self.evaluations = 0

    def ask(self):
        noise = mirrored_noise(self.rng, self.popsize, self.mean.size)
        return self.mean + self.sigma * noise

    def tell(self, candidates, scores):
        order = self._track(candidates, scores)
        best = candidates[order[: self.mu]]
        self.mean = self.weights @ best          # weighted average of the best mu


# ---------------------------------------------------------------------- #
# Version 3: separable CMA-ES (diagonal Covariance Matrix Adaptation)
# ---------------------------------------------------------------------- #
class SepCMAES(_Population):
    """RankES plus two things it learns from the selected steps:

      sigma - the overall step size, from the EVOLUTION PATH p_sigma: a running
              sum of recent mean moves. Long consistent path -> steps are too
              small, grow sigma. Moves that cancel out -> overshooting, shrink.
      d     - one "sensitivity" per weight (the square root of the diagonal of
              the covariance matrix C). Weights whose good values spread widely
              get a wide search; weights that need precision get a narrow one.

    A child is   x = mean + sigma * d * z,   with z ~ N(0, I).

    Full CMA-ES (Hansen & Ostermeier, 2001) learns a whole D x D matrix C, which
    also captures diagonal valleys. The separable version (Ros & Hansen, 2008)
    keeps only the diagonal: D numbers instead of D*D, so it scales to hundreds
    of weights (the racing car's policy has 538). The constants are Hansen's
    published defaults; they depend only on the dimension and mu.
    """

    name = "sep-CMA-ES"

    def __init__(self, x0, sigma=0.5, popsize=None, seed=0, mirrored=True):
        self.rng = np.random.default_rng(seed)
        self.mean = np.array(x0, dtype=float)
        n = self.mean.size
        self.sigma = float(sigma)
        self.popsize = popsize or 4 + int(3 * math.log(n))
        self.mirrored = mirrored
        self.mu = self.popsize // 2
        self.weights, self.mu_eff = log_rank_weights(self.mu)
        me = self.mu_eff

        # Learning rates (Hansen's defaults; sep-CMA multiplies c1 and cmu by (n+2)/3).
        self.c_sigma = (me + 2) / (n + me + 5)
        self.d_sigma = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n + 1)) - 1) + self.c_sigma
        self.c_c = (4 + me / n) / (n + 4 + 2 * me / n)
        sep = (n + 2) / 3
        self.c_1 = min(1.0, sep * 2 / ((n + 1.3) ** 2 + me))
        self.c_mu = min(1 - self.c_1, sep * 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))   # E||N(0, I)||

        self.C = np.ones(n)          # the diagonal of the covariance matrix
        self.d = np.ones(n)          # sqrt(C): per-weight sensitivities
        self.p_sigma = np.zeros(n)   # evolution path for sigma
        self.p_c = np.zeros(n)       # evolution path for C
        self.champion, self.champion_score = None, None
        self.generation = 0
        self.evaluations = 0

    def ask(self):
        n = self.mean.size
        if self.mirrored:
            z = mirrored_noise(self.rng, self.popsize, n)
        else:
            z = self.rng.standard_normal((self.popsize, n))
        return self.mean + self.sigma * self.d * z

    def tell(self, candidates, scores):
        order = self._track(candidates, scores)
        n = self.mean.size
        old_mean = self.mean
        y = (candidates[order[: self.mu]] - old_mean) / self.sigma   # selected steps, in sigma units
        y_w = self.weights @ y                                       # their weighted average

        # 1. Move the mean (exactly RankES's weighted average).
        self.mean = old_mean + self.sigma * y_w

        # 2. Step-size path: the mean moves, "un-stretched" by d so every weight counts equally.
        self.p_sigma = ((1 - self.c_sigma) * self.p_sigma
                        + math.sqrt(self.c_sigma * (2 - self.c_sigma) * self.mu_eff) * y_w / self.d)
        path_len = np.linalg.norm(self.p_sigma)

        # h_sigma pauses the C path while sigma is still catching up (Hansen's stall guard).
        h_sigma = (path_len / math.sqrt(1 - (1 - self.c_sigma) ** (2 * self.generation))
                   < (1.4 + 2 / (n + 1)) * self.chi_n)

        # 3. Covariance path + diagonal update: widen directions that good steps used.
        self.p_c = ((1 - self.c_c) * self.p_c
                    + h_sigma * math.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * y_w)
        rank_one = self.p_c ** 2 + (0 if h_sigma else self.c_c * (2 - self.c_c)) * self.C
        rank_mu = self.weights @ (y ** 2)
        self.C = (1 - self.c_1 - self.c_mu) * self.C + self.c_1 * rank_one + self.c_mu * rank_mu
        self.d = np.sqrt(self.C)

        # 4. Step size: grow if the path is longer than a random walk's, shrink if shorter.
        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (path_len / self.chi_n - 1))


METHODS = {
    "one_plus_one": OnePlusOneES,
    "rank": RankES,
    "sep_cma": SepCMAES,
}


def make(method, x0, sigma, popsize, seed):
    """Build an optimiser by name (used by the scripts and the web app)."""
    if method == "one_plus_one":
        return OnePlusOneES(x0, sigma=sigma, seed=seed)
    return METHODS[method](x0, sigma=sigma, popsize=popsize, seed=seed)


def optimise(es, score_fn, generations, on_generation=None):
    """The whole ES loop: ask, score, tell. `score_fn` scores a (pop, dim) array.

    `on_generation(es, candidates, scores)` is called after every generation,
    so scripts can print progress and the web app can record a trace.
    """
    first = es.ask()
    if isinstance(es, OnePlusOneES):             # score the starting parent once
        es.tell(first, score_fn(first))
        first = es.ask()
    candidates = first
    for _ in range(generations):
        scores = np.asarray(score_fn(candidates), dtype=float)
        es.tell(candidates, scores)
        if on_generation:
            on_generation(es, candidates, scores)
        candidates = es.ask()
    return es
