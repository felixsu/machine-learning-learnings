"""
Step 1 of the lesson: find the lowest point of a stretched valley using only scores.

The landscape has two weights (x, y), so we can draw it. Its height is

    height(x, y) = (x - 1)^2 + 20 * (y - 1)^2

The lowest point is (1, 1). The valley is 20 times steeper in y than in x, a
small version of a network where some weights need precision and others
don't. Score = -height (higher is better). The optimisers never see the
formula, only the score of every point they try.

Run:
    python3 train_valley.py                    # all three ES versions, same budget of 480 scores
    python3 train_valley.py --show sep_cma     # ASCII pictures of the search cloud over time
    python3 train_valley.py --trace            # every number in sep-CMA-ES's first generation
    python3 train_valley.py --scaling          # how the cost grows with the number of weights
    python3 train_valley.py --stretch 200      # a 200x steeper y direction
"""

import argparse

import numpy as np

import es

START = [-3.0, -1.5]
OPTIMUM = (1.0, 1.0)
STRETCH = 20.0
VIEW_X, VIEW_Y = (-4.5, 2.5), (-2.5, 2.5)
BUDGET = 480                     # scores per method, so the comparison is fair


def height(points, stretch=None):
    p = np.atleast_2d(points)
    stretch = STRETCH if stretch is None else stretch
    return (p[:, 0] - 1) ** 2 + stretch * (p[:, 1] - 1) ** 2


def score(points, stretch=None):
    return -height(points, stretch)


def run(method, seed=0, popsize=8, sigma=0.5, generations=None, on_generation=None, stretch=None):
    opt = es.make(method, START, sigma, popsize, seed)
    if generations is None:
        generations = BUDGET if method == "one_plus_one" else BUDGET // popsize
    return es.optimise(opt, lambda points: score(points, stretch), generations, on_generation)


def step_sizes(opt):
    """The actual search spread along x and y: sigma, times d for sep-CMA-ES."""
    d = getattr(opt, "d", np.ones(2))
    return opt.sigma * d


# ---------------------------------------------------------------------- #
# Terminal picture: contour shading, the cloud of candidates, the mean
# ---------------------------------------------------------------------- #
def ascii_plot(candidates, mean, width=64, rows=21):
    xs = np.linspace(*VIEW_X, width)
    ys = np.linspace(*VIEW_Y, rows)[::-1]
    shades = " .:-=+"
    grid = []
    for y in ys:
        row = []
        for x in xs:
            h = height([x, y])[0]
            row.append(shades[min(len(shades) - 1, int(np.log1p(h) / np.log1p(400) * len(shades)))])
        grid.append(row)

    def put(px, py, ch):
        c = int(round((px - VIEW_X[0]) / (VIEW_X[1] - VIEW_X[0]) * (width - 1)))
        r = int(round((VIEW_Y[1] - py) / (VIEW_Y[1] - VIEW_Y[0]) * (rows - 1)))
        if 0 <= c < width and 0 <= r < rows:
            grid[r][c] = ch

    put(*OPTIMUM, "*")
    for c in candidates:
        put(c[0], c[1], "o")
    put(mean[0], mean[1], "M")
    return "\n".join("    |" + "".join(r) + "|" for r in grid)


def compare(seed):
    print(f"Stretched valley (y is {STRETCH:g}x steeper), start {START}, lowest point {OPTIMUM}, budget {BUDGET} scores each (seed {seed})\n")
    print(f"  {'method':<18} {'generations':>11} {'scores':>7} {'best height':>12}   {'final step x, y':>18}")
    print("  " + "-" * 74)
    for method in es.METHODS:
        opt = run(method, seed)
        best, best_score = opt.best
        sx, sy = step_sizes(opt)
        print(f"  {opt.name:<18} {opt.generation:>11} {opt.evaluations:>7} {-best_score:>12.2e}   "
              f"{sx:>8.2g}, {sy:<8.2g}")
    print("""
  (1+1)-ES:  one child at a time, so 480 generations in a row. The 1/5 rule shrinks
             sigma as it closes in, and it gets very close.
  rank ES:   8 children per generation (they could all run at once), but sigma is
             fixed at 0.5, so the cloud can't shrink and it stalls near the bottom.
  sep-CMA:   8 per generation AND it adapts its steps: tiny at the end, and about
             6 times narrower in the steep y direction than in x (nobody told it the
             valley is sqrt(20) = 4.5 times steeper in y).""")


def show(method, seed):
    snapshots = {1, 3, 6, 10, 20, 30}
    print(f"{method}: o = the 8 candidates scored this generation, M = new mean, * = lowest point\n")

    def report(opt, candidates, scores):
        if opt.generation in snapshots:
            sx, sy = step_sizes(opt)
            print(f"  generation {opt.generation}: best height {-opt.best[1]:.4g}, "
                  f"step size x {sx:.3g}, y {sy:.3g}")
            print(ascii_plot(candidates, opt.mean))
            print()

    run(method, seed, generations=max(snapshots), on_generation=report)


def trace(seed):
    opt = es.SepCMAES(START, sigma=0.5, popsize=8, seed=seed)
    candidates = opt.ask()
    scores = score(candidates)
    order = np.argsort(-scores, kind="stable")
    print("=" * 76)
    print(" TRACE: sep-CMA-ES, generation 1 on the stretched valley (popsize 8, sigma 0.5)")
    print("=" * 76)
    print(f"\n mean = ({opt.mean[0]:+.4f}, {opt.mean[1]:+.4f})   height {height(opt.mean)[0]:.4f}\n")
    print(" 1. ASK: 8 children = mean + sigma * d * z  (mirrored pairs: child 5..8 = -z of child 1..4)")
    for i, c in enumerate(candidates):
        z = (c - opt.mean) / (opt.sigma * opt.d)
        print(f"    child {i + 1}: z = ({z[0]:+.4f}, {z[1]:+.4f})  ->  ({c[0]:+.4f}, {c[1]:+.4f})"
              f"   height {-scores[i]:8.4f}")
    print(f"\n 2. RANK by score (best first), and give the best mu = {opt.mu} log-rank weights:")
    for r, i in enumerate(order[: opt.mu]):
        print(f"    rank {r + 1}: child {i + 1}  height {-scores[i]:8.4f}  weight {opt.weights[r]:.4f}")
    print(f"    mu_eff = 1 / sum(w^2) = {opt.mu_eff:.4f}")
    old_mean, old_sigma = opt.mean.copy(), opt.sigma
    opt.tell(candidates, scores)
    print("\n 3. NEW MEAN = weighted average of the 4 best children")
    print(f"    ({old_mean[0]:+.4f}, {old_mean[1]:+.4f})  ->  ({opt.mean[0]:+.4f}, {opt.mean[1]:+.4f})"
          f"   height {height(opt.mean)[0]:.4f}")
    print("\n 4. LEARN from the move:")
    print(f"    evolution path p_sigma = ({opt.p_sigma[0]:+.4f}, {opt.p_sigma[1]:+.4f}),"
          f" length {np.linalg.norm(opt.p_sigma):.4f} vs random-walk length {opt.chi_n:.4f}")
    print(f"    sigma {old_sigma:.4f} -> {opt.sigma:.4f}")
    print(f"    sensitivities d = ({opt.d[0]:.4f}, {opt.d[1]:.4f})")


def scaling(seed):
    """sep-CMA-ES on a round bowl in more and more dimensions: scores needed to get within 1e-6."""
    print("A round bowl height = sum(w^2) in D dimensions, start at w = 1 everywhere.")
    print("Scores sep-CMA-ES needs to get the height below 1e-6:\n")
    print(f"  {'D':>5} {'popsize':>8} {'scores':>8}   scores per weight")
    for dim in (2, 8, 32, 128):
        opt = es.SepCMAES(np.ones(dim), sigma=0.5, seed=seed)
        while -(opt.best[1] or -np.inf) > 1e-6:
            c = opt.ask()
            opt.tell(c, -np.sum(c ** 2, axis=1))
        print(f"  {dim:>5} {opt.popsize:>8} {opt.evaluations:>8}   {opt.evaluations / dim:8.0f}")
    print("""
  The cost grows with the number of weights. Backpropagation computes the exact
  downhill direction for ALL weights in one backward pass, however many there are.
  That's why lessons 02-06 use gradients when labels exist, and ES is for problems
  that only give a score.""")


def main():
    global STRETCH
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", choices=list(es.METHODS), help="draw the search cloud of one method")
    parser.add_argument("--trace", action="store_true", help="every number in sep-CMA-ES's first generation")
    parser.add_argument("--scaling", action="store_true", help="cost vs number of weights")
    parser.add_argument("--stretch", type=float, default=STRETCH, help="how much steeper y is than x")
    args = parser.parse_args()
    STRETCH = args.stretch
    if args.trace:
        trace(args.seed)
    elif args.show:
        show(args.show, args.seed)
    elif args.scaling:
        scaling(args.seed)
    else:
        compare(args.seed)


if __name__ == "__main__":
    main()
