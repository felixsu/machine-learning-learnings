"""
Step 2 of the lesson: NEUROEVOLUTION. Evolve the weights of a neural network
that balances a pole, using only "how long did it stay up?" as the score.

The network (policy.py) is 4 -> 8 -> 1 with tanh: 49 weights in one flat
vector. All 49 start at 0, so at generation 0 it always pushes right and the
pole falls in about 10 steps (0.2 s). sep-CMA-ES then evolves the weights.

Run:
    python3 train_cartpole.py                  # sep-CMA-ES, 16 controllers per generation
    python3 train_cartpole.py --watch          # ...then watch the champion balance (ASCII)
    python3 train_cartpole.py --trace          # every number in the first physics steps
    python3 train_cartpole.py --compare        # (1+1)-ES vs rank ES vs sep-CMA-ES, 5 seeds each
    python3 train_cartpole.py --method rank --popsize 32 --seed 3
    python3 train_cartpole.py --score pass_fail   # score 1 if balanced from every start, else 0
"""

import argparse
import time

import numpy as np

import cartpole as cp
import es
import policy


def train(method="sep_cma", popsize=16, sigma=0.5, generations=30, seed=0, on_generation=None,
          score="average"):
    """score="average": fraction of the 1000 steps survived, averaged over the 8 starts.
    score="pass_fail":  1 if balanced from all 8 starts, else 0 (no "a little better")."""
    starts = cp.load_starts()
    opt = es.make(method, policy.initial_theta(), sigma, popsize, seed)

    def score_fn(thetas):
        scores = cp.score_population(thetas, starts)[0]
        return (scores >= 1.0).astype(float) if score == "pass_fail" else scores

    return es.optimise(opt, score_fn, generations, on_generation)


def print_table(args):
    starts = cp.load_starts()
    zero_steps = cp.score_population(policy.initial_theta(), starts)[1][0]
    print(f"Cart-pole neuroevolution: {args.method}, popsize {args.popsize}, sigma {args.sigma}, seed {args.seed}")
    print(f"Network 4 -> {policy.N_HIDDEN} -> 1 ({policy.N_PARAMS} weights), "
          f"{len(starts)} start states, {cp.MAX_STEPS} steps = balanced")
    print(f"Generation 0 (all weights 0): survives {zero_steps.tolist()} steps -> "
          f"score {zero_steps.mean() / cp.MAX_STEPS:.3f}\n")
    print(" gen | champion | gen best | gen median | balanced | sigma  | scores")
    print("-----+----------+----------+------------+----------+--------+-------")

    def report(opt, candidates, scores):
        champ_steps = cp.score_population(opt.best[0], starts)[1][0]
        champ = champ_steps.mean() / cp.MAX_STEPS
        balanced = int((champ_steps == cp.MAX_STEPS).sum())
        print(f" {opt.generation:3d} |   {champ:.3f}  |   {scores.max():.3f}  |"
              f"    {np.median(scores):.3f}   |   {balanced}/{len(starts)}    | {opt.sigma:.3f}  | {opt.evaluations:5d}")

    t0 = time.time()
    opt = train(args.method, args.popsize, args.sigma, args.generations, args.seed, report, args.score)
    print(f"\n{args.generations} generations in {time.time() - t0:.1f} s. Champion balances {int((cp.score_population(opt.best[0], cp.load_starts())[1][0] == cp.MAX_STEPS).sum())}/8 starts.")
    return opt


def watch(theta, start_index=0, every=50):
    """Draw the champion's run from one start state, one frame every `every` steps."""
    start = cp.load_starts()[start_index]
    steps, states = cp.run_episode(theta, start, record=True)
    width = 49
    print(f"\nThe champion from start {start_index + 1} "
          f"(cart at {start[0]:+.2f} m, pole at {np.degrees(start[2]):+.1f} deg): {steps} steps\n")
    for t in range(0, len(states), every):
        x, _, angle, _ = states[t]
        col = int(round((x + cp.X_LIMIT) / (2 * cp.X_LIMIT) * (width - 1)))
        track = [" "] * width
        lean = "|" if abs(angle) < 0.01 else ("/" if angle > 0 else "\\")
        if 0 <= col < width:
            track[col] = lean
        print(f"  t={t * cp.DT:5.1f}s  [{''.join(track)}]  x {x:+.2f} m  angle {np.degrees(angle):+5.1f} deg")


def trace():
    start = cp.load_starts()[0]
    theta = policy.initial_theta()
    print("=" * 74)
    print(" TRACE: the first 3 steps from start 1 with all 49 weights at 0")
    print("=" * 74)
    state = start.copy()
    for step in range(3):
        obs = state / cp.OBS_SCALE
        out = policy.forward(theta, obs)
        push = cp.decide(out)
        new = cp.physics_step(state, push)
        print(f"\n step {step + 1}: state  x {state[0]:+.4f}  x_dot {state[1]:+.4f}  "
              f"angle {state[2]:+.4f}  spin {state[3]:+.4f}")
        print(f"         scaled inputs {np.array2string(obs, precision=4, sign='+')}")
        print(f"         network output tanh(0) = {out:+.4f}  ->  push {'RIGHT' if push else 'LEFT'} (10 N)")
        print(f"         next   x {new[0]:+.4f}  x_dot {new[1]:+.4f}  angle {new[2]:+.4f}  spin {new[3]:+.4f}")
        state = new
    steps, _ = cp.run_episode(theta, start)
    print(f"\n The pole passes 12 degrees after {steps} steps ({steps * cp.DT:.2f} s): score {steps}/{cp.MAX_STEPS}.")
    print(" Which of those pushes was the mistake? Nobody can say. That is why there is no label.")


def compare():
    print("Scores (controller runs) until the champion first balances from all 8 starts,")
    print(f"budget 480 scores each, seeds 0-4. Every method uses 16 per generation except (1+1)-ES.\n")
    print(f"  {'method':<18} {'seed 0':>7} {'seed 1':>7} {'seed 2':>7} {'seed 3':>7} {'seed 4':>7}   time")
    for method in es.METHODS:
        row, t0 = [], time.time()
        for seed in range(5):
            gens = 480 if method == "one_plus_one" else 30
            solved = []

            def report(opt, c, s):
                if not solved and opt.best[1] >= 1.0:
                    solved.append(opt.evaluations)

            opt = train(method, 16, 0.5, gens, seed, report)
            row.append(f"{solved[0]:>7}" if solved else f"{'-':>7}")
        name = opt.name
        print(f"  {name:<18} {''.join(row)}   {time.time() - t0:4.1f} s")
    print("""
  Counted in scores, (1+1)-ES is often the quickest, but it's a gamble: one seed
  needs 404 scores and another never balances. The population methods solve every
  seed, and they score 16 controllers AT THE SAME TIME (here as one numpy batch;
  the racing car drives 48 cars side by side), so on the clock they finish about
  9 times sooner. One child at a time can't be parallelised.""")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=list(es.METHODS), default="sep_cma")
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--watch", action="store_true", help="animate the champion afterwards")
    parser.add_argument("--start", type=int, default=1, choices=range(1, 9), help="start state for --watch")
    parser.add_argument("--trace", action="store_true", help="every number in the first physics steps")
    parser.add_argument("--compare", action="store_true", help="the three ES versions, 5 seeds each")
    parser.add_argument("--score", choices=["average", "pass_fail"], default="average",
                        help="what the optimiser sees (the table always shows the average)")
    args = parser.parse_args()
    if args.trace:
        trace()
    elif args.compare:
        compare()
    else:
        opt = print_table(args)
        if args.watch:
            watch(opt.best[0], args.start - 1)


if __name__ == "__main__":
    main()
