"""
See the hidden neurons as LINES.

With only 2 inputs (x, y), every hidden neuron computes

    z = w_x * x + w_y * y + b        and fires (output > 0.5) when z > 0

The points where z = 0 form a straight line, so each hidden neuron is
literally a line on the plane, with a "fires" side and a "quiet" side. This
script trains the same network as train_circle.py / train_xor.py and draws
those lines:

  * in the terminal, as an ASCII plot (each neuron's line drawn with its number)
  * as SVG pictures in docs/images/ (open them in a browser, or view the docs on GitHub)

Run:
    python3 plot_hidden_lines.py                 # circle dataset, 6 hidden neurons
    python3 plot_hidden_lines.py --dataset xor   # XOR, 2 hidden neurons
    python3 plot_hidden_lines.py --hidden 3      # fewer lines to build the circle from
    python3 plot_hidden_lines.py --no-svg        # terminal only

Most of this file is drawing code. The machine learning is all in mlp.py.
"""

import argparse
import math
import os
import random

from mlp import NeuralNetwork, load_csv, sigmoid

HERE = os.path.dirname(os.path.abspath(__file__))

# Same settings as train_circle.py and train_xor.py, so the pictures match
# the numbers those scripts print.
SETTINGS = {
    "circle": dict(hidden=6, lr=0.5, epochs=1000, seed=1, shuffle=True,
                   view=(-1.0, 1.0), snapshots=[0, 10, 50, 200, 1000]),
    "xor": dict(hidden=2, lr=1.0, epochs=5000, seed=1, shuffle=False,
                view=(-0.5, 1.5), snapshots=[0, 100, 250, 500, 5000]),
}

# Line colours: a colour-blind-checked categorical palette (light and dark
# versions). More than 6 hidden neurons re-use colours, so every line is also
# labelled with its name (h1, h2, ...).
COLORS_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
COLORS_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"]


# ---------------------------------------------------------------------- #
# Data and training
# ---------------------------------------------------------------------- #
def load_dataset(name):
    if name == "circle":
        rows = load_csv(os.path.join(HERE, "data", "circle.csv"))
        X = [[float(r["x"]), float(r["y"])] for r in rows]
        y = [int(r["label"]) for r in rows]
        idx = list(range(len(X)))
        random.Random(42).shuffle(idx)          # same split as train_circle.py
        train = idx[:int(len(idx) * 0.8)]
        return [X[i] for i in train], [y[i] for i in train]
    rows = load_csv(os.path.join(HERE, "data", "xor.csv"))
    return ([[float(r["x1"]), float(r["x2"])] for r in rows],
            [int(r["label"]) for r in rows])


def snapshot(net):
    return {"w_hidden": [list(w) for w in net.w_hidden], "b_hidden": list(net.b_hidden),
            "w_out": list(net.w_out), "b_out": net.b_out}


def output_of(snap, p):
    hidden = [sigmoid(w[0] * p[0] + w[1] * p[1] + b)
              for w, b in zip(snap["w_hidden"], snap["b_hidden"])]
    return sigmoid(sum(w * h for w, h in zip(snap["w_out"], hidden)) + snap["b_out"])


def train_with_snapshots(X, y, cfg):
    net = NeuralNetwork(2, cfg["hidden"], learning_rate=cfg["lr"], seed=cfg["seed"])
    snaps = {0: snapshot(net)}

    def keep(epoch, _loss):
        if epoch in cfg["snapshots"]:
            snaps[epoch] = snapshot(net)

    net.train(X, y, epochs=cfg["epochs"],
              shuffle_seed=cfg["seed"] if cfg["shuffle"] else None, on_epoch=keep)
    snaps[cfg["epochs"]] = snapshot(net)
    return net, snaps


# ---------------------------------------------------------------------- #
# Geometry: where does a neuron's line cross the visible square?
# ---------------------------------------------------------------------- #
def clip_line(wx, wy, b, lo, hi):
    """Endpoints of the line wx*x + wy*y + b = 0 inside the square [lo,hi]^2."""
    pts = []
    if abs(wy) > 1e-12:
        for x in (lo, hi):
            yy = -(wx * x + b) / wy
            if lo - 1e-9 <= yy <= hi + 1e-9:
                pts.append((x, yy))
    if abs(wx) > 1e-12:
        for yy in (lo, hi):
            x = -(wy * yy + b) / wx
            if lo - 1e-9 <= x <= hi + 1e-9:
                pts.append((x, yy))
    unique = []
    for p in pts:
        if all(abs(p[0] - q[0]) > 1e-9 or abs(p[1] - q[1]) > 1e-9 for q in unique):
            unique.append(p)
    return unique[:2] if len(unique) >= 2 else None


def fires_polygon(wx, wy, b, lo, hi):
    """The part of the square where the neuron fires (z > 0), as a polygon."""
    square = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
    z = [wx * px + wy * py + b for px, py in square]
    poly = []
    for k in range(4):
        p, q, zp, zq = square[k], square[(k + 1) % 4], z[k], z[(k + 1) % 4]
        if zp >= 0:
            poly.append(p)
        if (zp >= 0) != (zq >= 0):
            t = zp / (zp - zq)
            poly.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return poly


VOTE_WORDS = {"circle": ("inside", "outside"), "xor": ("1", "0")}
DATASET = {"name": "circle"}   # set in main(); used for wording only


def vote_word(vote):
    """A positive output weight pushes the answer towards 1, a negative one towards 0."""
    yes, no = VOTE_WORDS[DATASET["name"]]
    return f"votes {yes if vote > 0 else no}"


def direction_name(wx, wy):
    """Which side of its line a neuron fires on (the way its weights point)."""
    names = ["right", "upper right", "top", "upper left",
             "left", "lower left", "bottom", "lower right"]
    angle = math.degrees(math.atan2(wy, wx)) % 360
    return names[int(((angle + 22.5) % 360) // 45)]


# ---------------------------------------------------------------------- #
# Terminal output
# ---------------------------------------------------------------------- #
def print_table(snap):
    print("\n  neuron | line: w_x*x + w_y*y + b = 0  | fires on the  | distance from | vote to output")
    print("         |                              | side facing   | centre        | (weight)")
    print("  -------+------------------------------+---------------+---------------+----------------------")
    for j, (w, b) in enumerate(zip(snap["w_hidden"], snap["b_hidden"])):
        dist = abs(b) / math.hypot(w[0], w[1])
        vote = snap["w_out"][j]
        print(f"   h{j + 1:<4} | {w[0]:+6.2f}*x {w[1]:+6.2f}*y {b:+6.2f} = 0 |"
              f" {direction_name(w[0], w[1]):<13} | {dist:13.2f} |"
              f" {vote_word(vote):<13} ({vote:+.2f})")
    print(f"   output bias {snap['b_out']:+.2f}")


def ascii_lines(snap, X, y, lo, hi, width=64, height=30):
    grid = [[" "] * width for _ in range(height)]

    def cell(px, py):
        c = int(round((px - lo) / (hi - lo) * (width - 1)))
        r = int(round((hi - py) / (hi - lo) * (height - 1)))
        return (r, c) if 0 <= r < height and 0 <= c < width else None

    for p, lab in zip(X, y):
        rc = cell(*p)
        if rc:
            grid[rc[0]][rc[1]] = "X" if lab else "o"
    for j, (w, b) in enumerate(zip(snap["w_hidden"], snap["b_hidden"])):
        seg = clip_line(w[0], w[1], b, lo, hi)
        if not seg:
            continue
        (x0, y0), (x1, y1) = seg
        for k in range(301):
            t = k / 300
            rc = cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if rc:
                grid[rc[0]][rc[1]] = str((j + 1) % 10)
    lines = [f"  {hi:5.1f} +" + "-" * width + "+"]
    lines += ["        |" + "".join(row) + "|" for row in grid]
    lines.append(f"  {lo:5.1f} +" + "-" * width + "+")
    lines.append(f"         {lo:<6.1f}{' ' * (width - 12)}{hi:>6.1f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
# SVG output
# ---------------------------------------------------------------------- #
SVG_STYLE = """
  <style>
    svg {{ --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#8a8984;
           --frame:#d9d8d3; --region:#e9e7e1; {light} }}
    @media (prefers-color-scheme: dark) {{
      svg {{ --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#8f8e86;
             --frame:#3a3a37; --region:#2f2f2c; {dark} }}
    }}
    .bg {{ fill: var(--surface); }}
    .frame {{ fill: none; stroke: var(--frame); stroke-width: 1; }}
    .region {{ fill: var(--region); shape-rendering: crispEdges; }}
    .truth {{ fill: none; stroke: var(--ink2); stroke-width: 1.5; stroke-dasharray: 5 4; }}
    .pt-in {{ fill: var(--ink); stroke: var(--surface); stroke-width: 1; }}
    .pt-out {{ fill: var(--surface); stroke: var(--ink2); stroke-width: 1.3; }}
    .title {{ font: 600 15px system-ui, sans-serif; fill: var(--ink); }}
    .subtitle {{ font: 12px system-ui, sans-serif; fill: var(--ink2); }}
    .ptitle {{ font: 600 13px system-ui, sans-serif; fill: var(--ink); }}
    .psub {{ font: 11.5px system-ui, sans-serif; fill: var(--ink2); }}
    .tick {{ font: 10.5px system-ui, sans-serif; fill: var(--muted); }}
    .label {{ font: 600 12px system-ui, sans-serif; fill: var(--ink);
              paint-order: stroke; stroke: var(--surface); stroke-width: 3px; }}
    .legend {{ font: 12px system-ui, sans-serif; fill: var(--ink2); }}
  </style>"""


def color_vars():
    light = " ".join(f"--c{k}:{c};" for k, c in enumerate(COLORS_LIGHT))
    dark = " ".join(f"--c{k}:{c};" for k, c in enumerate(COLORS_DARK))
    return SVG_STYLE.format(light=light, dark=dark)


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Panel:
    """One square plot of the input plane at pixel position (ox, oy), size s."""

    def __init__(self, ox, oy, s, lo, hi):
        self.ox, self.oy, self.s, self.lo, self.hi = ox, oy, s, lo, hi
        self.parts = []

    def px(self, x, y):
        f = self.s / (self.hi - self.lo)
        return self.ox + (x - self.lo) * f, self.oy + (self.hi - y) * f

    def background(self):
        self.parts.append(f'<rect class="bg" x="{self.ox}" y="{self.oy}" width="{self.s}" height="{self.s}"/>')

    def frame_and_ticks(self, ticks):
        self.parts.append(f'<rect class="frame" x="{self.ox}" y="{self.oy}" width="{self.s}" height="{self.s}"/>')
        for t in ticks:
            x, _ = self.px(t, self.lo)
            _, y = self.px(self.lo, t)
            self.parts.append(f'<text class="tick" x="{x:.1f}" y="{self.oy + self.s + 13}" text-anchor="middle">{t:g}</text>')
            self.parts.append(f'<text class="tick" x="{self.ox - 5}" y="{y + 3.5:.1f}" text-anchor="end">{t:g}</text>')

    def output_region(self, snap, n=90):
        """Shade where the whole network says 1 (run-length rows keep the file small)."""
        cell = (self.hi - self.lo) / n
        for r in range(n):
            py = self.hi - (r + 0.5) * cell
            c = 0
            while c < n:
                if output_of(snap, [self.lo + (c + 0.5) * cell, py]) >= 0.5:
                    start = c
                    while c < n and output_of(snap, [self.lo + (c + 0.5) * cell, py]) >= 0.5:
                        c += 1
                    x0, y0 = self.px(self.lo + start * cell, self.hi - r * cell)
                    x1, y1 = self.px(self.lo + c * cell, self.hi - (r + 1) * cell)
                    self.parts.append(f'<rect class="region" x="{x0:.1f}" y="{y0:.1f}" '
                                      f'width="{x1 - x0 + 0.3:.1f}" height="{y1 - y0 + 0.3:.1f}"/>')
                c += 1

    def fires_side(self, w, b, k):
        poly = fires_polygon(w[0], w[1], b, self.lo, self.hi)
        if len(poly) >= 3:
            pts = " ".join(f"{a:.1f},{c:.1f}" for a, c in (self.px(*p) for p in poly))
            self.parts.append(f'<polygon points="{pts}" style="fill:var(--c{k % 6}); fill-opacity:0.14"/>')

    def truth_circle(self, radius):
        cx, cy = self.px(0, 0)
        self.parts.append(f'<circle class="truth" cx="{cx:.1f}" cy="{cy:.1f}" r="{radius * self.s / (self.hi - self.lo):.1f}"/>')

    def points(self, X, y, r=3.4):
        for (a, c), lab in zip(X, y):
            x, yy = self.px(a, c)
            self.parts.append(f'<circle class="{"pt-in" if lab else "pt-out"}" cx="{x:.1f}" cy="{yy:.1f}" r="{r}"/>')

    def neuron_line(self, j, w, b, vote=None, label=True):
        seg = clip_line(w[0], w[1], b, self.lo, self.hi)
        if not seg:
            return
        (x0, y0), (x1, y1) = (self.px(*p) for p in seg)
        tip = f"h{j + 1}: {w[0]:+.2f}·x {w[1]:+.2f}·y {b:+.2f} = 0"
        if vote is not None:
            tip += f", {vote_word(vote)} ({vote:+.2f})"
        self.parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                          f'style="stroke:var(--c{j % 6}); stroke-width:2.2; stroke-linecap:round">'
                          f'<title>{esc(tip)}</title></line>')
        if label:
            # Put the name near whichever end is further from the panel centre's
            # vertical middle, nudged inwards along the line.
            cx, cy = self.ox + self.s / 2, self.oy + self.s / 2
            (ax, ay), (bx, by) = sorted([(x0, y0), (x1, y1)],
                                        key=lambda p: (p[1] - cy) ** 2 + (p[0] - cx) ** 2 * 0.2,
                                        reverse=True)[:2]
            length = math.hypot(bx - ax, by - ay) or 1
            lx, ly = ax + (bx - ax) / length * 18, ay + (by - ay) / length * 18
            self.parts.append(f'<text class="label" x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle">h{j + 1}</text>')

    def clip_open(self, cid):
        self.parts.append(f'<clipPath id="{cid}"><rect x="{self.ox}" y="{self.oy}" width="{self.s}" height="{self.s}"/></clipPath>'
                          f'<g clip-path="url(#{cid})">')

    def clip_close(self):
        self.parts.append("</g>")

    def svg(self):
        return "\n".join(self.parts)


def ticks_for(lo, hi):
    return [-1, 0, 1] if (lo, hi) == (-1.0, 1.0) else [0, 1]


def write_svg(path, width, height, title, subtitle, body, desc):
    content = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">\n'
               f'<title id="t">{esc(title)}</title>\n<desc id="d">{esc(desc)}</desc>\n'
               f'{color_vars()}\n<rect class="bg" width="{width}" height="{height}"/>\n'
               f'<text class="title" x="20" y="28">{esc(title)}</text>\n'
               f'<text class="subtitle" x="20" y="47">{esc(subtitle)}</text>\n{body}\n</svg>\n')
    with open(path, "w") as f:
        f.write(content)
    print(f"  wrote {os.path.relpath(path, HERE)}")


def legend_rows(x, y, rows):
    """rows: list of (kind, text). kind: 'in', 'out', 'truth', 'region', or ('line', k)."""
    out = []
    for i, (kind, text) in enumerate(rows):
        yy = y + i * 20
        if kind == "in":
            out.append(f'<circle class="pt-in" cx="{x + 9}" cy="{yy - 4}" r="4"/>')
        elif kind == "out":
            out.append(f'<circle class="pt-out" cx="{x + 9}" cy="{yy - 4}" r="4"/>')
        elif kind == "truth":
            out.append(f'<line x1="{x}" y1="{yy - 4}" x2="{x + 18}" y2="{yy - 4}" class="truth"/>')
        elif kind == "region":
            out.append(f'<rect class="region" x="{x}" y="{yy - 11}" width="18" height="13"/>')
        else:
            out.append(f'<line x1="{x}" y1="{yy - 4}" x2="{x + 18}" y2="{yy - 4}" '
                       f'style="stroke:var(--c{kind[1] % 6}); stroke-width:2.5; stroke-linecap:round"/>')
        out.append(f'<text class="legend" x="{x + 26}" y="{yy}">{esc(text)}</text>')
    return "\n".join(out)


def make_svgs(name, snaps, cfg, X, y, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = cfg["view"]
    final = snaps[cfg["epochs"]]
    n_hidden = len(final["w_hidden"])
    is_circle = name == "circle"
    point_rows = ([("in", "training point inside the circle"), ("out", "training point outside"),
                   ("truth", "true circle, r = 0.7 (hidden from network)")]
                  if is_circle else [("in", "XOR = 1"), ("out", "XOR = 0")])

    # 1) One small panel per hidden neuron ---------------------------------
    cols = min(3, n_hidden)
    rows_n = math.ceil(n_hidden / cols)
    s, gap, top, left = 230, 64, 92, 34
    width = left + cols * (s + gap) - gap + 90   # room for the last column's subtitle
    height = top + rows_n * (s + 72) + 10
    body = []
    for j in range(n_hidden):
        w, b, vote = final["w_hidden"][j], final["b_hidden"][j], final["w_out"][j]
        ox = left + (j % cols) * (s + gap)
        oy = top + (j // cols) * (s + 72)
        p = Panel(ox, oy, s, lo, hi)
        p.background()
        p.clip_open(f"n{j}")
        p.fires_side(w, b, j)
        if is_circle:
            p.truth_circle(0.7)
        p.points(X, y, r=2.6 if is_circle else 6)
        p.neuron_line(j, w, b, vote, label=False)
        p.clip_close()
        p.frame_and_ticks(ticks_for(lo, hi))
        body.append(p.svg())
        body.append(f'<text class="ptitle" x="{ox}" y="{oy - 22}">h{j + 1}: fires on the {direction_name(w[0], w[1])} side</text>')
        body.append(f'<text class="psub" x="{ox}" y="{oy - 7}">{w[0]:+.2f}·x {w[1]:+.2f}·y {b:+.2f} = 0 · '
                    f'{vote_word(vote)} ({vote:+.2f})</text>')
    write_svg(os.path.join(out_dir, f"{name}_each_neuron.svg"), width, height,
              f"Each hidden neuron is one straight line ({name}, {n_hidden} hidden neurons)",
              "Tinted side: where the neuron fires (output > 0.5). The line is where it is exactly 0.5.",
              "\n".join(body),
              f"{n_hidden} small plots, one per hidden neuron, each showing the neuron's line and the side where it fires.")

    # 2) All lines together + what the whole network decides ---------------
    s = 470
    left, top = 40, 70
    p = Panel(left, top, s, lo, hi)
    p.background()
    p.clip_open("all")
    p.output_region(final)
    if is_circle:
        p.truth_circle(0.7)
    p.points(X, y, r=3.2 if is_circle else 7)
    for j in range(n_hidden):
        p.neuron_line(j, final["w_hidden"][j], final["b_hidden"][j], final["w_out"][j])
    p.clip_close()
    p.frame_and_ticks(ticks_for(lo, hi))
    lx = left + s + 34
    rows = [(("line", j), f"h{j + 1}: {vote_word(final['w_out'][j])} ({final['w_out'][j]:+.1f})") for j in range(n_hidden)]
    rows += [("region", "network output > 0.5 (says 1)")] + point_rows
    body = p.svg() + "\n" + legend_rows(lx, top + 14, rows)
    write_svg(os.path.join(out_dir, f"{name}_all_lines.svg"), lx + 345, top + s + 30,
              f"All {n_hidden} hidden lines together ({name})",
              "The output neuron combines the lines' votes. Gray: where the whole network answers 1.",
              body, f"All hidden neuron lines over the data, with the region where the network outputs 1 shaded.")

    # 3) The lines moving during training ------------------------------------
    s, gap, left, top = 190, 26, 34, 92
    epochs = cfg["snapshots"]
    body = []
    for k, ep in enumerate(epochs):
        snap = snaps[ep]
        ox = left + k * (s + gap)
        p = Panel(ox, top, s, lo, hi)
        p.background()
        p.clip_open(f"e{ep}")
        p.output_region(snap, n=70)
        if is_circle:
            p.truth_circle(0.7)
        p.points(X, y, r=2.2 if is_circle else 5)
        for j in range(n_hidden):
            p.neuron_line(j, snap["w_hidden"][j], snap["b_hidden"][j], snap["w_out"][j], label=False)
        p.clip_close()
        p.frame_and_ticks(ticks_for(lo, hi))
        body.append(p.svg())
        body.append(f'<text class="ptitle" x="{ox}" y="{top - 10}">'
                    f'{"before training" if ep == 0 else f"after epoch {ep}"}</text>')
    legend_y = top + s + 40
    rows = [(("line", j), f"h{j + 1}") for j in range(n_hidden)]
    leg = []
    for j, row in enumerate(rows):
        leg.append(legend_rows(left + j * 70, legend_y, [row]))
    leg.append(legend_rows(left + n_hidden * 70 + 10, legend_y, [("region", "network says 1")]))
    body.append("\n".join(leg))
    write_svg(os.path.join(out_dir, f"{name}_training.svg"), left + len(epochs) * (s + gap) + 10, legend_y + 20,
              f"Watching the lines move during training ({name})",
              "Random lines at the start; backpropagation turns and shifts them until they fence off the right region.",
              "\n".join(body), "Snapshots of the hidden neuron lines at several points during training.")


# ---------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["circle", "xor"], default="circle")
    parser.add_argument("--hidden", type=int, help="number of hidden neurons (default: 6 circle, 2 xor)")
    parser.add_argument("--seed", type=int, help="random starting weights (default 1)")
    parser.add_argument("--no-svg", action="store_true", help="only print to the terminal")
    parser.add_argument("--out", default=os.path.join(HERE, "docs", "images"), help="folder for SVG files")
    args = parser.parse_args()

    cfg = dict(SETTINGS[args.dataset])
    DATASET["name"] = args.dataset
    if args.hidden:
        cfg["hidden"] = args.hidden
    if args.seed is not None:
        cfg["seed"] = args.seed

    X, y = load_dataset(args.dataset)
    print("=" * 76)
    print(f" Hidden neurons as lines: {args.dataset}, {cfg['hidden']} hidden neurons, "
          f"{cfg['epochs']} epochs, seed {cfg['seed']}")
    print("=" * 76)
    net, snaps = train_with_snapshots(X, y, cfg)
    final = snaps[cfg["epochs"]]
    print(f" training accuracy {net.accuracy(X, y):.0%}")
    print_table(final)
    print("\n Each number is one hidden neuron's line (where its output is exactly 0.5).")
    print(" o / X = data points (X = label 1).\n")
    print(ascii_lines(final, X, y, *cfg["view"]))

    if not args.no_svg:
        if args.hidden or args.seed is not None:
            name = f"{args.dataset}_h{cfg['hidden']}_s{cfg['seed']}"
        else:
            name = args.dataset
        print("\n SVG pictures:")
        make_svgs(name, snaps, cfg, X, y, args.out)
    print()


if __name__ == "__main__":
    main()
