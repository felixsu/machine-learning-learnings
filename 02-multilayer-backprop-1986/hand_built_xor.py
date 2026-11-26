"""
Step 1 of the lesson: prove that LAYERS can solve XOR, using weights picked
by hand. There's no learning yet.

We reuse lesson 01's step-function neuron (outputs 0 or 1) and wire three of
them together:

    hidden neuron A = OR    (fires if at least one input is 1)
    hidden neuron B = NAND  (fires unless both inputs are 1)
    output neuron   = AND of A and B

    "at least one is 1" AND "not both are 1"  =  "exactly one is 1"  =  XOR

Run:
    python3 hand_built_xor.py
"""


def step_neuron(inputs, weights, bias):
    """Lesson 01's perceptron neuron: weighted sum, then fire if >= 0."""
    total = sum(w * x for w, x in zip(weights, inputs)) + bias
    return 1 if total >= 0 else 0


# Hand-picked weights. Check each one with a pencil!
OR_W, OR_B = [1, 1], -1       # x1 + x2 - 1 >= 0   when at least one input is 1
NAND_W, NAND_B = [-1, -1], 1.5  # -x1 - x2 + 1.5 >= 0  unless both are 1
AND_W, AND_B = [1, 1], -2     # a + b - 2 >= 0     only when both are 1


def xor_network(x1, x2):
    a = step_neuron([x1, x2], OR_W, OR_B)       # hidden layer
    b = step_neuron([x1, x2], NAND_W, NAND_B)   # hidden layer
    out = step_neuron([a, b], AND_W, AND_B)     # output layer
    return a, b, out


def main():
    print("=" * 64)
    print(" XOR from three hand-wired step neurons (two layers)")
    print("=" * 64)
    print("\n  x1 x2 | hidden A (OR)  hidden B (NAND) | output | XOR should be")
    print("  ------+--------------------------------+--------+--------------")
    all_ok = True
    for x1 in (0, 1):
        for x2 in (0, 1):
            a, b, out = xor_network(x1, x2)
            expected = x1 ^ x2
            all_ok &= out == expected
            print(f"   {x1}  {x2} |       {a}               {b}         |   {out}    |      {expected}"
                  f"  {'ok' if out == expected else 'WRONG'}")
    print("\n  " + ("All four correct: layers CAN represent XOR." if all_ok else "Something is wrong."))
    print("""
  The catch: a human picked those 9 numbers. A real problem (like reading
  handwriting) needs thousands of weights, and nobody can pick them by hand.
  Lesson 01's learning rule can't help either: it needs to know the correct
  output of each neuron, and nobody tells us what a HIDDEN neuron "should"
  output.

  That's the "credit assignment problem". Backpropagation (1986) solves it.
  Next:  python3 train_xor.py
""")


if __name__ == "__main__":
    main()
