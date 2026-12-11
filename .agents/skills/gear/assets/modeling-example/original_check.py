"""Direct checks in the original selection coordinates, without a solver or Torch."""


def evaluate(instance, candidate):
    x = candidate["x"]
    if len(x) != len(instance["cost"]):
        raise ValueError("Wrong number of rotation decisions")
    coverage = [sum(x[j] for j, legs in enumerate(instance["covers"]) if i in legs)
                for i in range(instance["num_legs"])]
    base = [sum(a * v for a, v in zip(row, x, strict=True)) for row in instance["base"]]
    return {
        "objective": sum(c * v for c, v in zip(instance["cost"], x, strict=True)),
        "violations": {
            "box": max(0, max(-v for v in x), max(v - 1 for v in x)),
            "integrality": max(abs(v - round(v)) for v in x),
            "partition": max(abs(v - 1) for v in coverage),
            "base": max([0] + [max(lo - v, v - hi) for lo, v, hi in
                                zip(instance["base_lower"], base, instance["base_upper"], strict=True)]),
        },
    }
