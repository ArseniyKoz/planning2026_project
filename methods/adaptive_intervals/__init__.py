"""Offer a conservative inner incumbent, then promote violated outer intervals."""

from mpcbench.collision.baselines import promotion


def solve_collision(case, emit, rng):
    return promotion(case, emit, rng, two_sided=True)
