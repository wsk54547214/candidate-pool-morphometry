"""Tests for exact equal-inclusion-probability circular systematic sampling (v1.0.0)."""
import math
import numpy as np
import pytest
from poolstudy.sampling import serpentine_order, exact_circular_systematic


@pytest.mark.parametrize("n,budget", [(512, 32), (512, 16), (512, 64), (176, 16), (217, 32), (180, 32), (321, 32), (5, 3)])
def test_exact_circular_systematic_equal_inclusion_and_uniqueness(n: int, budget: int) -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1000, size=n)
    y = rng.uniform(0, 1000, size=n)
    order = serpentine_order(x, y, n_bands=8)
    samples, max_err = exact_circular_systematic(order, budget)

    expected_k = n // math.gcd(n, budget)
    assert samples.shape == (expected_k, budget)
    assert max_err < 1e-14
    # Every draw contains B unique elements
    for row in samples:
        assert len(np.unique(row)) == budget
    # Every element appears with exact count budget * K / N
    counts = np.bincount(samples.ravel(), minlength=n)
    assert np.all(counts == (budget * expected_k) // n)
