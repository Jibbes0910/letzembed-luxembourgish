"""Time only row selection on synthetic scores, excluding encoding and cosine."""

from statistics import median
from timeit import repeat

import numpy as np

from letzembed.search import top_rows

scores = np.random.default_rng(42).standard_normal(100000).astype(np.float32)


def baseline():
    return np.argsort(-scores, kind="stable")[:5]


def partial():
    return top_rows(scores, 5)


np.testing.assert_array_equal(partial(), baseline())
for method in (baseline, partial):
    print(method.__name__, median(repeat(method, number=1, repeat=31)) * 1000, "ms")
