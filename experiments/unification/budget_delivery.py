"""Causal, method-neutral delivery logic. Indices count paid trials, including the start."""
import numpy as np


def select(j, ok, take=None):
    j, ok = np.asarray(j), np.asarray(ok, bool)
    assert j.ndim == 2 and j.shape == ok.shape and np.isfinite(j).all()
    t = np.arange(len(j))[:, None]
    if take is None:
        take = np.ones_like(ok)
    assert take.shape == ok.shape and take[0].all()
    last = np.maximum.accumulate(np.where(take, t, 0), axis=0)
    actual = np.take_along_axis(ok, last, axis=0)
    best = np.full_like(last, -1)
    cost = np.full(j.shape[1], np.inf)
    for i in range(len(j)):
        update = ok[i] & (j[i] < cost)
        cost[update] = j[i, update]
        best[i] = np.where(update, i, best[i-1] if i else -1)
    assert np.array_equal(best >= 0, np.logical_or.accumulate(ok))
    first = np.minimum.accumulate(np.where(actual, t, len(j)), axis=0)
    losses = np.cumsum(actual[:-1] & ~actual[1:], axis=0)
    return last, best, np.where(first == len(j), -1, first), np.vstack([np.zeros_like(last[:1]), losses])


def validate_selector():
    # Cheapest invalid, later feasible, rejected trial, exact tie, no feasible return.
    j = np.array([[10,1,0],[9,2,1],[1,3,1],[8,1,1],[8,1,3.]])
    ok = np.array([[1,0,0],[1,1,0],[0,0,0],[1,1,0],[1,1,0]], bool)
    take = np.ones_like(ok)
    take[2,0] = False
    last, best, first, losses = select(j,ok,take)
    assert last[2,0] == 1 and best[2,0] == 1
    assert best[-1].tolist() == [3,3,-1] and first[-1].tolist() == [0,1,-1]
    assert losses[-1].tolist() == [0,1,0]
    for i in range(1, len(j)+1):
        for a, b in zip((last,best,first,losses), select(j[:i],ok[:i],take[:i])):
            np.testing.assert_array_equal(a[:i], b)
