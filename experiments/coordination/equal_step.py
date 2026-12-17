"""One passive comparison, independent of the task's representation and units."""
import numpy as np


def match(start, pair):
    # pair: (2, batch, coordinates)
    delta = pair-start[None]
    length = np.abs(delta).sum(-1, keepdims=True)
    common = length.min(axis=0)
    dx = delta*(common/np.where(length>0, length, 1.))
    np.testing.assert_allclose(abs(dx[0]).sum(-1), abs(dx[1]).sum(-1), atol=1e-12)
    return start[None]+dx


def compare(utility, gap, tol):
    diff = utility[0]-utility[1]
    better = np.where(diff[:, None]>0, gap[0], gap[1])
    other = np.where(diff[:, None]>0, gap[1], gap[0])
    worse = (better-other>tol) | ((other<=tol) & (better>tol))
    return np.where(abs(diff)<=1e-10, "tie", np.where(worse.any(1), "conflict", "dominates"))
