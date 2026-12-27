"""A spatial assignment that conserves every region's cell count on each piece.

What can move? A measured location is uncertain by one contact spacing in
any direction. Use a compact quadratic density with that variance; only
classes with positive local density can take a cell. A label arrangement
is valued by its neighbourhood agreement, with a penalty for contradicting
the cell's molecular profile. There are no labels to introduce or discard.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad_vec
from scipy.spatial import cKDTree
from scipy.special import digamma

from .solver import blocks_of, cores


def _touching(tree, x, radius, colours):
    """Patches touching a movable site, including any tied distance.

    Count only. The two counts are equal exactly when a patch is pure;
    mixed sites carry colour -1 and never count as same-colour neighbours.
    Only a cell in a mixed patch centred on itself can change, so skip
    every row touching none of them. No approximate neighbour search.
    """
    def counts(points, query=slice(None)):
        workers = min(cores(), len(blocks_of(len(x[query]))))
        return points.query_ball_point(x[query], radius[query], return_length=True, workers=workers)

    total = counts(tree)
    order = np.argsort(colours, kind="stable")
    same = np.zeros_like(total)
    for ix in np.split(order, 1 + np.flatnonzero(np.diff(colours[order]))):
        if colours[ix[0]] >= 0:
            same[ix] = counts(cKDTree(x[ix]), ix)
    return np.flatnonzero(counts(cKDTree(x[total != same])))


def _footprints(x, contacts, z):
    """Each row gives weight per cell. Coincident footprints have one row."""
    n, d = x.shape
    size = np.diff(contacts.indptr)
    cells = np.repeat(np.arange(n), size)
    dist = np.linalg.norm(x[cells] - x[contacts.indices], axis=1)
    ordered = dist[np.lexsort((dist, cells))]
    a = contacts.indptr[:-1]
    spacing = (ordered[a + size // 2] + ordered[a + (size - 1) // 2]) / 2
    # The Epanechnikov density in d dimensions has covariance r^2 I / (d+4).
    radius = np.sqrt(d + 4) * spacing
    _, keep, site, count = np.unique(np.column_stack([x, radius]), axis=0, return_index=True, return_inverse=True, return_counts=True)
    x, r, site = x[keep], radius[keep], site.ravel()
    tree = cKDTree(x)
    colours = z[keep].copy()
    colours[site[z != colours[site]]] = -1
    patch = _touching(tree, x, r, colours)
    if not len(patch):
        return sp.csr_matrix((len(x), len(x))), site, count

    def patches(b):
        at = patch[b]
        ids = tree.query_ball_point(x[at], r[at], return_sorted=True)
        ptr = np.r_[0, np.cumsum([len(row) for row in ids])]
        i, j = np.repeat(at, np.diff(ptr)), np.concatenate(ids).astype(np.int64)
        dx = x[i] - x[j]
        sq = np.einsum("ij,ij->i", dx, dx)
        # A zero-width footprint contains exactly the cells at the same site.
        weight = np.maximum(0., 1. - sq / np.where(r[i] > 0, r[i] ** 2, 1.))
        weight /= np.repeat(np.add.reduceat(weight * count[j], ptr[:-1]), np.diff(ptr))
        A = sp.csr_matrix((weight, j, ptr), shape=(len(ids), len(x)))
        A.eliminate_zeros()
        return A

    A = sp.vstack([patches(b) for b in blocks_of(len(patch))], format="csr")
    row = np.zeros(len(x) + 1, dtype=A.indptr.dtype)
    row[patch + 1] = np.diff(A.indptr)
    np.cumsum(row, out=row)
    return sp.csr_matrix((A.data, A.indices, row), shape=(len(x), len(x))), site, count


def _odds(signal, energy):
    """Posterior odds of a sharp edge under a uniform prior on its fraction.

    In whitened molecular coordinates model each high-pass measurement as
    the predicted sharp step times b, plus unit Gaussian noise. The log
    likelihood for a region is b * signal - b**2 * energy / 2. A new site
    has odds E[b] / E[1-b] of retaining its own profile over the local mix.

    Integrate both posterior moments on each side of the mode. Rescale the
    interval by its log slope and curvature so even a narrow peak at either
    endpoint is resolved without subtracting nearly equal tail probabilities.
    """
    mode = np.clip(np.divide(signal, energy, out=np.zeros_like(signal), where=energy > 0), 0., 1.)
    slope = np.abs(signal - energy * mode)
    scale = slope + np.sqrt(energy)

    def moments(t):
        out = np.zeros((2, len(mode)))
        for sign, width in ((-1, mode), (1, 1. - mode)):
            norm = 1. + scale * width * (1. - t)
            y = t * width / norm
            density = np.exp(-y * (slope + .5 * y * energy))
            jac = (1. + scale) * width * (1. + scale * width) / norm ** 2
            out += density * jac * np.stack([mode + sign * y, (1. - mode) - sign * y])
        return out

    sharp, blurred = quad_vec(moments, 0., 1., epsrel=np.sqrt(np.finfo(float).eps))[0]
    return sharp / blurred


def _cost(odds, loss):
    """Molecular evidence against a move, per unit probability of blur.

    A blurred site imposes no molecular loss. At a sharp site the relative
    likelihood is exp(-loss), compared with the better of moving and
    staying: never credit the same expression benefit twice. If b is the
    sharp probability this gives -log(1-b + b exp(-loss)) / (1-b).
    Work with odds b/(1-b) so neither extreme needs clipping.
    """
    return (1. + odds) * np.log1p(odds * (-np.expm1(-loss)) / (1. + odds * np.exp(-loss)))


def _cycle(gain):
    """Recover a strictly profitable cycle of class transfers, if one exists."""
    k = len(gain)
    total, back = np.zeros(k), np.arange(k)
    for _ in range(k):
        value = total[:, None] + gain
        src = value.argmax(axis=0)
        candidate = value[src, np.arange(k)]
        better = candidate > total
        if not np.any(better):
            return []
        total[better], back[better] = candidate[better], src[better]
    top = better.argmax()
    for _ in range(k):
        top = back[top]
    path = [top]
    at = back[top]
    while at != top:
        path.append(at)
        at = back[at]
    return path[::-1]


def _assign(score, start):
    """Maximize the linear score with fixed class sizes and forbidden moves.

    Two arrangements with the same class counts differ by cycles. Each
    directed class pair carries its best available transfer, so the absence
    of a positive cycle certifies the optimum. Push all profitable units on
    a cycle at once, best first. start contains every class in score.
    """
    k = score.shape[1]
    z, members, gain = start.copy(), [None] * k, np.empty((k, k))
    # Subtract each cell's present score. A row offset must never change
    # the tie tolerance; neither must a change in the units of the score.
    score = score - score[np.arange(len(z)), z, None]
    threshold = np.finfo(float).eps * k * np.max(score, initial=0.)
    path = list(range(k))
    while path:
        for a in path:
            i = members[a] = np.flatnonzero(z == a)
            gain[a] = (score[i] - score[i, a, None]).max(axis=0) - threshold
        path = _cycle(gain)
        if not path:
            break
        n = min(len(members[a]) for a in path)
        delta, rows = np.zeros(n), []
        for a, b in zip(path, path[1:] + path[:1]):
            i = members[a]
            value = score[i, b] - score[i, a]
            order = np.argsort(-value, kind="stable")[:n]
            delta += value[order]
            rows.append((i[order], b))
        take = np.count_nonzero(delta > len(path) * threshold)
        if not take:
            break
        for i, b in rows:
            z[i[:take]] = b
    return z


def _place(x, contacts, ix, cells, z):
    A, site, count = _footprints(x, contacts, z)
    n, k = len(z), len(cells.m)
    incidence = sp.csr_matrix((np.ones(n), (site, np.arange(n))), shape=(A.shape[0], n))
    labels = sp.csr_matrix((np.ones(n), (site, z)), shape=(A.shape[0], k))
    votes = A @ labels
    active = np.flatnonzero(np.diff(votes.indptr)[site] > 1)
    classes, first = np.unique(z[active], return_inverse=True)
    if len(classes) < 2:
        return z
    first = first.ravel()
    at, where = np.unique(site[active], return_inverse=True)
    where = where.ravel()
    # Regress the measured departure from the local mean on that of the
    # unsmoothed class profiles, separately for each class.
    W = A[at] @ incidence
    local = np.zeros(n, dtype=bool)
    local[W.indices] = True
    W = W[:, local]
    s, X, m = cells.s[ix[local]], cells.X[ix[local]], cells.m
    current_s = cells.s[ix[active]]
    mass = (W @ (s * s))[where]
    scale = (current_s / np.where(mass > 0., mass, 1.))[:, None]
    response = cells.X[ix[active]] - scale * (W @ (s[:, None] * X))[where]
    predicted = W @ ((s * s)[:, None] * m[z[local]])
    edge = current_s[:, None] * m[z[active]] - scale * predicted[where]

    def dot(v):
        return np.bincount(first, np.einsum("ij,ij->i", edge, v), minlength=len(classes))

    odds = _odds(dot(response), dot(edge))
    cost = cells.costs(ix[active])[:, classes]
    loss = np.maximum(0., cost - cost[np.arange(len(active)), first, None])
    penalty = _cost(odds[first, None], loss)
    support = votes[at][:, classes].toarray()[where] > 0.
    # Only patches touching movable cells can change. The effective number
    # of cells in a patch is the inverse variance of its weighted mean.
    touch = A[:, at]
    rows = np.flatnonzero(np.diff(touch.indptr))
    B, C = touch[rows], A[rows]
    nu = (1. / (C.multiply(C) @ count))[:, None]
    base = votes[rows][:, classes].toarray()
    h = np.eye(len(classes))
    M = sp.csr_matrix((np.ones(len(active)), (where, np.arange(len(active)))), shape=(len(at), len(active)))
    initial = M @ h[first]
    # Jeffreys' integrated multinomial score is a sum of log Gamma terms
    # (fractional counts, one composite-likelihood term per patch). It is
    # convex, so optimizing its tangent improves it. The possible labels
    # are finite and ties do not move: no iteration limit is needed.
    current = first
    while True:
        mix = base + B @ (M @ h[current] - initial)
        marginal = count[rows, None] * nu * digamma(.5 + nu * mix)
        score = (B.T @ marginal)[where] - penalty
        score[~support] = -np.inf
        better = _assign(score, current)
        if np.array_equal(current, better):
            break
        current = better
    z = z.copy()
    z[active] = classes[current]
    return z


def settle(coords, contacts, cells):
    """Use the same conserved assignment on every connected piece of tissue."""
    z = cells.z.copy()
    n, label = sp.csgraph.connected_components(contacts, directed=False)
    order = np.argsort(label, kind="stable")
    end = np.cumsum(np.bincount(label, minlength=n))
    start = np.r_[0, end[:-1]]
    for part in np.flatnonzero(end - start > 1):
        ix = order[start[part]:end[part]]
        if np.any(z[ix] != z[ix[0]]):
            z[ix] = _place(coords[ix], contacts[ix][:, ix], ix, cells, z[ix])
    return z
