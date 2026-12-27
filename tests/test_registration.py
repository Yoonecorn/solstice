"""Constrained boundary assignment and conservation of measured populations."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from solstice.fine import _Cells
from solstice.registration import _assign, _cost, _footprints, _odds, settle


def test_directed_cycle_and_change_of_units():
    # No pair wants to exchange labels. A three-way trade helps every cell.
    scores = np.array([[0., -4., 1.], [1., 0., -4.], [-4., 1., 0.]])
    initial = np.arange(3)
    for a, b in [(1., 0.), (1., 2.**51), (2.**-90, 0.), (2.**90, 0.)]:
        np.testing.assert_array_equal(_assign(scores * a + b, initial), [2, 0, 1])
    np.testing.assert_array_equal(_assign(np.zeros_like(scores), initial), initial)


def test_optimum_with_forbidden_destinations_and_ties():
    rng = np.random.default_rng(79)
    for k in (2, 5, 11):
        for tie in (False, True):
            for _ in range(12):
                n = 5 * k
                initial = rng.permutation(np.arange(n) % k)
                scores = rng.normal(size=(n, k))
                if tie:
                    scores = np.rint(scores)
                mask = rng.random(scores.shape) < .5
                mask[np.arange(n), initial] = False
                scores[mask] = -np.inf
                final = _assign(scores, initial)
                np.testing.assert_array_equal(np.bincount(final), np.bincount(initial))
                # Unroll the available places. An ordinary assignment problem
                # has the same optimum, but takes a quadratic matrix.
                row, slot = linear_sum_assignment(-scores[:, initial])
                np.testing.assert_allclose(scores[row, final[row]].sum(), scores[row, initial[slot]].sum(), rtol=1e-13, atol=1e-13)


def test_edge_odds_against_scalar_integrals():
    signal = np.array([0., -50., .1, .5, 24., 50., 120., 500.])
    energy = np.array([0., 30., 1., 1., 80., 50., 80., 260.])
    result = _odds(signal, energy)
    for a, v, got in zip(signal, energy, result):
        mode = np.clip(a / v, 0., 1.) if v else .5
        def density(b):
            return np.exp((b - mode) * (a - .5 * v * (b + mode)))
        b = quad(lambda x: x * density(x), 0., 1.)[0] / quad(density, 0., 1.)[0]
        np.testing.assert_allclose(got, b / (1. - b), rtol=1e-11)
    # At infinite precision the fitted fraction tends to 1 from below;
    # avoid 0/0 when the difference is smaller than one ulp of 1.
    p = _odds(np.array([2e32, -1e32]), np.full(2, 1e32))
    assert np.all(np.isfinite(p)) and 0. < p[1] < 1. < p[0]


def test_molecular_cost_is_a_mixture_and_resolves_tiny_differences():
    b = np.array([.01, .5, .9])[:, None]
    loss = np.array([0., .01, .1, 1., 100., 500.])[None, :]
    expected = -np.log(1. - b + b * np.exp(-loss)) / (1. - b)
    np.testing.assert_allclose(_cost(b / (1. - b), loss), expected, atol=2e-15, rtol=2e-14)
    # At small loss the slope is the odds. At large loss a single
    # discordant profile has a bounded cost, even at near-unit sharpness.
    odds = np.array([1e-20, 1., 1e20])
    np.testing.assert_allclose(_cost(odds, 1e-20) / 1e-20, odds, atol=0., rtol=1e-14)
    np.testing.assert_allclose(_cost(odds, 1e4), (1. + odds) * np.log1p(odds), rtol=1e-14)


def _contacts(x):
    n = len(x)
    _, j = cKDTree(x).query(x, k=7)
    w = sp.csr_matrix((np.ones(j.size), (np.repeat(np.arange(n), j.shape[1]), j.ravel())), shape=(n, n))
    w = w.maximum(w.T)
    w.setdiag(0.)
    w.eliminate_zeros()
    return w


@pytest.mark.parametrize("d", [2, 3])
def test_footprint_rows_and_skipped_interior_match_dense_sum(d):
    rng = np.random.default_rng(198)
    x = rng.normal(size=(400, d))
    x[:10] = x[0]
    z = (x[:, 0] > 0.).astype(int)
    z[0] = 1 - z[0]
    w = _contacts(x)
    a, index, _ = _footprints(x, w, z)
    observed = a[index][:, index].toarray()
    dist = cdist(x, x)
    h = np.array([np.median(dist[i, w[i].indices]) for i in range(len(x))])
    radius = np.sqrt(d + 4) * h
    # A zero radius averages only cells at exactly the same position.
    weights = np.maximum(0., 1. - (dist / np.where(radius, radius, 1.)[:, None])**2)
    weights[radius == 0.] = (dist[radius == 0.] == 0.)
    weights /= weights.sum(axis=1)[:, None]
    mixed = np.any((weights > 0.) & (z[:, None] != z[None, :]), axis=1)
    required = np.any(weights[:, mixed] > 0., axis=1)
    np.testing.assert_allclose(observed[required], weights[required], rtol=1e-13, atol=1e-14)
    assert np.all(observed[~required].sum(axis=1) == 0.)


def _measured(x, z, truth, strength):
    profiles = strength * np.eye(3)
    return _Cells(profiles[truth], np.ones(len(z)), z, 3, None, np.eye(3), profiles, np.eye(3))


def test_conservation_and_molecular_evidence_on_separate_pieces():
    i, j = np.meshgrid(np.arange(29), np.arange(23))
    x = np.column_stack([i.ravel(), j.ravel()]).astype(float)
    n = len(x)
    truth = (x[:, 0] > 14).astype(int)
    truth[x[:, 1] == 7] = 2
    w = _contacts(x)
    # Two isolated misplacements of equal area. The narrow transverse
    # layer, though locally outnumbered, has its own measured profile.
    z = truth.copy()
    z[16 * 29 + 10], z[16 * 29 + 20] = 1, 0
    both = np.vstack([x, x])
    z2, y2 = np.r_[z, 1 - np.minimum(z, 1)], np.r_[truth, 1 - np.minimum(truth, 1)]
    cells = _measured(both, z2, y2, 15.)
    sides = sp.block_diag([w, w], format="csr")
    got = settle(both, sides, cells)
    np.testing.assert_array_equal(got, y2)
    np.testing.assert_array_equal(cells.z, z2)
    for part in (slice(None, n), slice(n, None)):
        np.testing.assert_array_equal(np.sort(got[part]), np.sort(z2[part]))
        separate = settle(x, w, _measured(x, z2[part], y2[part], 15.))
        np.testing.assert_array_equal(separate, got[part])
    r = np.array([[.8, -.6], [.6, .8]])
    np.testing.assert_array_equal(settle((both @ r) * 128. + 10.3, sides, cells), got)
