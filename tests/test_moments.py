"""Domains that differ in how genes vary together, and the weight of the contacts that is measured on the tissue."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE
from solstice.fine import _Contacts
from solstice.moments import Products


def _together(rng, kind, blocks=3, each=15, others=45, sigma=0.9, base=3.0, depth=1.0):
    """Counts of cells in which the same genes, with the same means, go together in one of three ways."""
    n, genes = len(kind), blocks * each
    eta = rng.normal(0.0, sigma, (n, genes + others))
    for d in np.unique(kind):
        at = np.flatnonzero(kind == d)
        factor = rng.normal(0.0, sigma, (len(at), blocks))
        g = np.arange(genes)
        eta[np.ix_(at, g)] = factor[:, [g // each, g % blocks, (g // 2 + g) % blocks][d]]
    return rng.poisson(base * np.exp(eta - 0.5 * sigma**2) * np.reshape(depth, (-1, 1))).astype(np.float32)


def _grid(rng, side):
    return np.column_stack(np.divmod(np.arange(side * side), side)).astype(float) + rng.normal(0.0, 0.05, (side * side, 2))


@pytest.mark.parametrize("sigma, base", [(0.9, 3.0), (0.5, 1.0)])
def test_domains_with_equal_means_are_told_by_what_goes_together(sigma, base):
    for draw in range(2):
        rng = np.random.default_rng([41, draw])
        xy = _grid(rng, 36)
        stripe = np.minimum((xy[:, 0].clip(0) / 12).astype(int), 2)
        X = sp.csr_matrix(_together(rng, stripe, sigma=sigma, base=base))
        for given in (3, None):
            model = SOLSTICE(device="cpu", seed=0)
            r = model.fit(X, xy, n_domains=given)
            assert r.n_domains == 3 and adjusted_rand_score(stripe, r.domains) > 0.8
            assert np.array_equal(model.transform(X, xy).domains, r.domains)
        turn, genes = rng.permutation(len(xy)), rng.permutation(X.shape[1])
        assert np.array_equal(SOLSTICE(device="cpu", seed=0).fit(X[turn][:, genes], xy[turn]).domains, r.domains[turn])


@pytest.mark.parametrize("form", ["counts", "detected"])
@pytest.mark.parametrize("mixed", [False, True])
def test_what_goes_together_everywhere_makes_no_domains(form, mixed):
    """Not even where one end of the tissue is captured twenty times as well as the other: then shallow cells vary in another way than deep ones."""
    divided = 0
    for draw in range(6):
        rng = np.random.default_rng([43, draw])
        xy = _grid(rng, 50)
        kind = rng.integers(0, 3, len(xy)) if mixed else np.zeros(len(xy), dtype=int)
        X = _together(rng, kind, base=1.5, depth=np.exp(3.0 * xy[:, 0] / 50 - 1.5) * rng.lognormal(0.0, 0.2, len(xy)))
        divided += SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(X if form == "counts" else (X > 0).astype(np.float32)), xy).n_domains > 1
    assert divided <= 1


def test_domains_are_counted_on_a_slope_of_depth():
    for draw in range(3):
        rng = np.random.default_rng([47, draw])
        xy = _grid(rng, 50)
        band, kind = np.minimum((xy[:, 0].clip(0) / 12.5).astype(int), 3), rng.integers(0, 3, len(xy))
        mean = np.tile(rng.gamma(0.7, 1.0, 120) + 0.05, (len(xy), 1))
        for q in range(4):
            mean[np.ix_(band == q, np.arange(q * 10, q * 10 + 10))] *= 2.5
        for q in range(3):
            mean[np.ix_(kind == q, np.arange(40 + q * 20, 60 + q * 20))] *= 4.0
        X = rng.poisson(mean * (np.exp(3.0 * xy[:, 1] / 50 - 1.5) * rng.lognormal(0.0, 0.3, len(xy)))[:, None]).astype(np.float32)
        r = SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(X), xy)
        assert r.n_domains == 4 and adjusted_rand_score(band, r.domains) > 0.95


def test_products_say_nothing_about_depth():
    rng = np.random.default_rng(3)
    depth = np.exp(rng.normal(0.0, 1.0, 4000))
    states = rng.standard_normal((4000, 4)) * np.sqrt(depth)[:, None]          # deep cells are farther out
    products = Products(states, depth).of(states, depth)
    halves = [products[depth <= np.median(depth)].mean(axis=0), products[depth > np.median(depth)].mean(axis=0)]
    assert len(Products(states, depth)) == products.shape[1] == 10
    assert np.abs(halves).max() < 4.0 / np.sqrt(2000)


@pytest.mark.parametrize("borders", [False, True])
@pytest.mark.parametrize("pull", [5.0, 7.0])
def test_the_pull_of_the_contacts_is_measured(pull, borders):
    """Cells of three kinds that are drawn from their contacts with a known pull, until they have forgotten where they started."""
    side, rng = 60, np.random.default_rng(5)
    i = np.arange(side * side).reshape(side, side)
    a, b = np.concatenate([i[:-1].ravel(), i[:, :-1].ravel()]), np.concatenate([i[1:].ravel(), i[:, 1:].ravel()])
    G = sp.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(side * side, side * side))
    W = 0.25 * G
    z, odd = rng.integers(0, 3, side * side), np.add(*np.divmod(np.arange(side * side), side)) % 2
    for _ in range(200):
        for half in (0, 1):
            at = np.flatnonzero(odd == half)
            votes = pull * (W[at] @ np.eye(3)[z])
            z[at] = (votes + rng.gumbel(size=votes.shape)).argmax(axis=1)
    Z = 6.0 * np.eye(3)[z] + rng.standard_normal((side * side, 3))
    assert abs(_Contacts(W, np.inf).likely_pull(Z, np.ones(side * side), z, 3, borders) - pull) < 0.15 * pull


def test_programs_of_products_zero_variance_tiny_n_no_eigh_crash():
    """Tiny N=4..5 degenerate or symmetric-state inputs with zero second-moment variance return cleanly instead of raising LinAlgError in eigh()."""
    from solstice.consensus import Neighbourhood
    from solstice.domains import DomainModel
    from solstice.geometry import SpatialComplex
    from solstice.moments import Products

    coords4 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    dec = SpatialComplex(coords4, device="cpu", seed=0)
    t = Neighbourhood(dec.G0, dec.coords)
    # 1. Direct zero-variance P check (2 identical state rows per depth bin -> P identically 0)
    Y = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    depth = np.array([10.0, 10.0, 20.0, 20.0], dtype=np.float64)
    products = Products(Y, depth)
    M, scores, C = DomainModel._programs_of_products(products, Y, depth, dec, t)
    assert M.shape == (len(products), 0)
    assert scores.shape == (dec.N, 0)
    assert C.shape == (len(products), len(products))
    # 2. End-to-end SOLSTICE.fit on N=4 equal-depth symmetric states (nd=2 & nd=None) and N=5 distinct-depth counts
    X4 = sp.csr_matrix(np.array([[5, 0, 5, 0], [5, 0, 5, 0], [0, 5, 0, 5], [0, 5, 0, 5]], dtype=np.float32))
    for nd in (2, None):
        r4 = SOLSTICE(device="cpu", seed=0).fit(X4, coords4, n_domains=nd)
        assert len(r4.domains) == 4
    coords5 = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.5, 1.0], [1.5, 1.0]], dtype=np.float64)
    X5 = sp.csr_matrix(np.array([[1, 0, 0, 1], [0, 3, 0, 1], [0, 0, 6, 1], [4, 2, 0, 2], [0, 5, 5, 3]], dtype=np.float32))
    r5 = SOLSTICE(device="cpu", seed=0).fit(X5, coords5, n_domains=None)
    assert len(r5.domains) == 5
