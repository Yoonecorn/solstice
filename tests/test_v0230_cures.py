"""Permanent regression tests for v0.23.0 mathematical cures (zero new constants)."""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score as ARI

import solstice
from solstice.canonical import recover_exact_counts
from solstice.consensus import Consensus


def test_vectorized_primitive_count_recovery_and_preorder_duplicate_parity():
    """Exact continued-fraction count recovery restores small-panel float32 log1p counts and matches raw byte-for-byte with duplicate coords."""
    rng = np.random.default_rng(7701)
    N, G = 400, 33
    p = rng.dirichlet(np.full(G, 3.0))
    L = rng.lognormal(np.log(1500.0), 0.25, N)
    X_int = rng.poisson(L[:, None] * p[None, :]).astype(np.float32)
    rs = np.maximum(X_int.sum(axis=1, keepdims=True), 1.0)
    X_log = sp.csr_matrix(np.log1p(X_int * (1e4 / rs)).astype(np.float32))
    C_rec, info = recover_exact_counts(X_log)
    assert C_rec is not None and info["verified"] and info["n_gcd_rows"] > 0
    gcds = np.gcd.reduce(X_int.astype(np.int64), axis=1)
    prim = gcds == 1
    assert np.array_equal(C_rec.toarray()[prim], X_int[prim])

    base_c = rng.uniform(0.0, 10.0, (100, 2))
    c_dup = np.vstack([base_c, base_c[:20]])
    p0 = np.ones(25); p0[:8] = 5.0; p0 /= p0.sum()
    p1 = np.ones(25); p1[8:16] = 5.0; p1 /= p1.sum()
    dom = (c_dup[:, 0] > 5.0).astype(int)
    Xc = rng.poisson(120.0 * np.where(dom[:, None] == 0, p0, p1)).astype(np.float32)
    Xc[:, 0] = np.maximum(Xc[:, 0], 1.0)
    for i_d in range(20):
        Xc[i_d] = 0.0
        Xc[i_d, 0], Xc[i_d, 1] = 1.0, 21.0
        Xc[100 + i_d] = 0.0
        Xc[100 + i_d, 0], Xc[100 + i_d, 1:5] = 1.0, 5.0
    rs2 = Xc.sum(axis=1, keepdims=True)
    X_nl = sp.csr_matrix(np.log1p(Xc * (1e4 / rs2)).astype(np.float32))
    from solstice.domains import DomainModel
    dec_d = solstice.SpatialComplex(c_dup, device="cpu", seed=0)
    assert not np.array_equal(DomainModel._cells_in_order(dec_d, sp.csr_matrix(Xc)), DomainModel._cells_in_order(dec_d, X_nl))
    seen_orders = []
    _orig_taken = dec_d.taken_in
    def _spy_taken(ord_arr):
        seen_orders.append(np.asarray(ord_arr).copy())
        return _orig_taken(ord_arr)
    dec_d.taken_in = _spy_taken
    DomainModel(seed=0).fit(dec_d, sp.csr_matrix(Xc), n_domains=2)
    DomainModel(seed=0).fit(dec_d, X_nl, n_domains=2)
    assert len(seen_orders) == 2 and np.array_equal(seen_orders[0], seen_orders[1])
    r_raw = solstice.SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(Xc), c_dup, n_domains=2).domains
    r_nl = solstice.SOLSTICE(device="cpu", seed=0).fit(X_nl, c_dup, n_domains=2).domains
    assert np.array_equal(r_raw, r_nl)


def test_berkson_collider_seen_only_capture_instrument_and_equal_mean_power():
    """Conditioning second-order Products on a seen-only spatial capture instrument eliminates Berkson collider FPs while preserving equal-mean co-expression power."""
    def _factorial(n: int, seed: int):
        coord = np.random.default_rng([seed, 1]); rng = np.random.default_rng([seed, 2])
        side = math.sqrt(n); c = coord.uniform(0.0, side, (n, 2))
        y, p = rng.integers(0, 4, n), rng.gamma(0.3, 1.0, 300)
        P = p * rng.gamma(2.0, 0.5, (4, len(p))); P /= P.sum(axis=1, keepdims=True)
        size = np.array([0.5, 1.0, 2.0, 4.0]) / 1.875
        D = 200.0 + 1800.0 * c[:, 0] / side
        X = sp.csr_matrix(rng.poisson((D * size[y])[:, None] * P[y]).astype(np.float32))
        return X, c

    n_fp = sum(
        solstice.SOLSTICE(device="cpu", seed=0).fit(*_factorial(2500, 100 + sd), n_domains=None).n_domains > 1
        for sd in range(8)
    )
    assert n_fp == 0, f"Berkson collider hallucinated K>1 on {n_fp}/8 tissues"

    rng = np.random.default_rng(5501)
    xs, ys = np.meshgrid(np.arange(40, dtype=float), np.arange(40, dtype=float))
    cc = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0.0, 0.05, (1600, 2))
    left = cc[:, 0] < 20.0; u = rng.choice([-1.0, 1.0], 1600)
    rates = np.full((1600, 40), 2.0)
    rates[left, :10] = np.where(u[left, None] > 0, 3.8, 0.2); rates[left, 10:20] = np.where(u[left, None] > 0, 3.8, 0.2)
    rates[~left, :10] = np.where(u[~left, None] > 0, 3.8, 0.2); rates[~left, 10:20] = np.where(u[~left, None] > 0, 0.2, 3.8)
    r_eq = solstice.SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(rng.poisson(rates).astype(np.float32)), cc, n_domains=None)
    assert r_eq.n_domains >= 2 and float(ARI(left.astype(int), r_eq.domains)) > 0.50


def test_consensus_leave_self_out_rejects_singleton_sliver_slot_theft():
    """A 1-cell UPGMA outlier sliver cannot steal a consensus domain slot via self-similarity."""
    n_g = 50
    base = np.repeat(np.arange(3), n_g)
    lb0 = np.append(base, 3)
    lb1 = np.append(base, 3)
    lb2 = np.append(np.where(base == 2, 1, base), 3)
    lb3 = np.append(base, 3)
    from types import SimpleNamespace
    c = Consensus()
    c.k = 3
    c.say = np.array([1.0, 1.0, 1.0, 1.0])
    c.maps = [[SimpleNamespace(level=np.zeros(4))] for _ in range(4)]
    c._agree([lb0, lb1, lb2, lb3])
    H = c._shown([lb0, lb1, lb2, lb3])
    dom = np.asarray(H @ c.table.T).argmax(axis=1)
    assert float(ARI(base, dom[:-1])) == 1.0
