"""Values that were divided by the depth of the cell, brought to the spread of the gene, centred or cut off: counts are found again where they can be, and depth is taken out where not."""
from __future__ import annotations

import io
import json
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import solstice
from solstice.canonical import recover_exact_counts, recovered_counts
from solstice.units import GeneUnits, OfTotals, _by_depths, _unit, find_gene_units, in_one_form


def _tissue(n: int, seed: int, domains: bool = False, genes: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A disc in which cells here and there are several times as deep; four quarters that differ in twenty genes each, or none."""
    rng = np.random.default_rng([27, seed])
    r, turn = 100.0 * np.sqrt(rng.random(n)), 2.0 * np.pi * rng.random(n)
    c = np.column_stack([r * np.cos(turn), r * np.sin(turn)])
    depth = 180.0 * np.exp(0.8 * np.sin(c[:, 0] / 22.0) * np.cos(c[:, 1] / 22.0) + rng.normal(0.0, 0.25, n))
    y, P = (c[:, 0] > 0.0) + 2 * (c[:, 1] > 0.0), np.tile(rng.dirichlet(np.full(genes, 0.8)), (4, 1))
    if domains:
        for k in range(4):
            P[k, 20 * k : 20 * k + 20] *= 1.6
    P /= P.sum(axis=1, keepdims=True)
    return rng.poisson(depth[:, None] * P[y]).astype(np.float64), c, y


def _scaled(X: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """As scanpy hands it on: log1p of values per 10,000, by the deviation of the gene, with or without its mean, cut off at -10 and 10 or not. And the counts, where none are cut off."""
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    mean, sd = log.mean(axis=0), log.std(axis=0)
    Z = (log - (0.0 if kind == "spread" else mean)) / np.where(sd > 0.0, sd, 1.0)
    return (np.clip(Z, -10.0, 10.0) if kind == "cut" else Z).astype(np.float32), X


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
@pytest.mark.parametrize("sparse", [False, True])
def test_counts_are_found_behind_genes_of_one_spread(kind, sparse):
    X = _tissue(2500, 1)[0]
    X = X[X.sum(axis=1) > 0]
    Z, X = _scaled(X, kind)
    C, found, units = recovered_counts(sp.csr_matrix(Z) if sparse else Z)
    assert found and units is not None
    off = C.toarray() != X
    assert not off[Z < 10.0].any() and off.mean() < 1e-4
    same = units.counts(Z[:300])
    assert same is not None and (same != C[:300]).nnz == 0


def test_genes_that_no_cell_lacks_are_found_too():
    rng = np.random.default_rng(3)
    X = rng.poisson(rng.lognormal(np.log(1500.0), 0.5, (2500, 1)) * rng.dirichlet(np.full(300, 0.8))).astype(np.float64)
    assert (X.min(axis=0) > 0).any()
    C, units = find_gene_units(_scaled(X, "centred")[0])
    assert np.array_equal(C.toarray(), X)
    new, log = X[:200].copy(), lambda V: np.log1p(1e4 * V / V.sum(axis=1, keepdims=True))  # noqa: E731
    new[np.arange(200), rng.choice(np.flatnonzero(X.min(axis=0) > 0), 200)] = 0.0           # and new cells may lack them
    C = units.counts(((log(new) - log(X).mean(axis=0)) / log(X).std(axis=0)).astype(np.float32))
    assert C is not None and np.array_equal(C.toarray(), new)


def _with_housekeeping(n: int, seed: int) -> np.ndarray:
    """Three genes of which nearly every cell has hundreds and a few cells next to none: these are more than ten deviations below the mean."""
    rng = np.random.default_rng([28, seed])
    X = rng.poisson(rng.lognormal(np.log(600.0), 0.3, (n, 1)) * rng.dirichlet(np.full(200, 0.8))).astype(np.float64)
    X[:, :3] = rng.poisson(X.sum(axis=1, keepdims=True) * [[0.3, 0.2, 0.4]])
    for g in range(3):
        few = rng.choice(n, 6, replace=False)
        X[few, g] = np.arange(6) // 2
    return X


@pytest.mark.parametrize("sparse", [False, True])
def test_values_that_were_cut_off_below_hide_no_counts(sparse):
    """scanpy.pp.scale(max_value=10) cuts off at -10 as well, where the most common genes of a tissue have their few cells without any."""
    X = _with_housekeeping(3000, 1)
    Z = _scaled(X, "cut")[0]
    below, above = Z == -10.0, Z == 10.0
    assert below[:, :3].any(axis=0).all()
    found = find_gene_units(sp.csr_matrix(Z) if sparse else Z)
    assert found is not None
    C, units = found[0].toarray(), found[1]
    assert np.array_equal(C[~below & ~above], X[~below & ~above])
    assert (C[below] >= X[below]).all() and (C[above] <= X[above]).all()                    # as many as the value allows, as few as it takes
    assert (C[below] < 0.2 * np.median(X[:, :3])).all()
    assert (units.counts(Z[:40]) != found[0][:40]).nnz == 0
    whole = _scaled(X, "centred")[0]
    assert np.array_equal(find_gene_units(whole)[0].toarray(), X)                           # and where none are cut off, all are found


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
def test_genes_that_the_fit_did_not_see_do_no_harm(tmp_path, kind):
    """New tissue has a few molecules of genes that the fitted one had none of, or in a single cell: nothing is known of how these were scaled."""
    X, c, _ = _tissue(2000, 30, True)
    N = _tissue(2000, 30, True)[0]
    X[:, [150, 151]], X[500, 151], N[:, 152] = 0.0, 3.0, 0.0
    X[:, 152] = 0.0
    X[[3, 700, 1500], 152] = [2.0, 3.0, 4.0]
    N[[7, 11, 900], 150], N[[5, 60, 1200], 151], N[[8, 90, 1700], 152] = [1.0, 2.0, 1.0], [1.0, 1.0, 3.0], [1.0, 2.0, 1.0]
    logs = [np.log1p(1e4 * V / np.maximum(V.sum(axis=1, keepdims=True), 1.0)) for V in (X, N)]
    mean, sd = logs[0].mean(axis=0), logs[0].std(axis=0)
    Z, new = ((v - (0.0 if kind == "spread" else mean)) / np.where(sd > 0.0, sd, 1.0) for v in logs)
    Z, new = ((np.clip(v, -10.0, 10.0) if kind == "cut" else v).astype(np.float32) for v in (Z, new))
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(Z, c, n_domains=4)
    for one in (m, solstice.SOLSTICE.load(m.save(tmp_path / "m.solstice"))):
        for few in (slice(None), slice(0, 20)):
            assert np.mean(one.transform(new[few], c[few]).domains == one.transform(N[few], c[few]).domains) > 0.99
    moved = (Z * np.random.default_rng(2).uniform(0.5, 2.0, Z.shape[1]) + 0.3).astype(np.float32)
    try:
        assert np.mean(m.transform(moved, c).domains == m.transform(X, c).domains) > 0.99
    except ValueError as refused:
        assert "scaled" in str(refused)


def test_exact_counts_with_errors_given():
    rng = np.random.default_rng(31)
    for error in (1e-6, 1e-3, 0.05, 0.25):                                  # so uncertain that any number may be a whole one
        for base in (0.0, np.e):
            assert not recover_exact_counts(rng.gamma(2.0, 1.0, (200, 30)), log_base=base, error=np.full(6000, error))[1]["verified"]
    X = rng.poisson(1.5, (60, 20)).astype(np.float64)
    X[:, 0] += 1.0
    A = sp.csr_matrix(X * rng.uniform(0.5, 2.0, (60, 1)))
    wrong = np.where(rng.random(A.nnz) < 0.3, 1e-3, 1e-7)
    with_zeros, error = A.copy(), wrong.copy()
    lost = A.data == A.max(axis=1).toarray().ravel()[np.repeat(np.arange(60), np.diff(A.indptr))]
    with_zeros.data[lost], error[lost] = 0.0, 0.4                           # what is stored but 0 goes, and its error with it
    C, said = recover_exact_counts(with_zeros, log_base=0.0, error=error)
    assert said["verified"] and C.nnz == A.nnz - lost.sum()
    turned = sp.csr_matrix((A.data[::-1].copy(), A.indices[::-1].copy(), (A.nnz - A.indptr[::-1]).copy()), shape=A.shape)      # rows and genes the other way round
    assert (recover_exact_counts(turned, log_base=0.0, error=wrong[::-1])[0] != recover_exact_counts(A, log_base=0.0, error=wrong)[0][::-1]).nnz == 0
    with pytest.raises(ValueError, match="error has shape"):
        recover_exact_counts(A, log_base=0.0, error=wrong[:-1])
    twice = sp.csr_matrix((np.ones(3), np.array([0, 0, 1]), np.array([0, 3])), shape=(1, 2))
    with pytest.raises(ValueError, match="more than one value"):
        recover_exact_counts(twice, log_base=0.0, error=np.full(3, 1e-7))


def test_errors_given_are_neither_changed_nor_have_to_be_writable():
    """Also where the genes of a cell are not in order."""
    X = np.random.default_rng(32).poisson(3.0, (60, 30)).astype(np.float64)
    A = sp.csr_matrix(np.log1p(1e4 * X / X.sum(axis=1, keepdims=True)))
    for i in range(60):
        at = slice(A.indptr[i], A.indptr[i + 1])
        A.indices[at], A.data[at] = A.indices[at][::-1].copy(), A.data[at][::-1].copy()
    A.has_sorted_indices = False
    error = 1e-6 * (1.0 + np.arange(A.nnz) % 3)
    kept = error.copy()
    error.setflags(write=False)
    for given in (error, 1e-6, np.float32(1e-6)):
        assert np.array_equal(recover_exact_counts(A, error=given)[0].toarray(), X)
    error = kept.copy()
    recover_exact_counts(A, error=error)
    assert np.array_equal(error, kept)


def test_a_cut_off_value_beyond_all_numbers_of_molecules():
    """In cells whose values are next to nothing, what was cut off would stand for more than any number."""
    X = np.random.default_rng(33).poisson(4.0, (40, 20)) + 1.0
    Z = np.log1p(1e-5 * X)
    units = GeneUnits(np.zeros(20), np.ones(20), 1.0, -np.inf, 750.0, np.full(20, 1e-12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(units.counts(Z).toarray(), X)
        Z[3, 4] = 750.0
        assert units.counts(Z) is None


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
def test_new_cells_with_no_more_than_one_molecule_of_a_gene(kind):
    """Counts that are all 0 or 1 are counts too, if the fit was of counts: whether these were given or found behind scaled values."""
    X, c, _ = _tissue(1500, 34, True)
    few = np.random.default_rng(35).binomial(1, np.minimum(X[:300] / 20.0, 0.5)).astype(np.float64)
    a, b = (solstice.SOLSTICE(device="cpu", seed=0) for _ in range(2))
    a.fit(X, c, n_domains=4)
    b.fit(_scaled(X, kind)[0], c, n_domains=4)
    for V in (few, sp.csr_matrix(few), few.astype(np.int64)):
        t, u = a.transform(V, c[:300]), b.transform(V, c[:300])
        assert np.isfinite(u.confidence).all()
        if kind != "cut":                                                                   # of what was cut off the count is not known, and the fits differ a little
            assert np.array_equal(t.domains, u.domains) and np.array_equal(t.confidence, u.confidence)


def test_what_holds_no_counts_is_said_to_hold_none():
    rng = np.random.default_rng(4)
    X = _tissue(1500, 2)[0]
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    for Z in (rng.normal(size=(1500, 60)), rng.gamma(2.0, 1.0, (1500, 60)), rng.standard_t(3, (1500, 60)), log * rng.lognormal(0.0, 0.02, log.shape), (log - log.mean(axis=0)) * rng.lognormal(0.0, 0.02, log.shape)):
        assert find_gene_units(Z.astype(np.float32)) is None
        assert not recovered_counts(Z.astype(np.float32))[1]


def test_counts_of_many_cells_are_the_same_in_parts():
    rng = np.random.default_rng(5)
    X = sp.csr_matrix(rng.poisson(rng.lognormal(3.5, 0.5, (70_000, 1)) * rng.dirichlet(np.full(40, 0.8))).astype(np.float64))
    total = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    Z = (sp.diags(1e4 / total) @ X).tocsr()
    Z.data = np.log1p(Z.data).astype(np.float32)
    C, found, units = recovered_counts(Z.astype(np.float32))
    assert found and units is None
    share = np.asarray(C.sum(axis=1)).ravel()                               # of a cell whose counts have a divisor, that is not told
    assert np.allclose((sp.diags(total / np.maximum(share, 1.0)) @ C - X).data, 0.0) and (share == total).mean() > 0.9


FORMS = ["counts", "log", "gene factors", "gene spread", "z-scores cut at 10", "2% noise", "10% noise", "to the median, 2% noise", "no log, 2% noise", "undivided, 10% noise", "undivided, log, 10% noise"]


def _form(X: np.ndarray, kind: str, seed: int) -> np.ndarray:
    """The same counts in the ways in which they are handed on."""
    rng, total = np.random.default_rng([7, seed]), np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    log, noise = np.log1p(1e4 * X / total), lambda size: rng.lognormal(0.0, size, X.shape)
    of = {
        "counts": lambda: X, "log": lambda: log, "gene factors": lambda: log * rng.uniform(0.85, 1.15, X.shape[1]), "gene spread": lambda: _scaled(X, "spread")[0],
        "z-scores cut at 10": lambda: _scaled(X, "cut")[0], "2% noise": lambda: log * noise(0.02), "10% noise": lambda: log * noise(0.1),
        "to the median, 2% noise": lambda: np.log1p(X * np.median(total) / total) * noise(0.02), "no log, 2% noise": lambda: X / total * noise(0.02),
        "undivided, 10% noise": lambda: X * noise(0.1), "undivided, log, 10% noise": lambda: np.log1p(X * noise(0.1)),
    }
    return of[kind]().astype(np.float32)


@pytest.mark.parametrize("kind", FORMS)
def test_depth_makes_no_domains_and_hides_none(kind):
    for domains in (False, True):
        X, c, y = _tissue(4000, 6, domains)
        Z = _form(X, kind, 6)
        m = solstice.SOLSTICE(device="cpu", seed=0)
        r = m.fit(Z, c)
        assert r.n_domains == (4 if domains else 1)
        assert not domains or adjusted_rand_score(y, r.domains) > 0.95
        assert np.array_equal(m.transform(Z, c).domains, r.domains)
        same = solstice.SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(Z), c)
        assert np.array_equal(same.domains, r.domains) and np.array_equal(same.confidence, r.confidence)


def test_a_large_disc_of_uneven_depth_is_one_domain():
    """65,000 cells whose genes were multiplied by other factors in every part of the table, so that no counts are found behind them."""
    X, c, _ = _tissue(65_000, 15)
    rng = np.random.default_rng(16)
    Z = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0)) * np.repeat(rng.uniform(0.85, 1.15, (8, X.shape[1])), 8125, axis=0)
    assert solstice.SOLSTICE(device="cpu", seed=0).fit(sp.csr_matrix(Z.astype(np.float32)), c).n_domains == 1


@pytest.mark.parametrize("cells, genes, depth", [(20, 40, 300.0), (60, 50, 200.0), (17_000, 40, 150.0)])
@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_counts_are_found_in_few_cells_and_in_many_and_in_double_precision(cells, genes, depth, kind, dtype):
    """Many cells are equally deep, and any two numbers of molecules then have the same ratio again and again: this must not be taken for the units of the genes."""
    rng = np.random.default_rng([3, cells])
    X = rng.poisson(rng.lognormal(np.log(depth), 0.5, (cells, 1)) * rng.dirichlet(np.full(genes, 0.8))).astype(np.float64)
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    sd = log.std(axis=0)
    Z = (log - (0.0 if kind == "spread" else log.mean(axis=0))) / np.where(sd > 0.0, sd, 1.0)
    Z = (np.clip(Z, -10.0, 10.0) if kind == "cut" else Z).astype(dtype)
    found = find_gene_units(Z)
    assert found is not None and not (found[0].toarray() != X)[Z < 10.0].any()


def test_input_that_makes_no_sense_is_refused_or_harmless():
    rng = np.random.default_rng(17)
    X, c, _ = _tissue(400, 18)
    Z = _form(X, "2% noise", 1).astype(np.float64)
    fit = lambda Z, c=c: solstice.SOLSTICE(device="cpu", seed=0).fit(Z, c)  # noqa: E731
    for put in (sp.csr_matrix, np.asarray):
        for bad in (np.zeros_like(Z), np.full_like(Z, 1.7), Z * (np.arange(Z.shape[1]) == 0), np.where(rng.random(Z.shape) < 1e-3, np.nan, Z), np.where(rng.random(Z.shape) < 1e-3, np.inf, Z)):
            with pytest.raises(ValueError):
                fit(put(bad))
        constant = _scaled(X, "centred")[0]
        constant[:, 3] = 0.0
        empty = np.where(np.arange(len(Z))[:, None] < 150, 0.0, Z)
        for odd in (constant, empty, -1.0 - Z, Z * 1e30):
            r = fit(put(odd))
            assert r.n_domains < 4 and np.isfinite(r.confidence).all()
        for n in (5, 8):
            assert fit(put(Z[:n]), c[:n]).n_domains == 1
    assert find_gene_units(np.zeros((5, 5), np.float32)) is None and find_gene_units(np.zeros((0, 5), np.float32)) is None and find_gene_units(np.ones((5, 5), np.float32)) is None


@pytest.mark.parametrize("kind", ["jittered", "centred"])
def test_what_was_fitted_is_transformed_and_kept(tmp_path, kind):
    X, c, _ = _tissue(2000, 8, True)
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    Z = log * np.random.default_rng(9).lognormal(0.0, 0.02, log.shape) if kind == "jittered" else _scaled(X, "centred")[0]
    m = solstice.SOLSTICE(device="cpu", seed=0)
    r = m.fit(Z, c, n_domains=4)
    path = m.save(tmp_path / "m.solstice")
    for one in (m, solstice.SOLSTICE.load(path)):
        t = one.transform(Z, c)
        assert np.array_equal(t.domains, r.domains) and np.allclose(t.confidence, r.confidence, atol=1e-6)
    if kind == "centred":
        assert np.mean(m.transform(X, c).domains == r.domains) == 1.0        # counts are what they were taken for
        with pytest.raises(ValueError, match="scaled"):
            m.transform(np.random.default_rng(1).normal(size=X.shape), c)
        other = (Z * np.random.default_rng(2).uniform(0.5, 2.0, Z.shape[1]) + 0.3).astype(np.float32)
        assert np.array_equal(m.transform(other, c).domains, r.domains)     # scaled in another way, but counts are found behind that by itself


def test_earlier_versions_refuse_only_archives_that_they_would_misread(tmp_path):
    """They know nothing of what was done to genes and cells, and would give other domains without a word."""
    X, c, _ = _tissue(1000, 19, True)
    for kind, schema in (("counts", "v1"), ("log", "v1"), ("gene spread", "v2"), ("undivided, 10% noise", "v2")):
        m = solstice.SOLSTICE(device="cpu", seed=0)
        m.fit(_form(X, kind, 1), c, n_domains=4)
        with zipfile.ZipFile(m.save(tmp_path / "m.solstice")) as kept:
            assert json.loads(kept.read("manifest.json"))["schema"] == f"solstice-model/{schema}"


def test_a_damaged_archive_of_scaled_values_is_refused(tmp_path):
    X, c, _ = _tissue(1000, 20, True)
    for kind, key in (("gene spread", "_gene_units"), ("undivided, 10% noise", "_of_totals")):
        m = solstice.SOLSTICE(device="cpu", seed=0)
        m.fit(_form(X, kind, 1), c, n_domains=4)
        with zipfile.ZipFile(m.save(tmp_path / "m.solstice")) as kept:
            manifest, arrays = json.loads(kept.read("manifest.json")), kept.read("arrays.npz")
        good = manifest["domain_model"][key]
        assert good is not None
        if key == "_gene_units":
            short = next(k for k, v in np.load(io.BytesIO(arrays)).items() if v.shape != (X.shape[1],))
            bad = [[], "x", {}, {**good, "more": 1}, {k: v for k, v in good.items() if k != "unsure"}, {**good, "zero": "none"}, {**good, "unit": None}, {**good, "unit": 3}, {**good, "unsure": short}]
            bad += [{**good, "bend": v} for v in (0.0, -1.0, 1e4, None, "1", True, float("nan"), float("inf"))] + [{**good, k: v} for k in ("least", "most") for v in ("1", [1.0], float("nan"))] + [{**good, "least": 10.0, "most": -10.0}]
        else:
            bad = [{}, "ab", 1.0, [], [1.0], [1.0, 1.0, 1.0], [-1.0, 1.0], [0.0, 0.0], [None, 1.0], [1.0, "1"], [float("nan"), 1.0], [1.0, float("inf")]]
            bad += [[v, 1.0] for v in (1e300, 709.0, 1e-300)]
        for value in bad:
            manifest["domain_model"][key] = value
            with zipfile.ZipFile(tmp_path / "bad.solstice", "w") as out:
                out.writestr("manifest.json", json.dumps(manifest))
                out.writestr("arrays.npz", arrays)
            with pytest.raises(ValueError, match=key):
                solstice.SOLSTICE.load(tmp_path / "bad.solstice")


def test_an_archive_without_the_means_of_the_genes_is_refused(tmp_path):
    X, c, _ = _tissue(600, 23)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(X, c, n_domains=2)
    for lose in (lambda arrays: arrays.pop("mu"), lambda arrays: arrays.update(mu=None)):
        with zipfile.ZipFile(m.save(tmp_path / "m.solstice")) as kept, zipfile.ZipFile(tmp_path / "bad.solstice", "w") as out:
            manifest = json.loads(kept.read("manifest.json"))
            lose(manifest["domain_model"]["arrays"])
            out.writestr("manifest.json", json.dumps(manifest))
            out.writestr("arrays.npz", kept.read("arrays.npz"))
        with pytest.raises(ValueError, match="means of the genes"):
            solstice.SOLSTICE.load(tmp_path / "bad.solstice")


def test_new_values_that_are_no_logarithms_are_refused():
    """The fit was of logarithms; a value of 1,000 among new ones cannot be taken back, and must not turn the rest of its cell into nan."""
    X, c, _ = _tissue(1500, 24, True)
    Z = _form(X, "2% noise", 1)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(Z, c, n_domains=4)
    assert m.domain_model_._of_totals.bend > 0.0
    for bad in (1e3, np.inf, np.nan, -0.5):
        new = Z.copy()
        new[5, 3] = bad
        with pytest.raises(ValueError):
            m.transform(new, c)
    assert np.isfinite(m.transform(Z, c).embedding_h1).all()


@pytest.mark.parametrize("kind", ["2% noise", "undivided, 10% noise"])
def test_the_order_of_cells_and_genes_changes_no_digit(kind):
    X, c, _ = _tissue(3000, 25, True, genes=80)
    Z, rng = _form(X, kind, 2).astype(np.float64), np.random.default_rng(26)
    r = solstice.SOLSTICE(device="cpu", seed=0).fit(Z, c)
    for _ in range(3):
        cells, genes = rng.permutation(3000), rng.permutation(80)
        s = solstice.SOLSTICE(device="cpu", seed=0).fit(Z[cells][:, genes], c[cells])
        assert adjusted_rand_score(s.domains, r.domains[cells]) == 1.0 and np.array_equal(s.confidence, r.confidence[cells])


def test_cells_at_one_place_that_differ_in_nothing_but_their_total_are_kept_apart():
    """Two cells share a place and have one gene each, the same one: of the same total they are the same, but of one more was seen."""
    X, c, _ = _tissue(1500, 25, True, genes=40)
    rng = np.random.default_rng(29)
    c[750:] = c[:750]
    some = np.flatnonzero(rng.random(750) < 0.3)
    for cell, times in ((some, 1.0), (some + 750, 9.0)):
        X[cell] = 0.0
        X[cell, some % 40] = times
    Z = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 50.0)) * rng.lognormal(0.0, 0.05, X.shape)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    r = m.fit(Z, c)
    assert m.domain_model_._of_totals is not None
    t = m.transform(Z, c)
    for _ in range(4):
        cells = rng.permutation(1500)
        for s, whole in ((solstice.SOLSTICE(device="cpu", seed=0).fit(Z[cells], c[cells]), r), (m.transform(Z[cells], c[cells]), t)):
            assert np.array_equal(s.confidence, whole.confidence[cells]) and adjusted_rand_score(s.domains, whole.domains[cells]) == 1.0


def test_values_whose_sums_are_no_numbers_have_no_usual_total():
    for Z in (np.full((20, 50), 1e307), np.full((20, 2), 1e308), np.full((20, 5), 2.0**1023), np.full((20, 1), np.finfo(np.float64).max)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            totals = OfTotals.of(in_one_form(Z))
            assert totals is None or np.isfinite(totals(Z).data).all()
    assert OfTotals.of(in_one_form(np.full((20, 50), 1e307))) is None and OfTotals.of(in_one_form(np.full((20, 5), 5e-324))) is not None


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
def test_a_few_new_cells_of_an_anndata_are_read_as_the_fit_was(tmp_path, kind):
    """Five cells do not tell how their genes were scaled; the fitted model knows, also after it was saved, and also where a gene is missing."""
    ad = pytest.importorskip("anndata")
    X, c, _ = _tissue(2000, 21, True)
    Z, names = _scaled(X, kind)[0], np.array([f"g{i}" for i in range(X.shape[1])])

    def table(V, c, keep=slice(None)):
        return ad.AnnData(V[:, keep].astype(np.float32), var=pd.DataFrame(index=names[keep]), obsm={"spatial": c})

    m, a = solstice.SOLSTICE(device="cpu", seed=0), table(Z, c)
    m.fit_anndata(a, n_domains=4, run_svgs=False)
    r = solstice.SOLSTICE(device="cpu", seed=0).fit(Z, c, n_domains=4)
    assert a.uns["solstice_meta"]["count_source"] == "recovered_scaled" and np.array_equal(a.obs["solstice_domain"].astype(int), r.domains)
    whole = np.flatnonzero((Z < 10.0).all(axis=1))
    few, less = whole[np.argsort(np.sum((c[whole] - c[0]) ** 2, axis=1))[:5]], np.arange(X.shape[1]) != 7
    for one in (m, solstice.SOLSTICE.load(m.save(tmp_path / "m.solstice"))):
        t, u = (one.transform_anndata(table(V[few], c[few])) for V in (Z, X))
        assert np.array_equal(t.domains, u.domains) and np.array_equal(t.confidence, u.confidence)
        with pytest.warns(UserWarning, match="missing genes"):
            t, u = (one.transform_anndata(table(V[few], c[few], less), fill_missing_genes=True) for V in (Z, X))
        assert np.array_equal(t.domains, u.domains) and np.array_equal(t.confidence, u.confidence)
        with pytest.raises(ValueError, match="scaled"):
            one.transform_anndata(table(Z[few] * np.random.default_rng(1).uniform(0.5, 2.0, X.shape[1]) + 0.3, c[few]))


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_new_values_that_are_no_numbers_are_refused(kind, bad):
    """One of them, or all of a cell; dense or sparse; where a gene is known, and where the fit has not seen it. None may be taken for a gene without molecules."""
    X, c, _ = _tissue(1500, 31, True)
    X[:, 150] = 0.0
    Z = _scaled(X, kind)[0]
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(Z, c, n_domains=4)
    assert m.domain_model_._gene_units is not None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for genes in ([3], [150], slice(None)):
            new = Z[:300].copy()
            new[5, genes] = bad
            for V in (new, sp.csr_matrix(new), new.astype(np.float64)):
                assert m.domain_model_._gene_units.counts(V) is None
                with pytest.raises(ValueError):
                    m.transform(V, c[:300])


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_new_values_of_an_anndata_that_are_no_numbers_are_refused(kind, bad):
    ad = pytest.importorskip("anndata")
    X, c, _ = _tissue(1500, 31, True)
    Z, names = _scaled(X, kind)[0], pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])])
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(ad.AnnData(Z, var=names, obsm={"spatial": c}), n_domains=4, run_svgs=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for genes in ([3], slice(None)):
            new = Z[:300].copy()
            new[5, genes] = bad
            for V in (new, sp.csr_matrix(new)):
                with pytest.raises(ValueError):
                    m.transform_anndata(ad.AnnData(V, var=names, obsm={"spatial": c[:300]}))


@pytest.mark.parametrize("kind", ["spread", "centred", "cut"])
def test_new_values_that_no_number_of_molecules_explains_are_refused(kind):
    """Finite, but so large that the logarithm would have been taken of more molecules than there are whole numbers for; and next to nothing."""
    X, c, _ = _tissue(1500, 31, True)
    X[:, 150] = 0.0
    Z = _scaled(X, kind)[0].astype(np.float64)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit(Z, c, n_domains=4)
    common = int(np.argmax(X.sum(axis=0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bad in (60.0, 1e3, 1e30, 1e300, -1e300) + ((1e-10, 1e-40) if kind == "spread" else ()):
            new = Z[:300].copy()
            new[5, common] = bad
            with pytest.raises(ValueError):
                m.transform(new, c[:300])
            assert recovered_counts(new)[1] is False


def test_a_gene_that_most_cells_have_equally_little_of():
    """Of a gene that no cell lacks, zero and unit are told from two cells that differ: not from the least and the middle one, if these are the same."""
    s, k = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.37, 0.61, 0.43]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 2.0, 7.0])
    v = 0.3 + 1.7 * np.log1p(k * s)
    o = np.argsort(v)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zero, unit = _unit(v[o], np.full(8, 1e-7), s[o], np.full(8, 1e-7), 1.0, moved=True)
        assert _unit(np.ones(4), np.full(4, 1e-7), np.full(4, 0.5), np.full(4, 1e-7), 1.0, moved=True) is None
        assert _unit(np.array([1.0, 1.0, 1.0, 2.0]), np.full(4, 1e-7), np.full(4, 0.5), np.full(4, 1e-7), 1.0, moved=True) is None      # two values tell nothing
    assert abs(zero - 0.3) < 1e-5 and abs(unit - 1.7) < 1e-5


@pytest.mark.parametrize("moved", [False, True])
def test_one_value_that_no_number_of_molecules_explains_spoils_no_unit(moved):
    s = np.linspace(0.4, 0.7, 9)
    v = np.log1p(np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 5.0, 1.0, 1.0]) * s)
    o = np.argsort(v)
    v, s, e = np.r_[v[o], 1200.0], np.r_[s[o], 0.5], np.full(10, 1e-7)
    assert np.allclose(_unit(v[:9], e[:9], s[:9], e[:9], 1.0, moved=moved), (0.0, 1.0), atol=1e-5)
    assert _unit(v, e, s, e, 1.0, moved=moved) is None


@pytest.mark.parametrize("kind", ["spread", "centred"])
@pytest.mark.parametrize("above", ["a gene that the fit saw once", "a gene with a factor"])
def test_one_value_far_too_large_gives_no_counts_that_are_none(tmp_path, kind, above):
    """In a gene that every cell has, below the largest value of all, which is another gene's."""
    rng = np.random.default_rng(77)
    c, part = rng.uniform(0.0, 40.0, (500, 2)), rng.lognormal(-2.0, 0.9, 80)
    P = np.tile(part / part.sum(), (4, 1))
    for k in range(4):
        P[k, 10 * k : 10 * k + 10] *= 3.5
    y = (c[:, 0] > 20.0) + 2 * (c[:, 1] > 20.0)
    X = rng.poisson(200.0 * rng.lognormal(0.0, 0.5, (500, 1)) * (P / P.sum(axis=1, keepdims=True))[y]).astype(np.float64)
    X[:, 5] = rng.integers(5, 25, 500)
    if above.endswith("once"):
        X[:, 79] = 0.0
    log = np.log1p(1e4 * X / X.sum(axis=1, keepdims=True))
    Z = (log - (0.0 if kind == "spread" else log.mean(axis=0))) / np.where(log.std(axis=0) > 0.0, log.std(axis=0), 1.0)
    if above.endswith("once"):
        Z[0, 79] = 1201.0
    else:
        Z[:, 79] *= 1500.0 / Z[:, 79].max()
    few = (X == 1.0).sum(axis=1)
    few[0] = -1
    Z[few.argmax(), 5] = 1200.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = find_gene_units(Z)
        assert found is None or (np.isfinite(found[0].data).all() and np.isfinite(found[1].zero).all() and (found[1].unit > 0.0).all())
        m = solstice.SOLSTICE(device="cpu", seed=0)
        r = m.fit(Z, c, n_domains=4)
        assert np.array_equal(solstice.SOLSTICE.load(m.save(tmp_path / "m.solstice")).transform(Z, c).domains, r.domains)


def test_two_cells_that_differ_by_rounding_tell_no_unit():
    """A gene that has the same share of every cell but one, where it is far too large: a unit so large that all the others are the same would explain all of them."""
    rng = np.random.default_rng(2)
    P = rng.dirichlet(np.full(80, 0.8))
    P[5] = 0.2
    X = rng.poisson(rng.lognormal(np.log(600.0), 0.3, (500, 1)) * P / P.sum()).astype(np.float64)
    X[:, 79] = 0.0
    X[3, 79] = 1.0
    log = np.log1p(1e4 * X / X.sum(axis=1, keepdims=True))
    Z = (log - log.mean(axis=0)) / log.std(axis=0)
    Z[3, 79], Z[(X == 1.0).sum(axis=1).argmax(), 5] = 1201.0, 1200.0
    assert find_gene_units(Z.astype(np.float32)) is None


@pytest.mark.parametrize("kind", ["spread", "centred"])
def test_a_cell_with_one_molecule_that_is_the_largest_value(kind):
    """Nothing was cut off; the largest value of all is the only one of its cell, so nothing else tells the depth of that."""
    rng = np.random.default_rng(1)
    X = rng.poisson(rng.lognormal(np.log(60.0), 0.6, (1500, 1)) * rng.dirichlet(np.full(60, 0.8))).astype(np.float64)
    X[7] = 0.0
    X[7, 20] = 1.0
    Z = _scaled(X, kind)[0]
    assert Z.argmax() == 7 * 60 + 20
    assert np.array_equal(find_gene_units(Z)[0].toarray(), X)


def test_ratios_at_almost_the_same_depth_count_wherever_they_lie():
    """Of cells in the order of their depth, a ratio that is lower than that of the cell before is another one as well as a higher one."""
    base = 1.0 + 1e-4 * np.arange(60)
    ratio = np.r_[5.0, np.full(59, 3.0)]
    ratio[2:][::2] = np.linspace(9.0, 4.0, 29)
    out, known = _by_depths(ratio * base, base, np.zeros(60, dtype=np.int64), 1, 1e-6)
    many = np.r_[1.0, 1.0 + 1e-9 * np.arange(1, 60)]                                       # and here depths differ by less than can be told
    out_, known_ = _by_depths(ratio * many, many, np.zeros(60, dtype=np.int64), 1, 1e-6)
    assert known.all() and abs(out[0] - 3.0) < 1e-5 and known_.all() and abs(out_[0] - 3.0) < 1e-5


def test_totals_of_any_size_and_the_logarithm_that_makes_them_equal():
    X = _tissue(1500, 37, genes=300)[0]
    X = X[X.sum(axis=1) > 0.0]
    noise, share = np.random.default_rng(38).lognormal(0.0, 0.02, X.shape), X / X.sum(axis=1, keepdims=True)
    some = np.random.default_rng(39).permutation(300)[:75]                                  # of a part of the genes totals are not quite the same
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for base, V in ((1.0, np.log1p(1e4 * share)), (np.log(2.0), np.log2(1.0 + 1e4 * share)), (np.log(10.0), np.log10(1.0 + 1e4 * share)), (0.0, 1e4 * share), (0.0, share), (0.0, share / 20.0)):
            assert OfTotals.of(in_one_form(V * noise)).bend == base
        assert OfTotals.of(in_one_form((np.log1p(np.median(X.sum(axis=1)) * share) * noise)[:, some])).bend > 0.0
        deep = np.random.default_rng(42).lognormal(0.0, 1.0, (len(X), 1))                     # not divided by a total: then no logarithm makes them equal
        assert OfTotals.of(in_one_form(np.log1p(np.random.default_rng(43).poisson(300.0 * deep * share.mean(axis=0)) * noise))).bend == 0.0
        Y = in_one_form(X * noise)
        plain = OfTotals.of(Y)
        for size in (2.0**600, 2.0**-600, 2.0**-900):
            scaled = OfTotals.of(Y * size)
            assert scaled.bend == 0.0 and scaled.typical == plain.typical * size
            assert np.array_equal(scaled(Y * size).data, plain(Y).data * size)
        for bad in (np.array([[1.0, -1e-3]]), np.full((1, 40), 1e308)):
            with pytest.raises(ValueError):
                plain(bad)


def test_logarithms_that_were_asked_for_are_not_taken_back():
    ad = pytest.importorskip("anndata")
    X, c, _ = _tissue(1200, 40, True)
    V = X * np.random.default_rng(41).lognormal(0.0, 0.1, X.shape)
    given = {}
    for ask in (True, None, False):
        m = solstice.SOLSTICE(device="cpu", seed=0)
        with pytest.warns(UserWarning, match="taken as they are" if ask is False else "divided by the total"):
            m.fit_anndata(ad.AnnData(V.astype(np.float32), obsm={"spatial": c}), n_domains=4, normalize=ask, run_svgs=False)
        given[ask] = m.domain_model_._of_totals
    assert given[True] is None and given[False] is None and given[None] is not None
    with pytest.warns(UserWarning, match="taken as they are"):
        solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(ad.AnnData((V - V.mean(axis=0)).astype(np.float32), obsm={"spatial": c}), n_domains=4, run_svgs=False)


def test_values_of_any_kind_are_read_without_an_error():
    rng = np.random.default_rng(22)
    for k in range(120):
        n, genes = rng.integers(3, 60, 2)
        Z = [rng.lognormal(0.0, 20.0, (n, genes)), rng.integers(0, 3, (n, genes)) * 10.0 ** rng.integers(-37, 37), rng.choice([0.0, 1e-40, 1.0, 1e30], (n, genes)), rng.choice([0.0, 1.0, 1.0 + 1e-7], (n, genes)),
             np.log1p(rng.poisson(1.0, (n, genes)) * 1e-9), rng.poisson(1.0, (n, genes)) * rng.lognormal(0.0, 3.0, genes) - rng.normal(size=genes)][k % 6].astype(np.float32 if k % 2 else np.float64)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found, totals = find_gene_units(Z), OfTotals.of(in_one_form(Z))
        assert found is None or (np.isfinite(found[1].bend) and found[1].bend > 0.0 and np.isfinite(found[0].data).all())
        assert totals is None or (np.isfinite(totals.typical) and totals.typical > 0.0)
    for bad in (np.nan, np.inf):
        Z = np.abs(rng.normal(size=(20, 10)))
        Z[3, 4] = bad
        assert OfTotals.of(in_one_form(Z)) is None and find_gene_units(Z) is None


def test_archives_of_earlier_versions_are_read(tmp_path):
    X, c, _ = _tissue(1500, 10, True)
    m = solstice.SOLSTICE(device="cpu", seed=0)
    r, path = m.fit(X, c, n_domains=4), m.save(tmp_path / "m.solstice")
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(tmp_path / "old.solstice", "w") as new:
        manifest = json.loads(old.read("manifest.json"))
        assert manifest["domain_model"].pop("_gene_units") is None and manifest["domain_model"].pop("_of_totals") is None
        new.writestr("manifest.json", json.dumps(manifest))
        new.writestr("arrays.npz", old.read("arrays.npz"))
    assert np.array_equal(solstice.SOLSTICE.load(tmp_path / "old.solstice").transform(X, c).domains, r.domains)


@pytest.mark.parametrize("sparse", [False, True])
def test_genes_do_not_vary_in_space_because_depth_does(sparse):
    X, c, _ = _tissue(4000, 11)
    rng = np.random.default_rng(12)
    dec = solstice.SpatialComplex(c, device="cpu")
    log = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    for Z in (X * rng.lognormal(0.0, 0.1, X.shape), log * rng.lognormal(0.0, 0.02, log.shape), *(_scaled(X, kind)[0] for kind in ("spread", "centred", "cut"))):
        q = solstice.find_svgs(dec, sp.csr_matrix(Z) if sparse else Z).qvals
        assert (q < 0.05).sum() <= 2
    counts = X.copy()
    counts[:, 5] = rng.poisson(np.where(c[:, 0] > 20.0, 6.0, 2.0) * X.sum(axis=1) / 180.0)
    assert solstice.find_svgs(dec, counts * rng.lognormal(0.0, 0.1, X.shape)).qvals[5] < 1e-6


def test_no_logarithm_is_taken_back_that_was_not_taken():
    X = _tissue(1500, 13)[0]
    total = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    noise = np.random.default_rng(14).lognormal(0.0, 0.02, X.shape)
    for base in (np.e, 2.0, 10.0):
        assert np.isclose(OfTotals.of(in_one_form(np.log1p(1e4 * X / total) / np.log(base) * noise)).bend, np.log(base))
    assert OfTotals.of(in_one_form(1e4 * X / total * noise)).bend == 0.0
    assert OfTotals.of(in_one_form(X - 1.0)) is None and OfTotals.of(in_one_form(0.0 * X)) is None
