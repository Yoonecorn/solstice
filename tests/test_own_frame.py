"""However the tissue lay under the microscope, the answer is the same: turned, as its mirror image, or measured in other units."""
import numpy as np
import pytest

from solstice import SOLSTICE, SpatialComplex


def _turned(x, degrees=37.0, mirror=True, larger=100.0):
    a = np.deg2rad(degrees)
    R = np.eye(x.shape[1])
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return x @ R.T * np.r_[-1.0 if mirror else 1.0, np.ones(x.shape[1] - 1)] * larger + 5000.0


def _layers(seed, nx=52, ny=38, genes=120, layers=4):
    rng = np.random.default_rng(seed)
    x = np.stack(np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij"), axis=-1).reshape(-1, 2) * 10.0 + rng.normal(0.0, 2.0, (nx * ny, 2))
    z = np.minimum((x[:, 1] + 25.0 * np.sin(x[:, 0] / 90.0)) / x[:, 1].max() * layers, layers - 1e-9).clip(0).astype(int)
    rate = rng.gamma(0.6, 1.5, (1, genes)) * np.exp(rng.normal(0.0, 0.35, (layers, genes)))
    return x, rng.poisson(rate[z] * rng.lognormal(0.0, 0.3, (len(x), 1))).astype(np.float32), z


def test_a_frame_of_its_own_is_the_same_for_every_view_and_keeps_the_input():
    x, _, _ = _layers(0)
    a, b = SpatialComplex(x, device="cpu"), SpatialComplex(_turned(x), device="cpu")
    assert np.array_equal(a.place, b.place) and np.array_equal(a.edges, b.edges)
    assert (a.G0 != b.G0).nnz == 0
    assert np.array_equal(a.coords, x) and np.isclose(b.h0, 100.0 * a.h0, rtol=1e-9) and np.allclose(b.elen, 100.0 * a.elen) and np.isclose(b.area, 1e4 * a.area)
    f = np.random.default_rng(1).normal(size=(len(x), 3))
    assert np.allclose(a.solve_resolvent(f, 3.0 * a.h0), b.solve_resolvent(f, 3.0 * b.h0), atol=1e-5)
    order = np.random.default_rng(2).permutation(len(x))
    assert np.array_equal(SpatialComplex(x[order], device="cpu").place, a.place[order])


def test_a_perfect_square_and_a_stack_of_sections_keep_their_axes():
    square = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0), indexing="ij"), axis=-1).reshape(-1, 2) * 10.0
    dec = SpatialComplex(square, device="cpu")
    assert dec.h0 == 10.0 and len(np.unique(dec.place[:, 0])) == 20
    rng = np.random.default_rng(3)
    stack = np.vstack([np.column_stack([rng.uniform(0.0, 300.0, (400, 2)) * [1.0, 0.6], np.full(400, 200.0 * k)]) for k in range(4)])
    a, b = SpatialComplex(stack, device="cpu"), SpatialComplex(_turned(stack, larger=1.0), device="cpu")
    assert a.operator_mode == b.operator_mode == "serial_section_dec_3d" and np.array_equal(a.edges, b.edges)
    assert len(np.unique(a.place[:, 2])) == 4 and np.array_equal(a.place, b.place)


@pytest.mark.parametrize("n_domains", [None, 4])
def test_domains_and_genes_are_the_same_for_every_view(n_domains):
    for seed in range(2):
        x, X, _ = _layers(seed)
        a, b = (SOLSTICE(device="cpu", seed=0) for _ in range(2))
        a.fit(X, x, n_domains=n_domains)
        b.fit(X, _turned(x), n_domains=n_domains)
        assert np.array_equal(a.domain_result_.domains, b.domain_result_.domains)
        if n_domains is None and seed == 0:
            p, q = (m.find_svgs(X).table.sort_index() for m in (a, b))
            assert np.array_equal(p.p_val, q.p_val)


def test_own_frame_and_registration_edge_cases():
    """Tiny-N (4..7), 3D clouds, duplicate sites, K=1, 0-edge graphs, and rotated transform stay finite and invariant."""
    from solstice.registration import settle
    from solstice.fine import _Cells
    import scipy.sparse as sp

    rng = np.random.default_rng(77)
    for n in (4, 5, 7):
        x = rng.normal(size=(n, 2)) * 10.0
        X = rng.poisson(3.0, size=(n, 16)).astype(np.float32)
        r = SOLSTICE(device="cpu", seed=0).fit(X, x, n_domains=None)
        assert r.domains.shape == (n,) and np.all(np.isfinite(r.confidence))
    # 3D cloud rotated/scaled
    x3 = rng.normal(size=(120, 3)) * np.array([30.0, 15.0, 7.0])
    X3 = rng.poisson(2.0, size=(120, 24)).astype(np.float32)
    r3a = SOLSTICE(device="cpu", seed=0).fit(X3, x3, n_domains=2)
    r3b = SOLSTICE(device="cpu", seed=0).fit(X3, _turned(x3), n_domains=2)
    assert np.array_equal(r3a.domains, r3b.domains)
    # Duplicate coordinates + rotated transform()
    x, X, _ = _layers(5, nx=32, ny=24, genes=60, layers=3)
    x_dup = x.copy(); x_dup[:4] = x_dup[0]
    m = SOLSTICE(device="cpu", seed=0)
    ra = m.fit(X, x_dup, n_domains=3)
    ta = m.transform(X, _turned(x_dup))
    assert np.array_equal(ra.domains, ta.domains)
    # registration.settle on K=1 and 0-edge graphs is an exact no-op
    z1 = np.zeros(8, dtype=int)
    W0 = sp.csr_matrix((8, 8), dtype=np.float64)
    c_ = _Cells(np.ones((8, 2)), np.ones(8), z1, 1, None, np.eye(2), np.zeros((1, 2)), np.eye(1))
    assert np.array_equal(settle(rng.normal(size=(8, 2)), W0, c_), z1)
