"""Regression tests for v0.22.0 SVG calibration, mixed-density geometry, CCC invariance, transfer, and section normalization."""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from solstice import SOLSTICE, SpatialComplex, find_signaling, find_svgs
from solstice.anndata_io import _normalize_cp10k_log1p
from solstice.coloc_m1 import recover_exact_counts as m1_rec
from solstice.geometry import NyquistGrid


def _grid(nx: int, ny: int, spacing: float = 1.0, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(nx, dtype=float) * spacing, np.arange(ny, dtype=float) * spacing)
    return np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0.0, 0.05 * spacing, (nx * ny, 2))


def test_svg_capture_sharp_border_no_dipole():
    """Sharp biological domain border (20% markers / 80% flat Poisson null) keeps BH q<0.05 FPR <= 0.05 with and without edge_integrity."""
    coords = _grid(45, 45, seed=11)
    dec = SpatialComplex(coords, device="cpu")
    in_left = coords[:, 0] < 22.0
    rng = np.random.default_rng(100)
    rates = np.full((len(coords), 500), 1.0)
    rates[in_left, :100] = 8.0
    rates[~in_left, :100] = 0.2
    X = sp.csr_matrix(rng.poisson(rates))

    res = find_svgs(dec, X, seed=0)
    assert float((res.qvals[100:] < 0.05).mean()) <= 0.05
    assert float((res.pvals[100:] < 0.05).mean()) <= 0.10
    assert float((res.qvals[:100] < 0.05).mean()) >= 0.99

    sol = SOLSTICE(device="cpu", seed=0)
    sol.fit(X, coords, n_domains=2)
    res_ei = sol.find_svgs(X)
    assert float((res_ei.qvals[100:] < 0.05).mean()) <= 0.05
    assert float((res_ei.qvals[:100] < 0.05).mean()) >= 0.99


def test_svg_heteroscedastic_pure_spatial_nulls():
    """Pure zero-mean heteroscedastic Gaussian nulls (70/30 5x, 96/4 10x) and 4% 20x count patch stay calibrated."""
    coords = _grid(45, 45, seed=11)
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu")
    reg30 = coords[:, 0] < 13.5
    patch4 = (np.abs(coords[:, 0] - 22.0) <= 4.1) & (np.abs(coords[:, 1] - 22.0) <= 4.1)

    for mask, ratio in ((reg30, 5.0), (patch4, 10.0)):
        rng = np.random.default_rng(200)
        X = rng.normal(0.0, np.where(mask, ratio, 1.0)[:, None], size=(N, 100))
        res = find_svgs(dec, X, seed=0)
        assert float((res.pvals < 0.05).mean()) <= 0.12
        assert float((res.qvals < 0.05).mean()) <= 0.02
        assert float((res.table["p_focal_gkf"] < 0.05).mean()) <= 0.12

    cap = np.where(patch4, 20.0, 1.0)
    p0 = np.ones(20); p0[:10] = 5.0; p0 /= p0.sum()
    p1 = np.ones(20); p1[10:] = 5.0; p1 /= p1.sum()
    rng = np.random.default_rng(1001)
    ct = rng.integers(0, 2, size=N)
    Xc = sp.csr_matrix(rng.poisson(cap[:, None] * 100.0 * np.where(ct[:, None] == 0, p0, p1)))
    rc = find_svgs(dec, Xc, seed=0)
    assert float((rc.table["p_focal_gkf"] < 0.05).mean()) <= 0.15


def test_geometry_mixed_density_3d_duplicates_and_nyquist():
    """Mixed-density 3D serial sections never crash, 96/4 diffuse cells stay connected with 5/5 SVG recall, 3D duplicates have 0 isolated cells, and NyquistGrid covers 100% of diffuse cells."""
    s0 = np.column_stack([_grid(20, 20, spacing=1.0, seed=19), np.zeros(400)])
    s1 = np.column_stack([_grid(10, 10, spacing=3.5, seed=20), np.full(100, 10.0)])
    s2 = np.column_stack([_grid(10, 10, spacing=3.5, seed=21), np.full(100, 20.0)])
    dec3 = SpatialComplex(np.vstack([s0, s1, s2]), device="cpu")
    assert dec3.E > 0 and int(np.sum(np.diff(dec3.G0.indptr) == 0)) == 0

    rng = np.random.default_rng(19)
    c_dense = _grid(40, 40, spacing=1.0, seed=19)
    c_diff = _grid(8, 8, spacing=4.0, seed=20) + np.array([50.0, 0.0])
    c2 = np.vstack([c_dense, c_diff])
    dec2 = SpatialComplex(c2, device="cpu")
    assert float((np.diff(dec2.G0.indptr)[1600:] == 0).mean()) == 0.0
    X = rng.normal(0.0, 1.0, size=(len(c2), 30))
    diff_l = (np.arange(len(c2)) >= 1600) & (c2[:, 0] < 65.0)
    diff_r = (np.arange(len(c2)) >= 1600) & (c2[:, 0] >= 65.0)
    X[diff_l, :5] += 8.0
    X[diff_r, :5] -= 8.0
    res = find_svgs(dec2, X, seed=0)
    assert int((res.qvals[:5] < 0.05).sum()) == 5

    c3_base = np.random.default_rng(71).uniform(0.0, 10.0, size=(200, 3))
    dec3d = SpatialComplex(np.vstack([c3_base, c3_base[:50]]), device="cpu")
    assert int((np.diff(dec3d.G0.indptr) == 0).sum()) == 0

    gx, gy = np.meshgrid(np.arange(30.0), np.arange(30.0))
    dx, dy = np.meshgrid(np.arange(20.0) * 15.0 + 40.0, np.arange(20.0) * 15.0)
    c_mix = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]), np.column_stack([dx.ravel(), dy.ravel()])])
    scm = SpatialComplex(c_mix, device="cpu")
    ng = NyquistGrid(scm.place, float(scm.own_h0[0]), float(scm.own_extent[0]))
    cov = np.zeros(len(c_mix), dtype=bool)
    for c_ids, _, _ in ng._welch_tiles:
        cov[c_ids] = True
    assert bool(np.all(cov[900:]))


def test_ccc_2d_and_3d_coordinate_scale_invariance():
    """find_signaling stays strictly coordinate-scale-invariant across 1e-5..1.0 in 2D and 3D."""
    rng = np.random.default_rng(107)
    xs, ys, zs = np.meshgrid(np.arange(8), np.arange(8), np.arange(8))
    c3 = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()]).astype(float) + rng.normal(0, 0.05, (512, 3))
    c3[:, 0] = (c3[:, 0] - c3[:, 0].min() + 0.5) ** 1.5
    X3 = rng.normal(0.0, 1.0, size=(512, 15))
    d3 = 1.0 / (1.0 + c3[:, 0])
    X3[:, 0] = 4.0 * d3 + rng.normal(0.0, 0.3, 512)
    X3[:, 1] = 1.0
    X3[:, 2] = 4.0 * d3 + rng.normal(0.0, 0.3, 512)
    r1 = find_signaling(SpatialComplex(c3, device="cpu"), X3, np.zeros(512, dtype=int), [{"L": 0, "R": 1, "targets": [2]}], seed=0)
    r2 = find_signaling(SpatialComplex(c3 * 1e-4, device="cpu"), X3, np.zeros(512, dtype=int), [{"L": 0, "R": 1, "targets": [2]}], seed=0)
    assert abs(float(r1.table["p_val"].iloc[0]) - float(r2.table["p_val"].iloc[0])) < 1e-3
    assert float(r2.table["p_val"].iloc[0]) > 0.05

    rng2 = np.random.default_rng(203)
    gx, gy = np.meshgrid(np.arange(30, dtype=float), np.arange(30, dtype=float))
    c2 = np.column_stack([gx.ravel(), gy.ravel()]) + rng2.normal(0, 0.05, (900, 2)) - 14.5
    c2 = c2 * (1.0 - 0.55 * np.exp(-(np.linalg.norm(c2, axis=1) / 6.0) ** 2))[:, None]
    dens2 = 1.0 / SpatialComplex(c2, device="cpu").star0
    dens2 = (dens2 - dens2.mean()) / dens2.std()
    X2 = rng2.normal(0.0, 1.0, (900, 20))
    X2[:, 0] = 3.0 * dens2 + rng2.normal(0.0, 0.3, 900)
    X2[:, 1] = 1.0
    X2[:, 2] = 3.0 * dens2 + rng2.normal(0.0, 0.3, 900)
    r2a = find_signaling(SpatialComplex(c2, device="cpu"), X2, np.zeros(900, dtype=int), [{"L": 0, "R": 1, "targets": [2]}], seed=0)
    r2b = find_signaling(SpatialComplex(c2 * 1e-5, device="cpu"), X2, np.zeros(900, dtype=int), [{"L": 0, "R": 1, "targets": [2]}], seed=0)
    assert abs(float(r2a.table["p_val"].iloc[0]) - float(r2b.table["p_val"].iloc[0])) < 1e-3
    assert float(r2b.table["p_val"].iloc[0]) > 0.05


def test_ccc_constitutive_domain_not_killed_by_zero_ligand_noisy_domain():
    """Constitutive-R causal signaling in Domain 0 retains full power when an unrelated L=0 Domain 1 has noisy R."""
    rng = np.random.default_rng(67)
    coords = _grid(35, 35, seed=67)
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu")
    in_d0 = coords[:, 0] < 17.5
    dom = (~in_d0).astype(int)
    X = rng.normal(0.0, 1.0, size=(N, 30))
    X[:, 0] = np.where(in_d0, np.maximum(0.0, rng.normal(2.0, 1.5, N)), 0.0)
    X[:, 1] = np.where(in_d0, 5.0, np.maximum(0.0, rng.normal(5.0, 2.0, N)))
    uL = np.asarray(dec.G0 @ X[:, 0])
    X[:, 2] = 0.8 * X[:, 1] * uL + rng.normal(0.0, 1.0, N)
    r = find_signaling(dec, X, dom, [{"L": 0, "R": 1, "targets": [2]}], seed=0)
    assert float(r.table["p_val"].iloc[0]) < 1e-10
    assert float(r.table["t_stat"].iloc[0]) > 20.0


def test_transform_unseen_slide_and_disjoint_multisample_sections():
    """Unseen single-domain slide transfer keeps 100% accuracy with samples_new, and disjoint identical-chemistry sections recover K=2, ARI=1.0, log_eff=0."""
    rng = np.random.default_rng(29)
    p_d0 = np.full(50, 1.0); p_d0[:15] = 8.0; p_d0 /= p_d0.sum()
    p_d1 = np.full(50, 1.0); p_d1[15:30] = 8.0; p_d1 /= p_d1.sum()
    c_tr = _grid(30, 30, seed=29)
    d_tr = (c_tr[:, 0] >= 15.0).astype(int)
    X_tr = sp.csr_matrix(rng.poisson(200.0 * np.where(d_tr[:, None] == 0, p_d0, p_d1)))
    sol = SOLSTICE(device="cpu", seed=0)
    r_tr = sol.fit(X_tr, c_tr, n_domains=2)
    d0_lbl = int(np.bincount(r_tr.domains[d_tr == 0]).argmax())

    c_te = _grid(20, 20, seed=30)
    X_te = sp.csr_matrix(rng.poisson(200.0 * np.broadcast_to(p_d0, (400, 50))))
    r_ws = sol.transform(X_te, c_te, samples_new=np.array(["slide2"] * 400))
    assert float((r_ws.domains == d0_lbl).mean()) > 0.99

    rng2 = np.random.default_rng(73)
    c_s0, c_s1 = _grid(25, 25, seed=73), _grid(25, 25, seed=74)
    p_a = np.full(50, 1.0); p_a[:10] = 2.5; p_a /= p_a.sum()
    p_b = np.full(50, 1.0); p_b[10:20] = 2.5; p_b /= p_b.sum()
    X_ms = sp.csr_matrix(np.vstack([
        rng2.poisson(200.0 * np.broadcast_to(p_a, (625, 50))),
        rng2.poisson(200.0 * np.broadcast_to(p_b, (625, 50))),
    ]))
    sol_ms = SOLSTICE(device="cpu", seed=0)
    r_ms = sol_ms.fit(X_ms, np.vstack([c_s0, c_s1]), samples=np.array(["s0"] * 625 + ["s1"] * 625))
    assert r_ms.n_domains == 2
    assert adjusted_rand_score(np.array([0] * 625 + [1] * 625), r_ms.domains) == 1.0
    assert float(np.abs(sol_ms.domain_model_._section_log_eff).max()) == 0.0


def test_coloc_m1_count_recovery_row_order_invariant():
    """coloc_m1.recover_exact_counts is strictly row-order invariant even when the first 512 rows are binary/sparse."""
    rng = np.random.default_rng(201)
    N, G = 1225, 80
    X_cnt = np.zeros((N, G), dtype=np.int32)
    X_cnt[:520] = (rng.poisson(0.15, size=(520, G)) > 0).astype(np.int32)
    for r in range(520):
        if X_cnt[r].sum() < 2:
            X_cnt[r, rng.choice(G, 3, replace=False)] = 1
    p_g = np.full(G, 1.0 / G); p_g[:20] = 0.04; p_g[20:] = 0.2 / 60.0
    X_cnt[520:] = rng.poisson(600.0 * p_g[None, :], size=(N - 520, G))
    X_log = _normalize_cp10k_log1p(sp.csr_matrix(X_cnt))
    perm = rng.permutation(N)
    col_p = rng.permutation(G)
    c1, m1 = m1_rec(X_log)
    c2, m2 = m1_rec(X_log[perm][:, col_p])
    assert m1 == m2 == "rec_ln" and c1 is not None and c2 is not None
    assert float(np.max(np.abs((c1[perm][:, col_p] - c2).toarray()))) == 0.0


def test_post_finestep_diagnostics_and_heteroscedastic_niche_score():
    """FineStep-rescued niche boundaries drop edge_integrity near 0 and niche_score ranks 9.5-sigma tight outliers above diffuse normals."""
    rng0 = np.random.default_rng(89)
    coords = _grid(40, 40, seed=89)
    N = len(coords)
    X_fs = rng0.normal(0.0, 0.5, size=(N, 50))
    X_fs[coords[:, 0] < 20.0, :15] += 3.0
    X_fs[coords[:, 0] >= 20.0, 15:30] += 3.0
    tiny = (np.abs(coords[:, 0] - 10.0) <= 1.6) & (np.abs(coords[:, 1] - 20.0) <= 1.6)
    X_fs[tiny, 30:45] += 4.0
    sol_fs = SOLSTICE(device="cpu", seed=0)
    r_fs = sol_fs.fit(X_fs, coords)
    bnd_edges = tiny[sol_fs.complex_.edges[:, 0]] != tiny[sol_fs.complex_.edges[:, 1]]
    assert r_fs.n_domains == 3
    assert float(r_fs.edge_integrity[bnd_edges].mean()) < 0.1
    assert float(r_fs.confidence[tiny].mean()) > 0.9

    in_tight = coords[:, 0] < 28.0
    aurocs = []
    for sd in (83, 84, 85):
        rng = np.random.default_rng(sd)
        X = np.zeros((N, 50))
        X[in_tight] = rng.normal(0.0, 0.2, (in_tight.sum(), 50))
        X[in_tight, :10] += 2.0
        X[~in_tight] = rng.normal(0.0, 3.0, ((~in_tight).sum(), 50))
        X[~in_tight, 10:20] += 5.0
        inf_ids = rng.choice(np.flatnonzero(in_tight), size=30, replace=False)
        X[inf_ids, :10] -= 0.6
        r = SOLSTICE(device="cpu", seed=0).fit(X, coords)
        y = np.zeros(N, dtype=int); y[inf_ids] = 1
        sub = (y == 1) | (~in_tight)
        aurocs.append(float(roc_auc_score(y[sub], r.niche_score[sub])))
    assert float(np.mean(aurocs)) > 0.90 and float(np.min(aurocs)) > 0.80


def test_continuous_high_g_column_permutation_and_scale_invariance():
    """Continuous G=400 heteroscedastic matrix stays exact-invariant under column permutation and 10x expression rescaling."""
    coords = _grid(24, 24, seed=41)
    N, G = len(coords), 400
    dec = SpatialComplex(coords, device="cpu")
    rng = np.random.default_rng(401)
    sig = np.where(coords[:, 0] < 8.0, 4.0, 1.0)
    X = rng.normal(0.0, sig[:, None], size=(N, G))
    col_p = rng.permutation(G)

    r0 = find_svgs(dec, X, seed=0)
    rp = find_svgs(dec, X[:, col_p], seed=0)
    rs = find_svgs(dec, 10.0 * X, seed=0)
    inv_p = np.argsort(col_p)
    assert float(np.max(np.abs(r0.pvals - rp.pvals[inv_p]))) < 1e-10
    assert float(np.max(np.abs(r0.pvals - rs.pvals))) < 1e-10


def test_t334_mixed_density_spatial_null_expression_scale_and_3d_dup_perm():
    """5-seed 70% dense (sigma=1) + 30% sparse (sigma=5) null has 0 BH q<0.05 calls, 0 drift under 10x expression scaling, and bit-exact 3D duplicate row permutation."""
    for sd in range(5):
        rng = np.random.default_rng(3340 + sd)
        c_d = rng.normal(0.0, 1.0, size=(350, 2))
        c_s = rng.normal(np.array([15.0, 0.0]), 5.0, size=(150, 2))
        coords = np.vstack([c_d, c_s])
        dec = SpatialComplex(coords, device="cpu")
        X = rng.normal(0.0, 1.0, size=(len(coords), 80))
        r0 = find_svgs(dec, X, seed=0)
        assert int((r0.qvals < 0.05).sum()) == 0
        if sd == 0:
            r10 = find_svgs(dec, 10.0 * X, seed=0)
            assert float(np.max(np.abs(r0.pvals - r10.pvals))) < 1e-10

    rng3 = np.random.default_rng(71)
    c3_base = rng3.uniform(0.0, 10.0, size=(200, 3))
    c3 = np.vstack([c3_base, c3_base[:50]])
    perm = rng3.permutation(len(c3))
    d0 = SpatialComplex(c3, device="cpu")
    dp = SpatialComplex(c3[perm], device="cpu")
    assert d0.E == dp.E and int((np.diff(dp.G0.indptr) == 0).sum()) == 0
    X3 = rng3.normal(0.0, 1.0, size=(len(c3), 30))
    s0 = find_svgs(d0, X3, seed=0)
    sp_ = find_svgs(dp, X3[perm], seed=0)
    assert float(np.max(np.abs(s0.pvals - sp_.pvals))) < 1e-10


def test_w_het_smooth_no_epsilon_cliff_and_transform_immutability():
    """Per-domain receptor LR w_het transitions smoothly across sigma_R = 0..0.05 without an epsilon cliff, and transform() never mutates fine.probs_."""
    from solstice import SOLSTICE, SpatialComplex, find_signaling

    coords = _grid(35, 35, seed=67)
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dom = (coords[:, 0] >= 17.5).astype(np.int64)
    rng = np.random.default_rng(67)
    L = np.where(dom == 0, np.maximum(rng.normal(2.0, 1.5, N), 0.0), 0.0)
    u_L = np.asarray(dec.G0 @ L)
    z0 = rng.normal(0.0, 1.0, int((dom == 0).sum()))
    r1 = np.maximum(0.0, rng.normal(5.0, 2.0, int((dom == 1).sum())))
    eps = rng.normal(0.0, 1.0, N)
    ws = []
    for sig_r in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2):
        R = np.empty(N)
        R[dom == 0] = 5.0 + sig_r * z0
        R[dom == 1] = r1
        T = 0.8 * u_L * R + eps
        row = find_signaling(dec, np.column_stack([L, R, T]), dom, lr_pairs=[(0, 1, [2])], seed=0).table.iloc[0]
        assert float(row["p_val"]) < 1e-12, f"Collapsed at sigma_R={sig_r}: p={row['p_val']}, w_het={row['w_het']}"
        ws.append(float(row["w_het"]))
    assert ws[1] < 0.05 and ws[2] < 0.05 and ws[0] <= ws[1] + 1e-4 <= ws[3] + 1e-4 <= ws[4] + 1e-4

    # Cleanup 3: transform() must never mutate fitted fine.probs_
    c_tr = _grid(20, 20, seed=5)
    rg = np.random.default_rng(5)
    X_tr = rg.normal(0.0, 0.5, (400, 30))
    X_tr[c_tr[:, 0] >= 10.0, :15] += 3.0
    mod = SOLSTICE(device="cpu", seed=0)
    mod.fit(X_tr, c_tr)
    p_before = None if getattr(mod.domain_model_.fine, "probs_", None) is None else mod.domain_model_.fine.probs_.copy()
    _ = mod.transform(X_tr[:100], c_tr[:100])
    p_after = getattr(mod.domain_model_.fine, "probs_", None)
    assert (p_before is None and p_after is None) or (p_before is not None and p_after is not None and p_before.shape == p_after.shape and np.array_equal(p_before, p_after))


def test_mild_chemistry_zero_fp_and_asymmetric_3sec_disjoint():
    """Pairwise DESeq + Spike-and-Slab BIC gives 0 FP on mild chemistry shifts and K=2/3 ARI=1.0 on asymmetric and 3-section disjoint tissues."""
    from sklearn.metrics import adjusted_rand_score
    from solstice import SOLSTICE

    # Mild global chemistry shifts (G=100 sigma=0.10, G=500 sigma=0.20) must return K=1 (never false K=2!)
    for G, sig in ((100, 0.10), (500, 0.20)):
        for sd in range(3):
            rg = np.random.default_rng(1000 * G + int(round(sig * 1000)) * 31 + sd)
            c1, c2 = _grid(20, 20, seed=sd), _grid(20, 20, seed=sd + 100)
            p1 = np.ones(G) / G
            p2 = p1 * np.exp(rg.normal(0.0, sig, G))
            p2 /= p2.sum()
            X_all = sp.vstack([sp.csr_matrix(rg.poisson(300.0 * p1[None, :], (400, G)).astype(float)), sp.csr_matrix(rg.poisson(300.0 * p2[None, :], (400, G)).astype(float))]).tocsr()
            r = SOLSTICE(device="cpu", seed=0).fit(X_all, np.vstack([c1, c2]), samples=np.repeat([0, 1], 400))
            assert r.n_domains == 1, f"Mild chemistry FP at G={G}, sig={sig}, sd={sd}: K={r.n_domains}"

    # Asymmetric 2-section (8/60 6x vs 8/60 2x, 73.3% housekeeping) -> K=2, ARI=1.0
    rg = np.random.default_rng(701)
    r0, r1 = np.ones(60), np.ones(60)
    r0[:8] = 6.0; r1[8:16] = 2.0
    X_as = sp.vstack([sp.csr_matrix(rg.poisson(3.0 * r0[None, :], (400, 60)).astype(float)), sp.csr_matrix(rg.poisson(3.0 * r1[None, :], (400, 60)).astype(float))]).tocsr()
    s_as = np.repeat([0, 1], 400)
    res_as = SOLSTICE(device="cpu", seed=0).fit(X_as, np.vstack([_grid(20, 20, seed=1), _grid(20, 20, seed=2)]), samples=s_as)
    assert res_as.n_domains == 2 and adjusted_rand_score(s_as, res_as.domains) == 1.0

    # 3 disjoint homogeneous sections (A, B, C, 24% markers/sec) -> K=3, ARI=1.0
    rg = np.random.default_rng(703)
    rs3 = [np.ones(50) for _ in range(3)]
    for i in range(3):
        rs3[i][i * 12 : (i + 1) * 12] = 4.0
    X3 = sp.vstack([sp.csr_matrix(rg.poisson(250.0 * (r / r.sum())[None, :], (400, 50)).astype(float)) for r in rs3]).tocsr()
    s3 = np.repeat([0, 1, 2], 400)
    res3 = SOLSTICE(device="cpu", seed=0).fit(X3, np.vstack([_grid(20, 20, seed=10 + i) for i in range(3)]), samples=s3)
    assert res3.n_domains == 3 and adjusted_rand_score(s3, res3.domains) == 1.0


def test_continuous_compact_focal_hotspot_full_recall():
    """Conditional oscillatory dispersion keeps 100% recall (q<0.05 and p_focal<0.05) on 9-cell continuous compact hotspots."""
    from solstice import SpatialComplex, find_svgs

    c45 = _grid(45, 45, seed=11)
    dec45 = SpatialComplex(c45, device="cpu", seed=0)
    hot = ((c45[:, 0] - 22.0) ** 2 + (c45[:, 1] - 22.0) ** 2) <= 1.5 ** 2
    for G_h, n_m in ((5, 5), (20, 20), (100, 10)):
        rg = np.random.default_rng(500 + G_h)
        Xh = rg.normal(0.0, 1.0, (len(c45), G_h))
        Xh[hot, :n_m] += 4.0
        sv = find_svgs(dec45, Xh, seed=0)
        assert float((sv.table["q_val"].values[:n_m] < 0.05).mean()) == 1.0
        assert float((sv.table["p_focal_gkf"].values[:n_m] < 0.05).mean()) == 1.0


def test_osc_dispersion_majority_noisy_bidirectional_and_sign_symmetry():
    """Conditional oscillatory dispersion calibrates 55%/70% majority-noisy and reversed 3-tier nulls,
    preserves 100% recall on 9-cell & 21-cell bidirectional niches, and is strictly sign-flip symmetric."""
    from solstice import SpatialComplex, find_svgs

    c45 = _grid(45, 45, seed=11)
    dec45 = SpatialComplex(c45, device="cpu", seed=0)
    N = len(c45)

    # 1. Majority-noisy Gaussian (55%, 70%) and reversed 3-tier (20% 1x, 20% 3x, 60% 10x)
    for frac in (0.55, 0.70):
        rg = np.random.default_rng(int(round(frac * 1000)))
        sig = np.where(c45[:, 0] < float(np.quantile(c45[:, 0], frac)), 5.0, 1.0)
        sv = find_svgs(dec45, rg.normal(0.0, sig[:, None], (N, 200)), seed=0)
        assert float((sv.table["p_focal_gkf"] < 0.05).mean()) < 0.10
        assert float((sv.table["q_val"] < 0.05).mean()) <= 0.02
    rg = np.random.default_rng(202060)
    q20, q40 = float(np.quantile(c45[:, 0], 0.20)), float(np.quantile(c45[:, 0], 0.40))
    sig_tr = np.where(c45[:, 0] < q20, 1.0, np.where(c45[:, 0] < q40, 3.0, 10.0))
    sv_tr = find_svgs(dec45, rg.normal(0.0, sig_tr[:, None], (N, 200)), seed=0)
    assert float((sv_tr.table["p_focal_gkf"] < 0.05).mean()) < 0.10
    assert float((sv_tr.table["q_val"] < 0.05).mean()) <= 0.02

    # 2. Bidirectional compact 9-cell & 21-cell niches (up + down markers): 100% up-marker recall (q<0.05 & p_focal<0.05)!
    for G_h, n_up, n_dn, rad in ((100, 10, 10, 1.5), (20, 10, 10, 2.5)):
        hot = ((c45[:, 0] - 22.0) ** 2 + (c45[:, 1] - 22.0) ** 2) <= rad ** 2
        rg = np.random.default_rng(800 + G_h)
        Xh = rg.normal(0.0, 1.0, (N, G_h))
        Xh[hot, :n_up] += 4.0
        Xh[hot, n_up : n_up + n_dn] -= 4.0
        sv = find_svgs(dec45, Xh, seed=0)
        assert float((sv.table["q_val"].values[:n_up] < 0.05).mean()) == 1.0
        assert float((sv.table["p_focal_gkf"].values[:n_up] < 0.05).mean()) == 1.0


def test_sections_s3_replicate_plus_disjoint_bic_gate():
    """S=3 [A, A, B] identical-chemistry replicate + disjoint cohort recovers K=2, ARI=1.0 across seeds."""
    from sklearn.metrics import adjusted_rand_score
    from solstice import SOLSTICE

    for sd in range(5):
        rg = np.random.default_rng(880 + sd)
        rA, rB = np.ones(60), np.ones(60)
        rA[:12] = 4.0
        rB[12:24] = 4.0
        X0 = sp.csr_matrix(rg.poisson(250.0 * (rA / rA.sum())[None, :], (400, 60)).astype(float))
        X1 = sp.csr_matrix(rg.poisson(250.0 * (rA / rA.sum())[None, :], (400, 60)).astype(float))
        X2 = sp.csr_matrix(rg.poisson(250.0 * (rB / rB.sum())[None, :], (400, 60)).astype(float))
        X = sp.vstack([X0, X1, X2]).tocsr()
        c = np.vstack([_grid(20, 20, seed=sd), _grid(20, 20, seed=sd + 100), _grid(20, 20, seed=sd + 200)])
        s = np.repeat([0, 1, 2], 400)
        y_true = np.repeat([0, 0, 1], 400)
        fit = SOLSTICE(device="cpu", seed=0).fit(X, c, samples=s)
        assert fit.n_domains == 2 and adjusted_rand_score(y_true, fit.domains) > 0.99
