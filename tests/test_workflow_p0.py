"""Permanent P0/P1/P2 expert-workflow regression suite (SL-01 through SL-09)."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import solstice
from solstice import _cpu


def _synth_tissue(seed: int = 101, n_side: int = 12, n_genes: int = 36):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(n_side, dtype=np.float64), np.arange(n_side, dtype=np.float64))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N = len(coords)
    X = rng.poisson(2.0, size=(N, n_genes)).astype(np.float32)
    left = coords[:, 0] < (n_side / 2.0)
    X[left, :6] += rng.poisson(6.0, size=(int(left.sum()), 6))
    X[~left, 6:12] += rng.poisson(6.0, size=(int((~left).sum()), 6))
    return sp.csr_matrix(X), coords


def test_sl01_readme_quickstart_executes_verbatim_and_find_svgs_alias(tmp_path):
    """SL-01: The exact fenced Python Quickstart in README.md executes verbatim with zero errors, and find_svgs=True alias works."""
    ad = pytest.importorskip("anndata")
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if not (repo_root / "README.md").is_file():
        pytest.skip("the tests were taken out of the package: no README.md beside them")
    readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
    m = re.search(r"## Quickstart\s+```python\n(.*?)```", readme_txt, flags=re.S)
    assert m is not None, "README.md missing Quickstart fenced Python block"
    snippet = m.group(1)

    X, coords = _synth_tissue(seed=11)
    gnames = ["LigandA", "ReceptorB", *[f"G{i}" for i in range(2, X.shape[1])]]
    adata = ad.AnnData(X=X.copy(), obs=pd.DataFrame(index=[f"c{i}" for i in range(len(coords))]), var=pd.DataFrame(index=gnames))
    adata.obsm["spatial"] = coords.copy()
    unseen_adata = ad.AnnData(X=X.copy(), obs=pd.DataFrame(index=[f"u{i}" for i in range(len(coords))]), var=pd.DataFrame(index=gnames))
    unseen_adata.obsm["spatial"] = coords.copy()

    # Build a synthetic tissue.pbx for the .pbx Quickstart lines
    from test_pbx import write_synthetic_pbx
    pbx_path = write_synthetic_pbx(tmp_path / "tissue.pbx", X, coords, gnames)

    orig_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        ns = {"adata": adata, "unseen_adata": unseen_adata}
        exec(compile(snippet, "README.md::Quickstart", "exec"), ns)
    finally:
        os.chdir(orig_cwd)

    assert "solstice_domain" in ns["adata"].obs
    assert "solstice_domain" in unseen_adata.obs
    assert "solstice_svg_qval" in ns["adata"].var
    assert len(ns["sig"].table) == 1

    # Explicit find_svgs=True alias must also work without TypeError
    a_alias = ad.AnnData(X=X.copy(), var=pd.DataFrame(index=gnames))
    a_alias.obsm["spatial"] = coords.copy()
    solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(a_alias, spatial_key="spatial", find_svgs=True)
    assert "solstice_svg_qval" in a_alias.var


def test_sl02_lr_resources_heteromeric_complexes_skip_missing_and_by_cell_type(tmp_path):
    """SL-02: Built-in human/mouse L-R resources, geometric-mean heteromeric complexes, absent-gene skipping, and sender x receiver breakdown."""
    ad = pytest.importorskip("anndata")
    hu = solstice.get_lr_resource("human")
    mo = solstice.get_lr_resource("mouse")
    assert len(hu) >= 250 and len(mo) >= 250
    assert ("TGFB1", "TGFBR1_TGFBR2") in hu
    assert ("Tgfb1", "Tgfbr1_Tgfbr2") in mo

    X, coords = _synth_tissue(seed=22, n_side=14, n_genes=40)
    # Include both single genes, heteromeric subunits, AND a real literal underscore gene symbol!
    gnames = [
        "TGFB1", "TGFBR1", "TGFBR2", "SPP1", "CD44", "ITGA4", "ITGB1",
        "CXCL12", "CXCR4", "LITERAL_GENE",
        *[f"G{i}" for i in range(10, 40)],
    ]
    adata = ad.AnnData(X=X.copy(), var=pd.DataFrame(index=gnames))
    adata.obsm["spatial"] = coords.copy()
    adata.obs["cell_type"] = np.where(coords[:, 0] < 7.0, "SenderType", "ReceiverType")

    # 1. Mixed CellChat/LIANA+ table with heteromeric complexes, absent genes, and literal underscore gene: ZERO KeyError!
    mixed_lr = [
        ("TGFB1", "TGFBR1_TGFBR2"),
        ("SPP1", "ITGA4+ITGB1"),
        ("CXCL12", "CXCR4"),
        ("LITERAL_GENE", "CD44"),
        ("NOT_IN_PANEL_L", "CD44"),
        ("TGFB1", "TGFBR1_MISSING_SUBUNIT"),
    ]
    model = solstice.SOLSTICE(device="cpu", seed=0)
    model.fit_anndata(adata, run_svgs=False, lr_pairs=mixed_lr, cell_type_key="cell_type")
    tbl = adata.uns["solstice_ccc"]
    assert len(tbl) == 4
    assert set(tbl["receptor"]) >= {"TGFBR1_TGFBR2", "ITGA4+ITGB1", "CXCR4", "CD44"}
    assert "solstice_ccc_by_cell_type" in adata.uns
    bct = adata.uns["solstice_ccc_by_cell_type"]
    assert list(bct.columns) == ["source", "target", "pair", "ligand", "receptor", "score", "p_val", "q_val"]
    assert len(bct) == 4 * 4  # 4 pairs x (2 x 2) directed cell-type pairs
    assert np.all(np.isfinite(bct["score"])) and np.all((bct["p_val"] >= 0.0) & (bct["p_val"] <= 1.0))

    # 2. Direct built-in human consensus resource on a targeted 40-gene panel skips absent pairs gracefully!
    res_hu = model.find_signaling(adata, resource="human")
    assert len(res_hu.table) >= 3
    assert res_hu.n_skipped_pairs > 200
    assert res_hu.by_cell_type is not None and len(res_hu.by_cell_type) > 0

    # 3. All-absent panel returns empty well-typed DataFrames without KeyError
    res_empty = model.find_signaling(adata, lr_pairs=[("NO_SUCH_L", "NO_SUCH_R")])
    assert len(res_empty.table) == 0 and res_empty.n_skipped_pairs == 1

    # 4. Full fit_anndata(..., run_svgs=True, lr_resource="human") round-trips cleanly through write_h5ad / read_h5ad!
    a_rt = ad.AnnData(X=X.copy(), var=pd.DataFrame(index=gnames))
    a_rt.obsm["spatial"] = coords.copy()
    a_rt.obs["cell_type"] = np.where(coords[:, 0] < 7.0, "SenderType", "ReceiverType")
    solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(a_rt, run_svgs=True, lr_resource="human", cell_type_key="cell_type")
    h5_rt = tmp_path / "full_roundtrip.h5ad"
    a_rt.write_h5ad(h5_rt)
    a_re = ad.read_h5ad(h5_rt)
    assert "solstice_domain" in a_re.obs and "solstice_svg_qval" in a_re.var
    assert "solstice_ccc" in a_re.uns and "solstice_ccc_by_cell_type" in a_re.uns
    assert "spatial_connectivities" in a_re.obsp and "spatial_distances" in a_re.obsp


def test_sl03_native_cpp_int64_indptr_and_indices_zero_ulp():
    """SL-03: Native C++17 _ordered kernels execute directly on int64 indptr/indices CSR and match int32 at 0-ULP."""
    if _cpu.native is None:
        pytest.skip("Pure-Python wheel without compiled _ordered extension")
    rng = np.random.default_rng(33)
    A32 = sp.random(256, 128, density=0.15, format="csr", dtype=np.float64, random_state=rng)
    A32.sort_indices(); A32.sum_duplicates()
    A32 = sp.csr_matrix((A32.data, A32.indices.astype(np.int32), A32.indptr.astype(np.int32)), shape=A32.shape)
    A32.has_canonical_format = True
    A64_32 = A32.copy()
    A64_32.indptr = A64_32.indptr.astype(np.int64)
    A64_32.has_canonical_format = True
    A64_64 = A32.copy()
    A64_64.indptr = A64_64.indptr.astype(np.int64)
    A64_64.indices = A64_64.indices.astype(np.int64)
    A64_64.has_canonical_format = True
    assert A64_32.indptr.dtype == np.int64 and A64_64.indices.dtype == np.int64

    # 1. Bands native C++17 on int64 indptr + int32/int64 indices!
    b32 = _cpu.Bands(A32, team=2)
    b64_32 = _cpu.Bands(A64_32, team=2)
    b64_64 = _cpu.Bands(A64_64, team=2)
    assert b32._index is not None and b64_32._index is not None and b64_64._index is not None
    B = rng.normal(size=(128, 8))
    Bt = rng.normal(size=(256, 8))
    assert np.array_equal(b32.product(B, team=2), b64_32.product(B, team=2))
    assert np.array_equal(b32.product(B, team=2), b64_64.product(B, team=2))
    assert np.array_equal(b32.product(Bt, transpose=True, team=2), b64_64.product(Bt, transpose=True, team=2))
    assert np.array_equal(b32.tile(10, 40), b64_64.tile(10, 40))

    # 2. Graph walk + forms native C++17 on int64 CSR!
    G32 = sp.random(256, 256, density=0.04, format="csr", dtype=np.float64, random_state=rng)
    G32 = (G32 + G32.T + sp.eye(256, format="csr")).tocsr()
    G32 = sp.csr_matrix((G32.data, G32.indices.astype(np.int32), G32.indptr.astype(np.int32)), shape=G32.shape)
    G64 = G32.copy()
    G64.indptr = G64.indptr.astype(np.int64)
    G64.indices = G64.indices.astype(np.int64)
    F = rng.normal(size=(256, 8))
    w32 = _cpu.walk(G32, F, 4, team=2)
    w64 = _cpu.walk(G64, F, 4, team=2)
    assert w32 is not None and w64 is not None and np.array_equal(w32, w64)

    f32 = _cpu.forms(A32, G32)((0, 128))
    f64 = _cpu.forms(A64_64, G64)((0, 128))
    for u, v in zip(f32, f64):
        assert np.array_equal(u, v)


def test_sl04_slurm_thread_control_and_zero_workers_minus_one(monkeypatch):
    """SL-04: solver.cores() respects n_threads, OMP_NUM_THREADS, and sched_getaffinity; zero workers=-1 in src/solstice/."""
    from solstice.solver import cores, use_threads
    src_dir = pathlib.Path(solstice.__file__).resolve().parent
    offenders = []
    for pyf in sorted(src_dir.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        if "workers=-1" in txt or "joblib.cpu_count" in txt:
            offenders.append(pyf.name)
    assert not offenders, f"Found unguarded thread oversubscription in: {offenders}"

    monkeypatch.delenv("SOLSTICE_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3, 4, 5, 6, 7})
        assert cores() == 4
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
        assert cores() == 2
    with use_threads(1):
        assert cores() == 1

    X, coords = _synth_tissue(seed=44, n_side=10, n_genes=18)
    m = solstice.SOLSTICE(device="cpu", seed=0, n_threads=2)
    assert m.n_threads == 2
    r = m.fit(X, coords, n_domains=2)
    assert r.n_domains == 2


def test_sl05_squidpy_graph_slots_spatialdata_and_subprocess_save_load(tmp_path):
    """SL-05/SL-08: Standard squidpy graph slots, SpatialData duck-typing, and pickle-free save/load with 0-ULP fresh-process transform."""
    ad = pytest.importorskip("anndata")
    X, coords = _synth_tissue(seed=55, n_side=12, n_genes=24)
    gnames = [f"G{i}" for i in range(X.shape[1])]
    adata = ad.AnnData(X=X.copy(), var=pd.DataFrame(index=gnames))
    adata.obsm["spatial"] = coords.copy()

    class _MockSpatialData:
        def __init__(self, tbl):
            self.tables = {"table": tbl}

    sdata = _MockSpatialData(adata)
    model = solstice.SOLSTICE(device="cpu", seed=0)
    ret = model.fit_anndata(sdata, run_svgs=False)
    assert ret is sdata

    # Verify exact squidpy / LIANA+ / Scanpy spatial neighbors contract
    assert "spatial_connectivities" in adata.obsp
    assert "spatial_distances" in adata.obsp
    assert "spatial_neighbors" in adata.uns
    conn = adata.obsp["spatial_connectivities"]
    dist = adata.obsp["spatial_distances"]
    assert sp.issparse(conn) and sp.issparse(dist)
    assert conn.shape == dist.shape == (len(coords), len(coords))
    assert np.allclose((conn - conn.T).data, 0.0)
    assert np.allclose((dist - dist.T).data, 0.0)
    assert np.all(conn.diagonal() == 0.0) and np.all(dist.diagonal() == 0.0)
    assert conn.nnz == dist.nnz and conn.nnz > 0
    assert np.all(dist.data >= 0.0)
    sn = adata.uns["spatial_neighbors"]
    assert sn["connectivities_key"] == "spatial_connectivities"
    assert sn["distances_key"] == "spatial_distances"

    # Zero-drift pickle-free save() & load() in a FRESH Python subprocess -> literal 0-ULP parity!
    X_new, coords_new = _synth_tissue(seed=56, n_side=10, n_genes=24)
    a_new = ad.AnnData(X=X_new.copy(), var=pd.DataFrame(index=gnames))
    a_new.obsm["spatial"] = coords_new.copy()
    res_mem = model.transform_anndata(a_new)
    assert "spatial_connectivities" in a_new.obsp

    mpath = tmp_path / "atlas.solstice"
    qpath = tmp_path / "query.h5ad"
    opath = tmp_path / "out.npz"
    model.save(mpath)
    ad.AnnData(X=X_new.copy(), var=pd.DataFrame(index=gnames), obsm={"spatial": coords_new.copy()}).write_h5ad(qpath)

    sub_code = (
        "import sys, anndata as ad, numpy as np, solstice; "
        "m = solstice.SOLSTICE.load(sys.argv[1]); "
        "a = ad.read_h5ad(sys.argv[2]); "
        "r = m.transform_anndata(a); "
        "np.savez(sys.argv[3], domains=r.domains, bv=r.embedding_bv, conf=r.confidence, edge=r.edge_integrity)"
    )
    subprocess.run([sys.executable, "-c", sub_code, str(mpath), str(qpath), str(opath)], check=True)
    with np.load(opath) as ld:
        assert np.array_equal(ld["domains"], res_mem.domains)
        assert np.array_equal(ld["bv"], res_mem.embedding_bv)
        assert np.array_equal(ld["conf"], res_mem.confidence)
        assert np.array_equal(ld["edge"], res_mem.edge_integrity)

    # Corrupt / unexpected-member archive raises ValueError cleanly
    import zipfile as _zf
    bad_zip = tmp_path / "bad.solstice"
    with _zf.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"x")
    with pytest.raises(ValueError, match="archive"):
        solstice.SOLSTICE.load(bad_zip)


def test_sl06_sl07_sl08_sl09_layer_dup_var_backed_cli_and_coord_fallbacks(tmp_path):
    """SL-06/07/08/09: layer= selection, duplicate var_names in transform_anndata, backed='r' h5ad, CLI fit/transform, and coordinate fallbacks."""
    ad = pytest.importorskip("anndata")
    X, coords = _synth_tissue(seed=66, n_side=10, n_genes=20)
    gnames = [f"G{i}" for i in range(X.shape[1])]

    # SL-06(a): explicit layer="raw_counts" while X holds z-scored floats
    X_z = (X.toarray() - X.toarray().mean(axis=0)) / np.maximum(X.toarray().std(axis=0), 1e-6)
    a_lay = ad.AnnData(X=X_z.astype(np.float32), var=pd.DataFrame(index=gnames), layers={"raw_counts": X.copy()})
    # SL-09: fallback to obs[['x_centroid', 'y_centroid']] when obsm['spatial'] is absent!
    a_lay.obs["x_centroid"] = coords[:, 0]
    a_lay.obs["y_centroid"] = coords[:, 1]
    m = solstice.SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(a_lay, layer="raw_counts", run_svgs=False)
    assert a_lay.uns["solstice_meta"]["depth_model"] == "count"
    assert a_lay.uns["solstice_meta"]["count_source"] == "layers['raw_counts']"

    # SL-06(b): duplicate var_names in transform_anndata() + X_spatial fallback!
    X_dup = sp.hstack([X, X[:, :2]]).tocsr()
    dup_names = gnames + [gnames[0], gnames[1]]
    a_dup = ad.AnnData(X=X_dup, var=pd.DataFrame(index=dup_names))
    a_dup.obsm["X_spatial"] = coords.copy()
    with pytest.warns(UserWarning, match="duplicate"):
        r_dup = m.transform_anndata(a_dup)
    assert len(r_dup.domains) == len(coords)

    # SL-07: read-only backed='r' .h5ad succeeds cleanly without mutating the file!
    h5_in = tmp_path / "backed_ro.h5ad"
    ad.AnnData(X=X.copy(), var=pd.DataFrame(index=gnames), obsm={"spatial": coords.copy()}).write_h5ad(h5_in)
    os.chmod(h5_in, 0o444)
    try:
        a_bk = ad.read_h5ad(h5_in, backed="r")
        try:
            a_out = solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(a_bk, run_svgs=False)
            assert "solstice_domain" in a_out.obs and "spatial_connectivities" in a_out.obsp
        finally:
            a_bk.file.close()
    finally:
        os.chmod(h5_in, 0o644)

    # SL-08: CLI fit + --save-model + CLI transform end-to-end!
    h5_fit = tmp_path / "cli_fit.h5ad"
    h5_tr = tmp_path / "cli_tr.h5ad"
    m_cli = tmp_path / "cli.solstice"
    subprocess.run(
        [sys.executable, "-m", "solstice.cli", "fit", str(h5_in), "--out", str(h5_fit), "--threads", "2", "--save-model", str(m_cli)],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "solstice.cli", "transform", str(m_cli), str(h5_in), "--out", str(h5_tr), "--threads", "2"],
        check=True,
    )
    af = ad.read_h5ad(h5_fit)
    at = ad.read_h5ad(h5_tr)
    assert "solstice_domain" in af.obs and "solstice_domain" in at.obs
    assert np.array_equal(af.obs["solstice_domain"].to_numpy(), at.obs["solstice_domain"].to_numpy())


def test_v0250_r2_by_cell_type_null_calibration_k1_save_and_cross_slide_anndata(tmp_path):
    """R2 cures: geometry-conditioned by_cell_type null calibration (0 FPs on constant & contiguous noise, power on planted), K=1 save/load, cross-slide find_signaling(adata2), Ensembl complexes, and scale-free of_entity."""
    rng = np.random.default_rng(777)
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N = len(coords)
    dom4 = ((coords[:, 0] >= 10.0).astype(int) + 2 * (coords[:, 1] >= 10.0).astype(int)).astype(str)
    dec = solstice.SpatialComplex(coords, device="cpu", seed=0)

    # 1. Constant L=1, R=1 across 4 contiguous spatial domains -> 0/16 FPs, all p_val == 1.0!
    X_const = np.ones((N, 12), dtype=np.float64)
    g12 = [f"G{i}" for i in range(12)]
    cc_c = solstice.find_signaling(dec, X_const, dom4, lr_pairs=[("G0", "G1"), ("G0", "G0")], gene_names=g12, cell_types=dom4)
    assert np.all(cc_c.by_cell_type["p_val"].to_numpy() == 1.0)

    # 2. Pure i.i.d. Poisson noise across 4 contiguous spatial domains (10 heterotypic + 4 homotypic pairs) -> 0 FPs at q < 0.05!
    X_null = rng.poisson(3.0, size=(N, 30)).astype(np.float64)
    g30 = [f"G{i}" for i in range(30)]
    null_lr = [(f"G{2*i}", f"G{2*i+1}") for i in range(10)] + [(f"G{20+i}", f"G{20+i}") for i in range(4)]
    cc_n = solstice.find_signaling(dec, X_null, dom4, lr_pairs=null_lr, gene_names=g30, cell_types=dom4)
    assert int((cc_n.by_cell_type["q_val"] < 0.05).sum()) == 0

    # 3. Planted directed domain 0 -> domain 1 enrichment detected cleanly!
    X_sig = X_null.copy()
    X_sig[dom4 == "0", 0] += 8.0
    X_sig[dom4 == "1", 1] += 8.0
    cc_p = solstice.find_signaling(dec, X_sig, dom4, lr_pairs=[("G0", "G1")], gene_names=g30, cell_types=dom4)
    row_01 = cc_p.by_cell_type[(cc_p.by_cell_type["source"] == "0") & (cc_p.by_cell_type["target"] == "1")]
    assert len(row_01) == 1 and float(row_01["q_val"].iloc[0]) < 1e-4

    # 4. K=1 (explicit n_domains=1 AND natural auto-K=1) save() / load() round-trips 0-ULP!
    m_k1 = solstice.SOLSTICE(device="cpu", seed=0)
    r_k1 = m_k1.fit(X_null, coords, n_domains=1)
    p_k1 = tmp_path / "k1.solstice"
    m_k1.save(p_k1)
    m_k1_ld = solstice.SOLSTICE.load(p_k1)
    assert np.array_equal(m_k1_ld.transform(X_null, coords).domains, r_k1.domains)
    m_auto1 = solstice.SOLSTICE(device="cpu", seed=0)
    m_auto1.fit(X_null, coords)
    assert m_auto1.domain_result_.n_domains == 1
    m_auto1.save(tmp_path / "auto_k1.solstice")
    assert solstice.SOLSTICE.load(tmp_path / "auto_k1.solstice").domain_model_.n_domains == 1

    # 4b. Archive hardening: attribute-injection ('transform'), missing keys, wrong JSON types, & truncated arrays.npz -> ValueError!
    import json as _json, zipfile as _zf
    with _zf.ZipFile(p_k1, "r") as zf:
        good_man = _json.loads(zf.read("manifest.json").decode("utf-8"))
        good_npz = zf.read("arrays.npz")

    def _write_arc(name: str, man_obj, npz_raw: bytes) -> pathlib.Path:
        out_p = tmp_path / name
        with _zf.ZipFile(out_p, "w") as zf:
            zf.writestr("manifest.json", _json.dumps(man_obj).encode("utf-8"))
            zf.writestr("arrays.npz", npz_raw)
        return out_p

    inj_man = _json.loads(_json.dumps(good_man))
    inj_man["domain_model"]["arrays"]["transform"] = "a0"
    with pytest.raises(ValueError, match="Disallowed"):
        solstice.SOLSTICE.load(_write_arc("inj.solstice", inj_man, good_npz))
    for bad in ([], 123, "x"):
        fine_man = _json.loads(_json.dumps(good_man))
        fine_man["domain_model"]["fine"] = bad
        with pytest.raises(ValueError, match="fine"):
            solstice.SOLSTICE.load(_write_arc("fine.solstice", fine_man, good_npz))
    with pytest.raises(ValueError):
        solstice.SOLSTICE.load(_write_arc("miss_est.solstice", {"schema": "solstice-model/v1"}, good_npz))
    with pytest.raises(ValueError):
        solstice.SOLSTICE.load(_write_arc("null_est.solstice", {"schema": "solstice-model/v1", "estimator": None, "domain_model": {}}, good_npz))
    with pytest.raises(ValueError):
        solstice.SOLSTICE.load(_write_arc("trunc_npz.solstice", good_man, good_npz[:32]))

    # 5. model.find_signaling(adata2) after model.fit_anndata(adata1) with different N & Ensembl heteromeric complexes!
    ad = pytest.importorskip("anndata")
    X1, c1 = _synth_tissue(seed=81, n_side=10, n_genes=16)
    X2, c2 = _synth_tissue(seed=82, n_side=12, n_genes=16)
    ens = [f"ENSG{i:011d}" for i in range(16)]
    syms = ["TGFB1", "TGFBR1", "TGFBR2", "LGALS9", "PTPRC", *[f"S{i}" for i in range(5, 16)]]
    a1 = ad.AnnData(X=X1, var=pd.DataFrame({"gene_name": syms}, index=ens), obsm={"spatial": c1})
    a2 = ad.AnnData(X=X2, var=pd.DataFrame({"gene_name": syms}, index=ens), obsm={"spatial": c2})
    m_cs = solstice.SOLSTICE(device="cpu", seed=0)
    m_cs.fit_anndata(a1, run_svgs=False)
    res_a2 = m_cs.find_signaling(a2, resource="human")
    assert len(res_a2.table) >= 2 and set(res_a2.table["receptor"]) >= {"TGFBR1_TGFBR2", "PTPRC"}
    m_ens = solstice.SOLSTICE(device="cpu", seed=0)
    m_ens.fit_anndata(a2, run_svgs=False, lr_pairs=[("TGFB1_LGALS9", "TGFBR1_TGFBR2")])
    assert len(a2.uns["solstice_ccc"]) == 1
    class _SD:
        def __init__(self, t): self.tables = {"table": t}
    res_sd = m_cs.find_signaling(_SD(a2), lr_pairs=[("TGFB1", "TGFBR1_TGFBR2")])
    assert len(res_sd.table) == 1

    # 6. Scale-free heteromeric of_entity: 1e-13 scaling preserves p_val; 5.0 + 1e-11*noise zeros cleanly!
    X_sc = X_sig[:, :20].copy()
    g20 = ["L0", "R1", "R2", *[f"G{i}" for i in range(3, 20)]]
    cc_1 = solstice.find_signaling(dec, X_sc, dom4, lr_pairs=[("L0", "R1_R2")], gene_names=g20)
    cc_tiny = solstice.find_signaling(dec, X_sc * 1e-13, dom4, lr_pairs=[("L0", "R1_R2")], gene_names=g20)
    assert np.isclose(float(cc_1.table["p_val"].iloc[0]), float(cc_tiny.table["p_val"].iloc[0]), atol=1e-9)
    X_flat = X_sc.copy()
    X_flat[:, 1] = 5.0 + 1e-11 * rng.normal(size=N)
    X_flat[:, 2] = 5.0 + 1e-11 * rng.normal(size=N)
    cc_fl = solstice.find_signaling(dec, X_flat, dom4, lr_pairs=[("L0", "R1_R2")], gene_names=g20)
    assert float(cc_fl.table["p_val"].iloc[0]) == 1.0
