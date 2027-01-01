#!/usr/bin/env python3
"""Self-contained public verification and reproduction script for SOLSTICE (solstice-spatial).

Zero private paths, zero broken external URLs, zero mandatory extra dependencies beyond
`pip install solstice-spatial`. Optionally verifies AnnData/Squidpy interoperability and
the `solstice` CLI when `anndata` is installed.

Usage:
  python3 benchmarks/reproduce_public.py [--out summary.json] [--threads 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score

import solstice
import solstice._cpu as scpu


def _sha16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _make_layered_tissue(
    n_cells: int = 600,
    n_genes: int = 48,
    seed: int = 0,
    irregular: bool = True,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Synthetic 3-layer spatial tissue with log-normal sequencing-depth heterogeneity."""
    rng = np.random.default_rng(seed)
    if irregular:
        coords = rng.uniform(0.0, 24.0, size=(n_cells, 2))
    else:
        nx, ny = 24, 25
        gx, gy = np.meshgrid(np.arange(float(nx)), np.arange(float(ny)))
        coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_cells]
    labels = np.where(coords[:, 0] < 8.0, 0, np.where(coords[:, 0] < 16.0, 1, 2))
    depth = rng.lognormal(0.0, 0.4, size=len(coords))
    rates = np.full((len(coords), n_genes), 1.5, dtype=np.float64)
    for k in range(3):
        rates[labels == k, k * 8 : (k + 1) * 8] = 6.5
    rates *= depth[:, None]
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    return X, coords, labels


def _run_expression_only_baseline(X: sp.csr_matrix, n_domains: int) -> np.ndarray:
    """Fair fixed-K expression-only baseline: CP10k -> log1p -> SVD -> KMeans(K)."""
    Xd = X.toarray().astype(np.float64)
    rs = np.maximum(Xd.sum(axis=1, keepdims=True), 1.0)
    Xn = np.log1p(Xd / rs * 1e4)
    Xn -= Xn.mean(axis=0, keepdims=True)
    n_comp = min(20, Xn.shape[0] - 1, Xn.shape[1] - 1)
    Z = TruncatedSVD(n_components=max(2, n_comp), random_state=0).fit_transform(Xn)
    return KMeans(n_clusters=n_domains, n_init=10, random_state=0).fit_predict(Z)


def run_verification(n_threads: int = 2) -> dict[str, Any]:
    t_start = time.perf_counter()

    # 1. Domain accuracy (fixed-K and auto-K) vs expression-only fixed-K baseline
    X, coords, y = _make_layered_tissue(n_cells=600, n_genes=48, seed=0, irregular=True)
    N, G = X.shape
    gnames = [f"G{i}" for i in range(G)]

    m_fk = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads)
    r_fk = m_fk.fit(X, coords, n_domains=3, gene_names=gnames)
    m_ak = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads)
    r_ak = m_ak.fit(X, coords, gene_names=gnames)
    base_pred = _run_expression_only_baseline(X, n_domains=3)

    fk_ari = float(adjusted_rand_score(y, r_fk.domains))
    ak_ari = float(adjusted_rand_score(y, r_ak.domains))
    base_ari = float(adjusted_rand_score(y, base_pred))

    # 2. SVG recall and false-positive control
    svg_res = m_ak.find_svgs(X, gene_names=gnames)
    svg_recall = float(np.mean(svg_res.qvals[:24] < 0.05))
    svg_null_fp = int(np.sum(svg_res.qvals[24:] < 0.05))

    # 3. Structureless spatial nulls (0 domain splits, 0 SVG false positives)
    rng = np.random.default_rng(42)
    c_null = rng.uniform(0.0, 20.0, size=(400, 2))
    depth10 = np.exp(math.log(10.0) * (c_null[:, 0] / 20.0 - 0.5))
    depth_step = np.where(c_null[:, 0] < 10.0, 1.0, 5.0)

    null_specs = {
        "poisson_uniform": sp.csr_matrix(rng.poisson(2.5, size=(400, 36)).astype(np.float32)),
        "poisson_depth_10x": sp.csr_matrix(rng.poisson(2.0 * depth10[:, None], size=(400, 36)).astype(np.float32)),
        "nb_sharp_5x_step": sp.csr_matrix(
            rng.poisson(rng.gamma(1.0, 2.0, size=(400, 36)) * depth_step[:, None]).astype(np.float32)
        ),
        "zi30_depth_10x": sp.csr_matrix(
            rng.poisson(4.0 * depth10[:, None] * (rng.random((400, 36)) < 0.3)).astype(np.float32)
        ),
    }
    null_results: dict[str, dict[str, int]] = {}
    for name, Xn in null_specs.items():
        mn = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads)
        rn = mn.fit(Xn, c_null)
        sn = mn.find_svgs(Xn)
        null_results[name] = {
            "auto_k": int(rn.n_domains),
            "svg_fp_q05": int(np.sum(sn.qvals < 0.05)),
        }

    # Uniform 2,000-cell constant-density Poisson disc
    n_disc = 2000
    R = math.sqrt(n_disc / math.pi)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_disc)
    rad = R * np.sqrt(rng.uniform(0.0, 1.0, size=n_disc))
    c_disc = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    X_disc = sp.csr_matrix(rng.poisson(2.0, size=(n_disc, 32)).astype(np.float32))
    r_disc = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads).fit(X_disc, c_disc)
    null_results["poisson_disc_2000"] = {"auto_k": int(r_disc.n_domains)}

    # 4. Invariances & determinism (irregular tissue E(2), row/col permutation, 3D E(3), threads, dense-vs-sparse, save/load)
    theta = 1.234
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    c_e2 = (coords @ rot.T) * np.array([1.0, -1.0]) * 100.0 + np.array([500.0, -300.0])
    m_e2 = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads)
    r_e2 = m_e2.fit(X, c_e2, gene_names=gnames)
    s_e2 = m_e2.find_svgs(X, gene_names=gnames)
    e2_dom_ari = float(adjusted_rand_score(r_ak.domains, r_e2.domains))
    e2_svg_max_dp = float(np.max(np.abs(svg_res.pvals - s_e2.pvals)))

    rp = rng.permutation(N)
    cp = rng.permutation(G)
    g_perm = [gnames[i] for i in cp]
    m_perm = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads)
    r_perm = m_perm.fit(X[rp][:, cp], coords[rp], gene_names=g_perm)
    s_perm = m_perm.find_svgs(X[rp][:, cp], gene_names=g_perm)
    perm_dom_ari = float(adjusted_rand_score(r_ak.domains[rp], r_perm.domains))
    perm_svg_max_dp = float(np.max(np.abs(svg_res.pvals - s_perm.pvals[np.argsort(cp)])))

    # 3D SO(3)/E(3) invariance
    c3 = rng.uniform(0.0, 10.0, size=(320, 3))
    y3 = (c3[:, 2] >= 5.0).astype(int)
    rates3 = np.full((320, 24), 2.0)
    rates3[y3 == 0, :6] = 8.0
    rates3[y3 == 1, 6:12] = 8.0
    X3 = sp.csr_matrix(rng.poisson(rates3).astype(np.float32))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    c3_rot = (c3 @ Q.T) * 25.0 + np.array([-100.0, 250.0, 400.0])
    r3a = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads).fit(X3, c3)
    r3b = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads).fit(X3, c3_rot)
    e3_dom_ari = float(adjusted_rand_score(r3a.domains, r3b.domains))

    # Thread determinism (1 vs n_threads) + dense vs sparse bit-exactness
    r_t1 = solstice.SOLSTICE(device="cpu", seed=0, n_threads=1).fit(X, coords)
    r_dn = solstice.SOLSTICE(device="cpu", seed=0, n_threads=n_threads).fit(X.toarray(), coords)
    thread_dom_exact = bool(np.array_equal(r_t1.domains, r_ak.domains))
    dense_sparse_exact = bool(np.array_equal(r_dn.domains, r_ak.domains))

    # Zero-drift pickle-free .solstice save/load replay
    with tempfile.TemporaryDirectory() as td:
        mp = os.path.join(td, "fitted.solstice")
        m_ak.save(mp)
        m_ld = solstice.SOLSTICE.load(mp)
        rt = m_ld.transform(X, coords)
        replay_dom_exact = bool(np.array_equal(r_ak.domains, rt.domains))
        replay_max_conf_diff = float(np.max(np.abs(r_ak.confidence - rt.confidence)))

    # 5. Calibrated cell-cell signaling (nulls + planted directed interaction + heteromeric complex)
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    c_sig = np.column_stack([gx.ravel(), gy.ravel()])
    dec_sig = solstice.SpatialComplex(c_sig, device="cpu", seed=0, n_threads=n_threads)
    dom4 = ((c_sig[:, 0] >= 10.0).astype(int) + 2 * (c_sig[:, 1] >= 10.0).astype(int)).astype(str)
    g20 = [f"G{i}" for i in range(20)]

    cc_const = solstice.find_signaling(
        dec_sig, np.ones((len(c_sig), 20)), dom4,
        lr_pairs=[("G0", "G1")], gene_names=g20, cell_types=dom4, n_threads=n_threads,
    )
    X_sig_null = np.log1p(rng.poisson(3.0, size=(len(c_sig), 20)).astype(np.float64))
    cc_null = solstice.find_signaling(
        dec_sig, X_sig_null, dom4,
        lr_pairs=[(f"G{2*i}", f"G{2*i+1}") for i in range(6)],
        gene_names=g20, cell_types=dom4, n_threads=n_threads,
    )
    X_sig_pl = X_sig_null.copy()
    X_sig_pl[dom4 == "0", 0] += 3.0
    X_sig_pl[dom4 == "1", 1] += 3.0
    X_sig_pl[dom4 == "1", 2] += 3.0
    cc_pl = solstice.find_signaling(
        dec_sig, X_sig_pl, dom4,
        lr_pairs=[("G0", "G1_G2")], gene_names=g20, cell_types=dom4, n_threads=n_threads,
    )
    row_01 = cc_pl.by_cell_type[(cc_pl.by_cell_type["source"] == "0") & (cc_pl.by_cell_type["target"] == "1")]

    # 6. Optional AnnData + Squidpy graph contract + CLI roundtrip check
    anndata_check: dict[str, Any] = {"available": False}
    try:
        import anndata as ad
        import pandas as pd

        with tempfile.TemporaryDirectory() as td:
            in_h5 = os.path.join(td, "in.h5ad")
            out_h5 = os.path.join(td, "out.h5ad")
            mod_p = os.path.join(td, "model.solstice")
            tr_h5 = os.path.join(td, "tr.h5ad")

            adata = ad.AnnData(
                X=X.copy(),
                var=pd.DataFrame(index=gnames),
                obsm={"spatial": coords.copy()},
            )
            adata.write_h5ad(in_h5)

            cli = [sys.executable, "-c", "from solstice.cli import main; raise SystemExit(main())"]
            p_fit = subprocess.run(
                [*cli, "fit", in_h5, "-o", out_h5, "--svgs", "--threads", str(n_threads), "--save-model", mod_p],
                capture_output=True, text=True, check=True,
            )
            p_tr = subprocess.run(
                [*cli, "transform", mod_p, in_h5, "-o", tr_h5, "--threads", str(n_threads)],
                capture_output=True, text=True, check=True,
            )
            a_out = ad.read_h5ad(out_h5)
            a_tr = ad.read_h5ad(tr_h5)
            anndata_check = {
                "available": True,
                "cli_fit_rc": p_fit.returncode,
                "cli_transform_rc": p_tr.returncode,
                "has_spatial_connectivities": "spatial_connectivities" in a_out.obsp,
                "has_spatial_distances": "spatial_distances" in a_out.obsp,
                "has_spatial_neighbors": "spatial_neighbors" in a_out.uns,
                "cli_replay_exact": bool(
                    np.array_equal(
                        a_out.obs["solstice_domain"].astype(str).to_numpy(),
                        a_tr.obs["solstice_domain"].astype(str).to_numpy(),
                    )
                ),
            }
    except ImportError:
        pass

    return {
        "solstice_version": solstice.__version__,
        "native_cpp17_loaded": scpu.native is not None,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "domains": {
            "fixed_k_ari": round(fk_ari, 4),
            "auto_k_ari": round(ak_ari, 4),
            "auto_k": int(r_ak.n_domains),
            "expr_only_fixed_k_ari": round(base_ari, 4),
            "dom_sha16": _sha16(r_ak.domains.astype(np.int64)),
        },
        "svg": {
            "planted_recall_q05": round(svg_recall, 4),
            "null_fp_of_24": svg_null_fp,
        },
        "nulls": null_results,
        "invariants": {
            "e2_irregular_dom_ari": round(e2_dom_ari, 4),
            "e2_irregular_svg_max_dp": e2_svg_max_dp,
            "row_col_perm_dom_ari": round(perm_dom_ari, 4),
            "row_col_perm_svg_max_dp": perm_svg_max_dp,
            "e3_3d_dom_ari": round(e3_dom_ari, 4),
            "thread_dom_exact": thread_dom_exact,
            "dense_sparse_exact": dense_sparse_exact,
            "save_load_replay_dom_exact": replay_dom_exact,
            "save_load_replay_max_conf_diff": replay_max_conf_diff,
        },
        "signaling": {
            "const_L1_R1_bct_fp": int((cc_const.by_cell_type["q_val"] < 0.05).sum()),
            "noise_bct_fp_of_96": int((cc_null.by_cell_type["q_val"] < 0.05).sum()),
            "heteromer_planted_0_to_1_qval": float(row_01["q_val"].iloc[0]),
        },
        "anndata_cli": anndata_check,
    }


def _print_summary(res: dict[str, Any]) -> None:
    print(f"SOLSTICE {res['solstice_version']} public verification (native C++17={res['native_cpp17_loaded']}, {res['wall_s']:.2f}s)")
    print("-" * 78)
    d = res["domains"]
    print(f"  Domains   : fixed-K ARI={d['fixed_k_ari']:.4f} | auto-K ARI={d['auto_k_ari']:.4f} (K={d['auto_k']}) | Expr-only fK={d['expr_only_fixed_k_ari']:.4f}")
    sg = res["svg"]
    print(f"  SVGs      : planted recall={sg['planted_recall_q05']:.4f} | null FP={sg['null_fp_of_24']}/24")
    nl = res["nulls"]
    null_str = ", ".join(f"{k}: K={v['auto_k']}" + (f"/svgFP={v['svg_fp_q05']}" if "svg_fp_q05" in v else "") for k, v in nl.items())
    print(f"  Nulls     : {null_str}")
    inv = res["invariants"]
    print(
        f"  Invariants: E(2) dom={inv['e2_irregular_dom_ari']:.4f} svg_dp={inv['e2_irregular_svg_max_dp']:.2e} | "
        f"perm dom={inv['row_col_perm_dom_ari']:.4f} svg_dp={inv['row_col_perm_svg_max_dp']:.2e} | "
        f"E(3)={inv['e3_3d_dom_ari']:.4f} | thr={inv['thread_dom_exact']} | sp=dn={inv['dense_sparse_exact']} | "
        f"replay_diff={inv['save_load_replay_max_conf_diff']:.2e}"
    )
    cc = res["signaling"]
    print(
        f"  Signaling : const FP={cc['const_L1_R1_bct_fp']} | noise bct FP={cc['noise_bct_fp_of_96']}/96 | "
        f"planted heteromer 0->1 q={cc['heteromer_planted_0_to_1_qval']:.2e}"
    )
    ac = res["anndata_cli"]
    if ac["available"]:
        print(
            f"  AnnData/CLI: fit_rc={ac['cli_fit_rc']} tr_rc={ac['cli_transform_rc']} | "
            f"squidpy_graph={ac['has_spatial_connectivities'] and ac['has_spatial_distances']} | "
            f"cli_replay_exact={ac['cli_replay_exact']}"
        )
    else:
        print("  AnnData/CLI: skipped (anndata not installed)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Self-contained public verification of SOLSTICE.")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON output path.")
    ap.add_argument("--threads", type=int, default=2, help="CPU worker threads (default: 2).")
    args = ap.parse_args(argv)

    res = run_verification(n_threads=args.threads)
    _print_summary(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Sanity assertions so CI / users get non-zero exit on real regressions
    assert res["domains"]["fixed_k_ari"] >= 0.90, f"Low fixed-K ARI: {res['domains']['fixed_k_ari']}"
    assert res["domains"]["auto_k"] == 3, f"Expected auto-K=3, got {res['domains']['auto_k']}"
    assert res["svg"]["planted_recall_q05"] >= 0.95, f"Low SVG recall: {res['svg']['planted_recall_q05']}"
    assert res["svg"]["null_fp_of_24"] <= 1, f"High SVG null FP: {res['svg']['null_fp_of_24']}"
    for name, nv in res["nulls"].items():
        assert nv["auto_k"] == 1, f"Null {name} split into K={nv['auto_k']}"
        assert nv.get("svg_fp_q05", 0) == 0, f"Null {name} had {nv.get('svg_fp_q05')} SVG FPs"
    assert res["invariants"]["e2_irregular_dom_ari"] == 1.0
    assert res["invariants"]["row_col_perm_dom_ari"] == 1.0
    assert res["invariants"]["e3_3d_dom_ari"] == 1.0
    assert res["invariants"]["thread_dom_exact"]
    assert res["invariants"]["dense_sparse_exact"]
    assert res["invariants"]["save_load_replay_dom_exact"]
    assert res["invariants"]["save_load_replay_max_conf_diff"] == 0.0
    assert res["signaling"]["const_L1_R1_bct_fp"] == 0
    assert res["signaling"]["heteromer_planted_0_to_1_qval"] < 1e-3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
