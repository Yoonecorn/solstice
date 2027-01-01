#!/usr/bin/env python3
"""Reproduce SOLSTICE domain, SVG, cell-cell signaling, and 5-class null benchmarks.

Usage:
  python3 benchmarks/reproduce.py --quick [--out results.json]
  python3 benchmarks/reproduce.py --all --data-dir ./data [--label COLUMN] [--out results.json]

--all needs anndata and reads every .h5ad and .pbx slide that you put into --data-dir (coordinates in .obsm["spatial"], an expert
annotation in .obs). Nothing is downloaded. The human cortex slides of our benchmark come from the spatialLIBD package, the mouse
cortex slides from SDMBench.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import solstice


LABELS = ("Region", "layer_guess", "ground_truth", "domain", "cluster")                  # columns of .obs that may hold an expert annotation


def _make_layered_tissue(seed: int = 0, nx: int = 24, ny: int = 18, n_genes: int = 48):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(float(nx)), np.arange(float(ny)))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    N = len(coords)
    labels = np.where(coords[:, 0] < nx / 3.0, 0, np.where(coords[:, 0] < 2.0 * nx / 3.0, 1, 2))
    depth = rng.lognormal(0.0, 0.35, size=N)
    rates = np.full((N, n_genes), 1.5, dtype=np.float64)
    for k in range(3):
        rates[labels == k, k * 8 : (k + 1) * 8] = 6.0
    rates *= depth[:, None]
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    return X, coords, labels


def _run_textbook_scanpy_pca_leiden(X: sp.spmatrix, n_domains: int | None = None) -> tuple[np.ndarray | None, str]:
    """Optional textbook Scanpy baseline (normalize_total -> log1p -> HVG -> PCA -> Leiden)."""
    try:
        import anndata as ad
        import scanpy as sc
    except ImportError:
        return None, "scanpy not installed"
    adata = ad.AnnData(X=X.copy().astype(np.float32))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    n_hvg = min(2000, adata.n_vars)
    if n_hvg < adata.n_vars:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg)
        adata = adata[:, adata.var["highly_variable"]].copy()
    n_pcs = min(50, adata.n_obs - 1, adata.n_vars - 1)
    sc.tl.pca(adata, n_comps=max(2, n_pcs), random_state=0)
    sc.pp.neighbors(adata, n_pcs=max(2, n_pcs), random_state=0)
    found: dict[int, tuple[float, np.ndarray]] = {}

    def groups(resolution: float) -> int:
        sc.tl.leiden(adata, resolution=resolution, random_state=0, flavor="igraph", n_iterations=2, directed=False)
        labels = adata.obs["leiden"].astype(str).to_numpy()
        found.setdefault(len(np.unique(labels)), (resolution, labels))
        return len(np.unique(labels))

    try:
        if n_domains is None:
            k = groups(1.0)
            return found[k][1], f"ok (resolution 1, K={k})"
        low, high = 0.0, 1.0
        while groups(high) < n_domains and high < 1000.0:
            low, high = high, 2.0 * high
        for _ in range(30):                                                                 # the more resolution, the more groups
            if n_domains in found:
                break
            middle = 0.5 * (low + high)
            low, high = (middle, high) if groups(middle) < n_domains else (low, middle)
        k = min(found, key=lambda q: (abs(q - n_domains), q))
        return found[k][1], f"ok (resolution {found[k][0]:.3g}, K={k})"
    except Exception as exc:
        return None, f"leiden unavailable ({exc})"


def run_quick() -> dict[str, Any]:
    """Fast (<60s), zero-download self-contained reproduction of core accuracy, invariants, signaling, and 5 null classes."""
    t0 = time.perf_counter()
    X, coords, y = _make_layered_tissue(seed=0)
    N, G = X.shape

    # 1. Domain recovery (fixed-K and auto-K) + optional Scanpy incumbent
    m_fk = solstice.SOLSTICE(device="cpu", seed=0)
    r_fk = m_fk.fit(X, coords, n_domains=3)
    m_ak = solstice.SOLSTICE(device="cpu", seed=0)
    r_ak = m_ak.fit(X, coords)
    fk_ari = float(adjusted_rand_score(y, r_fk.domains))
    ak_ari = float(adjusted_rand_score(y, r_ak.domains))

    sc_lab, sc_status = _run_textbook_scanpy_pca_leiden(X, n_domains=3)
    sc_ari = float(adjusted_rand_score(y, sc_lab)) if sc_lab is not None else None

    # 2. Exact E(2) rotation/mirror/scale & row/column shuffle invariance (Null Class 2 & 4)
    theta = 0.618
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    c_e2 = (coords @ rot.T) * np.array([1.0, -1.0]) * 2.5 + np.array([100.0, -50.0])
    r_e2 = solstice.SOLSTICE(device="cpu", seed=0).fit(X, c_e2, n_domains=3)
    e2_ari = float(adjusted_rand_score(r_fk.domains, r_e2.domains))

    rng = np.random.default_rng(7)
    rp = rng.permutation(N)
    cp = rng.permutation(G)
    r_shuf = solstice.SOLSTICE(device="cpu", seed=0).fit(X[rp][:, cp], coords[rp], n_domains=3)
    shuf_ari = float(adjusted_rand_score(r_fk.domains[rp], r_shuf.domains))

    # 3. 5-seed stability (Null Class 3) + zero-drift self-transform replay
    seed_flips = 0
    for sd in (1, 2, 3, 4):
        rs = solstice.SOLSTICE(device="cpu", seed=sd).fit(X, coords)
        if rs.n_domains != r_ak.n_domains or float(adjusted_rand_score(r_ak.domains, rs.domains)) < 0.9999:
            seed_flips += 1
    rt = m_ak.transform(X, coords)
    replay_max_diff = float(max(np.max(np.abs(rt.confidence - r_ak.confidence)), np.max(np.abs(rt.edge_integrity - r_ak.edge_integrity))))

    # 4. Null Class 1 (depth/exposure gradients across raw counts, log1p float32, and binary 0/1)
    gx, gy = np.meshgrid(np.arange(20.0), np.arange(20.0))
    c_null = np.column_stack([gx.ravel(), gy.ravel()])
    depth_grad = np.exp(1.2 * (c_null[:, 0] / 19.0 - 0.5))
    X_c1_cnt = sp.csr_matrix(rng.poisson(2.0 * depth_grad[:, None], size=(len(c_null), 40)).astype(np.float32))
    rs_cnt = np.asarray(X_c1_cnt.sum(axis=1)).ravel()
    X_c1_log = np.log1p(X_c1_cnt.toarray() / np.maximum(rs_cnt[:, None], 1.0) * 1e4).astype(np.float32)
    p_bin = 1.0 - np.exp(-0.25 * depth_grad[:, None])
    X_c1_bin = sp.csr_matrix((rng.random((len(c_null), 40)) < p_bin).astype(np.float32))
    c1_fp = int(
        (solstice.SOLSTICE(device="cpu", seed=0).fit(X_c1_cnt, c_null).n_domains > 1)
        + (solstice.SOLSTICE(device="cpu", seed=0).fit(X_c1_log, c_null).n_domains > 1)
        + (solstice.SOLSTICE(device="cpu", seed=0).fit(X_c1_bin, c_null).n_domains > 1)
    )

    # 5. Null Class 5 (structureless constant-density uniform disc, N=2000)
    n_disc = 2000
    R = math.sqrt(n_disc / math.pi)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_disc)
    rad = R * np.sqrt(rng.uniform(0.0, 1.0, size=n_disc))
    c_disc = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    X_disc = sp.csr_matrix(rng.poisson(2.0, size=(n_disc, 40)).astype(np.float32))
    disc_k = int(solstice.SOLSTICE(device="cpu", seed=0).fit(X_disc, c_disc).n_domains)

    # 6. SVG detection + calibrated signaling & geometry-conditioned by_cell_type (constant & noise nulls + planted)
    gnames = [f"G{i}" for i in range(G)]
    svg_res = m_ak.find_svgs(X, gene_names=gnames)
    svg_marker_recall = float(np.mean(svg_res.table.set_index("gene").loc[[f"G{i}" for i in range(24)], "q_val"] < 0.05))
    svg_null_fp = int((svg_res.table.set_index("gene").loc[[f"G{i}" for i in range(24, G)], "q_val"] < 0.05).sum())

    dec_n = solstice.SpatialComplex(c_null, device="cpu", seed=0)
    dom4 = ((c_null[:, 0] >= 10.0).astype(int) + 2 * (c_null[:, 1] >= 10.0).astype(int)).astype(str)
    g20 = [f"G{i}" for i in range(20)]
    cc_const = solstice.find_signaling(dec_n, np.ones((len(c_null), 20)), dom4, lr_pairs=[("G0", "G1")], gene_names=g20, cell_types=dom4)
    X_sig_null = rng.poisson(3.0, size=(len(c_null), 20)).astype(np.float64)
    cc_null = solstice.find_signaling(dec_n, X_sig_null, dom4, lr_pairs=[(f"G{2*i}", f"G{2*i+1}") for i in range(8)], gene_names=g20, cell_types=dom4)
    X_sig_pl = X_sig_null.copy()
    X_sig_pl[dom4 == "0", 0] += 8.0
    X_sig_pl[dom4 == "1", 1] += 8.0
    cc_pl = solstice.find_signaling(dec_n, X_sig_pl, dom4, lr_pairs=[("G0", "G1")], gene_names=g20, cell_types=dom4)
    row_01 = cc_pl.by_cell_type[(cc_pl.by_cell_type["source"] == "0") & (cc_pl.by_cell_type["target"] == "1")]

    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "mode": "quick",
        "solstice_version": solstice.__version__,
        "wall_s": wall_s,
        "domains": {
            "fixed_k_ari": round(fk_ari, 4),
            "auto_k_ari": round(ak_ari, 4),
            "auto_k": int(r_ak.n_domains),
            "scanpy_pca_leiden_ari": None if sc_ari is None else round(sc_ari, 4),
            "scanpy_status": sc_status,
        },
        "invariants": {
            "e2_rotation_mirror_scale_ari": round(e2_ari, 4),
            "row_col_shuffle_ari": round(shuf_ari, 4),
            "seed5_flips_of_4": seed_flips,
            "self_transform_max_diff": replay_max_diff,
        },
        "null_classes": {
            "c1_depth_fp_of_3": c1_fp,
            "c2_shuffle_exact": shuf_ari == 1.0,
            "c3_seed5_flips": seed_flips,
            "c4_e2_exact": e2_ari == 1.0,
            "c5_disc_2k_k": disc_k,
        },
        "svg": {
            "planted_marker_recall_q05": round(svg_marker_recall, 4),
            "null_gene_fp_of_24": svg_null_fp,
        },
        "signaling": {
            "const_L1_R1_bct_fp": int((cc_const.by_cell_type["q_val"] < 0.05).sum()),
            "contiguous_noise_bct_fp_of_128": int((cc_null.by_cell_type["q_val"] < 0.05).sum()),
            "planted_0_to_1_qval": float(row_01["q_val"].iloc[0]),
        },
    }


def _slides(data_dir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in data_dir.glob("*") if p.suffix in (".h5ad", ".pbx")) if data_dir.is_dir() else []


def run_all(data_dir: pathlib.Path, label: str | None = None) -> dict[str, Any]:
    """Run --quick, then every .h5ad and .pbx slide in --data-dir."""
    import anndata as ad

    out = run_quick()
    out["mode"], out["data_dir"], rows = "all", str(data_dir), []
    for path in _slides(data_dir):
        if path.suffix == ".pbx":
            from solstice._pbx import PbxReader

            with PbxReader(path) as reader:
                adata = reader.to_anndata(load_counts=True)
        else:
            adata = ad.read_h5ad(path)
        if "spatial" not in adata.obsm:
            rows.append({"dataset": path.stem, "status": "skipped (no .obsm['spatial'])"})
            continue
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        X = adata.X.tocsr() if sp.issparse(adata.X) else np.asarray(adata.X)
        column = next((c for c in ((label,) if label else LABELS) if c in adata.obs.columns), None)
        t0 = time.perf_counter()
        r_ak = solstice.SOLSTICE(device="cpu", seed=0).fit(X, coords)
        entry: dict[str, Any] = {
            "dataset": path.stem,
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "label_column": column,
            "solstice_auto_k": int(r_ak.n_domains),
            "wall_s": round(time.perf_counter() - t0, 2),
            "status": "ok" if column else "ok (no annotation found; name one with --label)",
        }
        if column is not None:
            vals = adata.obs[column].astype(object).to_numpy()
            valid = np.array([v is not None and v == v and str(v).strip() not in ("", "nan", "NA", "None") for v in vals], dtype=bool)
            y = adata.obs[column].astype(str).to_numpy()[valid]
            K = int(len(np.unique(y)))
            r_fk = solstice.SOLSTICE(device="cpu", seed=0).fit(X, coords, n_domains=K)
            entry["annotated_k"] = K
            entry["solstice_fk_ari"] = round(float(adjusted_rand_score(y, r_fk.domains[valid])), 4)
            entry["solstice_ak_ari"] = round(float(adjusted_rand_score(y, r_ak.domains[valid])), 4)
            sc_lab, sc_st = _run_textbook_scanpy_pca_leiden(X if sp.issparse(X) else sp.csr_matrix(X), n_domains=K)
            entry["scanpy_ari"] = None if sc_lab is None else round(float(adjusted_rand_score(y, sc_lab[valid])), 4)
            entry["scanpy_status"] = sc_st
        rows.append(entry)
    out["slides"] = rows
    return out


def _print_table(res: dict[str, Any]) -> None:
    print(f"SOLSTICE {res['solstice_version']} reproduction ({res['mode']} mode, {res['wall_s']:.2f}s)")
    print("-" * 72)
    d = res["domains"]
    print(f"  Domains   : fixed-K ARI={d['fixed_k_ari']:.4f} | auto-K ARI={d['auto_k_ari']:.4f} (K={d['auto_k']}) | Scanpy={d['scanpy_pca_leiden_ari']} ({d['scanpy_status']})")
    inv = res["invariants"]
    print(f"  Invariants: E(2) ARI={inv['e2_rotation_mirror_scale_ari']:.4f} | shuffle ARI={inv['row_col_shuffle_ari']:.4f} | 5-seed flips={inv['seed5_flips_of_4']}/4 | replay max diff={inv['self_transform_max_diff']:.2e}")
    nc = res["null_classes"]
    print(f"  5 Nulls   : C1 depth FP={nc['c1_depth_fp_of_3']}/3 | C2 shuffle={nc['c2_shuffle_exact']} | C3 flips={nc['c3_seed5_flips']} | C4 E(2)={nc['c4_e2_exact']} | C5 disc K={nc['c5_disc_2k_k']}")
    sg = res["svg"]
    print(f"  SVG       : planted recall={sg['planted_marker_recall_q05']:.4f} | null FP={sg['null_gene_fp_of_24']}/24")
    cc = res["signaling"]
    print(f"  Signaling : const(L=1,R=1) FP={cc['const_L1_R1_bct_fp']} | contiguous noise FP={cc['contiguous_noise_bct_fp_of_128']}/128 | planted 0->1 q={cc['planted_0_to_1_qval']:.2e}")
    if res.get("slides"):
        print("-" * 72)
        print(f"  {'Slide':24s} | {'K':>3s} | {'fixed-K ARI':11s} | {'auto-K ARI':10s} | {'Scanpy ARI':10s} | Status")
        for row in res["slides"]:
            print(f"  {row['dataset']:24s} | {str(row.get('annotated_k', '-')):>3s} | {str(row.get('solstice_fk_ari', '-')):11s} | {str(row.get('solstice_ak_ari', '-')):10s} | {str(row.get('scanpy_ari', '-')):10s} | {row['status']}; Scanpy: {row.get('scanpy_status', '-')}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce SOLSTICE accuracy, invariants, signaling, and 5-class nulls.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--quick", action="store_true", help="Fast (<60s) zero-download self-contained reproduction.")
    grp.add_argument("--all", action="store_true", help="Run --quick, then every .h5ad and .pbx slide in --data-dir.")
    ap.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("./data"), help="Folder with your slides (.h5ad or .pbx).")
    ap.add_argument("--label", default=None, help=f"Column of .obs with the annotation (default: the first of {', '.join(LABELS)}).")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args(argv)

    if args.all:
        if not _slides(args.data_dir):
            ap.error(f"no .h5ad or .pbx slide in {args.data_dir}: put your slides there, or use --quick")
        if importlib.util.find_spec("anndata") is None:
            ap.error("--all needs anndata: pip install 'solstice-spatial[anndata]'")
    res = run_quick() if args.quick else run_all(args.data_dir, args.label)
    _print_table(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
