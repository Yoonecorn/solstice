# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.22.0:**
>
> - **Border & heteroscedastic SVGs (`svg.py`, `focal.py`):** Bilateral capture normalization (counting variance + `edge_integrity`), conditional oscillatory dispersion (100% niche recall), and hybrid log-scale classes cut sharp-border FPR **80.7% -> 1.1%** (`q < 0.05`) and heteroscedastic Gaussian FPR **22.8–64.4% -> 4.4–6.4%** (**0.0–0.2%** `q < 0.05`), holding **0/26** real null runs.
> - **Mixed-density geometry & scale-invariant CCC (`geometry.py`, `ccc.py`):** Per-slice serial scales, 1-NN void pruning, 3D unique-site Delaunay, and retained <64-cell Welch tiles fix 3D crashes, **64/64 -> 0/64** diffuse isolation (**5/5** recall), and 3D dups. `dec.unit` REML fixes scale drift (**80% -> 0%**); bounded LR `w_het` restores **5/5** recall (**9 -> 8** open targets).
> - **Transfer, multi-section, coloc & diagnostics (`anndata_io.py`, `sections.py`, `coloc_m1.py`, `fine.py`, `domains.py`):** Frozen-ref `transform()` (**73.1% -> 100%**), DESeq + Spike-and-Slab BIC (**0%** mild-chem FP, 2/3-sec **ARI 1.000**), symmetric `coloc_m1` (**0.0000** drift), post-`FineStep` `edge_integrity` (**0.0000**), and L1 `niche_score` (**0.246 -> 0.938**).
https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.22.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale domains & registration:** Intrinsic Euclidean frame (`geometry.py`), fused CSR ordering (`canonical.py`), multinomial residuals (`sections.py`), Fisher co-expression (`moments.py`), laminar consensus (`consensus.py`), slope auto-K (`resolution.py`), niche scan (`scan.py`), likelihood pull (`fine.py`), and conserved boundary registration (`registration.py`).
- **Calibrated SVGs (deterministic seeded Haar-sign pyramid, 0.0% seed flips):** Broad patterns score multi-scale random walks by exact first three cumulants with deterministic seeded Haar signs (`seed + 303`). Hot spots use exact depth-matched saddlepoint laws; periodic patterns use tiled periodograms with exact tile covariance.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary {0, 1} matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Unit-RMS triplet normalization with bounded normal LR `w_het`, full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Plates below show v0.5.1 renders; Section B2 reports paired v0.21.0 vs. v0.22.0 open benchmarks while Sections A, B, C, and D carry v0.10.0 references.)*

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME

![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs

![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling & Generalization Across All 7 Real Tissues

![SOLSTICE Multi-Million-Cell Scaling and Generalization](figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install solstice-spatial                    # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"    # with AnnData/Scanpy + CUDA GPU acceleration
```

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; 2D, 3D, or multi-sample
model.fit_anndata(
    adata,
    sample_key="donor_id",           # optional: block-diagonal multi-sample complex + donor centering
    n_domains=None,                  # twin-calibrated auto-K up to 32 (~N/25; K=1 on spatial shuffles)
    run_svgs=True,                   # solve-free pyramid broad + saddlepoint focal + tile-covariance periodic SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # include downstream-program matrix (untargeted pairs always run all-gene ACAT + spec_coloc)
)

# Zero-retrain projection onto an unseen slide (use a distinct section ID for unseen batches; reusing a fitted ID applies its fitted chemistry)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains.
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score.
- `adata.obsm["X_solstice"]`, `adata.obsm["X_solstice_h1"]` — sharp BV and continuous H¹ embeddings.
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `adata.uns["solstice_ccc"]` — causal signaling table (`length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, `coloc_p_val` / `coloc_q_val`, Born diagnostics, and appended `spec_coloc_score` / `spec_coloc_p_val` / `spec_coloc_q_val`).

---

## Benchmarks (v0.22.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT follow published methods.

Sections A, B, C, and D carry v0.10.0 references. Section B2 reports paired v0.21.0 vs. v0.22.0 open benchmarks under the consistent unfiltered evaluation protocol.

### A. Multi-Physics Synthetic Ground-Truth Suite (T1–T9)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE v0.10.0 |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (0.5 / 0.8): ARI 0.143 / 0.136 | **ARI 0.9679** (K = 6, exact tied-GMM parity) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density | CellChat-style 18/24 (75%) · COMMOT-style OT 24/24 (100%) | **2/24 (8.3%)** at p < 0.05 · **0/24 (0.0%)** at FDR q < 0.05 |
| **T3: Curved Tumor-Stroma PDE** | Contact/short/long paracrine, variable & constitutive R, hypoxia null | Cluster methods fail hypoxia & range recovery | **varR 15/15, constR 14/15, Hypoxia 0/30 q** across 5 seeds (seed 103: 3/3 varR, 3/3 constR, 0/6 hypoxia) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across 2.6 h₀ empty lumen void | Straight-line kernel: 23.6% cross-lumen spillover | **0.017% spillover**, Geodesic r = 0.9968 *(v0.7.2 ref)* |
| **T5: Zonation + Capillary + Junction** | Continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI 1.0000** (K = 3) |
| **T6a: 0.1% Focal TLS** (50,000 cells) | 50-cell hotspot in 50,000 non-uniform cells (6 true, 54 null) | SPARK-X-style 0/6 · Squidpy Moran's I 6/6 | **6/6 (100%) recall, 0/54 false calls** |
| **T6b: Nonlinear Hill (n=4) & Bistable** | Saturating Hill switch & symmetric bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill p = 4.3×10⁻¹², Bistable p = 5.4×10⁻¹⁷, Null FPR 0/6 q** (0/6 p CPU; 2/6 p GPU s106) |
| **T7: Invariance & `transform()`** | 1000× rescaling + 37° synthetic rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI 0.9990** (GT 0.9616), **Unseen 3×-density ARI 0.9334** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style 0/6 · Squidpy Moran's I 4/6 | **6/6 (100%) recall, 0/54** at q < 0.05 |
| **T9: Native 3D Hollow-Cleft Organoid** (5,111 cells) | 3D tetrahedral DEC, cavity no-flux, z-layers, 3D focal SVGs | 2D tools cannot separate z-layers or block cavities | **3D z-Layer ARI 0.999, Spillover 0.0005%, Focal 3/3, Sparse Null 1/30** (N = 1,483: 0/30) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

SOLSTICE v0.10.0 leads tested comparators on **6 of 7** real-tissue domain datasets (matching v0.8.0 fixed-K ARI across all 5 DLPFC slides and SeqFISH while curing Visium lymph-node auto-K over-splitting; Visium brain labels remain identical at K = 9).

On Xenium Breast Cancer across 3 seeds, `CXCL12->CXCR4` hits **p = 0.0039–0.0084** (q = 0.0118–0.0252 within-canonical on 3/3 seeds), unrelated pairs drop **39/240 (16.2%) → 10/240 (4.2%)** at p < 0.05 (**9/240 → 1/240** at q < 0.05), and adjacent border controls drop **4/4 → 2–3/4**.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE v0.10.0 | Runtime (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Human DLPFC 151673 (Dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **ARI 0.5562** (v0.8.0: 0.5562) | 6.09 s |
| Human DLPFC 151674 (Dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **ARI 0.6387** (v0.8.0: 0.6387) | 6.38 s |
| Human DLPFC 151675 (Dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **ARI 0.6180** (v0.8.0: 0.6180) | 5.77 s |
| DLPFC Cross-Slide `transform()` (151673 → 74 / 75) | 3,635 / 3,566 | — | — | **ARI 0.5620 / 0.5821** (v0.8.0: 0.5620 / 0.5821) | 0.84 / 0.65 s (CPU) |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | `serial_section_dec_3d`; slice 5→6 ARI 0.6908 / NMI 0.7643 *(v0.7.2 ref)* | 6.97 s *(ref)* |
| Slide-seqV2 Hippocampus (Dev, `fit_anndata`) | 41,786 | 0.197 | 0.213 (λ=0.5) | **ARI 0.1407** (v0.7.3: 0.1232; 3-seed pair ARI 0.9928) | 15.36 s |
| Visium Mouse Brain (Dev, 32,285 genes; 1,500 HVGs) | 2,695 | — | — | **Decoys 0/20**; paired 8-pair CCC AUROC **0.5813** (v0.8.0: 0.5188; K = 9, PAS 0.0367) | 15.8 s |
| **Held-Out 1:** Human DLPFC 151507 (Donor 1, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **ARI 0.5770** (v0.8.0: 0.5770) | 7.34 s |
| **Held-Out 2:** Human DLPFC 151669 (Donor 2, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **ARI 0.3560** (v0.8.0: 0.3560) | 6.05 s |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, K=15) | 19,416 | 0.399 | 0.339 (λ=0.5) | **ARI 0.4332** (v0.7.3: 0.4330; 351/351 SVGs) | 1.88 s |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | **K = 9 (PAS 0.1926 vs. 0.3006)**; **Decoys 0/20** (5/5, 0/27 q-flips; no pair reaches q < 0.05 in 27-pair family); raw-fit `CCL21` p **0.0051–0.0286** (v0.8.0: 0.0255–0.1463); CPU shuf 1.82×10⁻¹¹ | 24.4 s |
| **Held-Out 5:** 10x Xenium Breast Cancer Rep1 (313 genes, K=10) | 167,780 | — | — | **313/313 SVGs** (128.2 s vs. 131.8 s in v0.8.0); **CCC (3 seeds): `CXCL12->CXCR4` p 0.0039–0.0084 (3/3); unrelated 10/240 (4.2%) p < 0.05, 1/240 q < 0.05; adj 2–3/4** | 128.17 s (SVGs) |

### B2. 15-Dataset Open & Non-Cortex Benchmarks (v0.22.0 vs. v0.21.0 and Incumbents)

Paired on unfiltered full slides (0/15 5-seed flips, 30/30 matched-ISA CPU==L4 GPU [29/30 cross-ISA Zen vs AVX-512], 42/42 native == portable exact), SOLSTICE v0.22.0 lifts Open-15 to **0.6722 (0.6774)** fK / **0.5852 (0.6081)** aK, holds **42/42** Class-4 **1.0000**, and **0/26** real SVG null runs.

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI (Mean) | SDMBench-8 Median ARI (Mean) |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.22.0 (fixed-K, 5-seed)** | **0.6722** (0.6774) | **0.5827** (0.6140) | 0.7049 (0.7329) |
| **SOLSTICE 0.22.0 (auto-K, 5-seed)** | **0.5852** (0.6081) | 0.5281 (0.5251) | **0.6508** (0.6808) |
| SOLSTICE 0.21.0 (fixed-K, 5-seed) | 0.6233 (0.6582) | 0.5827 (0.6138) | 0.6729 (0.6971) |
| SOLSTICE 0.21.0 (auto-K, 5-seed) | 0.5690 (0.6013) | 0.5281 (0.5262) | 0.6483 (0.6671) |
| SOLSTICE 0.20.0 (fixed-K, 5-seed) | 0.6233 (0.6582) | **0.5827** (0.6138) | 0.6729 (0.6971) |
| SOLSTICE 0.20.0 (auto-K, 5-seed) | 0.5690 (0.6013) | 0.5281 (0.5262) | **0.6483** (0.6671) |
| SOLSTICE 0.19.0 (fixed-K, 5-seed) | 0.6233 (0.6582) | **0.5827** (0.6138) | 0.6729 (0.6971) |
| SOLSTICE 0.19.0 (auto-K, 5-seed) | 0.5690 (0.6013) | 0.5281 (0.5262) | **0.6483** (0.6671) |
| SOLSTICE 0.18.0 (fixed-K, 5-seed) | **0.6715** (**0.6865**) | 0.5664 (**0.6286**) | 0.6955 (0.7371) |
| SOLSTICE 0.18.0 (auto-K, 5-seed) | **0.6238** (**0.6307**) | **0.5704** (**0.5819**) | 0.6481 (**0.6734**) |
| SOLSTICE 0.17.0 (fixed-K, 5-seed) | 0.6647 (0.6809) | **0.6069** (0.6137) | **0.6991** (0.7397) |
| SOLSTICE 0.17.0 (auto-K, 5-seed) | 0.5849 (0.6077) | 0.5391 (0.5331) | 0.6438 (0.6729) |
| SOLSTICE 0.16.0 (fixed-K, 5-seed) | 0.6459 (0.6397) | 0.4969 (0.5415) | 0.6932 (0.7255) |
| SOLSTICE 0.16.0 (auto-K, 5-seed) | 0.5703 (0.5974) | 0.4888 (0.4904) | 0.6777 (0.6910) |
| SOLSTICE 0.15.0 (fixed-K, 5-seed) | 0.6459 (0.6397) | 0.4969 (0.5413) | 0.6932 (0.7255) |
| SOLSTICE 0.14.0 (fixed-K) | 0.6456 (0.6519) | 0.5306 (0.5468) | 0.6864 (0.7438) |
| SOLSTICE 0.14.0 (auto-K) | 0.5935 (0.6027) | 0.4815 (0.4948) | 0.6349 (0.6971) |
| SOLSTICE 0.13.0 (fixed-K, 5-seed) | **0.6472** (0.6500) | 0.5021 (0.5421) | 0.7308 (**0.7443**) |
| SOLSTICE 0.13.0 (auto-K, 5-seed) | 0.5942 (**0.6075**) | 0.5433 (0.5475) | 0.6515 (0.6600) |
| SOLSTICE 0.12.0 (fixed-K, 5-seed) | 0.5817 (0.6360) | **0.5321** (**0.5649**) | 0.6617 (0.6982) |
| SOLSTICE 0.12.0 (auto-K, 5-seed) | 0.5922 (0.6066) | 0.5399 (0.5123) | 0.6547 (0.6891) |
| SOLSTICE 0.11.0 (fixed-K, 5-seed) | 0.5817 (0.6365) | 0.5321 (0.5649) | 0.6617 (0.6991) |
| SOLSTICE 0.11.0 (auto-K, 5-seed) | **0.6101** (0.6023) | 0.4773 (0.4962) | 0.6640 (0.6952) |
| SOLSTICE 0.10.0 (fixed-K, 5-seed) | 0.5765 (0.5853) | 0.5084 (0.4830) | 0.6864 (0.6748) |
| SOLSTICE 0.10.0 (auto-K, 5-seed) | 0.5751 (0.5744) | 0.5390 (**0.5522**) | 0.6077 (0.5937) |
| SOLSTICE 0.8.0 (auto-K) | 0.5598 (0.5663) | **0.5598** | 0.5994 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | 0.5170 | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **Hidden niches, mixed-type domains & thin layers (`scan.py`, `fine.py`):** 20-cell hidden niches in 8,100 cells jump **0.019 → 0.987** F1; mixed-cell-type domains jump **0.295 → 0.943** (K = 4), **0.391 → 0.946** (K = 5, 5/5 niche F1 1.000), **0.797 → 0.948** (auto-K), and **0.422 → 0.944** (3× UMI); all 12 small-structure configs hit **0.996–1.000** (20-cell in 8.1k aK **0.342 → 1.000**).
- **Cohorts, thinning & torn tissue:** Open-15 91-region F1 rises **0.743 → 0.750** (<250-cell **0.706 → 0.723**); multi-section 16/16 hits **0.991–1.000** (strong sd 0.5: **0.901 → 0.991**); joint cohorts rise **0.644 → 0.653** unthinned / **0.629 → 0.640** 3×-thinned; Open-15 3× agreement rises **0.771/0.783 → 0.792/0.792**; fixed-K torn tissue rises on 4/6 (1 equal, 1 down; **0.956–0.997**).
- **Scale, 3D invariance & SVG parity:** 300k 20×-dense K = 20 rises **0.939 → 0.972** (2.0 GiB VRAM); Visium HD holds **1.000** ARI (**0.49/1.88 GiB**); 3D 1e-3 scale jumps **0.011 → 1.000** (50× non-aligned z-anisotropy **1.000**, 0 null FPs); sparse 1M × 5k (12 nnz/cell) CPU holds **1.000** ARI (**8.9 GiB**); SVG markers (0.897–0.996), 1D 0-NaN, and 30/30 CPU==GPU parity hold.
- **Honest v0.14.0 trades:** Auto-K DLPFC-7 drops **0.548 → 0.495** (flat real layers 7/30 vs. 18/30), duplicated-slide |dK| rises **0.133 → 0.467**, 5 two-sample detached slides exceed 1% stray cells (vs. 3/90 half-slide splits in v0.13.0), small-piece K = 4 has 1/180 `transform` drift, `mob19k` & non-cortex Visium PAS rise, and scale walls rise ~15–30%.

### C. Smooth-GRF CCC Null Calibration (v0.10.0 / v0.9.0 vs. v0.8.0 & v0.7.3)

Across smooth Matérn-3/2 random fields (`G = 50`, auto-K), SOLSTICE's full-N excess PSD variance guard, B = 3 composite Harville REML, and Laplace-smoothed `U_lo` eliminate large-N false calls:

| Null Regime | SOLSTICE v0.7.3 (live paired) | SOLSTICE v0.8.0 (live paired) | SOLSTICE v0.10.0 (v0.9.0) |
| :--- | :---: | :---: | :---: |
| Matérn-3/2 GRF (ℓ = 30–120, 2,500 spots, 60 pairs) | 0–4/60 p · 0–1/60 q *(v0.7.2)* | 0/60 p · 0/60 q | **0/60 p · 0/60 q** |
| Matérn-3/2 GRF (ℓ = 60 grid, 16,129 spots, 5 seeds × 3 reps = 300 pairs) | 28/300 p · 12/300 q | 1/300 p · 0/300 q *(0/300 spec)* | **11/300 p · 0/300 q** *(0/300 spec)* |
| Matérn-3/2 GRF (ℓ = 60 grid, 65,536 spots, 5 direct seeds = 100 pairs) | 45/100 p · 39/100 q | 1/100 p · 0/100 q *(K = 16–23)* | **0/100 p · 0/100 q** *(0/100 spec; K = 11–18)* |

### D. Null Calibration, Invariance & Scaling Summary (v0.10.0)

| Verification Class | SOLSTICE v0.9.0 | SOLSTICE v0.10.0 |
| :--- | :--- | :--- |
| **Depth & zero-inflated nulls** (eval pack ZI 10/30/60%, 8k uniform 70% ZI, 40k & 102.4k grad/block, 55k grad, S1, sharp minority) | ZI 0/0/0; 8k ZI 0/200; 40k grad 0–3, blk 0; 102.4k grad 1, blk 0; 55k 0/250; S1 0; sharp 0 | **ZI 0/0/0; 8k ZI 0/200 (K = 1, 3/3); 40k grad 0–3, blk 0/300; 102.4k grad 1, blk 0; 55k 0/250 (K = 1); S1 0/1,000; sharp 0/400** |
| **Compositional & dense-marker SVGs** (S4 unbalanced at <= 5 counts/gene, S4 balanced, 60%-marker 4-quad) | S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%) | **S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%)** |
| **Binary 0/1 & recovered inputs** (DLPFC 151508 Poisson-redraw & thin-block as 0/1 or CP10k+log1p) | 0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7); CP10k+log1p: 0/500 | **0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7; see Limitations); CP10k+log1p: 0/500** |
| **Shuffle, duplicate-coord & role-swap** (eval pack col/row; dup-coord; CCC row-shuffle & role-swap) | exact dup 18/18 (1/162 FP); LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.9839 | **exact dup 18/18 (1/162 FP); 300×12 islets & organoids exact; LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.5057** |
| **5-seed & CCC stability** (DLPFC 151508, 151673, BZ14, Kuppe, Slide-seqV2; Visium LN 5-seed & Xenium 80p 3-seed CCC) | SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips; Xenium 80p 1/80 (1.25%) q-flips | **SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips (1/7 CPU, 0/20 dec); Xenium 80p 1/80 (1.25%) q-flips** |
| **Structureless, skewed-panel & fragments** (160k × 20g 10× grad; 1k–120k struct; 120k × 30g 10s; 5k Gauss; 25×40 & 100×10 frags) | 160k × 20g 5/5 K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU) | **160k × 20g K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 5k Gauss 5/250; 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU)** |
| **Weak focal power & full-transcriptome CPU** (r = 5 disk 120 UMI 12 reps; 24-seed 0.6-rate; 55k Gauss; DLPFC 33.5k 8t & 3-shuf) | Weak disk 47/120 (24-seed 26/240); 55k 3-seed 71.0 s (K = 1); 33.5k 8t 385.6 s (1,886 SVGs); 3-shuf [3, 0, 0] | **Weak disk 47/120 (24-seed 26/240); 55k 3-seed 72.9 s (level, K = 1); 33.5k 8t 382.7 s (level, 1,886 SVGs); 3-shuf [3, 0, 0] (K = 1)** |

---

## Limitations & Tradeoffs

- **Euclidean invariance & Open-15:** `_own_frame` holds **1.0000** invariance on 42/42 real slides (0 flips). Open-15 lifts to **0.6722 (0.6774)** fK and **0.5852 (0.6081)** aK, DLPFC-5 fK holds **0.4976 (0.5243)**, Allen-16 fK lifts **0.4421 -> 0.4520**, and All-42 fK lifts **0.5307 -> 0.5396**.
- **Smoothness & diagnostics:** `registration.py` holds PAS at **0.0051** (Visium-3), **0.0079** (Allen-16), **0.0097** (DLPFC-5), and **0.0086** (Open-15). Post-`FineStep` diagnostics drop rescued niche-boundary `edge_integrity` to **0.0000** and lift heteroscedastic `niche_score` AUROC **0.2464 -> 0.9377**.
- **SVG nulls, borders & power:** Bilateral `_capture`, conditional oscillatory dispersion (100% niche recall), and hybrid classes hit **0/26** real null runs (>533k genes: 0/14 perm, 0/12 Poisson), **80.7% -> 1.1%** border `q < 0.05` FPR, **0.0–0.2%** Gaussian `q < 0.05`, **0** `peak`/`comb`/`frag5`, **0.9410** DLPFC-7 AUROC, and **0/500** CUDA flips.
- **Depth nulls, CCC & shuffles:** Holds **0/90** count & binary depth nulls, **0/40** co-expression nulls, **0/9** `log1p` slides, **0/64** detached role-swaps (0.0% max), **0/48** N >= 10k & **0/24** `osmFISH` shuffles, **0/15** 5-seed flips, **10/10** discs (1k–70k = 1), **0/5** 3D/2D scaled CCC nulls, and **5/5** constitutive-R recall.
- **Speed, RAM & megascale (8-thread matched CPU):** Holds all 42/42 real tissues **< 1.09 GiB** (geomean **6.99 s** / **577 MiB**, max **1111 MiB**, Modal L4 Open-15 **227.7 s**). Megascale stays bit-exact (`bin01_6k` **7.16 s**, 300k **38.02 s**, 1M **125.97 s**, 2M **339.64 s**).
- **Open constants (8 conservative targets — `w_het` retired from 9 -> 8):** Bounded normal LR `w_het`, bilateral `_capture`, oscillatory dispersion, hybrid `like_cells`, and DESeq + Spike-and-Slab BIC add **zero** new statistical cliffs; note `geometry.py` extends its 2.2 void-cut factor to local 1-NN `2.2 * min(h_loc)` (ARI-sensitive across 0.5x..2x on irregular slides).

<details>
<summary><b>Code-Verified Open Constants & Scaling Reference (v0.22.0, 8 Open Targets)</b></summary>

- **Retired in v0.22.0 (9 -> 8):** Replaced global `w_het` gate (0.01) & exponents (2, 4) with bounded per-domain normal LR `1 - (1 - s_k)^(n_k / 2)` (`s_k = min(Var_k(R_res), Var_k(R)) / max(Var(R), Var_k(R), 1e-6)`) and BMA energy-squared weights (`ccc.py`). Zero new statistical cliffs added.
- **Carried CCC (`ccc.py`, 1 open):** `w_lo` (`ccc.py:1969`, Laplace weight 1.0, flat <3% across 0.5x..2x).
- **Domains (`domains.py`, 2 open):** `alpha_g` cap 2.0 (`domains.py:728`); `PROGRAMS = 24` (`domains.py:237`). *(Swept flat: `bio_floor = 0.04` [`domains.py:1434`], 0.00000 delta.)*
- **Consensus (`consensus.py`, 3 open, unchanged from v0.17.0):** `FINEST, WIDE = 4, 8` (`consensus.py:31`, auto-K sensitive across 2..16); `FINER` span 1.5 (`consensus.py:32`); `RIDGE = 0.2` (`consensus.py:35`). *(Swept flat: `ROUNDS = 1..128`, `sweeps = 5`.)*
- **Auto-K resolution (`resolution.py`, 2 open):** `WITHIN = 0.25` (`resolution.py:35`, derived 1/4 slope-halving ratio); `FOREST` leaf range 32–64 (`resolution.py:38`). *(Swept flat: `MAX_TWINS = 64` [`resolution.py:36`].)*
- **Geometry note (`geometry.py`):** Adaptive void pruning extends the existing 2.2 factor (`2.2 * min(h_loc)`) to preserve diffuse regions; 0.5x..2x sweeps vary ARI on irregular slides (`sdm_starmap_bz9` 0.671..0.529, `dlpfc_151669` aK 0.434..0.332) while keeping diffuse isolation at 0.0%.
- **Fine, registration & second-moment modules (`fine.py`, `registration.py`, `moments.py`, 0 open):** Contact pull derived from likelihood (`_Contacts.likely_pull`); boundary assignment derived from exact Epanechnikov covariance + Bayesian edge odds + Jeffreys multinomial transport; state rank derived spectrally. *(Flat/infra: `SEEDS = 32` [`fine.py:35`], `self.n // 16` [`fine.py:232`].)*
- **Scan & fine reference constants:** Hidden-niche scan (`scan.py`): `BLOCK = 1024`, `CUT = 4.0`, `MOST = 16`, self-weight cut-off 0.5, place cap 512. Fine (`fine.py`): `SHUFFLES = 8`, `WITNESSES = 5_000`.
- **Gene test constants (`svg.py`, `focal.py`, `tilenull.py`):** 4 walk steps, 2 & 8 focal steps, 64 top groups, 4th-largest cap, 2-SE unit, n^(1/4) depth/log-scale classes, 0.5 self-weight, 24 freqs.
- **Multi-section (`sections.py`) & solvers:** `WIDTH = 1.6` (`:27`), `CUT = 3.5` (`:28`), `DIRECTIONS = 24` (`:29`), `RANK = 64` (`:30`), `MAX_WINDOWS = 2048` (`:31`), `MAX_TOTAL = 16384` (`:32`); Marchenko-Pastur overlapping-window edge + pairwise DESeq-anchored Spike-and-Slab vs `_Mixed` BIC. Exact LU for N <= 10k (2D) / 3k (3D); canonical XOR AMG; ref-counted BLAS locking (`solver.py`).

</details>

---

## Changelog & Citation

See [CHANGELOG.md](CHANGELOG.md) for the full release history. If you use SOLSTICE, please cite `CITATION.cff`:

```bibtex
@software{tarashansky2026solstice,
  author = {Tarashansky, Alexander},
  title = {SOLSTICE: Spatial Operator Learning for Signaling, Tissue Interfaces, and Cellular Ecosystems},
  year = {2026},
  publisher = {OpenEvidence},
  url = {https://github.com/openevidence/solstice}
}
```

## License

MIT License — see [LICENSE](LICENSE).
