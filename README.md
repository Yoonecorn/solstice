# SOLSTICE

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**Zero-tuning spatial transcriptomics for tissue domains, spatial genes, and cell-cell signaling.**

SOLSTICE finds spatial tissue regions, spatially variable genes, and cell-cell signaling interactions across 2D, 3D, serial-section 3D, and multi-sample cohorts on CPU or CUDA GPU, with no dataset-specific tuning knobs.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE overview video (4:33; [full 1080p60 MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

## Benchmarks

![SOLSTICE benchmarks across 15 real slides, scaling, and controls](figures/fig_benchmarks.png)

- **Highest domain accuracy across real slides:** SOLSTICE reaches a median ARI of **0.66** when given the domain count and **0.60** when inferring it automatically across 15 public human cortex and mouse imaging slides, outperforming STAGATE, BANKSY, GraphST, BayesSpace, SpaGCN, and Scanpy + Leiden.
- **Fast on CPU and scales to millions of cells:** Real slides finish in a geometric mean of **8.1 seconds** and **0.60 GiB** of memory on 8 CPU threads, and a 2-million-cell, 5,000-gene tissue completes in **8.3 minutes** using **13 GiB** of RAM.
- **Strict false-discovery control and invariance:** Zero false calls across 480 adversarial null, depth-gradient, mixed cell-size, and geometric invariance checks (with roughly 1 false split per 100 correlated random-noise controls), alongside **0.941** cortical layer marker AUROC across human DLPFC slides.

## Cell-Cell Signaling

![SOLSTICE signaling across public tools, null tissues, planted responses, melanoma interferon, range, and runtime](figures/fig2_signaling.png)

- **Calibrated across multi-type tissues:** Comparing cells matched by kind, state, depth, surroundings, and place cuts multi-type null calls from **22–30% to 2–6%** while outperforming LIANA+ and SpatialDM on real MERFISH and Visium co-localization (**3–4%** unrelated calls vs **100%** planted detection).
- **Finds both rising and falling responses:** Detects inhibitory targets (**93%** MERFISH, **64%** Visium) and target-free responses across all genes, scaling 16 pairs on 640,000 cells in **4.2 minutes** and 16-section cohorts of 175,000 cells in **7 minutes**.

## Tissue Maps & Non-Convex Geometry

![SOLSTICE tissue domains, non-convex lumen diffusion, and breast cancer tumor microenvironment](figures/fig1_domains_and_tme.png)

SOLSTICE models transport directly on the cellular tissue mesh rather than straight-line Euclidean disks, keeping molecular diffusion from leaking across empty lumens, cavities, or anatomical fissures. The mesh is built the same way for any number of cells in two or three dimensions, and regions are counted without a preset maximum. Fitted domains transfer to unseen slides without retraining.

## Install

```bash
pip install solstice-spatial              # CPU with prebuilt C++17 wheels (Python 3.10–3.14)
pip install "solstice-spatial[anndata]"   # optional AnnData / Scanpy integration
pip install "solstice-spatial[cuda]"      # optional PyTorch CUDA acceleration
```

## Quickstart

```python
import solstice

# Fit domains, infer K automatically, and score spatial genes directly from AnnData
model = solstice.SOLSTICE(device="auto")
adata = model.fit_anndata(
    adata,
    spatial_key="spatial",
    run_svgs=True,
)
domains = adata.obs["solstice_domain"]

# Transfer the fitted model to an unseen slide (writes unseen_adata.obs["solstice_domain"])
res = model.transform_anndata(unseen_adata, spatial_key="spatial")

# Or pass a .pbx spatial file or HTTPS URL directly (zero extra dependencies)
domains = model.fit("tissue.pbx")
svgs = solstice.find_svgs("tissue.pbx")
sig = solstice.find_signaling("tissue.pbx", lr_pairs=[("LigandA", "ReceptorB")])
```

For raw NumPy arrays and SciPy sparse matrices, pass `(X, coords)` directly to `model.fit(X, coords)`, `model.transform(X_new, coords_new)`, `model.find_svgs(X, coords)`, and `model.find_signaling(X, lr_pairs)`.

## How It Works

SOLSTICE builds an intrinsic coordinate frame and cellular neighborhood graph from the tissue geometry, so rotating, mirroring, rescaling, or reordering cells does not change the result. It separates local cell-state variation from sequencing depth and spatial scale using Discrete Exterior Calculus diffusion operators, merges multi-scale neighborhood partitions into coherent tissue domains while automatically choosing the number of regions, and calibrates spatial gene and signaling p-values against matched null distributions directly on the tissue mesh.

## Limitations & Tradeoffs

- **Correlated random noise:** On pure correlated Gaussian noise with no spatial domains, automatic domain-count selection produces roughly 1 false split per 100 runs. Log-normalized data with very uneven depth, from which counts cannot be recovered, can also be split where there is nothing to find (1 of 48 structureless slides of 65,000 cells with varied inputs).
- **Narrow gaps in 3D:** Two sheets of cells that face each other across an empty gap of less than about two cell spacings are still linked.
- **Many domains take longer:** Where 12 or more domains are found, the tissue is looked at a second time in finer detail; a simulated tissue with 108 domains took about 7 times as long as when at most 32 were looked for.
- **Signaling memory, range & flipping slopes:** Large signaling runs use more memory (~21 GB at 640,000 cells), long ligand ranges compress modestly (~1.5x), and spatially flipping receptor slopes still trigger 8–19% false calls at p < 0.05.
- **Zero user tuning knobs:** Seven internal mathematical constants remain documented in source (see [CHANGELOG.md](CHANGELOG.md) for the full audit history and earlier release benchmarks).

## Citation & License

Reproduce benchmarks and all five null classes locally with `python3 benchmarks/reproduce.py --quick` (or `--all --data-dir ./data`). Full release notes and archived benchmark tables live in [CHANGELOG.md](CHANGELOG.md). Released under the [MIT License](LICENSE).

```bibtex
@software{tarashansky2026solstice,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {SOLSTICE: Unified Zero-Tuning Spatial Operator Learning for Tissue Domains, Spatially Variable Genes, and Causal Cell-Cell Signaling},
  year    = {2026},
  url     = {https://github.com/openevidence/solstice},
  note    = {Corresponding author: OpenEvidence}
}
```
