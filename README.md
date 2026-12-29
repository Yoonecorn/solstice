# SOLSTICE

**Zero-tuning spatial transcriptomics for tissue domains, spatial genes, and cell-cell signaling.**

SOLSTICE finds spatial tissue regions, spatially variable genes, and cell-cell signaling interactions across 2D, 3D, serial-section 3D, and multi-sample cohorts on CPU or CUDA GPU, with no dataset-specific tuning knobs.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE overview video (4:33; [full 1080p60 MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

## Benchmarks

![SOLSTICE v0.23.0 benchmarks across 15 real slides, scaling, and controls](figures/fig_benchmarks.png)

- **Highest domain accuracy across real slides:** SOLSTICE reaches a median ARI of **0.67** when given the domain count and **0.60** when inferring it automatically across 15 public human cortex and mouse imaging slides, outperforming STAGATE, BANKSY, GraphST, BayesSpace, SpaGCN, and Scanpy + Leiden.
- **Fast on CPU and scales to millions of cells:** Real slides finish in a geometric mean of **7.3 seconds** and **0.57 GiB** of memory on 8 CPU threads, and a 2-million-cell, 5,000-gene tissue completes in **5.6 minutes** using **14 GiB** of RAM.
- **Strict false-discovery control and invariance:** Zero false calls across 480 adversarial null, depth-gradient, mixed cell-size, and geometric invariance checks (with 1 false split in 100 correlated random-noise controls), alongside **0.941** cortical layer marker AUROC across human DLPFC slides.

## Tissue Maps & Non-Convex Geometry

![SOLSTICE tissue domains, non-convex lumen diffusion, and breast cancer tumor microenvironment](figures/fig1_domains_and_tme.png)

SOLSTICE models transport directly on the cellular tissue mesh rather than straight-line Euclidean disks, keeping molecular diffusion from leaking across empty lumens, cavities, or anatomical fissures while transferring fitted domains to unseen slides without retraining.

## Install

```bash
pip install solstice-spatial              # CPU with prebuilt C++17 wheels (Python 3.10–3.14)
pip install "solstice-spatial[anndata]"   # optional AnnData / Scanpy integration
pip install "solstice-spatial[gpu]"       # optional PyTorch CUDA acceleration
```

## Quickstart

```python
import solstice

# Fit domains, infer K automatically, and score spatial genes directly from AnnData
model = solstice.SOLSTICE(device="auto")
adata = model.fit_anndata(
    adata,
    spatial_key="spatial",
    find_svgs=True,
)
domains = adata.obs["solstice_domain"]

# Transfer the fitted model to an unseen slide without retraining
unseen = model.transform_anndata(unseen_adata, spatial_key="spatial")

# Or pass a .pbx spatial file or HTTPS URL directly (zero extra dependencies)
domains = model.fit("tissue.pbx")
svgs = solstice.find_svgs("tissue.pbx")
```

For raw NumPy arrays and SciPy sparse matrices, pass `(X, coords)` directly to `model.fit(X, coords)`, `model.transform(X_new, coords_new)`, `model.find_svgs(X, coords)`, and `model.find_signaling(X, coords, lr_pairs)`.

## How It Works

SOLSTICE builds an intrinsic coordinate frame and cellular neighborhood graph from the tissue geometry, so rotating, mirroring, rescaling, or reordering cells does not change the result. It separates local cell-state variation from sequencing depth and spatial scale using Discrete Exterior Calculus diffusion operators, merges multi-scale neighborhood partitions into coherent tissue domains while automatically choosing the number of regions, and calibrates spatial gene and signaling p-values against matched null distributions directly on the tissue mesh.

## Limitations & Tradeoffs

- **Correlated random noise:** On pure correlated Gaussian noise with no spatial domains, automatic domain-count selection produces roughly 1 false split per 100 runs.
- **Large multi-million-cell RAM:** Fitting 2 million cells across 5,000 genes stays under 15 GiB of CPU memory, while smaller real slides stay around 0.6–1.1 GiB.
- **Zero user tuning knobs:** Eight internal mathematical constants remain documented in source (see [CHANGELOG.md](CHANGELOG.md) for the full audit history and earlier release benchmarks).

## Citation & License

Full release notes and archived benchmark tables live in [CHANGELOG.md](CHANGELOG.md). Released under the [MIT License](LICENSE).

```bibtex
@software{tarashansky2026solstice,
  author = {Tarashansky, Alexander},
  title = {SOLSTICE: Spatial Operator Learning for Signaling, Tissue Interfaces, and Cellular Ecosystems},
  year = {2026},
  publisher = {OpenEvidence},
  url = {https://github.com/openevidence/solstice}
}
```
