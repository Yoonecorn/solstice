"""Ligand-receptor lists in the symbols of each species, and which cell types bear a pair where they touch."""
from __future__ import annotations

import numpy as np
import pytest

import solstice
from solstice import get_lr_resource


def _genes(pairs) -> set[str]:
    return {gene for pair in pairs for entity in pair for gene in entity.split("_")}


def test_mouse_pairs_are_written_in_mouse_symbols():
    human, mouse = get_lr_resource("human"), get_lr_resource("mouse")
    assert len(set(human)) == len(human) and len(set(mouse)) == len(mouse)
    assert "CD45" not in _genes(human) and ("LGALS9", "PTPRC") in human
    for pair in (
        ("Il6", "Il6ra_Il6st"), ("Il4", "Il4ra_Il2rg"), ("Il11", "Il11ra1_Il6st"), ("Kitl", "Kit"), ("Flt3l", "Flt3"), ("Fasl", "Fas"), ("Icosl", "Icos"), ("Ccl21a", "Ccr7"),
        ("Ccl27a", "Ccr10"), ("Agt", "Agtr1a"), ("Ins1", "Insr"), ("Ins2", "Insr"), ("Fgf15", "Fgfr4"), ("Hc", "C5ar1"), ("Serpina1a", "Lrp1"), ("Cd24a", "Siglecg"),
        ("H2-K1", "Cd8b1"), ("Lgals9", "Ptprc"), ("Tnfsf10", "Tnfrsf10b"), ("H2-Ea", "Cd4"), ("H2-Eb1", "Cd4"), ("Ifnl2", "Ifnlr1_Il10rb"),
    ):
        assert pair in mouse, pair
    absent = {"Cxcl8", "Cd58", "Ccl13", "Ccl18", "Xcl2", "Micb", "Mica", "Ncr3", "Lilra4", "Lilrb1", "Il6r", "Il4r", "Kitlg", "Flt3lg", "Faslg", "Icoslg", "Fgf19", "Ins", "C5", "Cd45", "Serpina1"}
    assert not absent & _genes(mouse)


@pytest.mark.parametrize("kind", ["slope", "patch", "sizes"])
@pytest.mark.parametrize("logarithmic", [False, True])
def test_cell_types_are_not_said_to_signal_because_they_are_deep(kind, logarithmic):
    """Genes that all cells express alike, five times as many counts on one side, or in one patch, or in one cell type: ligand and receptor go up together, and it means nothing."""
    from solstice.signaling import _by_cell_type_table

    rng = np.random.default_rng(5)
    c = rng.uniform(0.0, 55.0, (3000, 2))
    size = rng.integers(0, 4, len(c))
    depth = {"slope": 100.0 * (1.0 + 4.0 * c[:, 0] / 55.0), "patch": np.where(np.hypot(*(c - 27.0).T) < 12.0, 500.0, 100.0), "sizes": 60.0 * np.array([0.5, 1.0, 2.0, 3.0])[size]}[kind]
    X = rng.poisson(depth[:, None] * rng.dirichlet(np.full(80, 0.7))).astype(float)
    if logarithmic:
        X = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
    domains = (c[:, 0] > 27.0).astype(int) + 2 * (c[:, 1] > 27.0)
    pairs = [((a,), (b,), None, f"{a}_{b}", str(a), str(b)) for a, b in [rng.choice(80, 2, replace=False) for _ in range(80)] + [(g, g) for g in range(8)]]
    dec = solstice.SpatialComplex(c, device="cpu")
    for types in (domains, size):
        table = _by_cell_type_table(dec, solstice.signaling.sp.csc_matrix(X), np.arange(80), pairs, types)
        assert (table["q_val"] < 0.05).mean() <= 0.01 and (table["p_val"] < 0.05).mean() < 0.09


def test_a_pair_borne_by_two_cell_types_is_found_on_a_slope_of_depth():
    rng = np.random.default_rng(6)
    c = rng.uniform(0.0, 50.0, (2500, 2))
    types = rng.integers(0, 4, len(c))
    rate = 100.0 * (1.0 + 4.0 * c[:, :1] / 50.0) * np.tile(rng.dirichlet(np.full(60, 1.0)), (len(c), 1))
    rate[types == 0, 0] *= 2.0
    rate[types == 1, 1] *= 2.0
    table = solstice.find_signaling(solstice.SpatialComplex(c, device="cpu"), rng.poisson(rate).astype(float), types, lr_pairs=[(0, 1), (2, 3)]).by_cell_type
    row = table[(table["source"] == "0") & (table["target"] == "1") & (table["ligand"].astype(str) == "0")]
    assert float(row["q_val"].iloc[0]) < 1e-3 and table.loc[table["ligand"].astype(str) == "2", "q_val"].min() > 0.05
