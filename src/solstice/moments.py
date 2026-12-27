"""
How genes vary together: programs of second order.

A neighbourhood is a distribution of cells. Two of them with means m and covariances S differ by dm' S^-1 dm + 1/2 tr (S^-1 dS)^2 (the information of Fisher):
in what their cells are on average, and in how they vary about it. So not only expression is averaged over the contacts but also the products of the leading
states of the cells, both in units of the spread of single cells. Where the same means come from other kinds of cells, or from genes that keep other company,
the averages of the products differ.

The products are moments about the mean of the tissue, not of the place: a place on both sides of a border then lies between its two domains, as it does in the
means, and a border is no domain. Shallow cells vary in another way than deep ones; what the depth of a cell makes of a product is taken away.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .solver import blocks_of, share_out

class Products:
    """The products u_a u_b (a <= b) of the states of a cell, each with mean 0 and, among cells whose states have nothing to do with each other, spread 1."""

    def __init__(self, Y: np.ndarray, depth: np.ndarray, seen: np.ndarray | None = None):
        """Y: the cells (rows) on the leading principal components of all cells; seen: the cells that everything is learned from (all)."""
        ix = np.arange(len(Y)) if seen is None else np.flatnonzero(seen)
        self.centre, self.spread = Y[ix].mean(axis=0), np.maximum(Y[ix].std(axis=0), 1e-300)
        self.typical = 1.0
        self.typical = float(np.median(self._far(Y[ix])))
        self.pairs = np.triu_indices(Y.shape[1])
        self.learn_depth(Y, depth, ix)

    def __len__(self) -> int:
        return len(self.pairs[0])

    def _far(self, Y: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", (Y - self.centre) / self.spread, (Y - self.centre) / self.spread)

    def learn_depth(self, Y: np.ndarray, depth: np.ndarray, ix: np.ndarray) -> None:
        """What cells of like depth have on average: as many classes of depth as there are cells in each."""
        self.edges = np.unique(np.sort(depth[ix])[:: max(1, int(np.sqrt(len(ix))))])
        self.level = np.zeros((len(self.edges), len(self)))
        of = self._class(depth[ix])
        sums = sum(share_out(lambda b: sp.csr_matrix((np.ones(len(of[b])), (of[b], np.arange(len(of[b])))), shape=(len(self.edges), len(of[b]))) @ self.of(Y[ix[b]], depth[ix[b]]), blocks_of(len(ix))))
        self.level = sums / np.maximum(np.bincount(of, minlength=len(self.edges)), 1)[:, None]

    def _class(self, depth: np.ndarray) -> np.ndarray:
        return np.maximum(np.searchsorted(self.edges, depth, side="right") - 1, 0)

    def of(self, Y: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """All products of some cells. No cell is farther out than root 2 times the typical one, so that single odd cells do not make a program."""
        u = (Y - self.centre) / self.spread
        u = u * np.sqrt(2.0 * self.typical / np.maximum(np.einsum("ij,ij->i", u, u) + self.typical, 1e-300))[:, None]
        a, b = self.pairs
        return u[:, a] * u[:, b] * np.where(a == b, np.sqrt(0.5), 1.0) - self.level[self._class(depth)]

    def of_averages(self, Y: np.ndarray) -> np.ndarray:
        """The products of averages of cells: what the products of cells would be on average if cells differed only in their means."""
        u, (a, b) = (Y - self.centre) / self.spread, self.pairs
        return u[:, a] * u[:, b] * np.where(a == b, np.sqrt(0.5), 1.0)

    def on(self, Y: np.ndarray, depth: np.ndarray, M: np.ndarray) -> np.ndarray:
        """The cells on programs M of products (columns)."""
        return np.concatenate(share_out(lambda b: self.of(Y[b], depth[b]) @ M, blocks_of(len(Y))))

    def from_cells(self, Y: np.ndarray, depth: np.ndarray, A: np.ndarray) -> np.ndarray:
        """The programs that the scores A of the cells make: the sum of their products, each times its scores."""
        return sum(share_out(lambda b: self.of(Y[b], depth[b]).T @ A[b], blocks_of(len(Y))))
