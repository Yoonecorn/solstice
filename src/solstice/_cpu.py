"""Ordered matrix operations. A compiler is optional; NumPy and SciPy define the contract.

A band is a collection of contiguous slices of the same sorted CSR, not
another sparse representation. Both directions use the original row order.
Only disjoint output regions are written concurrently. A transposed product
still visits repeated and reordered observations in the order requested.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import linkage as _linkage

try:
    from . import _ordered as native
except ImportError:
    native = None


_INDEX_LIMIT = np.iinfo(np.int32).max
_REAL = (np.dtype('float32'), np.dtype('float64'))


_IDX_DTYPES = (np.dtype("int32"), np.dtype("int64"))


def _csr32(A):
    return (native is not None and A.format == "csr" and min(A.shape) > 0
            and max(A.shape) < _INDEX_LIMIT and A.nnz < _INDEX_LIMIT
            and A.indices.dtype == A.indptr.dtype == np.int32
            and len(A.data) == len(A.indices) == A.nnz)


def _csr_native(A):
    if (native is None or A.format != "csr" or min(A.shape) <= 0
            or max(A.shape) >= _INDEX_LIMIT
            or A.indptr.dtype not in _IDX_DTYPES or A.indices.dtype not in _IDX_DTYPES
            or len(A.data) != A.nnz or len(A.indices) != A.nnz):
        return False
    if A.indptr.dtype == np.int32 and A.nnz >= _INDEX_LIMIT:
        return False
    return True


def _as_native_csr(A):
    """Ensure CSR indptr/indices match one of our 3 native C++17 index pairs: (i32,i32), (i64,i32), (i64,i64)."""
    if A.indptr.dtype == np.int32 and A.indices.dtype == np.int64:
        return sp.csr_matrix((A.data, A.indices, A.indptr.astype(np.int64)), shape=A.shape, copy=False)
    return A


class Bands:
    """A lazy index for repeated products with one immutable CSR matrix (native C++17 for int32 and int64 CSR)."""

    def __init__(self, A, team):
        self.A = A
        n, g = A.shape
        self._index = None
        if _csr_native(A) and A.has_canonical_format and A.dtype == np.float64:
            A_use = _as_native_csr(A)
            # 1024 rows of a 32-column right operand occupy 256 KiB.
            # Spend at most one extra cut per nonzero for a very sparse A.
            bands = min(max(team, -(-g // 1024)), max(1, A_use.nnz // n))
            w_band = -(-g // bands)
            if A_use.indptr.dtype == np.int32 and A_use.indices.dtype == np.int32:
                self._index = native.Bands(A_use, w_band, team)
            elif A_use.indices.dtype == np.int32 and hasattr(native, "Bands64_32"):
                self._index = native.Bands64_32(A_use, w_band, team)
            elif hasattr(native, "Bands64"):
                self._index = native.Bands64(A_use, w_band, team)
        self.rows = np.arange(n, dtype=np.int32 if self._index is not None else np.intp)

    def variation(self, inv, W, team):
        if self._index is None or not _csr_native(W) or W.dtype != np.float64:
            return None
        W = _as_native_csr(W)
        d = np.asarray(W.sum(axis=1)).ravel()
        diagonal, cross = self._index.variation(W, inv, d, team)
        return np.maximum(0., diagonal - cross)

    def indices(self, rows):
        if rows is None:
            return self.rows
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in 'iu':
            raise IndexError("expected a vector of row numbers")
        if np.any(rows < 0) or np.any(rows >= len(self.rows)):
            raise IndexError("row outside matrix")
        return np.ascontiguousarray(rows, dtype=self.rows.dtype)

    def product(self, B, rows=None, transpose=False, team=1):
        if self._index is not None:
            return self._index.product(self.indices(rows), np.asarray(B, dtype=np.float64), transpose, team)
        A = self.A if rows is None else self.A[self.indices(rows)]
        if transpose or team <= 1 or A.shape[0] < 4096:
            return (A.T if transpose else A) @ B
        from .solver import blocks_of, share_out
        step = max(1, min(65536, A.shape[0] * (2 ** 19) // max(A.nnz, 1)))
        panels = blocks_of(A.shape[0], step)
        if len(panels) <= 1:
            return A @ B
        def _slice(b):
            lo, hi = A.indptr[b.start], A.indptr[b.stop]
            return sp.csr_matrix((A.data[lo:hi], A.indices[lo:hi], A.indptr[b.start:b.stop + 1] - lo), shape=(b.stop - b.start, A.shape[1])) @ B
        return np.concatenate(share_out(_slice, panels, team))

    def tile(self, a, b, rows=None):
        if self._index is not None:
            return self._index.tile(self.indices(rows), a, b)
        A = self.A if rows is None else self.A[self.indices(rows)]
        return A[:, a:b].toarray(order="C")


def forms(X, G):
    """Y = G X, Z = (G G) X. Return per-column sums of X², XY, Y² and YZ.

    Preserve the order of G @ G, including unsorted column indices. The
    native kernel computes Y and the entries of Z needed for YZ one row at
    a time. X and G remain immutable until all blocks have been processed.
    """
    fast = None
    if _csr_native(X) and _csr_native(G) and G.dtype == np.float64 and X.dtype in _REAL and X.has_canonical_format:
        X_u, G_u = _as_native_csr(X), _as_native_csr(G)
        is32 = X_u.dtype == np.float32
        if X_u.indptr.dtype == np.int32 and G_u.indptr.dtype == np.int32:
            fast = (native.Forms32 if is32 else native.Forms64)(X_u, G_u)
        elif X_u.indices.dtype == np.int32 and G_u.indptr.dtype == np.int32 and hasattr(native, "Forms64_64_32"):
            fast = (native.Forms32_64_32 if is32 else native.Forms64_64_32)(X_u, G_u)
        elif G_u.indptr.dtype == np.int32 and hasattr(native, "Forms64_64_g32"):
            fast = (native.Forms32_64_g32 if is32 else native.Forms64_64_g32)(X_u, G_u)
        elif hasattr(native, "Forms64_64"):
            if X_u.indices.dtype == np.int32:
                X_u = sp.csr_matrix((X_u.data, X_u.indices.astype(np.int64), X_u.indptr.astype(np.int64)), shape=X_u.shape, copy=False)
            if G_u.indices.dtype == np.int32 or G_u.indptr.dtype == np.int32:
                G_u = sp.csr_matrix((G_u.data, G_u.indices.astype(np.int64), G_u.indptr.astype(np.int64)), shape=G_u.shape, copy=False)
            fast = (native.Forms32_64 if is32 else native.Forms64_64)(X_u, G_u)

    def evaluate(span):
        lo, hi = span
        W = G[lo:hi]
        P = W @ G
        if fast is not None and _csr_native(P):
            return fast.sum(lo, _as_native_csr(P))
        A, B, C = X[lo:hi], W @ X, P @ X
        return (np.bincount(A.indices, weights=A.data.astype(float) ** 2, minlength=X.shape[1]),
                np.asarray(A.multiply(B).sum(axis=0), dtype=float).ravel(),
                np.bincount(B.indices, weights=B.data.astype(float) ** 2, minlength=X.shape[1]),
                np.asarray(B.multiply(C).sum(axis=0), dtype=float).ravel())

    return evaluate


def walk(P, F, times, team):
    """Fast graph power (int32 or int64 CSR), or None when SciPy must perform the products."""
    if not _csr_native(P) or F.dtype not in _REAL or not 0 < times < _INDEX_LIMIT:
        return None
    P = _as_native_csr(P)
    if P.dtype != F.dtype:
        P = sp.csr_matrix((P.data.astype(F.dtype), P.indices, P.indptr), shape=P.shape, copy=False)
    is32 = F.dtype == np.float32
    if P.indptr.dtype == np.int32 and P.indices.dtype == np.int32:
        fn = native.walk32 if is32 else native.walk64
    elif P.indices.dtype == np.int32 and hasattr(native, "walk64_64_32"):
        fn = native.walk32_64_32 if is32 else native.walk64_64_32
    elif hasattr(native, "walk64_64"):
        fn = native.walk32_64 if is32 else native.walk64_64
    else:
        return None
    out = fn(P, F, times, team)
    # Following operations reduce along contiguous axes in a different order.
    if not F.flags.c_contiguous:
        result = np.empty_like(F)
        result[...] = out
        return result
    return out


def linkage(X, method):
    if native is not None and method == "ward" and X.ndim == 2 and len(X) > 1 and X.shape[1] and np.isfinite(X).all():
        return native.ward(np.asarray(X, dtype=float))
    return _linkage(X, method=method)


def nearest(X, C, turns, drop, tolerance):
    """Return labels and centres only when every comparison is unambiguous.

    On a tie (including a possible floating-point tie) the caller replays the
    original NumPy operations from the original, unchanged centres.
    """
    if native is not None and X.dtype == C.dtype == np.float64 and len(X) and X.shape[1]:
        return native.assign(X, C, turns, drop, tolerance)
    return None


def posterior(L, old=None, beta=0.0):
    """Update all row probabilities. NumPy evaluates exp on both paths."""
    if native is None or not L.flags.c_contiguous or L.dtype not in _REAL:
        Z = L if old is None else L + beta * old
        Z = np.exp(Z - Z.max(axis=1, keepdims=True))
        Z = Z / Z.sum(axis=1, keepdims=True)
        return Z, 0. if old is None else float(np.abs(Z - old).max())
    Z = L.copy()
    op = native.centre32 if L.dtype == np.float32 else native.centre64
    op(Z, old, beta, False)
    np.exp(Z, out=Z)
    return Z, op(Z, old, beta, True)


def scan(W, permutations, spread, cut):
    """Sum local excesses for each assignment using a shared set of edge indices."""
    scales = np.asarray(spread, dtype=np.float32)
    fast = _csr32(W) and W.dtype == np.float32
    if fast:
        indices = np.stack([p[W.indices] for p in permutations]).astype(np.int32)

    def add(D, noise, out):
        if fast:
            out += native.patches(W.indptr, W.data, indices, D, noise, scales, cut)
        else:
            for t, p in zip(out, permutations):
                E = D[p]
                Y = W @ E
                Y2 = W @ (E * E)
                var = np.maximum(Y2 - Y * Y, noise) * scales[:, None]
                t += np.sum(np.maximum(Y * Y / np.maximum(var, 1e-30) - cut, 0.), axis=1, dtype=float)

    return add


def potts_groups(L: np.ndarray, votes_f32: sp.csr_matrix, beta: float, sweeps: int, team: int) -> np.ndarray:
    """0-ULP multi-threaded Potts posterior sweeps avoiding 6-thread memory multiplication and t.blocks copies."""
    if native is None or not L.flags.c_contiguous or L.dtype != np.float32 or not _csr32(votes_f32) or votes_f32.dtype != np.float32:
        return None
    R = L.copy()
    native.centre32(R, None, np.float32(0.0), False)
    np.exp(R, out=R)
    native.centre32(R, None, np.float32(0.0), True)
    if sweeps > 0 and votes_f32.nnz > 0:
        Z = np.empty_like(R)
        b32 = np.float32(beta)
        for _ in range(sweeps):
            native.potts_logits32(votes_f32, L, R, Z, b32, team)
            np.exp(Z, out=Z)
            native.centre32(Z, None, np.float32(0.0), True)
            R, Z = Z, R
    return R.argmax(axis=1).astype(np.min_scalar_type(R.shape[1] - 1))
