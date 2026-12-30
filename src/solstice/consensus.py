"""
Domains as what many maps of the tissue agree on.

How wide to smooth and how finely to cut a tissue cannot be read off the data: many cuts are almost equally good, and which of them is best changes with
the noise. So none is chosen. Every cell is averaged with its contacts again and again, and after 1, 2, 4, ... 128 rounds the field is cut into six numbers
of groups between K / 1.5 and 1.5 K. Two cells belong together as far as these maps put them into one group: average linkage over this agreement gives a
tree, and its K branches are the domains.

The maps of a scale have as much to say as its field tells about cells it was not made of: the squared correlation between the averages over one half of the
cells and the values of the other half. Where structure is finer than a scale, nothing is left of it; where a scale hardly averages, noise is.

Programs do not count alike. What makes a domain changes across its borders, that is, along the one direction in which the tissue around a place changes.
With J the gradient of the programs at a place and T the mean of JJ' around it, B = sum J'J is how much every program changes at all, and
A = sum J'(d T / tr T - 1)J how much more it does so in the direction of its surroundings. The programs are weighted by 1 + B^-1 A: a program counts d
times the share of its changes that go the way of the tissue (d: dimensions).

A map is a mixture of groups with one common covariance. Its parameters are learned from at most PLACES cells, evenly spread over the tissue: the field is
smooth, so more of them say the same. Then all cells, those of the fit and later ones alike, are given to groups by one function, with the votes of their
contacts.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import squareform
from ._cpu import linkage, native, nearest, posterior

from .solver import again, blocks_of, share_out

ROUNDS = (1, 2, 4, 8, 16, 32, 64, 128)
FINEST, WIDE = 4, 8
FINER = tuple(1.5 ** (x / 5.0) for x in (-5, -3, -1, 1, 3, 5))
PLACES = 16_384
MARKS = 1_500
RIDGE = 0.2


def _evenly(n: int, most: int, shift: float = 0.0) -> np.ndarray:
    """At most so many of n places, evenly spread; shift: by which part of their distance they are moved on."""
    m = min(n, most)
    return np.unique(((np.arange(m) + shift) * n / m).astype(np.int64) % n)


def _softmax(L: np.ndarray) -> np.ndarray:
    return posterior(L)[0]


class Neighbourhood:
    """The contacts of the cells, whatever their weights."""

    def __init__(self, contacts: sp.spmatrix, coords: np.ndarray):
        self.n, self.coords = len(coords), coords
        A = abs(sp.csr_matrix(contacts, dtype=np.float64))
        A = sp.csr_matrix((A + A.T) > 0, dtype=np.float64)
        A = sp.csr_matrix(A - sp.diags(A.diagonal()))
        A.eliminate_zeros()
        A.sort_indices()
        if max(A.shape) < 2**31 and A.nnz < 2**31:
            if A.indices.dtype != np.int32:
                A.indices = A.indices.astype(np.int32)
            if A.indptr.dtype != np.int32:
                A.indptr = A.indptr.astype(np.int32)
        degree = np.diff(A.indptr)
        self.contacts = A
        inv_deg = 1.0 / np.maximum(degree, 1.0)
        v_data = np.repeat(inv_deg, degree) * A.data
        self.votes = sp.csr_matrix((v_data, A.indices, A.indptr), shape=A.shape, copy=False)
        self.votes_f32 = sp.csr_matrix((v_data.astype(np.float32), A.indices, A.indptr), shape=A.shape, copy=False)
        self.mean = (sp.diags(1.0 / (degree + 1.0)) @ (A + sp.identity(self.n, format="csr"))).tocsr()
        self.mean.sort_indices()
        if max(self.mean.shape) < 2**31 and self.mean.nnz < 2**31:
            if self.mean.indices.dtype != np.int32:
                self.mean.indices = self.mean.indices.astype(np.int32)
            if self.mean.indptr.dtype != np.int32:
                self.mean.indptr = self.mean.indptr.astype(np.int32)
        self._blocks_cache = None
        self._slopes = None
        self._adjoint = None

    @property
    def blocks(self):
        if self._blocks_cache is None:
            self._blocks_cache = [(b, self.votes[b].astype(np.float32)) for b in blocks_of(self.n)]
        return self._blocks_cache

    def smooth(self, F: np.ndarray, times: int) -> np.ndarray:
        """Means over the contacts, so many times."""
        return again(self.mean, F, times) if times and self.contacts.nnz else F

    def spread(self, F: np.ndarray, times: int) -> np.ndarray:
        """The transpose of smooth()."""
        if not times or not self.contacts.nnz:
            return F
        if self._adjoint is None:
            self._adjoint = self.mean.T.tocsr()
        return again(self._adjoint, F, times)

    def rounds(self, Z: np.ndarray, weight: np.ndarray | None, after: tuple[int, ...]):
        """Weighted means of the columns of Z over the contacts, after so many rounds of averaging (one array for each), in single precision."""
        w = np.ones((self.n, 1)) if weight is None else np.asarray(weight, dtype=np.float64)[:, None]
        X, done = np.hstack([w * Z, w]).astype(np.float32), 0
        for q in after:
            X, done = self.smooth(X, q - done), q
            if self.contacts.nnz:
                view = X[:, :-1].astype(np.float64)
                view /= np.maximum(X[:, -1:], 1e-3)
                yield view
                del view
            else:
                yield Z * (w > 0.0)

    def _slope_block(self, b: slice) -> list[sp.csr_matrix]:
        lo_p, hi_p = self.contacts.indptr[b.start], self.contacts.indptr[b.stop]
        A = sp.csr_matrix(
            (self.contacts.data[lo_p:hi_p], self.contacts.indices[lo_p:hi_p], self.contacts.indptr[b.start : b.stop + 1] - lo_p),
            shape=(b.stop - b.start, self.n),
            copy=False,
        )
        d = self.coords.shape[1]
        m, i = A.shape[0], np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        u = self.coords[A.indices] - self.coords[b][i]
        far = np.sqrt(np.einsum("ij,ij->i", u, u))
        per = np.where(far > 0.0, 1.0 / np.where(far > 0.0, far, 1.0), 0.0)
        u = u * per[:, None]
        S = np.stack([np.bincount(i, u[:, p] * u[:, q], m) for p in range(d) for q in range(d)], axis=1).reshape(m, d, d)
        S += (1e-3 * np.trace(S, axis1=1, axis2=2) / d + 1e-9)[:, None, None] * np.eye(d)
        c = np.einsum("nab,nb->na", np.linalg.inv(S)[i], u) * per[:, None]
        own = sp.csr_matrix((np.ones(m), np.arange(b.start, b.stop), np.arange(m + 1)), shape=A.shape)
        return [sp.csr_matrix((c[:, a], A.indices, A.indptr), shape=A.shape) - sp.diags(np.bincount(i, c[:, a], m)) @ own for a in range(d)]

    def slopes(self) -> list[list[sp.csr_matrix]]:
        """Least-squares gradient of a field, every contact counting alike: for every block of cells one matrix for each dimension."""
        if self._slopes is None:
            if self.n > 50_000:
                return [self._slope_block(b) for b in blocks_of(self.n, 16384)]
            self._slopes = share_out(self._slope_block, blocks_of(self.n))
        return self._slopes


def direction_weights(t: Neighbourhood, P: np.ndarray, times: int) -> np.ndarray:
    """1 + B^-1 A of the programs P (columns), see above; the surroundings of a place are as wide as the field is smooth."""
    d, r = t.coords.shape[1], P.shape[1]
    if d < 2 or t.contacts.nnz == 0:
        return np.eye(r)
    if t.n <= 50_000:
        slopes = t.slopes()
        T = np.concatenate(share_out(lambda G: np.stack([np.einsum("nr,nr->n", p, q) for J in [[g @ P for g in G]] for p in J for q in J], axis=1), slopes))
        T = t.smooth((T / max(float(np.mean(T[:, :: d + 1])), 1e-300)).astype(np.float32), times).astype(np.float64)
        T = d * T / np.maximum(T[:, :: d + 1].sum(axis=1), 1e-12)[:, None] - np.eye(d).ravel()

        def parts(at: tuple[slice, list[sp.csr_matrix]]) -> np.ndarray:
            b, G = at
            J = [g @ P for g in G]
            return np.stack([sum(q.T @ q for q in J), sum(J[p].T @ (T[b, d * p + q, None] * J[q]) for p in range(d) for q in range(d))])

        B, A = sum(share_out(parts, list(zip(blocks_of(t.n), slopes))))
        return np.eye(r) + np.linalg.solve(B + (1e-6 * np.trace(B) / r + 1e-300) * np.eye(r), 0.5 * (A + A.T))

    # Megascale (>50k cells): stream 16,384-row blocks without caching 360 MB _slopes CSRs or 805 MB 65k-block J arrays (0-ULP identical!):
    blks = blocks_of(t.n, 16384)
    T = np.concatenate(share_out(
        lambda b: np.stack([np.einsum("nr,nr->n", p, q) for J in [[g @ P for g in t._slope_block(b)]] for p in J for q in J], axis=1),
        blks,
    ))
    T = t.smooth((T / max(float(np.mean(T[:, :: d + 1])), 1e-300)).astype(np.float32), times).astype(np.float64)
    T = d * T / np.maximum(T[:, :: d + 1].sum(axis=1), 1e-12)[:, None] - np.eye(d).ravel()

    def parts_stream(b: slice) -> np.ndarray:
        J = [g @ P for g in t._slope_block(b)]
        return np.stack([sum(q.T @ q for q in J), sum(J[p].T @ (T[b, d * p + q, None] * J[q]) for p in range(d) for q in range(d))])

    B, A = sum(share_out(parts_stream, blks))
    return np.eye(r) + np.linalg.solve(B + (1e-6 * np.trace(B) / r + 1e-300) * np.eye(r), 0.5 * (A + A.T))


class Map:
    """One mixture: what every group adds to the logarithm of a cell's likelihood (linear in the field), and the weight of the contacts' votes."""

    def __init__(self, slope: np.ndarray, level: np.ndarray, beta: float):
        self.slope, self.level, self.beta = slope, level, beta

    def groups(self, X: np.ndarray, t: Neighbourhood, sweeps: int = 5) -> np.ndarray:
        """Group of every cell."""
        from . import _cpu
        from .solver import team
        L = np.ascontiguousarray((X @ self.slope.T + self.level), dtype=np.float32)
        fast = _cpu.potts_groups(L, t.votes_f32, float(self.beta), sweeps if t.contacts.nnz else 0, team())
        if fast is not None:
            return fast
        R, beta = _softmax(L), np.float32(self.beta)
        for _ in range(sweeps if t.contacts.nnz else 0):
            R = np.concatenate([_softmax(L[b] + beta * (V @ R)) for b, V in t.blocks])
        return R.argmax(axis=1).astype(np.min_scalar_type(R.shape[1]-1))


def _mixture(X: np.ndarray, R: np.ndarray, XX: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Slopes and levels of the mixture that fits the shares R, and what of its free energy does not depend on the groups."""
    n, r = X.shape
    m = np.maximum(R.sum(axis=0), 1e-6)
    C = (R.T @ X) / m[:, None]
    S = (XX - (C * m[:, None]).T @ C) / n
    S = (1.0 - RIDGE) * 0.5 * (S + S.T) + (RIDGE * float(np.trace(S)) / r + 1e-9) * np.eye(r)
    P = np.linalg.inv(S)
    B = C @ P
    return B, np.log(np.maximum(m / n, 1e-3 / len(m))) - 0.5 * np.einsum("ij,ij->i", B, C), 0.5 * float(np.linalg.slogdet(S)[1] + np.sum(P * XX) / n)


def _learn(X: np.ndarray, R: np.ndarray, beta: float | None, turns: int = 60) -> tuple[float, Map]:
    """Mean-field fit from the shares R, and its free energy. In a smooth field the contacts of a cell are what it is itself: its own shares stand for their votes."""
    XX = X.T @ X
    for it in range(turns):
        B, c, rest = _mixture(X, R, XX)
        L = X @ B.T + c
        if beta is None:                                      # the median advantage of the best group over the next one: votes and field weigh alike
            two = np.partition(L, -2, axis=1)[:, -2:] if L.shape[1] > 1 else np.zeros((1, 2))
            beta = float(np.median(two[:, 1] - two[:, 0]))
        R, change = posterior(L, R, beta)
        if change < 1e-2 and it >= 6:
            break
    return rest - float(np.sum(R * L) + 0.5 * beta * np.sum(R * R) - np.sum(R * np.log(np.maximum(R, 1e-300)))) / len(X), Map(B, c, beta)


def _shares(lab: np.ndarray) -> np.ndarray:
    k = int(lab.max()) + 1
    R = np.full((len(lab), k), 0.02 / max(k - 1, 1))
    R[np.arange(len(lab)), lab] = 0.98
    return R


def _means(X: np.ndarray, lab: np.ndarray) -> np.ndarray:
    k = int(lab.max()) + 1
    # One entry per input column, in order. A column scatter preserves the
    # increasing order of the cells summed at every centroid.
    at = sp.csc_matrix((np.ones(len(lab)), lab, np.arange(len(lab)+1)), shape=(k, len(lab)))
    return np.asarray(at @ X) / np.maximum(np.bincount(lab, minlength=k), 1)[:, None]


def _nearest(X: np.ndarray, C: np.ndarray, turns: int = 30) -> np.ndarray:
    """Lloyd's algorithm from the centres C; centres without cells are left out."""
    tolerance = 1e-3
    result = nearest(X, C, turns, True, tolerance)
    if result is not None:
        return result[0]
    last = None
    for _ in range(turns):
        lab = (np.einsum("ij,ij->i", C, C)[None] - 2.0 * (X @ C.T)).argmin(axis=1)
        lab = np.unique(lab, return_inverse=True)[1].ravel()
        if last is not None and np.count_nonzero(lab != last) <= tolerance * len(lab):
            break
        last, C = lab, _means(X, lab)
    return lab


def branches(tree: np.ndarray, k: int) -> np.ndarray:
    """The k branches of a tree over n points: branch of every point."""
    if native is not None:
        return native.branches(tree, int(k))
    n = len(tree) + 1
    top = np.arange(2 * n - 1)
    for i in range(n - min(k, n)):
        top[int(tree[i, 0])] = top[int(tree[i, 1])] = n + i
    for i in range(2 * n - 2, -1, -1):
        top[i] = top[top[i]]
    return np.unique(top[:n], return_inverse=True)[1].ravel()


class Consensus:
    """The maps of one tissue, and the domains they agree on."""

    def fit(self, t: Neighbourhood, Z: np.ndarray, Z_free: np.ndarray, half: np.ndarray, weight: np.ndarray | None, k: int) -> tuple[np.ndarray, sp.csr_matrix | None]:
        """
        Z: programs of the cells, unsmoothed; Z_free: the same as programs see every cell that it had no part in; half: whether a cell is in the first half of
        the cells, which are mixed everywhere; weight: how much every cell counts in a mean; k: number of domains. Returns what predict() returns.
        """
        self.k, self.scales, self.maps, self.table, self.say = min(k, t.n), [], [], None, []
        if self.k < 2:
            return self.predict(t, Z, weight)
        finer = list(dict.fromkeys(min(max(2, int(round(k * f))), t.n) for f in FINER))
        labels, weight = [], np.ones(t.n) if weight is None else weight
        if float(weight.sum()) <= 0.0:
            weight = np.ones(t.n)
        free_mu = (weight @ Z_free) / weight.sum()
        r_dim = Z.shape[1]
        # Build float32 walk states in-place without 384 MB float64 `free`, `U`, `V` allocations (-1.54 GiB at 1M cells, 0-ULP identical!):
        w_col = np.asarray(weight, dtype=np.float64)[:, None]
        Xz = np.empty((t.n, r_dim + 1), dtype=np.float32)
        Xu = np.empty((t.n, r_dim + 1), dtype=np.float32)
        Xv = np.empty((t.n, r_dim + 1), dtype=np.float32)
        for b in blocks_of(t.n):
            wb = w_col[b]
            wh = wb * half[b, None]
            wn = wb * (~half[b, None])
            fb = Z_free[b] - free_mu
            Xz[b, :r_dim] = wb * Z[b]
            Xz[b, r_dim:] = wb
            Xu[b, :r_dim] = wh * fb
            Xu[b, r_dim:] = wh
            Xv[b, :r_dim] = wn * fb
            Xv[b, r_dim:] = wn
        done = 0
        has_c = bool(t.contacts.nnz)
        for times in ROUNDS:
            step_q = times - done
            done = times
            if step_q > 0 and has_c:
                Xz = t.smooth(Xz, step_q)
            if has_c:
                F = Xz[:, :-1].astype(np.float64)
                F /= np.maximum(Xz[:, -1:], 1e-3)
            else:
                F = Z * (w_col > 0.0)
            mean = F.mean(axis=0)
            F -= mean
            size = float(np.sqrt(np.mean(np.sum(F ** 2, axis=1))))
            W = direction_weights(t, F / max(size, 1e-300), times)
            X = F @ W
            del F
            size = float(np.sqrt(np.mean(np.sum(X ** 2, axis=1))))
            if size > 0.0:
                W = W / size
                X /= size
            else:
                W = 0.0 * W
                X.fill(0.0)
            self.scales.append((mean, W))
            maps_s = self._learned(X, finer)
            self.maps.append(maps_s)
            # Run each Map across all C++ threads sequentially when native is active (-480 MB thread-pool RAM!), else share_out:
            from . import _cpu
            if _cpu.native is not None and has_c:
                labels += [m.groups(X, t) for m in maps_s]
            else:
                labels += share_out(lambda m: m.groups(X, t), maps_s)
            del X

            if step_q > 0 and has_c:
                Xu = t.smooth(Xu, step_q)
                Xv = t.smooth(Xv, step_q)
            both = size_v = all_ = 0.0
            for b in blocks_of(t.n):
                fb = Z_free[b] - free_mu
                if has_c:
                    ub = Xu[b, :-1].astype(np.float64) / np.maximum(Xu[b, -1:], 1e-3)
                    vb = Xv[b, :-1].astype(np.float64) / np.maximum(Xv[b, -1:], 1e-3)
                else:
                    ub = fb * ((w_col[b] * half[b, None]) > 0.0)
                    vb = fb * ((w_col[b] * (~half[b, None])) > 0.0)
                told_b = np.where(half[b, None], vb, ub) @ W
                cells_b = fb @ W
                wb1 = weight[b]
                both += float(wb1 @ np.einsum("ij,ij->i", told_b, cells_b))
                size_v += float(wb1 @ np.einsum("ij,ij->i", told_b, told_b))
                all_ += float(wb1 @ np.einsum("ij,ij->i", cells_b, cells_b))
            self.say.append(max(both, 0.0) ** 2 / max(size_v * all_, 1e-300))
        del Xz, Xu, Xv
        t._slopes = None
        self.say = np.array(self.say) if max(self.say) > 0.0 else np.ones(len(ROUNDS))
        self._agree(labels)
        return self._domains(t, labels)

    @staticmethod
    def _learned(X: np.ndarray, finer: list[int]) -> list[Map]:
        """For every number of groups the best of three starts: Ward trees over two sets of cells, and equal parts of the leading axis."""
        n = len(X)
        few, many = X[_evenly(n, 4096)], X[_evenly(n, PLACES)]
        marks = [X[_evenly(n, MARKS, s)] for s in (0.0, 0.5)]
        trees = share_out(lambda M: linkage(M, method="ward"), marks)
        v = np.linalg.eigh(np.cov(marks[0], rowvar=False).reshape(X.shape[1], -1))[1][:, -1]
        p = marks[0] @ (v * np.sign(v[int(np.argmax(np.abs(v)))]))
        place = np.argsort(np.argsort(p, kind="stable"), kind="stable")

        def best(k: int) -> Map:
            beta, found = None, (np.inf, None)
            for M, g in [(M, branches(tree, k)) for M, tree in zip(marks, trees)] + [(marks[0], (place * k) // len(place))]:
                free, m = _learn(few, _shares(_nearest(few, _means(M, np.unique(g, return_inverse=True)[1].ravel()))), beta)
                beta = m.beta
                if free < found[0] - 1e-9 * abs(free):
                    found = free, m
            m = found[1]
            return _learn(many, _softmax(many @ m.slope.T + m.level), beta)[1] if len(many) > len(few) else m

        return share_out(best, finer)

    def _shown(self, labels: list[np.ndarray]) -> sp.csr_matrix:
        """Which group of every map each cell is in: cells x groups of all maps, the root of what the map has to say (in all 1) or zero."""
        at = np.cumsum([0] + [len(m.level) for maps in self.maps for m in maps])
        n, q, say = len(labels[0]), len(labels), np.repeat(self.say, [len(maps) for maps in self.maps])
        dtype = np.int32 if max(at[-1], n*q) < 2**31 else np.int64
        groups = np.empty((n, q), dtype=dtype)
        for j, label in enumerate(labels):
            np.add(label, at[j], out=groups[:, j], dtype=dtype, casting="unsafe")
        return sp.csr_matrix((np.tile(np.sqrt(say / say.sum()), n), groups.ravel(), np.arange(0, n * q + 1, q, dtype=dtype)), shape=(n, at[-1]))

    def _agree(self, labels: list[np.ndarray]) -> None:
        """The k branches of the tree over the agreement of the maps, each as the mean of its cells in _shown()."""
        marks = _evenly(len(labels[0]), 2500)
        M = self._shown([x[marks] for x in labels]).toarray()
        distance = M @ M.T
        np.subtract(1.0, distance, out=distance)
        np.maximum(distance, 0., out=distance)
        short = squareform(distance, checks=False)
        del distance
        tree = linkage(short, method="average")
        most = len(np.unique(M, axis=0))
        own = np.arange(len(M))
        target_k = min(self.k, most)
        found_lso = False
        for k in range(target_k, most + 1):                        # a 1-cell singleton cannot vote for itself to steal a domain slot
            br = branches(tree, k)
            cnt = np.bincount(br, minlength=k)
            table = _means(M, br)
            sim = M @ table.T
            sim[own, br] = np.where(cnt[br] > 1, sim[own, br], -np.inf)
            valid = np.any(np.isfinite(sim), axis=1)
            size = np.bincount(sim[valid].argmax(axis=1), minlength=k) if np.any(valid) else np.zeros(k, dtype=np.int64)
            if np.count_nonzero(size) >= target_k:
                self.table = table[np.sort(np.argsort(-size, kind="stable")[:target_k])]
                found_lso = True
                break
        if not found_lso:
            for k in range(target_k, most + 1):
                table = _means(M, branches(tree, k))
                size = np.bincount((M @ table.T).argmax(axis=1), minlength=k)
                if np.count_nonzero(size) >= target_k:
                    break
            self.table = table[np.sort(np.argsort(-size, kind="stable")[:target_k])]

    def predict(self, t: Neighbourhood, Z: np.ndarray, weight: np.ndarray | None) -> tuple[np.ndarray, sp.csr_matrix | None]:
        """For every cell of a tissue the share of the maps that keep it with the cells of each domain, and its group in every map."""
        if self.k < 2:
            return np.ones((t.n, 1)), None
        if weight is not None and float(weight.sum()) <= 0.0:
            weight = np.ones(t.n)
        labels = []
        for F, (mean, W), maps in zip(t.rounds(Z, weight, ROUNDS), self.scales, self.maps):
            X = (F - mean) @ W
            labels += share_out(lambda m: m.groups(X, t), maps)
        return self._domains(t, labels)

    def _domains(self, t: Neighbourhood, labels: list[np.ndarray]):
        # Zero-CSR block-streaming accumulation: avoids 576 MB (1M x 48) float64 CSR + 384 MB int64 reshape at megascale!
        at = np.cumsum([0] + [len(m.level) for maps in self.maps for m in maps])
        n, q = len(labels[0]), len(labels)
        say = np.repeat(self.say, [len(maps) for maps in self.maps])
        w = np.sqrt(say / say.sum())
        out = np.zeros((n, len(self.table)), dtype=np.float64)
        for j, label in enumerate(labels):
            T_j = w[j] * self.table[:, at[j] : at[j + 1]].T
            for b in range(0, n, 65536):
                sl = slice(b, min(b + 65536, n))
                out[sl] += T_j[label[sl]]
        dt = np.uint16 if int(at[-1]) < 65535 else np.int32
        groups = np.empty((n, q), dtype=dt)
        for j, label in enumerate(labels):
            np.add(label, at[j], out=groups[:, j], dtype=dt, casting="unsafe")
        return out, groups
