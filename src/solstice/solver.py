"""
Smoothing over the graph of the cells: u = (M + s^2 K)^-1 M f, for many columns at once.

Small systems are factorised. Large ones are solved by conjugate gradients in single precision, with a multigrid cycle over pairwise aggregates as
preconditioner. Every column stops on its own: what it becomes does not depend on the columns beside it. On the processor the cells are taken in
spatial order, and blocks of columns are shared out over the cores.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from threadpoolctl import ThreadpoolController

from . import _cpu

try:
    import torch
except ImportError:
    torch = None

ROUNDS = 300
_inside = threading.local()
_thread_cap = threading.local()
_blas_lock = threading.Lock()
_blas_depth = 0
_blas_ctx = None


def _available_cores() -> int:
    """Cores permitted to this process by OS affinity (Slurm/cgroups-aware on Linux)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                return aff
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


@contextmanager
def use_threads(n_threads: int | None):
    """Temporarily cap SOLSTICE worker threads on the calling thread."""
    if n_threads is None:
        yield
        return
    cap = int(n_threads)
    if cap < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads!r}")
    prev = getattr(_thread_cap, "limit", None)
    _thread_cap.limit = cap if prev is None else min(prev, cap)
    try:
        yield
    finally:
        if prev is None:
            delattr(_thread_cap, "limit")
        else:
            _thread_cap.limit = prev


def cores() -> int:
    """Processor cores this process may use (respecting n_threads, SOLSTICE_NUM_THREADS, OMP_NUM_THREADS, and sched_getaffinity)."""
    avail = _available_cores()
    for env_key in ("SOLSTICE_NUM_THREADS", "OMP_NUM_THREADS"):
        asked = os.environ.get(env_key, "").strip()
        if asked.isdigit() and int(asked) > 0:
            avail = min(avail, int(asked))
            break
    cap = getattr(_thread_cap, "limit", None)
    if cap is not None:
        avail = min(avail, cap)
    return max(1, avail)


@lru_cache(maxsize=1)
def _controller() -> ThreadpoolController:
    return ThreadpoolController()


def blocks_of(n: int, size: int = 65_536) -> list[slice]:
    """n cells in blocks, at least one."""
    return [slice(i, min(i + size, n)) for i in range(0, max(n, 1), size)]


def workers(fn):
    """Share one executor across the short parallel phases of a fit."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if getattr(_inside, "task", False) or getattr(_inside, "pool", None) is not None:
            return fn(*args, **kwargs)
        _inside.width = cores()
        with ThreadPoolExecutor(_inside.width) as pool:
            _inside.pool = pool
            try:
                return fn(*args, **kwargs)
            finally:
                del _inside.pool, _inside.width
    return wrapped


def _c_library():
    """The part of the C library that gives memory back, where there is one."""
    try:
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        return trim
    except (AttributeError, OSError, TypeError):
        return lambda pad: 0


_trim = _c_library()


def trim_heap() -> None:
    """Memory of arrays that are gone goes back to the system; the C library would keep it, for every thread some."""
    _trim(0)


def share_out(task, items: list, crew: int | None = None) -> list:
    """[task(i) for i in items], on all cores (or on a smaller crew); whatever a task calls itself stays on one."""
    global _blas_depth, _blas_ctx
    pool = getattr(_inside, "pool", None)
    capacity = _inside.width if pool is not None else cores()
    n = 1 if getattr(_inside, "task", False) else min(crew or capacity, capacity, len(items))
    if n <= 1:
        return [task(i) for i in items]

    def run(i):
        _inside.task = True
        return task(i)

    with _blas_lock:
        if _blas_depth == 0:
            _blas_ctx = _controller().limit(limits=1, user_api="blas")
            _blas_ctx.__enter__()
        _blas_depth += 1
    try:
        if pool is not None and (not crew or crew >= capacity or len(items) <= crew):
            return list(pool.map(run, items))
        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(run, items))
    finally:
        with _blas_lock:
            _blas_depth -= 1
            if _blas_depth == 0 and _blas_ctx is not None:
                ctx, _blas_ctx = _blas_ctx, None
                ctx.__exit__(None, None, None)


def again(P: sp.csr_matrix, F: np.ndarray, times: int) -> np.ndarray:
    """P F, so many times, in the precision of F; blocks of columns are shared out over the cores."""
    result = _cpu.walk(P, F, times, team())
    if result is not None:
        return result
    P, out = sp.csr_matrix((P.data.astype(F.dtype), P.indices, P.indptr), shape=P.shape), np.empty_like(F)

    def some(c: int) -> None:
        X = np.ascontiguousarray(F[:, c : c + 8])
        for _ in range(times):
            X = P @ X
        out[:, c : c + 8] = X

    share_out(some, list(range(0, F.shape[1], 8)))
    return out


def team() -> int:
    if getattr(_inside, "task", False):
        return 1
    return getattr(_inside, "width", None) or cores()


def _aggregates(K: sp.csr_matrix, smallest: int = 2000) -> list[sp.csr_matrix]:
    """Every cell joins the neighbour it is tied to most, again and again until few are left: cells x aggregates of every step."""
    steps = []
    while (n := K.shape[0]) > smallest:
        k = K.tocoo()
        link = (k.row != k.col) & (k.data < 0.0)
        i, j = k.row[link].astype(np.int64), k.col[link].astype(np.int64)
        w = -k.data[link]
        # K is already in canonical spatial order. Among exactly tied strongest
        # neighbours (e.g., regular Visium HD square or 3D cubic lattices),
        # prefer the endpoint sharing the longest binary rank prefix via XOR:
        # symmetric in (i, j) and unique per node so tied grids pair up ~2x per level.
        peak = np.zeros(n, dtype=w.dtype)
        np.maximum.at(peak, i, w)
        tied = w == peak[i]
        priority = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(priority, i[tied], i[tied] ^ j[tied])
        idx = np.arange(n, dtype=np.int64)
        best = np.where(peak > 0.0, idx ^ priority, -1)
        mutual = (best >= 0) & (best[np.maximum(best, 0)] == idx)
        head = np.where(mutual, np.minimum(idx, best), -1)
        rest = np.flatnonzero(~mutual)
        to = np.where(best[rest] >= 0, head[np.maximum(best[rest], 0)], -1)
        head[rest] = np.where(to >= 0, to, rest)
        kept, group = np.unique(head, return_inverse=True)
        if len(kept) > 0.82 * n or len(kept) < 2:
            break
        steps.append(sp.csr_matrix((np.ones(n), (idx, group.ravel())), shape=(n, len(kept))))
        K = (steps[-1].T @ K @ steps[-1]).tocsr()
    return steps


class Smoother:
    """M: weights of the cells; K: stiffness (rows sum to 0); order: cells in spatial order; h: their spacing; direct: factorise."""

    def __init__(self, M: np.ndarray, K: sp.csr_matrix, order: np.ndarray, h: float, gpu: bool, direct: bool):
        m_pos = M[M > 0.0]
        self._m_scale = float(np.median(m_pos)) if len(m_pos) else 1.0
        self.M, self.order, self.h, self.direct = M[order] / self._m_scale, np.ascontiguousarray(order), h, direct
        self.gpu = bool(gpu and torch is not None and torch.cuda.is_available())
        self.K = (K[order][:, order] / self._m_scale).tocsr()
        self.n = len(M)
        self._steps: list[sp.csr_matrix] | None = None
        self._ready: dict = {}

    def __call__(self, F: np.ndarray, s: float, K: sp.csr_matrix | None = None, tol: float = 1e-4) -> np.ndarray:
        """Columns of F smoothed over the length s; K: another stiffness on the same graph."""
        F2 = np.asarray(F, dtype=np.float64).reshape(self.n, -1)
        out = np.empty_like(F2)
        if self.gpu and not self.direct:
            width = max(4, 200_000_000 // self.n)
            for j in range(0, F2.shape[1], width):
                out[:, j : j + width] = self.on_card(torch.from_numpy(np.ascontiguousarray(F2[:, j : j + width], dtype=np.float32)).cuda(), s, K, tol).cpu().numpy()
        else:
            system = self._system(s, K, "factor" if self.direct else "host")
            width = int(np.clip(2 ** 22 // self.n, 4, 32))

            def block(j: int) -> None:
                f = F2[self.order, j : j + width]
                out[self.order, j : j + width] = (
                    system.solve(f * self.M[:, None]) if self.direct else self._conjugate_gradients(system, f.astype(np.float32), tol)
                )

            share_out(block, list(range(0, F2.shape[1], width)))
        return out[:, 0] if np.ndim(F) == 1 else out

    def on_card(self, F, s: float, K: sp.csr_matrix | None = None, tol: float = 1e-4):
        """The same for a tensor on the graphics card."""
        U, system = torch.empty_like(F), self._system(s, K, "card")
        U[system["order"]] = self._conjugate_gradients(system, F[system["order"]], tol)
        return U

    def _system(self, s: float, K: sp.csr_matrix | None, where: str):
        """M + s^2 K as a factor, or as a multigrid hierarchy in single precision on the host or on the card."""
        if K is None and (where, s) in self._ready:
            return self._ready[where, s]
        A = (sp.diags(self.M) + s * s * (self.K if K is None else K[self.order][:, self.order] / self._m_scale)).tocsr()
        if where == "factor":
            system = spla.splu(A.tocsc())
        else:
            card = where == "card"
            # Over short lengths the card is faster without the hierarchy
            plain = card and s <= (1.5 if self.n >= 10_000 else 4.0) * self.h
            if not plain and self._steps is None:
                self._steps = _aggregates(self.K)
            steps = [] if plain else self._steps
            put = to_card if card else lambda a: a.astype(np.float32)
            matrices, inverse, coarse = [], [], A
            for step in steps:
                matrices.append(put(coarse))
                cd = coarse.diagonal(); cd_pos = cd[cd > 0.0]; c_fl = max(float(np.median(cd_pos)) * 1e-12, 1e-300) if len(cd_pos) else 1e-300; inverse.append(put(2.0 / 3.0 / np.maximum(cd, c_fl)[:, None]))
                coarse = (step.T @ coarse @ step).tocsr()
            if plain or coarse.shape[0] > 4000:
                cd = coarse.diagonal(); cd_pos = cd[cd > 0.0]; c_fl = max(float(np.median(cd_pos)) * 1e-12, 1e-300) if len(cd_pos) else 1e-300; d = put(1.0 / np.maximum(cd, c_fl)[:, None])
                coarsest = lambda B: B * d  # noqa: E731
            elif card:
                L = torch.linalg.cholesky(torch.from_numpy(coarse.toarray()).cuda())
                coarsest = lambda B: torch.cholesky_solve(B.to(torch.float64), L).to(torch.float32)  # noqa: E731
            else:
                factor = spla.splu(coarse.tocsc())
                coarsest = lambda B: factor.solve(B.astype(np.float64)).astype(np.float32)  # noqa: E731
            system = dict(
                A=matrices or [put(A)], inverse=inverse, coarsest=coarsest, up=[put(step) for step in steps], down=[put(step.T.tocsr()) for step in steps],
                M=put(self.M[:, None]), order=torch.from_numpy(self.order).cuda() if card else self.order, card=card,
            )
        if K is None:
            self._ready[where, s] = system
        return system

    def _cycle(self, system: dict, level: int, B):
        """One multigrid cycle: a damped Jacobi step before and after the correction from the next aggregates."""
        if level == len(system["up"]):
            return system["coarsest"](B)
        xp = torch if system["card"] else np
        A, d = system["A"][level], system["inverse"][level]
        X = B * d
        R = A @ X
        X += system["up"][level] @ self._cycle(system, level + 1, system["down"][level] @ xp.subtract(B, R, out=R))
        R = A @ X
        xp.subtract(B, R, out=R)
        R *= d
        X += R
        return X

    def _conjugate_gradients(self, system: dict, F, tol: float):
        """F: columns in spatial order, single precision."""
        xp = torch if system["card"] else np
        dot = (lambda a, b: (a * b).sum(0)) if system["card"] else (lambda a, b: np.einsum("ij,ij->j", a, b))
        A = system["A"][0]
        R = F * system["M"]
        size = dot(R, R) ** 0.5
        live = size > 0.0
        size = xp.where(live, size, 1.0 + 0.0 * size)
        R /= size
        X = xp.zeros_like(R)
        P = self._cycle(system, 0, R)
        rz = dot(R, P)
        for i in range(ROUNDS):
            AP = A @ P
            a = live * rz / dot(P, AP).clip(1e-37)
            X += P * a
            AP *= a
            R -= AP
            if not system["card"] or i % 4 == 3:
                live = live & (dot(R, R) ** 0.5 >= tol)
                if not bool(live.any()):
                    break
            Z = self._cycle(system, 0, R)
            new = dot(R, Z)
            P *= live * new / rz.clip(1e-37)
            P += Z
            rz = new
        else:
            warnings.warn(f"SOLSTICE: smoothing has not converged after {ROUNDS} rounds.", RuntimeWarning, stacklevel=2)
        X *= size
        return X


def to_card(a):
    """An array or a sparse matrix in single precision on the graphics card."""
    if torch.is_tensor(a):
        return a
    if not sp.issparse(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    a = a.tocsr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(
            torch.from_numpy(a.indptr.astype(np.int64)).cuda(), torch.from_numpy(a.indices.astype(np.int64)).cuda(),
            torch.from_numpy(a.data.astype(np.float32)).cuda(), size=a.shape,
        )
