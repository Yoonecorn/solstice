"""
Gene efficiencies of tissue sections that are fitted together.

Two sections differ for two reasons: the tissue they hold and the way they were measured. Centring every section on its
own mean removes both. Here only the second part is estimated, so that it alone can be removed.

A gene's efficiency (chemistry, tissue quality, probes) multiplies its counts by the same factor everywhere in a section.
It is read off places that match: windows of a section and of the other sections that are among each other's nearest,
compared only in the directions in which windows vary inside sections. Between matched places the difference of the root
rates has three independent parts with known shapes:

    chemistry_g ~ N(0, v p_g / 4)      one factor per gene, independent from gene to gene; p_g = share of gene g,
    tissue      ~ N(0, t C)            C = covariance of root rates between places inside sections,
    noise_g     ~ N(0, f_g h / 4)      counting noise times the measured excess f_g of gene g.

v and t are found by maximum likelihood and the chemistry is predicted by its conditional mean. Sections measured alike
have v = 0 and are left as they are, however different their tissue is.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

WIDTH = 1.6            # window width (Gaussian), in cell spacings
CUT = 3.5              # the Gaussian is cut at this many widths
DIRECTIONS = 24        # directions of tissue variation in which places are compared
RANK = 64              # leading directions of the tissue covariance; the rest is kept as one variance per gene
MAX_WINDOWS = 2048     # windows used per section, and
MAX_TOTAL = 16384      # in all sections together, which keeps many sections affordable


def _windows(coords, idx, most):
    """Gaussian windows around at most `most` evenly spread cells of one section: (centres, weights over its cells)."""
    c = coords[idx]
    tree = cKDTree(c)
    n = len(idx)
    pick = np.arange(n) if n <= most else np.unique(np.linspace(0, n - 1, most).round().astype(np.int64))
    h = WIDTH * max(float(np.median(tree.query(c[pick], k=min(7, n))[0][:, -1])), 1e-300)      # spacing = distance to the 6th neighbour
    D = cKDTree(c[pick]).sparse_distance_matrix(tree, CUT * h, output_type="coo_matrix")
    W = sp.csr_matrix((np.exp(-0.5 * (D.data / h) ** 2), (D.row, D.col)), shape=(len(pick), n))
    return pick, W


def _root_rates(W, X):
    """Square roots of the depth-free expression of windows, as a dense float32 array."""
    P = np.asarray((W @ X).todense(), dtype=np.float32)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    return np.sqrt(P, out=P)


def _within_radius(A, k):
    """Local within-section radius of each window (distance to its k-th within-section neighbor, excluding self)."""
    n = len(A)
    if n <= 1:
        return np.full(n, np.inf, dtype=np.float64)
    D = cdist(A, A)
    kk = min(max(k, 1), n - 1)
    return np.partition(D, kk, axis=1)[:, kk]


def _mutual(A, B, ka, kb, rad_a=None, rad_b=None):
    """Pairs of rows of A and B that are mutual nearest neighbors within each section's local neighborhood radius."""
    D = cdist(A, B)
    ka, kb = min(max(ka, 1), len(B)), min(max(kb, 1), len(A))
    near_a = D <= np.partition(D, ka - 1, axis=1)[:, ka - 1 : ka]
    near_b = D <= np.partition(D, kb - 1, axis=0)[kb - 1 : kb]
    M = near_a & near_b
    if rad_a is not None and rad_b is not None:
        # Reject cross-section pairs far outside both sections' within-section expression neighborhoods
        # (disjoint homogeneous tissues with no shared biology cannot anchor chemistry estimates).
        gate = np.maximum(rad_a[:, None], rad_b[None, :])
        M = M & (D <= gate)
    return M


class _Mixed:
    """y ~ N(0, v p / 4 + noise + t (V diag(l) V' + diag(rest)))."""

    def __init__(self, y, p, noise, V, lam, rest):
        self.y, self.w, self.noise, self.rest = y, 0.25 * p, noise, rest
        self.F = V * np.sqrt(lam)[None]

    def _parts(self, v, t):
        d = v * self.w + self.noise + t * self.rest
        iy = self.y / d
        M = np.eye(self.F.shape[1]) + t * (self.F.T @ (self.F / d[:, None]))
        c = cho_factor(M, lower=True)
        z = cho_solve(c, t * (self.F.T @ iy))
        return d, iy, c, z

    def loglik(self, v, t):
        d, iy, c, z = self._parts(v, t)
        return -0.5 * float(np.log(d).sum() + 2.0 * np.log(np.diag(c[0])).sum() + self.y @ iy - (self.F.T @ iy) @ z)

    def chemistry(self, v, t):
        d, iy, _, z = self._parts(v, t)
        return v * self.w * (iy - (self.F @ z) / d)

    def fit(self):
        scale = float((self.y ** 2).sum()) / max(float((self.F ** 2).sum() + self.rest.sum()), 1e-300)
        grid = [(v, t) for v in np.r_[0.0, 10.0 ** np.arange(-5.0, 1.01, 0.5)] for t in np.r_[0.0, scale * 10.0 ** np.arange(-4.0, 1.01, 0.5)]]
        best = max((self.loglik(v, t), v, t) for v, t in grid)
        for step in (0.25, 0.125, 0.0625):
            _, v, t = best
            for a in (-step, 0.0, step):
                for b in (-step, 0.0, step):
                    q = (v * 10.0 ** a, t * 10.0 ** b)
                    best = max(best, (self.loglik(*q),) + q)
        return best[1], best[2]


def _fit_spike_slab_bic(y0: np.ndarray, p_bar: np.ndarray, n0: np.ndarray, v0: float, ll_chem: float) -> bool:
    """Return True iff 2-component spike-and-slab H_bio beats 1-param global Gaussian H_chem by BIC (0 tuning cliffs)."""
    G = len(y0)
    w0 = 0.25 * p_bar
    y0_sq = y0 * y0
    bic_chem = -2.0 * ll_chem + (np.log(max(G, 2)) if v0 > 0.0 else 0.0)
    log_n0 = -0.5 * (np.log(n0) + y0_sq / n0)
    tau_grid = np.unique(np.r_[
        10.0 ** np.arange(-5.0, 2.51, 0.5),
        ([v0 * f for f in (1.0, 2.0, 5.0, 15.0, 50.0)] if v0 > 0.0 else []),
    ])
    best_ll, pi_em, tau_em = -np.inf, 0.5, float(tau_grid[0])
    for tau_c in tau_grid:
        var1 = n0 + tau_c * w0
        log_n1 = -0.5 * (np.log(var1) + y0_sq / var1)
        for pi_c in (0.05, 0.2, 0.5, 0.75):
            a0 = np.log(1.0 - pi_c) + log_n0
            a1 = np.log(pi_c) + log_n1
            mx = np.maximum(a0, a1)
            ll_c = float(np.sum(mx + np.log(np.exp(a0 - mx) + np.exp(a1 - mx))))
            if ll_c > best_ll:
                best_ll, pi_em, tau_em = ll_c, pi_c, float(tau_c)
    lo_p, hi_p = 1.0 / max(G, 2), 1.0 - 1.0 / max(G, 2)
    for _ in range(25):
        var1 = n0 + tau_em * w0
        a0 = np.log(1.0 - pi_em) + log_n0
        a1 = np.log(pi_em) - 0.5 * (np.log(var1) + y0_sq / var1)
        mx = np.maximum(a0, a1)
        r1 = np.exp(a1 - mx) / (np.exp(a0 - mx) + np.exp(a1 - mx))
        pi_em = float(np.clip(np.mean(r1), lo_p, hi_p))
        for step in (0.25, 0.125, 0.0625):
            best_q, best_t = -np.inf, tau_em
            for d_s in (-step, 0.0, step):
                tc = tau_em * (10.0 ** d_s)
                v1 = n0 + tc * w0
                q_val = -0.5 * float(np.sum(r1 * (np.log(v1) + y0_sq / v1)))
                if q_val > best_q:
                    best_q, best_t = q_val, tc
            tau_em = best_t
    var1 = n0 + tau_em * w0
    a0 = np.log(1.0 - pi_em) + log_n0
    a1 = np.log(pi_em) - 0.5 * (np.log(var1) + y0_sq / var1)
    mx = np.maximum(a0, a1)
    ll_bio = float(np.sum(mx + np.log(np.exp(a0 - mx) + np.exp(a1 - mx))))
    bic_bio = -2.0 * ll_bio + 2.0 * np.log(max(G, 2))
    return bool(bic_bio < bic_chem)


def section_efficiencies(X, coords, sample_indices):
    """
    Log efficiency of every gene in every section (sections x genes), relative to the average section.

    X: counts, cells x genes (sparse). sample_indices: cells of every section.
    """
    return _section_efficiencies_with_regime(X, coords, sample_indices)[0]


def _section_efficiencies_with_regime(X, coords, sample_indices):
    """Return (log_eff, disjoint_bio) where disjoint_bio is True iff no within-section structure exists
    and pairwise DESeq-anchored BIC selects sparse biological divergence H_bio over global chemistry H_chem."""
    X = X.tocsr().astype(np.float64) if sp.issparse(X) else sp.csr_matrix(np.asarray(X, dtype=np.float64))
    coords = np.asarray(coords, dtype=np.float64)
    S, G = len(sample_indices), X.shape[1]
    out = np.zeros((S, G))
    if S < 2 or X.nnz == 0:
        return out, False
    depth = np.asarray(X.sum(axis=1)).ravel()
    p = np.asarray(X.sum(axis=0)).ravel() / depth.sum()
    Xs = [X[idx] for idx in sample_indices]
    win = [_windows(coords, idx, min(MAX_WINDOWS, -(-MAX_TOTAL // S))) for idx in sample_indices]

    # tissue: how root rates vary between places of the same section; noise: excess of single cells around their window
    share = [max(2, int(np.ceil(MAX_WINDOWS * len(w[0]) / sum(len(q[0]) for q in win)))) for w in win]
    R, num, den, h_win = [], np.zeros(G), np.zeros(G), []
    for s, (pick, W) in enumerate(win):
        n = len(pick)
        sub = np.arange(n) if n <= share[s] else np.unique(np.linspace(0, n - 1, share[s]).round().astype(np.int64))
        L = depth[sample_indices[s]]
        for b in np.array_split(sub, max(1, len(sub) // 512)):
            Y = _root_rates(W[b], Xs[s])
            R.append((s, Y))
            own = sp.csr_matrix((np.ones(len(b)), (np.arange(len(b)), pick[b])), shape=(len(b), W.shape[1]))
            other = _root_rates(W[b] - own, Xs[s]) ** 2
            e = L[pick[b]][:, None] * other
            num += ((Xs[s][pick[b]].toarray() - e) ** 2).sum(axis=0)
            den += e.sum(axis=0)
        h_win.append(np.asarray(W[sub].multiply(W[sub]) @ L).ravel() / np.maximum(np.asarray(W[sub] @ L).ravel(), 1e-12) ** 2)
    excess = np.maximum(num / np.maximum(den, 1e-12), 1.0)
    for s in range(S):
        m = np.mean(np.vstack([Y for q, Y in R if q == s]), axis=0)
        for q, Y in R:
            if q == s:
                Y -= m
    R = np.vstack([Y for _, Y in R])
    n = len(R)
    noise_place = 0.25 * excess * float(np.mean(np.concatenate(h_win)))
    if n <= G:
        l, U = np.linalg.eigh(R.astype(np.float64) @ R.T.astype(np.float64))
        l, U = l[::-1][:RANK], U[:, ::-1][:, :RANK]
        keep = l > 1e-10 * max(float(l[0]), 1e-300)
        l, V = l[keep], (R.T @ U[:, keep]) / np.sqrt(l[keep])[None]
    else:
        l, V = np.linalg.eigh((R.T @ R).astype(np.float64))
        l, V = l[::-1][:RANK], V[:, ::-1][:, :RANK]
    # Exact Marchenko-Pastur finite-sample noise edge accounting for overlapping windows (n_indep = total cells / n_eff)
    n_eff_est = [float(np.median(np.asarray(W.sum(axis=1)).ravel() ** 2 / np.asarray(W.multiply(W).sum(axis=1)).ravel())) for _, W in win]
    n_indep = max(float(sum(len(idx) / max(ne, 1.0) for idx, ne in zip(sample_indices, n_eff_est))), 1.0)
    mp_edge = (1.0 + np.sqrt(float(G) / n_indep)) ** 2
    lam = l / n - np.einsum("gk,g,gk->k", V, noise_place, V)
    keep = l / n > mp_edge * np.einsum("gk,g,gk->k", V, noise_place, V)
    V, lam = V[:, keep], lam[keep]
    if V.shape[1] == 0:
        # No within-section spatial biology above the Marchenko-Pastur edge: compare every pair of sections (s, q)
        # anchored by DESeq median log-rate ratio (compositional-denominator invariant on asymmetric markers AND
        # S >= 3 disjoint tissues!) and select between H_chem (1-param global Gaussian _Mixed) vs H_bio (2-param
        # spike-and-slab identical chemistry + sparse biological markers) by exact BIC (zero tuning thresholds!).
        sec_tot = np.array([float(depth[idx].sum()) for idx in sample_indices], dtype=np.float64)
        sec_sums = np.vstack([np.asarray(Xs[s].sum(axis=0)).ravel() for s in range(S)])
        rows_B, rows_Y = [], []
        bio_pairs, chem_pairs = 0, 0
        for s in range(S):
            for q in range(s + 1, S):
                if sec_tot[s] <= 0.0 or sec_tot[q] <= 0.0:
                    continue
                ps_raw = sec_sums[s] / sec_tot[s]
                pq_raw = sec_sums[q] / sec_tot[q]
                pos_both = (sec_sums[s] > 0.0) & (sec_sums[q] > 0.0)
                delta = float(np.median(np.log(ps_raw[pos_both] / pq_raw[pos_both]))) if np.any(pos_both) else 0.0
                eff_s = sec_tot[s] * float(np.exp(0.5 * delta))
                eff_q = sec_tot[q] * float(np.exp(-0.5 * delta))
                ps_adj = sec_sums[s] / eff_s
                pq_adj = sec_sums[q] / eff_q
                p_bar = np.maximum(0.5 * (ps_adj + pq_adj), 1e-300)
                y_sq = np.sqrt(ps_adj) - np.sqrt(pq_adj)
                n_sq = np.maximum(0.25 * excess * (1.0 / eff_s + 1.0 / eff_q), 1e-300)
                m_sq = _Mixed(y_sq, p_bar, n_sq, np.zeros((G, 0)), np.zeros(0), np.zeros(G))
                v_sq, t_sq = m_sq.fit()
                ll_chem = float(m_sq.loglik(v_sq, 0.0))
                if _fit_spike_slab_bic(y_sq, p_bar, n_sq, v_sq, ll_chem):
                    bio_pairs += 1
                else:
                    row_b = np.zeros(S, dtype=np.float64)
                    row_b[s], row_b[q] = 1.0, -1.0
                    rows_B.append(row_b)
                    ll_zero = float(m_sq.loglik(0.0, 0.0))
                    if v_sq > 0.0 and (-2.0 * ll_chem + np.log(max(G, 2)) < -2.0 * ll_zero):
                        chem_pairs += 1
                        b_sq, r_sq = 0.5 * m_sq.chemistry(v_sq, t_sq), np.sqrt(p_bar)
                        rows_Y.append(2.0 * np.log(np.maximum(r_sq + b_sq, 0.05 * r_sq) / np.maximum(r_sq - b_sq, 0.05 * r_sq)))
                    else:
                        rows_Y.append(np.zeros(G, dtype=np.float64))
        if chem_pairs > 0 and rows_B and bio_pairs == 0:
            size0 = np.array([len(i) for i in sample_indices], dtype=np.float64)
            B_mat = np.vstack([np.vstack(rows_B), size0[None] / size0.sum()])
            Y_mat = np.vstack([np.vstack(rows_Y), np.zeros(G)])
            return np.linalg.lstsq(B_mat, Y_mat, rcond=None)[0], False
        return out, bool(bio_pairs > 0 and chem_pairs == 0)
    rest = np.maximum(np.einsum("ng,ng->g", R, R) / n - noise_place - (V ** 2) @ lam, 0.0)
    del R

    # every section against all others, at matching places
    Z = [np.vstack([_root_rates(W[b], Xs[s]) @ V[:, :DIRECTIONS] for b in np.array_split(np.arange(W.shape[0]), max(1, W.shape[0] // 512))]) for s, (_, W) in enumerate(win)]
    n_eff = [float(np.median(np.asarray(W.sum(axis=1)).ravel() ** 2 / np.asarray(W.multiply(W).sum(axis=1)).ravel())) for _, W in win]
    near = [int(round(n_eff[s] * len(win[s][0]) / len(sample_indices[s]))) for s in range(S)]          # as many windows as share their cells
    Y, B = np.zeros((S, G)), np.eye(S)

    def pooled(s, w):
        u = np.asarray(win[s][1].T @ w).ravel()
        return np.asarray(u @ Xs[s]).ravel(), float((u ** 2) @ depth[sample_indices[s]])

    rad_z = [_within_radius(Z[s], max(near[s], min(16, len(Z[s]) - 1))) for s in range(S)]

    for s in range(S):
        own, theirs, partner, var = np.zeros(len(Z[s])), np.zeros(G), np.zeros(S), 0.0
        for q in range(S):
            if q == s:
                continue
            M = _mutual(Z[s], Z[q], near[q], near[s], rad_z[s], rad_z[q])
            own += M.sum(axis=1)
            a, h = pooled(q, M.sum(axis=0).astype(np.float64))
            theirs, var, partner[q] = theirs + a, var + h, a.sum()
        mine, h = pooled(s, own)
        A, T = mine.sum(), theirs.sum()
        if A <= 0 or T <= 0:
            continue
        y = np.sqrt(mine / A) - np.sqrt(theirs / T)
        noise = np.maximum(0.25 * excess * (h / A ** 2 + var / T ** 2), 1e-300)
        model = _Mixed(y, p, noise, V, lam, rest)
        v, t = model.fit()
        if v > 0:
            b, r = 0.5 * model.chemistry(v, t), np.sqrt(np.maximum(p, 1e-300))
            Y[s] = 2.0 * np.log(np.maximum(r + b, 0.05 * r) / np.maximum(r - b, 0.05 * r))
        B[s] -= partner / T
    # y_s = m_s - (average of the partners' m): solve for m, with a weighted mean of zero for every gene
    size = np.array([len(i) for i in sample_indices], dtype=np.float64)
    out = np.linalg.lstsq(np.vstack([B, size[None] / size.sum()]), np.vstack([Y, np.zeros(G)]), rcond=None)[0]
    return out, False
