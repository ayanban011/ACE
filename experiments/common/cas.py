"""Circuit Alignment Score (CAS) with explicit, testable graph kernels.

A circuit family is the list of c class circuits of one learner on one domain,
in the format returned by ``extract_circuits_ace`` (dicts with "nodes",
"edges", "importance").

    S_ij = k_hat(C1^i, C2^j)                      (normalised kernel, in [0, 1])
    Coh  = mean_i S_ii                            same-class coherence
    Conf = mean_{i != j} S_ij                     cross-class confusion
    CAS  = Coh - Conf
    Delta = 1 - CAS = (1 - Coh) + Conf            circuit dissimilarity

Kernels
-------
"wl"      Weisfeiler-Lehman subtree kernel on directed circuits. Node labels are
          (layer, unit type, importance-rank bin within the layer); edges carry
          their sign. Unit ids are NOT used, so the kernel is invariant to
          permutations of hidden units. Fast (explicit feature maps).
"rw"      Weighted geometric random-walk kernel on the label-matched direct
          product graph, started from the outer product of node importances.
          Also permutation-invariant.
"jaccard" The conference default in analysis/evaluation.py: Jaccard overlap of
          node identities plus weighted edge overlap. NOT permutation-invariant:
          it compares unit ids, which are arbitrary across random seeds for
          adapter hidden neurons. Use it only for comparisons within one model.

All kernel values are computed from the circuits; nothing is reordered,
re-ranked or forced on the diagonal.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

INVARIANT_KERNELS = {"wl", "rw"}


# --------------------------------------------------------------------------
# graph preprocessing
# --------------------------------------------------------------------------


def _lab(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


class _G:
    """Compact directed weighted graph built from an ACE circuit dict."""

    __slots__ = ("nodes", "labels", "imp", "W", "S", "empty", "_bins")

    def __init__(self, circ: Dict, n_bins: int = 3):
        nodes = list(circ.get("nodes", []))
        self.empty = len(nodes) == 0
        self.nodes = nodes
        idx = {n: i for i, n in enumerate(nodes)}
        imp = np.array([abs(circ["importance"].get(n, 0.0)) for n in nodes], dtype=float)
        self.imp = imp / imp.max() if len(imp) and imp.max() > 0 else imp
        # importance-rank bin within each layer (largest = bin 0)
        layer_of = [(n[0], n[1]) for n in nodes]
        bins = np.zeros(len(nodes), dtype=int)
        for lt in set(layer_of):
            members = [i for i, x in enumerate(layer_of) if x == lt]
            order = sorted(members, key=lambda i: -imp[i])
            for r, i in enumerate(order):
                bins[i] = min(n_bins - 1, r * n_bins // max(len(order), 1))
        self.labels = [f"{lt[0]}:{lt[1]}" for lt in layer_of]
        self._bins = bins
        n = len(nodes)
        self.W = np.zeros((n, n))
        self.S = np.zeros((n, n), dtype=int)
        for e in circ.get("edges", []):
            s, t = idx.get(e["source"]), idx.get(e["target"])
            if s is None or t is None:
                continue
            self.W[s, t] = abs(e["weight"])
            self.S[s, t] = 1 if e["weight"] >= 0 else -1
        if self.W.max() > 0:
            self.W = self.W / self.W.max()

    def wl_features(self, h: int = 3) -> Counter:
        lab = [_lab(self.labels[i], self._bins[i]) for i in range(len(self.nodes))]
        feats = Counter(lab)
        out_nb = [np.nonzero(self.S[i])[0] for i in range(len(lab))]
        in_nb = [np.nonzero(self.S[:, i])[0] for i in range(len(lab))]
        for _ in range(h):
            new = []
            for i in range(len(lab)):
                o = sorted(f"o{self.S[i, j]}{lab[j]}" for j in out_nb[i])
                n_ = sorted(f"i{self.S[j, i]}{lab[j]}" for j in in_nb[i])
                new.append(_lab(lab[i], *o, "/", *n_))
            lab = new
            feats.update(lab)
        return feats


# --------------------------------------------------------------------------
# kernels on families
# --------------------------------------------------------------------------


def _wl_matrix(F1: Sequence[_G], F2: Sequence[_G], h: int) -> np.ndarray:
    phi1 = [g.wl_features(h) for g in F1]
    phi2 = [g.wl_features(h) for g in F2]
    vocab = {}
    for phi in phi1 + phi2:
        for k in phi:
            vocab.setdefault(k, len(vocab))
    X1 = np.zeros((len(phi1), len(vocab)))
    X2 = np.zeros((len(phi2), len(vocab)))
    for X, phis in ((X1, phi1), (X2, phi2)):
        for i, phi in enumerate(phis):
            for k, v in phi.items():
                X[i, vocab[k]] = v
    n1 = np.linalg.norm(X1, axis=1, keepdims=True)
    n2 = np.linalg.norm(X2, axis=1, keepdims=True)
    return (X1 / np.maximum(n1, 1e-12)) @ (X2 / np.maximum(n2, 1e-12)).T


def _rw_raw(a: _G, b: _G, lam: float, P: int) -> float:
    if a.empty or b.empty:
        return 0.0
    match = np.array([[la == lb for lb in b.labels] for la in a.labels], dtype=float)
    q = (np.outer(a.imp, b.imp) * match).ravel()
    Wx = np.kron(a.W, b.W) * match.ravel()[None, :] * match.ravel()[:, None]
    total, v = q @ q, q.copy()
    for p in range(1, P + 1):
        v = Wx.T @ v
        total += (lam ** p) * (q @ v)
    return float(total)


def _rw_matrix(F1, F2, lam, P) -> np.ndarray:
    d1 = np.array([_rw_raw(g, g, lam, P) for g in F1])
    d2 = np.array([_rw_raw(g, g, lam, P) for g in F2])
    K = np.array([[_rw_raw(a, b, lam, P) for b in F2] for a in F1])
    return K / np.sqrt(np.maximum(np.outer(d1, d2), 1e-24))


def _jaccard(c1: Dict, c2: Dict) -> float:
    """Exactly the default kernel of analysis/evaluation.py."""
    n1, n2 = set(c1["nodes"]), set(c2["nodes"])
    if not n1 and not n2:
        return 1.0
    node_j = len(n1 & n2) / max(len(n1 | n2), 1)
    e1 = {(e["source"], e["target"]): e["weight"] for e in c1["edges"]}
    e2 = {(e["source"], e["target"]): e["weight"] for e in c2["edges"]}
    common = set(e1) & set(e2)
    if not common:
        edge_sim = 0.0
    else:
        edge_sim = sum(1.0 - abs(e1[e] - e2[e]) / (abs(e1[e]) + abs(e2[e]) + 1e-10)
                       for e in common) / max(len(set(e1) | set(e2)), 1)
    return 0.5 * node_j + 0.5 * edge_sim


def similarity_matrix(fam1: List[Dict], fam2: List[Dict], kernel: str = "wl",
                      wl_h: int = 3, rw_lam: float = 0.5, rw_steps: int = 4) -> np.ndarray:
    """S_ij = k_hat(fam1[i], fam2[j]) for two circuit families of equal size."""
    assert len(fam1) == len(fam2), "families must have the same number of classes"
    if kernel == "jaccard":
        return np.array([[_jaccard(a, b) for b in fam2] for a in fam1])
    G1 = [_G(c) for c in fam1]
    G2 = [_G(c) for c in fam2]
    if kernel == "wl":
        S = _wl_matrix(G1, G2, wl_h)
    elif kernel == "rw":
        S = _rw_matrix(G1, G2, rw_lam, rw_steps)
    else:
        raise ValueError(f"unknown kernel {kernel}")
    for i, a in enumerate(G1):          # empty circuits match nothing
        for j, b in enumerate(G2):
            if a.empty or b.empty:
                S[i, j] = 1.0 if (a.empty and b.empty) else 0.0
    return np.clip(S, 0.0, 1.0)


def cas_terms(S: np.ndarray) -> Dict[str, float]:
    c = S.shape[0]
    coh = float(np.trace(S) / c)
    conf = float(S[~np.eye(c, dtype=bool)].mean()) if c > 1 else 0.0
    return {"coh": coh, "conf": conf, "cas": coh - conf,
            "delta": 1.0 - (coh - conf), "coh_loss": 1.0 - coh}


def cas(fam1, fam2, kernel="wl", **kw) -> Dict[str, float]:
    return cas_terms(similarity_matrix(fam1, fam2, kernel, **kw))
