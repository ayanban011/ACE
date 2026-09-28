"""
drift_diagnostics.py
--------------------
Pre-registration diagnostics for circuit-guided adaptation.

Answers three questions BEFORE any adaptation code is written:

  D1  CONCENTRATION  Is circuit drift localized, or spread thinly over
                     most edges?  (Gini / top-k mass vs. uniform null)
  D2  CONNECTIVITY   Do drifted edges form connected pathways, or are
                     they scattered singletons?  (component structure vs.
                     degree-matched permutation null)
  D3  DIVERGENCE     Does the drift set differ from what Fisher /
                     gradient-magnitude selection would pick?
                     (rank + set overlap vs. chance)

Plus:
  S   STABILITY      Are D1-D3 stable across seeds / target batches, or
                     are we measuring estimation noise?

Every statistic is reported against an explicit null. A number without a
null is not evidence.

You supply circuits via the CircuitExtractor protocol (see extractors.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import networkx as nx


# --------------------------------------------------------------------------
# Core data structures
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Circuit:
    """
    A circuit over a FIXED computational graph.

    edges : (E, 2) int array of (src, dst) node indices. MUST be identical
            (same order) across all circuits being compared -- drift is a
            difference over a shared edge index set.
    weights : (E,) float array of edge attribution scores.
    n_nodes : number of nodes in the computational graph.
    """
    edges: np.ndarray
    weights: np.ndarray
    n_nodes: int

    def __post_init__(self):
        assert self.edges.ndim == 2 and self.edges.shape[1] == 2, "edges must be (E,2)"
        assert self.weights.shape == (self.edges.shape[0],), "weights must be (E,)"

    @property
    def n_edges(self) -> int:
        return self.edges.shape[0]


def check_aligned(a: Circuit, b: Circuit) -> None:
    """Drift is only meaningful over a shared, identically-ordered edge set."""
    if a.n_edges != b.n_edges:
        raise ValueError(f"edge count mismatch: {a.n_edges} vs {b.n_edges}")
    if not np.array_equal(a.edges, b.edges):
        raise ValueError(
            "edge index sets differ or are ordered differently. "
            "Extract both circuits over the same fixed computational graph."
        )


# --------------------------------------------------------------------------
# Drift definitions
#
# Two DISTINCT notions, and keeping them separate is the point:
#
#   magnitude drift : |w_S - w_T|  -- an edge got more/less important
#   topological drift: edge crossed the inclusion threshold in one
#                      circuit but not the other -- the pathway REROUTED
#
# The mechanism argument (rerouting is not representable by per-parameter
# statistics) rests on the SECOND. If your eventual advantage over Fisher
# comes only from the first, you are a more expensive Fisher.
# --------------------------------------------------------------------------

def normalize(w: np.ndarray, mode: str = "l1") -> np.ndarray:
    """Circuits from different domains have different overall attribution
    scale; without normalization 'drift' is dominated by a global factor."""
    w = np.asarray(w, dtype=float)
    if mode == "l1":
        s = np.abs(w).sum()
    elif mode == "l2":
        s = np.linalg.norm(w)
    elif mode == "max":
        s = np.abs(w).max()
    elif mode == "none":
        s = 1.0
    else:
        raise ValueError(f"unknown normalization {mode}")
    return w / s if s > 0 else w


def magnitude_drift(src: Circuit, tgt: Circuit, norm: str = "l1") -> np.ndarray:
    """Per-edge |Δw| after scale normalization."""
    check_aligned(src, tgt)
    return np.abs(normalize(src.weights, norm) - normalize(tgt.weights, norm))


def rank_drift(src: Circuit, tgt: Circuit) -> np.ndarray:
    """Per-edge |Δrank|, scale-free. Inside-Out found rank-based circuit
    comparison beat absolute magnitudes, so this is the better default."""
    check_aligned(src, tgt)
    rs = np.argsort(np.argsort(-np.abs(src.weights)))
    rt = np.argsort(np.argsort(-np.abs(tgt.weights)))
    return np.abs(rs - rt).astype(float) / len(rs)


def topological_drift(src: Circuit, tgt: Circuit, keep_frac: float = 0.05
                      ) -> tuple[np.ndarray, np.ndarray]:
    """
    Edges that ENTER or LEAVE the top-keep_frac circuit between domains.
    Returns (appeared_mask, disappeared_mask) -- rerouting proper.
    """
    check_aligned(src, tgt)
    k = max(1, int(round(keep_frac * src.n_edges)))
    top_s = np.zeros(src.n_edges, dtype=bool)
    top_t = np.zeros(tgt.n_edges, dtype=bool)
    top_s[np.argsort(-np.abs(src.weights))[:k]] = True
    top_t[np.argsort(-np.abs(tgt.weights))[:k]] = True
    return (~top_s) & top_t, top_s & (~top_t)


def drift_scores(src: Circuit, tgt: Circuit, kind: str = "rank",
                 norm: str = "l1") -> np.ndarray:
    if kind == "rank":
        return rank_drift(src, tgt)
    if kind == "magnitude":
        return magnitude_drift(src, tgt, norm)
    if kind == "topological":
        app, dis = topological_drift(src, tgt)
        return (app | dis).astype(float)
    raise ValueError(f"unknown drift kind {kind}")


# --------------------------------------------------------------------------
# D1  CONCENTRATION
# --------------------------------------------------------------------------

@dataclass
class ConcentrationResult:
    gini: float
    gini_null_mean: float
    gini_null_std: float
    gini_z: float
    top_mass: dict            # {frac: share of total drift mass}
    top_mass_null: dict       # same under uniform null
    n_edges: int
    effective_support: float  # exp(entropy): "how many edges really drift"

    def verdict(self, mass_ratio_thresh: float = 4.0,
                support_frac_thresh: float = 0.25) -> str:
        """
        Gini alone is NOT sufficient: heavy-tailed attribution scores produce
        high Gini even under diffuse multiplicative perturbation, so a
        Gini-vs-exponential-null test over-calls localization. The decisive
        quantities are (a) how much more top-1% mass you have than the null
        predicts, and (b) effective support as a fraction of all edges --
        if drift 'concentrates' onto 40% of the graph, no budget follows.
        """
        f = min(self.top_mass)                     # smallest reported fraction
        ratio = (self.top_mass[f] / self.top_mass_null[f]
                 if self.top_mass_null[f] > 0 else 0.0)
        support = self.effective_support / max(self.n_edges, 1)
        if self.gini_z < 3:
            return "DIFFUSE - not distinguishable from noise. Program at risk."
        if ratio >= mass_ratio_thresh and support <= support_frac_thresh:
            return (f"LOCALIZED - top {f*100:.0f}% carries {ratio:.1f}x the null "
                    f"mass; effective support {support*100:.0f}% of edges. "
                    "Selection has room to operate.")
        if ratio >= mass_ratio_thresh:
            return (f"WEAKLY LOCALIZED - {ratio:.1f}x null mass but support is "
                    f"{support*100:.0f}% of edges; too broad for a tight budget.")
        return (f"DIFFUSE - only {ratio:.1f}x null top-mass. Drift is spread; "
                "selection has little to exploit. Program at risk.")


def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector. 0 = uniform, 1 = all mass
    on one element."""
    x = np.sort(np.abs(np.asarray(x, dtype=float)))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * x).sum()) / (n * x.sum()) - (n + 1) / n)


def concentration(scores: np.ndarray,
                  fracs: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.20),
                  n_null: int = 200,
                  rng: np.random.Generator | None = None) -> ConcentrationResult:
    """
    Null model: drift magnitudes drawn i.i.d. from a distribution with the
    same mean but no concentration (exponential). This asks 'is the observed
    inequality more than you'd get from generic positive noise', which is a
    stricter null than a uniform-constant baseline.
    """
    rng = rng or np.random.default_rng(0)
    scores = np.abs(np.asarray(scores, dtype=float))
    n = len(scores)
    total = scores.sum()

    obs_gini = gini(scores)
    order = np.argsort(-scores)
    cum = np.cumsum(scores[order])

    top_mass = {}
    for f in fracs:
        k = max(1, int(round(f * n)))
        top_mass[f] = float(cum[k - 1] / total) if total > 0 else 0.0

    null_ginis = np.empty(n_null)
    null_masses = {f: np.empty(n_null) for f in fracs}
    mean = scores.mean() if n else 0.0
    for i in range(n_null):
        s = rng.exponential(scale=max(mean, 1e-12), size=n)
        null_ginis[i] = gini(s)
        so = np.sort(s)[::-1]
        c = np.cumsum(so)
        t = s.sum()
        for f in fracs:
            k = max(1, int(round(f * n)))
            null_masses[f][i] = c[k - 1] / t if t > 0 else 0.0

    sd = null_ginis.std() or 1e-12
    # Shannon effective support: how many edges carry the drift, really
    p = scores / total if total > 0 else np.full(n, 1.0 / max(n, 1))
    p = p[p > 0]
    eff = float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0

    return ConcentrationResult(
        gini=obs_gini,
        gini_null_mean=float(null_ginis.mean()),
        gini_null_std=float(sd),
        gini_z=float((obs_gini - null_ginis.mean()) / sd),
        top_mass=top_mass,
        top_mass_null={f: float(v.mean()) for f, v in null_masses.items()},
        n_edges=n,
        effective_support=eff,
    )


# --------------------------------------------------------------------------
# D2  CONNECTIVITY  (the path-completeness prerequisite)
# --------------------------------------------------------------------------

@dataclass
class ConnectivityResult:
    k: int
    n_components: int
    largest_component: int
    mean_component_size: int | float
    n_singletons: int
    longest_path: int
    null_components_mean: float
    null_components_std: float
    components_z: float          # NEGATIVE z = fewer components = more connected
    null_largest_mean: float
    largest_z: float             # POSITIVE z = bigger component than chance
    null_longest_path_mean: float
    longest_path_z: float
    # --- path continuity: THE load-bearing statistic ---------------------
    # In a residual-stream DAG every earlier node feeds every later one, so
    # node-level connectivity is vacuous: any k-edge subset is one component.
    # What actually matters for path-completeness is whether drifted edges
    # CHAIN -- dst(e_i) == src(e_j) -- more than an equal-sized random subset.
    adjacency: int = 0           # # of ordered drifted-edge pairs that chain
    null_adjacency_mean: float = 0.0
    adjacency_z: float = 0.0
    chain2_frac: float = 0.0     # frac of drifted edges in a >=2-edge chain
    null_chain2_frac: float = 0.0
    chain2_z: float = 0.0

    def verdict(self) -> str:
        if self.adjacency_z > 3 and self.chain2_z > 2:
            return ("PATH-STRUCTURED - drifted edges chain into pathways well "
                    "beyond chance. Path-completeness argument is supported.")
        if self.adjacency_z > 2:
            return "WEAKLY PATH-STRUCTURED - suggestive; test more shifts."
        return ("SCATTERED - drifted edges do not chain beyond chance. "
                "Path-completeness argument does NOT hold; connectedness buys "
                "nothing and the budget advantage must come from elsewhere.")


def _edge_subgraph(edges: np.ndarray, mask: np.ndarray, n_nodes: int) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n_nodes))
    g.add_edges_from(map(tuple, edges[mask]))
    g.remove_nodes_from([n for n, d in g.degree() if d == 0])
    return g


def _longest_path_len(g: nx.DiGraph) -> int:
    """Longest directed path. Computational graphs are DAGs; fall back to
    diameter-ish estimate if a cycle sneaks in."""
    if g.number_of_edges() == 0:
        return 0
    try:
        return len(nx.dag_longest_path(g)) - 1
    except nx.NetworkXUnfeasible:
        return max((len(c) for c in nx.weakly_connected_components(g)), default=0)


def _path_continuity(edges: np.ndarray, sel: np.ndarray) -> tuple[int, float]:
    """
    Do the selected edges CHAIN into pathways?

    adjacency  : number of ordered pairs (e_i, e_j) in the selection with
                 dst(e_i) == src(e_j) -- i.e. information could flow along
                 e_i then e_j entirely within the selected set.
    chain2_frac: fraction of selected edges participating in at least one
                 such chain (as head or tail).

    This is the statistic that node-level connectivity cannot see in a
    densely-connected residual-stream graph.
    """
    sub = edges[sel]
    srcs, dsts = sub[:, 0], sub[:, 1]
    from collections import Counter
    src_count = Counter(srcs.tolist())
    adjacency = int(sum(src_count.get(int(d), 0) for d in dsts))
    src_set, dst_set = set(srcs.tolist()), set(dsts.tolist())
    in_chain = sum(1 for s, d in sub if int(d) in src_set or int(s) in dst_set)
    return adjacency, in_chain / len(sub) if len(sub) else 0.0


def connectivity(edges: np.ndarray, scores: np.ndarray, n_nodes: int,
                 k: int | None = None, top_frac: float = 0.05,
                 n_null: int = 500,
                 rng: np.random.Generator | None = None) -> ConnectivityResult:
    """
    Null model: sample the SAME NUMBER of edges uniformly from the same edge
    set. This controls for graph topology and subset size -- the only thing
    that varies is WHICH edges. If drifted edges are no more connected than a
    random equal-sized subset, path-completeness has no basis.
    """
    rng = rng or np.random.default_rng(0)
    n_edges = len(scores)
    k = k or max(1, int(round(top_frac * n_edges)))
    sel = np.argsort(-np.abs(scores))[:k]

    mask = np.zeros(n_edges, dtype=bool)
    mask[sel] = True
    g = _edge_subgraph(edges, mask, n_nodes)

    comps = list(nx.weakly_connected_components(g))
    sizes = [len(c) for c in comps] or [0]

    obs_adj, obs_ch2 = _path_continuity(edges, sel)

    null_nc, null_lg, null_lp = np.empty(n_null), np.empty(n_null), np.empty(n_null)
    null_adj, null_ch2 = np.empty(n_null), np.empty(n_null)
    for i in range(n_null):
        pick = rng.choice(n_edges, size=k, replace=False)
        m = np.zeros(n_edges, dtype=bool)
        m[pick] = True
        gn = _edge_subgraph(edges, m, n_nodes)
        cn = list(nx.weakly_connected_components(gn))
        null_nc[i] = len(cn)
        null_lg[i] = max((len(c) for c in cn), default=0)
        null_lp[i] = _longest_path_len(gn)
        null_adj[i], null_ch2[i] = _path_continuity(edges, pick)

    def z(obs, arr):
        sd = arr.std() or 1e-12
        return float((obs - arr.mean()) / sd)

    return ConnectivityResult(
        k=k,
        n_components=len(comps),
        largest_component=max(sizes),
        mean_component_size=float(np.mean(sizes)),
        n_singletons=sum(1 for s in sizes if s <= 1),
        longest_path=_longest_path_len(g),
        null_components_mean=float(null_nc.mean()),
        null_components_std=float(null_nc.std()),
        components_z=z(len(comps), null_nc),
        null_largest_mean=float(null_lg.mean()),
        largest_z=z(max(sizes), null_lg),
        null_longest_path_mean=float(null_lp.mean()),
        longest_path_z=z(_longest_path_len(g), null_lp),
        adjacency=int(obs_adj),
        null_adjacency_mean=float(null_adj.mean()),
        adjacency_z=z(obs_adj, null_adj),
        chain2_frac=float(obs_ch2),
        null_chain2_frac=float(null_ch2.mean()),
        chain2_z=z(obs_ch2, null_ch2),
    )


# --------------------------------------------------------------------------
# D3  DIVERGENCE from per-parameter statistics
# --------------------------------------------------------------------------

@dataclass
class DivergenceResult:
    baseline: str
    k: int
    jaccard: float
    overlap_coef: float          # |A∩B| / k
    expected_overlap: float      # k/n under chance
    overlap_z: float
    spearman: float
    kendall_tau: float

    def verdict(self) -> str:
        if self.overlap_z > 10 and self.overlap_coef > 0.6:
            return (f"REDUNDANT with {self.baseline} - drift selection largely "
                    "reproduces it. Novelty claim fails; method is expensive Fisher.")
        if self.overlap_coef < 0.35:
            return (f"DIVERGENT from {self.baseline} - drift carries substantially "
                    "independent information.")
        return f"PARTIAL overlap with {self.baseline} - independent but correlated."


def divergence(drift: np.ndarray, baseline: np.ndarray, name: str,
               k: int | None = None, top_frac: float = 0.05) -> DivergenceResult:
    from scipy.stats import spearmanr, kendalltau
    from scipy.stats import hypergeom

    n = len(drift)
    assert len(baseline) == n, "baseline must be aligned to the same edge/param set"
    k = k or max(1, int(round(top_frac * n)))

    a = set(np.argsort(-np.abs(drift))[:k].tolist())
    b = set(np.argsort(-np.abs(baseline))[:k].tolist())
    inter = len(a & b)

    # exact hypergeometric null for set overlap
    mean = hypergeom.mean(n, k, k)
    sd = hypergeom.std(n, k, k) or 1e-12

    return DivergenceResult(
        baseline=name,
        k=k,
        jaccard=inter / len(a | b) if (a | b) else 0.0,
        overlap_coef=inter / k,
        expected_overlap=float(mean / k),
        overlap_z=float((inter - mean) / sd),
        spearman=float(spearmanr(np.abs(drift), np.abs(baseline)).statistic),
        kendall_tau=float(kendalltau(np.abs(drift), np.abs(baseline)).statistic),
    )


# --------------------------------------------------------------------------
# S  STABILITY  -- is any of the above just estimation noise?
# --------------------------------------------------------------------------

@dataclass
class StabilityResult:
    n_replicates: int
    mean_pairwise_jaccard: float
    std_pairwise_jaccard: float
    mean_pairwise_spearman: float
    rank_icc: float   # fraction of rank variance that is between-edge

    def verdict(self, thresh: float = 0.6) -> str:
        if self.mean_pairwise_jaccard >= thresh:
            return "STABLE - drift set reproducible across replicates."
        if self.mean_pairwise_jaccard >= 0.35:
            return "MARGINALLY STABLE - increase target batch size before trusting."
        return ("UNSTABLE - drift set is largely estimation noise. "
                "All downstream results are suspect.")


def stability(replicate_scores: Sequence[np.ndarray],
              top_frac: float = 0.05) -> StabilityResult:
    from scipy.stats import spearmanr
    from itertools import combinations

    R = [np.abs(np.asarray(s, float)) for s in replicate_scores]
    n = len(R[0])
    k = max(1, int(round(top_frac * n)))
    sets = [set(np.argsort(-s)[:k].tolist()) for s in R]

    jac, spr = [], []
    for a, b in combinations(range(len(R)), 2):
        u = sets[a] | sets[b]
        jac.append(len(sets[a] & sets[b]) / len(u) if u else 0.0)
        spr.append(spearmanr(R[a], R[b]).statistic)

    ranks = np.vstack([np.argsort(np.argsort(-s)) for s in R]).astype(float)
    between = ranks.mean(axis=0).var()
    within = ranks.var(axis=0).mean()
    icc = float(between / (between + within)) if (between + within) > 0 else 0.0

    return StabilityResult(
        n_replicates=len(R),
        mean_pairwise_jaccard=float(np.mean(jac)) if jac else 1.0,
        std_pairwise_jaccard=float(np.std(jac)) if jac else 0.0,
        mean_pairwise_spearman=float(np.mean(spr)) if spr else 1.0,
        rank_icc=icc,
    )


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_all(src: Circuit,
            tgt: Circuit,
            baselines: dict[str, np.ndarray] | None = None,
            replicates: Sequence[np.ndarray] | None = None,
            drift_kind: str = "rank",
            top_frac: float = 0.05,
            seed: int = 0) -> dict:
    """Run D1-D3 (+S) for one (source, target) circuit pair."""
    rng = np.random.default_rng(seed)
    d = drift_scores(src, tgt, kind=drift_kind)

    out = {
        "drift_kind": drift_kind,
        "top_frac": top_frac,
        "concentration": asdict(concentration(d, rng=rng)),
        "connectivity": asdict(connectivity(src.edges, d, src.n_nodes,
                                            top_frac=top_frac, rng=rng)),
    }
    out["concentration"]["verdict"] = concentration(d, rng=np.random.default_rng(seed)).verdict()
    out["connectivity"]["verdict"] = connectivity(src.edges, d, src.n_nodes,
                                                  top_frac=top_frac,
                                                  rng=np.random.default_rng(seed)).verdict()

    # rerouting decomposition: how much drift is topological vs magnitude?
    app, dis = topological_drift(src, tgt, keep_frac=top_frac)
    out["rerouting"] = {
        "n_appeared": int(app.sum()),
        "n_disappeared": int(dis.sum()),
        "topological_churn_frac": float((app | dis).sum() / src.n_edges),
        "note": ("Fraction of edges crossing the inclusion threshold. This is "
                 "rerouting proper -- the component no per-parameter statistic "
                 "can represent."),
    }

    if baselines:
        out["divergence"] = {}
        for name, b in baselines.items():
            r = divergence(d, b, name, top_frac=top_frac)
            out["divergence"][name] = {**asdict(r), "verdict": r.verdict()}

    if replicates:
        s = stability(replicates, top_frac=top_frac)
        out["stability"] = {**asdict(s), "verdict": s.verdict()}

    return out


def summarize(results: dict) -> str:
    L = []
    c, k = results["concentration"], results["connectivity"]
    L.append("=" * 74)
    L.append(f"DRIFT DIAGNOSTICS  (drift={results['drift_kind']}, "
             f"top_frac={results['top_frac']})")
    L.append("=" * 74)
    L.append("")
    L.append("D1 CONCENTRATION")
    L.append(f"   Gini {c['gini']:.3f}  (null {c['gini_null_mean']:.3f}"
             f" ± {c['gini_null_std']:.3f}, z={c['gini_z']:+.1f})")
    for f in sorted(c["top_mass"]):
        L.append(f"   top {float(f)*100:5.1f}% of edges hold "
                 f"{c['top_mass'][f]*100:5.1f}% of drift "
                 f"(null {c['top_mass_null'][f]*100:.1f}%)")
    L.append(f"   effective support: {c['effective_support']:.0f} / {c['n_edges']} edges")
    L.append(f"   -> {c['verdict']}")
    L.append("")
    L.append("D2 CONNECTIVITY")
    L.append(f"   k={k['k']} edges -> {k['n_components']} components "
             f"(null {k['null_components_mean']:.1f}, z={k['components_z']:+.1f})")
    L.append(f"   largest component {k['largest_component']} nodes "
             f"(null {k['null_largest_mean']:.1f}, z={k['largest_z']:+.1f})")
    L.append(f"   longest path {k['longest_path']} "
             f"(null {k['null_longest_path_mean']:.1f}, z={k['longest_path_z']:+.1f})")
    L.append(f"   chaining edge-pairs {k['adjacency']} "
             f"(null {k['null_adjacency_mean']:.1f}, z={k['adjacency_z']:+.1f})   <-- key")
    L.append(f"   edges in a >=2-chain {k['chain2_frac']*100:.1f}% "
             f"(null {k['null_chain2_frac']*100:.1f}%, z={k['chain2_z']:+.1f})")
    L.append(f"   -> {k['verdict']}")
    L.append("")
    r = results["rerouting"]
    L.append("REROUTING DECOMPOSITION")
    L.append(f"   edges entering circuit:  {r['n_appeared']}")
    L.append(f"   edges leaving circuit:   {r['n_disappeared']}")
    L.append(f"   topological churn:       {r['topological_churn_frac']*100:.2f}% of edges")
    L.append("")
    if "divergence" in results:
        L.append("D3 DIVERGENCE FROM PER-PARAMETER BASELINES")
        for name, d in results["divergence"].items():
            L.append(f"   vs {name:<22} overlap {d['overlap_coef']:.3f} "
                     f"(chance {d['expected_overlap']:.3f}, z={d['overlap_z']:+.1f})  "
                     f"rho={d['spearman']:+.3f}")
            L.append(f"      -> {d['verdict']}")
        L.append("")
    if "stability" in results:
        s = results["stability"]
        L.append("S  STABILITY")
        L.append(f"   pairwise Jaccard {s['mean_pairwise_jaccard']:.3f} "
                 f"± {s['std_pairwise_jaccard']:.3f} over {s['n_replicates']} reps")
        L.append(f"   pairwise Spearman {s['mean_pairwise_spearman']:.3f},  "
                 f"rank ICC {s['rank_icc']:.3f}")
        L.append(f"   -> {s['verdict']}")
        L.append("")
    L.append("=" * 74)
    return "\n".join(L)


def save(results: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(results, indent=2, default=float))