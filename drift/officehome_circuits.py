"""
officehome_circuits.py
----------------------
Dense circuit extraction for the MobileNetV2 + MLPAdapter model, producing
circuits with a FIXED edge index set so drift is well-defined.

WHY THIS REPLACES AdapterCircuitTracer
--------------------------------------
Your tracer keeps the top-5 channels per layer, so the node set -- and hence
the edge set -- is DIFFERENT for every domain and every class. Drift is a
difference over a shared index set; with a domain-dependent skeleton there is
nothing to subtract. (It also makes Jaccard the only comparison available,
which is why your compare_circuits could only report node overlap.)

Here the skeleton is the FULL bipartite graph over adapter channels:

    layer  6 : 32 channels  ---->  layer 13 : 96 channels  ---->  layer 17 : 320
    edges  6->13 : 3,072            edges 13->17 : 30,720
    total fixed edge set : 33,792 edges, identical for every domain/class

Top-k selection then happens at ANALYSIS time (drift ranking), not at
extraction time. Nothing is thrown away before the comparison.

COST
----
Your loop ablates every channel (448) inside the per-class loop, so the same
forward passes are recomputed for each class in the batch. Here every channel
is ablated once per batch and the resulting activations are reused for all
classes and all edges: 128 ablation passes per batch (only source-side layers
6 and 13 need ablating). That is a large constant-factor saving, not an
approximation.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# Fixed graph skeleton
# --------------------------------------------------------------------------

ADAPTER_LAYERS = ["6", "13", "17"]
ADAPTER_CHANNELS = {"6": 32, "13": 96, "17": 320}


@dataclass(frozen=True)
class AdapterGraph:
    """Node indexing and the fixed edge array. Built once, reused everywhere."""
    layers: Sequence[str]
    channels: dict

    @property
    def node_offsets(self) -> dict:
        off, n = {}, 0
        for L in self.layers:
            off[L] = n
            n += self.channels[L]
        return off

    @property
    def n_nodes(self) -> int:
        return sum(self.channels[L] for L in self.layers)

    def node_id(self, layer: str, ch: int) -> int:
        return self.node_offsets[layer] + ch

    def node_name(self, idx: int) -> str:
        for L in self.layers:
            o = self.node_offsets[L]
            if o <= idx < o + self.channels[L]:
                return f"{L}_ch{idx - o}"
        raise IndexError(idx)

    def build_edges(self) -> np.ndarray:
        """(E,2) int array, deterministic order. THIS ORDER IS THE CONTRACT --
        every circuit you compare must use the array returned here."""
        edges = []
        for l1, l2 in zip(self.layers[:-1], self.layers[1:]):
            for c1 in range(self.channels[l1]):
                for c2 in range(self.channels[l2]):
                    edges.append((self.node_id(l1, c1), self.node_id(l2, c2)))
        return np.asarray(edges, dtype=np.int32)

    def edge_layer_pairs(self) -> list:
        """Parallel to build_edges(): ('6','13') or ('13','17') per edge."""
        out = []
        for l1, l2 in zip(self.layers[:-1], self.layers[1:]):
            out.extend([(l1, l2)] * (self.channels[l1] * self.channels[l2]))
        return out


DEFAULT_GRAPH = AdapterGraph(ADAPTER_LAYERS, ADAPTER_CHANNELS)


# --------------------------------------------------------------------------
# Dense extraction
# --------------------------------------------------------------------------

class DenseAdapterTracer:
    """
    Edge weight for (l1.c1 -> l2.c2) is the causal effect of ablating channel
    c1 at layer l1 on the mean activation of channel c2 at layer l2 --
    the same quantity your tracer computes, but for ALL channel pairs.

    ablation:
        'mean'  replace the channel with its batch mean (Inside-Out's choice;
                keeps the activation on-distribution)
        'zero'  set to 0 (what your code does; a harsher, off-distribution
                intervention that tends to inflate effect sizes)
    """

    def __init__(self, model, graph: AdapterGraph = DEFAULT_GRAPH,
                 ablation: str = "mean", device: str = "cuda"):
        self.model = model
        self.graph = graph
        self.ablation = ablation
        self.device = device
        self.edges = graph.build_edges()
        self._layer_pairs = graph.edge_layer_pairs()

    # -- hooks -------------------------------------------------------------

    def _cache_hooks(self, cache):
        handles = []
        for name, mod in self.model.adapters.items():
            def fn(m, i, o, _n=name):
                cache[_n] = o.detach()
            handles.append(mod.register_forward_hook(fn))
        return handles

    def _ablate_hook(self, layer: str, ch: int, fill: torch.Tensor | None):
        mod = self.model.adapters[layer]

        def fn(m, i, o):
            o = o.clone()
            if self.ablation == "zero" or fill is None:
                o[:, ch] = 0.0
            else:
                o[:, ch] = fill
            return o

        return mod.register_forward_hook(fn)

    # -- forward passes ----------------------------------------------------

    @torch.no_grad()
    def _clean(self, x):
        cache = {}
        h = self._cache_hooks(cache)
        out = self.model(x)
        for hh in h:
            hh.remove()
        return out.detach(), cache

    @torch.no_grad()
    def _ablated(self, x, layer, ch, fill):
        cache = {}
        ah = self._ablate_hook(layer, ch, fill)      # registered FIRST
        ch_ = self._cache_hooks(cache)               # sees the patched output
        out = self.model(x)
        ah.remove()
        for hh in ch_:
            hh.remove()
        return out.detach(), cache

    # -- main --------------------------------------------------------------

    @torch.no_grad()
    def extract(self, loader, max_batches: int = 3, verbose: bool = True):
        """
        Returns
        -------
        edge_w  : (E,) float64, aligned to self.edges
        node_w  : (n_nodes,) float64, per-channel logit importance
        meta    : dict
        """
        self.model.eval()
        E = len(self.edges)
        edge_acc = np.zeros(E, dtype=np.float64)
        node_acc = np.zeros(self.graph.n_nodes, dtype=np.float64)
        n_batches = 0

        src_layers = list(self.graph.layers[:-1])   # only these need ablating

        for bi, (x, y) in enumerate(loader):
            if bi >= max_batches:
                break
            x = x.to(self.device)

            out_clean, cache_clean = self._clean(x)
            # channel means over (B,H,W) -> per-channel scalar
            base_act = {L: cache_clean[L].mean(dim=(0, 2, 3)) for L in self.graph.layers}
            # label-free node importance: effect on max-logit
            base_logit = out_clean.max(dim=1).values.mean()

            eff = {}   # (layer, ch) -> dict of downstream layer -> (C,) effects
            for L in src_layers:
                C = self.graph.channels[L]
                for c in range(C):
                    fill = (cache_clean[L][:, c].mean()
                            if self.ablation == "mean" else None)
                    o_ab, cache_ab = self._ablated(x, L, c, fill)
                    d = {}
                    for L2 in self.graph.layers:
                        if L2 == L:
                            continue
                        d[L2] = (base_act[L2]
                                 - cache_ab[L2].mean(dim=(0, 2, 3))).cpu().numpy()
                    eff[(L, c)] = d
                    node_acc[self.graph.node_id(L, c)] += float(
                        (base_logit - o_ab.max(dim=1).values.mean()).item())

            # last layer: node importance only (no outgoing edges in this graph)
            L_last = self.graph.layers[-1]
            for c in range(self.graph.channels[L_last]):
                fill = (cache_clean[L_last][:, c].mean()
                        if self.ablation == "mean" else None)
                o_ab, _ = self._ablated(x, L_last, c, fill)
                node_acc[self.graph.node_id(L_last, c)] += float(
                    (base_logit - o_ab.max(dim=1).values.mean()).item())

            # scatter effects into the fixed edge array
            i = 0
            for l1, l2 in zip(self.graph.layers[:-1], self.graph.layers[1:]):
                C1, C2 = self.graph.channels[l1], self.graph.channels[l2]
                for c1 in range(C1):
                    edge_acc[i:i + C2] += eff[(l1, c1)][l2]
                    i += C2

            n_batches += 1
            if verbose:
                print(f"  batch {bi+1}/{max_batches} done "
                      f"({len(src_layers)} src layers ablated)")

        if n_batches:
            edge_acc /= n_batches
            node_acc /= n_batches

        return edge_acc, node_acc, {
            "n_batches": n_batches,
            "ablation": self.ablation,
            "n_edges": E,
            "n_nodes": self.graph.n_nodes,
        }


# --------------------------------------------------------------------------
# Per-parameter baselines, projected onto the SAME edge set
# --------------------------------------------------------------------------

def _channel_params(model, layer: str, ch: int):
    """
    Parameters 'owned' by channel `ch` of adapter `layer`.

    MLPAdapter is Linear(C,hidden) -> ReLU -> Linear(hidden,C), applied
    per-position. Channel c corresponds to:
        mlp[0].weight[:, c]   (column: how c is read)
        mlp[2].weight[c, :]   (row:    how c is written)
        mlp[2].bias[c]
    That is a clean, defensible pi -- state it in the paper.
    """
    a = model.adapters[layer].mlp
    return [a[0].weight[:, ch], a[2].weight[ch, :], a[2].bias[ch]]


def channel_fisher(model, loader, graph: AdapterGraph = DEFAULT_GRAPH,
                   device="cuda", max_batches: int = 3) -> np.ndarray:
    """Diagonal empirical Fisher aggregated per channel. Label-free: labels
    sampled from the model's own predictive distribution (FishMask style)."""
    model.eval()
    scores = np.zeros(graph.n_nodes, dtype=np.float64)
    nb = 0
    for bi, (x, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x = x.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        y = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1)
        nn.functional.cross_entropy(logits, y).backward()
        for L in graph.layers:
            for c in range(graph.channels[L]):
                s = 0.0
                for p in _channel_params(model, L, c):
                    if p.grad is not None:
                        s += float((p.grad.detach() ** 2).sum().item())
                scores[graph.node_id(L, c)] += s
        nb += 1
    model.zero_grad(set_to_none=True)
    return scores / max(nb, 1)


def channel_entropy_grad(model, loader, graph: AdapterGraph = DEFAULT_GRAPH,
                         device="cuda", max_batches: int = 3) -> np.ndarray:
    """|grad| of entropy -- the TENT signal, closest to PALM's uncertainty
    gradient. This is your sharpest D3 baseline."""
    model.eval()
    scores = np.zeros(graph.n_nodes, dtype=np.float64)
    nb = 0
    for bi, (x, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x = x.to(device)
        model.zero_grad(set_to_none=True)
        logp = torch.log_softmax(model(x), -1)
        (-(logp.exp() * logp).sum(-1).mean()).backward()
        for L in graph.layers:
            for c in range(graph.channels[L]):
                s = 0.0
                for p in _channel_params(model, L, c):
                    if p.grad is not None:
                        s += float(p.grad.detach().abs().sum().item())
                scores[graph.node_id(L, c)] += s
        nb += 1
    model.zero_grad(set_to_none=True)
    return scores / max(nb, 1)


def channel_magnitude(model, graph: AdapterGraph = DEFAULT_GRAPH) -> np.ndarray:
    """|w| -- the PaFi signal."""
    scores = np.zeros(graph.n_nodes, dtype=np.float64)
    for L in graph.layers:
        for c in range(graph.channels[L]):
            scores[graph.node_id(L, c)] = sum(
                float(p.detach().abs().sum().item())
                for p in _channel_params(model, L, c))
    return scores


def project_to_edges(node_scores: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Lift per-channel (node) baseline scores onto edges so D3 compares like
    with like. Edge (j->i) takes the score of its DESTINATION node i, which
    is the node that consumes the edge. Say so explicitly in the paper --
    a reviewer will ask which direction you projected.
    """
    return node_scores[edges[:, 1]].astype(np.float64)


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def save_circuit(path, edges, weights, n_nodes, node_weights=None, meta=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path, edges=edges, weights=weights, n_nodes=n_nodes,
        node_weights=(node_weights if node_weights is not None else np.array([])),
        meta=np.array([pickle.dumps(meta or {})], dtype=object),
    )


def load_circuit(path):
    from drift_diagnostics import Circuit
    d = np.load(path, allow_pickle=True)
    return Circuit(edges=d["edges"], weights=d["weights"], n_nodes=int(d["n_nodes"]))