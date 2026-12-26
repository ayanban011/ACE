"""
EAP-IG circuit extraction for adapter-based vision models (ACE).

This module replaces the per-unit activation-patching loops of the original
tracers with Edge Attribution Patching with Integrated Gradients (EAP-IG),
following the ``EAP-IG-activations`` method of

    M. Hanna, S. Pezzelle, Y. Belinkov. "Have Faith in Faithfulness: Going
    Beyond Circuit Overlap When Finding Model Mechanisms." COLM 2024.
    Reference implementation: https://github.com/hannamw/eap-ig (MIT licence).

That implementation is built on TransformerLens and assumes a residual stream,
so it cannot be applied to CNNs or adapter models directly. This file ports
the method to plain PyTorch modules through forward hooks.

What is computed
----------------
The original ACE tracers zero one unit at a time and record the change in the
target-class logit (zero ablation)::

    importance(u, c) = E_{x in class c} [ m(x) - m(x | a_u := 0) ],
    m(x) = logit_c(x)

EAP-IG approximates the same quantity with integrated gradients along the
straight path from the ablated activation (0, or the mean) to the clean one::

    importance(u, c) ~= E_{x in c} [ sum_pos (a_u - a_u^abl) *
                                     (1/S) sum_{k=1..S} dm/da_u (a^abl + k/S (a - a^abl)) ]

For every node layer, one forward/backward pass per IG step yields gradients
for *all* units of that layer and, because each sample's metric uses its own
label, for *all* classes at once. The cost per batch drops from
O(#units x #classes) forward passes to O(#layers x S) forward+backward passes.

Edges keep ACE's definition, the effect of ablating a source unit on the mean
activation of a target unit in the next node layer, and are estimated the same
way with the target activation as the metric. Edges are computed only between
the top-k nodes of each class, as before.

Sign convention: positive importance means ablating the unit *lowers* the
class logit, i.e. the same sign as the original ``base - patched``.

Differences from the original tracers (all intentional)
-------------------------------------------------------
* Node scores are accumulated over all batches before top-k selection,
  instead of taking the union of per-batch top-k sets (order-independent).
* Edge effects are averaged over samples of the class, not the whole batch.
* ViT head edges now depend on the target head (the original used the mean
  over the whole attention output, so every target head got the same weight).
* All adapter dimensions are scored, not a random subset of TOPK of them.

Use ``method="exact"`` to run true zero-ablation patching with the same
interface (slow; for validation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None


# --------------------------------------------------------------------------
# Node layer specification
# --------------------------------------------------------------------------


@dataclass
class NodeLayer:
    """A group of candidate circuit nodes living in one tensor.

    Attributes:
        name: layer key used in node names (e.g. "layer3", "2", "9").
        module: module whose output (or input) holds the activations.
        kind: "channel" | "hidden" | "dim" | "head". Only affects naming and
            grouping; "head" groups the unit axis into ``n_heads`` blocks.
        hook: "output" (forward hook) or "input" (forward pre-hook on the
            module's first positional input).
        unit_axis: axis that indexes units, or "auto" (axis 1 for 4-D
            tensors, last axis otherwise).
        positions: "all" or "cls" (only position 0 of a token sequence is
            ablated, as in the original ViT tracer).
        n_heads: number of heads for kind == "head".
        node_fmt: networkx node-name format, with {layer} and {unit}.
    """

    name: str
    module: nn.Module
    kind: str = "channel"
    hook: str = "output"
    unit_axis: object = "auto"
    positions: str = "all"
    n_heads: Optional[int] = None
    node_fmt: str = "{layer}_ch{unit}"

    # filled at runtime
    n_units: int = field(default=0, init=False)


def _get_tensor(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def _set_tensor(o, t):
    if isinstance(o, tuple):
        return (t,) + tuple(o[1:])
    if isinstance(o, list):
        return [t] + list(o[1:])
    return t


def _canon(t: torch.Tensor, batch_size: int, unit_axis) -> torch.Tensor:
    """Reshape an activation tensor to (B, P, U)."""
    if unit_axis == "auto":
        unit_axis = 1 if t.dim() == 4 else t.dim() - 1
    t = t.movedim(unit_axis, -1)
    return t.reshape(batch_size, -1, t.shape[-1])


def _position_mask(t: torch.Tensor, batch_size: int, layer: NodeLayer) -> torch.Tensor:
    """Mask (same shape as t) selecting the positions that are ablated."""
    if layer.positions == "all":
        return torch.ones_like(t)
    if layer.positions == "cls":
        if t.dim() != 3:
            raise ValueError(f"positions='cls' needs a (B, N, D) tensor, got {tuple(t.shape)}")
        m = torch.zeros_like(t)
        m[:, 0] = 1.0
        return m
    raise ValueError(f"unknown positions={layer.positions}")


def _group_units(s: torch.Tensor, layer: NodeLayer) -> torch.Tensor:
    """(B, U_raw) per-dimension scores -> (B, U) per-node scores."""
    if layer.kind != "head":
        return s
    B, D = s.shape
    return s.reshape(B, layer.n_heads, D // layer.n_heads).sum(-1)


# --------------------------------------------------------------------------
# Hook management
# --------------------------------------------------------------------------


class _Hooks:
    def __init__(self):
        self.handles = []

    def add(self, layer: NodeLayer, fn):
        """fn(tensor) -> tensor or None. Applied to the layer's activation."""
        if layer.hook == "output":
            def hook(m, i, o):
                t = fn(_get_tensor(o))
                return None if t is None else _set_tensor(o, t)
            self.handles.append(layer.module.register_forward_hook(hook))
        elif layer.hook == "input":
            def pre_hook(m, args):
                t = fn(args[0])
                return None if t is None else (t,) + tuple(args[1:])
            self.handles.append(layer.module.register_forward_pre_hook(pre_hook))
        else:
            raise ValueError(layer.hook)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.remove()


# --------------------------------------------------------------------------
# Tracer
# --------------------------------------------------------------------------


def target_logit_metric(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-sample metric: logit of the sample's own class (ACE's metric)."""
    return logits.gather(1, y.view(-1, 1)).squeeze(1)


class EAPIGTracer:
    """EAP-IG circuit extraction for any model with hookable node layers.

    Args:
        model: the trained model (put in eval mode during extraction).
        layers: list of NodeLayer.
        top_k: nodes kept per layer and class.
        ig_steps: integrated-gradient steps for node scores.
        edge_ig_steps: IG steps for edges (1 = plain attribution patching).
        edge_threshold: |w| below which edges are dropped.
        ablation: "zero" (original ACE) or "mean".
        edge_pairs: "same_kind" (consecutive layers of the same kind, as in
            the original tracers) or "consecutive" (forward order).
        metric: per-sample metric fn(logits, y) -> (B,).
        device: torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[NodeLayer],
        top_k: int = 5,
        ig_steps: int = 5,
        edge_ig_steps: int = 1,
        edge_threshold: float = 1e-3,
        ablation: str = "zero",
        edge_pairs: str = "same_kind",
        metric: Callable = target_logit_metric,
        device=None,
    ):
        self.model = model
        self.layers = list(layers)
        self.top_k = top_k
        self.ig_steps = ig_steps
        self.edge_ig_steps = edge_ig_steps
        self.edge_threshold = edge_threshold
        self.ablation = ablation
        self.edge_pairs = edge_pairs
        self.metric = metric
        self.device = device or next(model.parameters()).device
        self.means: Dict[str, torch.Tensor] = {}
        self.timing: Dict[str, float] = {}

    # ---------------- batches ----------------

    def _collect_batches(self, loader, max_batches=None, samples_per_class=None,
                         num_classes=None, generator=None):
        """Materialise the batches used for extraction (kept on CPU).

        If ``samples_per_class`` is given, up to that many samples per class are
        gathered (as in analysis/evaluation.py) and re-batched; otherwise the
        first ``max_batches`` batches of the loader are used.
        """
        if samples_per_class is None:
            batches = []
            for i, (x, y) in enumerate(loader):
                batches.append((x, y))
                if max_batches is not None and len(batches) >= max_batches:
                    break
            return batches

        per_class: Dict[int, List[torch.Tensor]] = {}
        for x, y in loader:
            for xi, yi in zip(x, y):
                c = int(yi)
                lst = per_class.setdefault(c, [])
                if len(lst) < samples_per_class:
                    lst.append(xi)
            if num_classes is not None and len(per_class) == num_classes and all(
                len(v) >= samples_per_class for v in per_class.values()
            ):
                break
        xs, ys = [], []
        for c in sorted(per_class):
            xs.extend(per_class[c])
            ys.extend([c] * len(per_class[c]))
        X = torch.stack(xs)
        Y = torch.tensor(ys, dtype=torch.long)
        bs = getattr(loader, "batch_size", None) or 64
        return [(X[i:i + bs], Y[i:i + bs]) for i in range(0, len(Y), bs)]

    # ---------------- helpers ----------------

    @torch.no_grad()
    def _forward_order_and_shapes(self, x):
        order, shapes = [], {}
        hooks = _Hooks()
        for L in self.layers:
            def fn(t, _L=L):
                if _L.name not in shapes:
                    order.append(_L.name)
                    shapes[_L.name] = t.shape
                return None
            hooks.add(L, fn)
        with hooks:
            self.model(x)
        B = x.shape[0]
        for L in self.layers:
            if L.name not in shapes:
                raise RuntimeError(f"node layer {L.name} never fired during forward")
            t = torch.zeros(shapes[L.name])
            U = _canon(t, B, L.unit_axis).shape[-1]
            L.n_units = L.n_heads if L.kind == "head" else U
        name2layer = {L.name: L for L in self.layers}
        self.layers = [name2layer[n] for n in order]

    @torch.no_grad()
    def compute_means(self, batches):
        """Per-unit mean activations, for ablation='mean'."""
        sums, counts = {}, {}
        hooks = _Hooks()
        for L in self.layers:
            def fn(t, _L=L):
                c = _canon(t, t.shape[0] if t.dim() > 1 else 1, _L.unit_axis)
                c = c.reshape(-1, c.shape[-1])
                sums[_L.name] = sums.get(_L.name, 0) + c.sum(0)
                counts[_L.name] = counts.get(_L.name, 0) + c.shape[0]
                return None
            hooks.add(L, fn)
        with hooks:
            for x, _ in batches:
                self.model(x.to(self.device))
        self.means = {n: sums[n] / counts[n] for n in sums}

    def _ablated(self, t: torch.Tensor, L: NodeLayer) -> torch.Tensor:
        if self.ablation == "zero":
            return torch.zeros_like(t)
        if self.ablation == "mean":
            mu = self.means[L.name]
            ua = 1 if (L.unit_axis == "auto" and t.dim() == 4) else (
                t.dim() - 1 if L.unit_axis == "auto" else L.unit_axis)
            shape = [1] * t.dim()
            shape[ua] = -1
            return mu.view(shape).expand_as(t)
        raise ValueError(self.ablation)

    # ---------------- node scores ----------------

    def _node_scores_eapig(self, batches, num_classes):
        """Returns {layer: (C, U)} mean importance per class and unit."""
        acc = {L.name: torch.zeros(num_classes, L.n_units, dtype=torch.float64) for L in self.layers}
        cnt = torch.zeros(num_classes, dtype=torch.float64)
        S = self.ig_steps

        for x, y in batches:
            x, y = x.to(self.device), y.to(self.device)
            B = x.shape[0]
            cnt += torch.bincount(y.cpu(), minlength=num_classes).double()
            for L in self.layers:
                per_sample = torch.zeros(B, L.n_units, dtype=torch.float64, device="cpu")
                for k in range(1, S + 1):
                    alpha = k / S
                    store = {}

                    def fn(t, _L=L, _alpha=alpha):
                        a = t.detach()
                        abl = self._ablated(a, _L)
                        mask = _position_mask(a, B, _L)
                        delta = (a - abl) * mask
                        new = (a - (1.0 - _alpha) * delta).requires_grad_(True)
                        store["new"], store["delta"] = new, delta
                        return new

                    with _Hooks() as hooks, torch.enable_grad():
                        hooks.add(L, fn)
                        logits = self.model(x)
                        m = self.metric(logits, y).sum()
                        (g,) = torch.autograd.grad(m, store["new"])
                    s = _canon(store["delta"] * g, B, L.unit_axis).sum(1)  # (B, U_raw)
                    per_sample += _group_units(s, L).double().cpu() / S
                acc[L.name].index_add_(0, y.cpu(), per_sample)
        return {n: (v / cnt.clamp(min=1).unsqueeze(1)).float() for n, v in acc.items()}, cnt

    @torch.no_grad()
    def _node_scores_exact(self, batches, num_classes):
        """True zero/mean ablation, one forward per unit (slow; validation)."""
        acc = {L.name: torch.zeros(num_classes, L.n_units, dtype=torch.float64) for L in self.layers}
        cnt = torch.zeros(num_classes, dtype=torch.float64)
        for x, y in batches:
            x, y = x.to(self.device), y.to(self.device)
            B = x.shape[0]
            cnt += torch.bincount(y.cpu(), minlength=num_classes).double()
            base = self.metric(self.model(x), y)
            for L in self.layers:
                per_sample = torch.zeros(B, L.n_units, dtype=torch.float64)
                for u in range(L.n_units):
                    def fn(t, _L=L, _u=u):
                        a = t.clone()
                        abl = self._ablated(a, _L)
                        mask = _position_mask(a, B, _L)
                        c = _canon(mask, B, _L.unit_axis)
                        sel = torch.zeros_like(c)
                        if _L.kind == "head":
                            hd = c.shape[-1] // _L.n_heads
                            sel[..., _u * hd:(_u + 1) * hd] = 1
                        else:
                            sel[..., _u] = 1
                        ua = 1 if (_L.unit_axis == "auto" and a.dim() == 4) else (
                            a.dim() - 1 if _L.unit_axis == "auto" else _L.unit_axis)
                        moved_shape = list(a.movedim(ua, -1).shape)
                        sel = (sel * c).reshape(moved_shape).movedim(-1, ua)
                        return a * (1 - sel) + abl * sel
                    with _Hooks() as hooks:
                        hooks.add(L, fn)
                        out = self.metric(self.model(x), y)
                    per_sample[:, u] = (base - out).double().cpu()
                acc[L.name].index_add_(0, y.cpu(), per_sample)
        return {n: (v / cnt.clamp(min=1).unsqueeze(1)).float() for n, v in acc.items()}, cnt

    # ---------------- edges ----------------

    def _edge_layer_pairs(self) -> List[Tuple[NodeLayer, NodeLayer]]:
        if self.edge_pairs == "consecutive":
            return list(zip(self.layers[:-1], self.layers[1:]))
        pairs = []
        by_kind: Dict[str, List[NodeLayer]] = {}
        for L in self.layers:
            by_kind.setdefault(L.kind, []).append(L)
        for lst in by_kind.values():
            pairs.extend(zip(lst[:-1], lst[1:]))
        return pairs

    def _target_unit_mean(self, t: torch.Tensor, L: NodeLayer, units: torch.Tensor, B: int):
        """Mean activation of a per-sample target unit over ablated positions."""
        mask = _position_mask(t, B, L)
        c = _canon(t * mask, B, L.unit_axis)            # (B, P, U_raw)
        npos = _canon(mask, B, L.unit_axis)[..., 0].sum(1).clamp(min=1)  # (B,)
        if L.kind == "head":
            hd = c.shape[-1] // L.n_heads
            c = c.reshape(B, c.shape[1], L.n_heads, hd).mean(-1)
        vals = c.gather(2, units.view(B, 1, 1).expand(B, c.shape[1], 1)).squeeze(2)
        return vals.sum(1) / npos

    def _edge_scores(self, batches, top: Dict[str, torch.Tensor], num_classes, method):
        """top[layer]: (C, k) indices. Returns {(l1,l2): (C, k1, k2)} edge weights."""
        out = {}
        for L1, L2 in self._edge_layer_pairs():
            k1 = top[L1.name].shape[1]
            k2 = top[L2.name].shape[1]
            acc = torch.zeros(num_classes, k2, L1.n_units, dtype=torch.float64)
            cnt = torch.zeros(num_classes, dtype=torch.float64)
            for x, y in batches:
                x, y = x.to(self.device), y.to(self.device)
                B = x.shape[0]
                cnt += torch.bincount(y.cpu(), minlength=num_classes).double()
                for r in range(k2):
                    tgt_units = top[L2.name][y.cpu(), r].to(self.device)   # (B,)
                    if method == "exact":
                        contrib = self._edge_exact(x, B, L1, L2, tgt_units)
                    else:
                        contrib = self._edge_eapig(x, B, L1, L2, tgt_units)
                    acc[:, r].index_add_(0, y.cpu(), contrib)
            acc = acc / cnt.clamp(min=1).view(-1, 1, 1)
            # gather source top-k: (C, k2, k1) -> (C, k1, k2)
            idx = top[L1.name].unsqueeze(1).expand(-1, k2, -1)
            w = acc.gather(2, idx).permute(0, 2, 1).float()
            out[(L1.name, L2.name)] = w
        return out

    def _edge_eapig(self, x, B, L1, L2, tgt_units):
        S = self.edge_ig_steps
        contrib = torch.zeros(B, L1.n_units, dtype=torch.float64)
        for k in range(1, S + 1):
            alpha = k / S
            store = {}

            def f1(t, _alpha=alpha):
                a = t.detach()
                delta = (a - self._ablated(a, L1)) * _position_mask(a, B, L1)
                new = (a - (1.0 - _alpha) * delta).requires_grad_(True)
                store["new"], store["delta"] = new, delta
                return new

            def f2(t):
                store["t2"] = t
                return None

            with _Hooks() as hooks, torch.enable_grad():
                hooks.add(L1, f1)
                hooks.add(L2, f2)
                self.model(x)
                tgt = self._target_unit_mean(store["t2"], L2, tgt_units, B).sum()
                (g,) = torch.autograd.grad(tgt, store["new"])
            s = _canon(store["delta"] * g, B, L1.unit_axis).sum(1)
            contrib += _group_units(s, L1).double().cpu() / S
        return contrib

    @torch.no_grad()
    def _edge_exact(self, x, B, L1, L2, tgt_units):
        store = {}

        def f2(t):
            store["t2"] = t
            return None

        with _Hooks() as hooks:
            hooks.add(L2, f2)
            self.model(x)
        base = self._target_unit_mean(store["t2"], L2, tgt_units, B)
        contrib = torch.zeros(B, L1.n_units, dtype=torch.float64)
        for u in range(L1.n_units):
            def f1(t, _u=u):
                a = t.clone()
                mask = _position_mask(a, B, L1)
                ua = 1 if (L1.unit_axis == "auto" and a.dim() == 4) else (
                    a.dim() - 1 if L1.unit_axis == "auto" else L1.unit_axis)
                am = a.movedim(ua, -1)
                mm = mask.movedim(ua, -1)
                ab = self._ablated(a, L1).movedim(ua, -1)
                if L1.kind == "head":
                    hd = am.shape[-1] // L1.n_heads
                    sl = slice(_u * hd, (_u + 1) * hd)
                else:
                    sl = slice(_u, _u + 1)
                am = am.clone()
                am[..., sl] = am[..., sl] * (1 - mm[..., sl]) + ab[..., sl] * mm[..., sl]
                return am.movedim(-1, ua)
            with _Hooks() as hooks:
                hooks.add(L1, f1)
                hooks.add(L2, f2)
                self.model(x)
            contrib[:, u] = (base - self._target_unit_mean(store["t2"], L2, tgt_units, B)).double().cpu()
        return contrib

    # ---------------- main entry ----------------

    def extract(self, loader, num_classes: int, max_batches: Optional[int] = 4,
                samples_per_class: Optional[int] = None, method: str = "eap-ig",
                compute_edges: bool = True) -> "CircuitSet":
        """Extract one circuit per class.

        Args:
            loader: DataLoader of (x, y).
            num_classes: number of classes.
            max_batches: batches used when samples_per_class is None.
            samples_per_class: if set, balance samples per class instead.
            method: "eap-ig" (fast) or "exact" (zero-ablation patching).
            compute_edges: also estimate edges between top-k nodes.
        """
        was_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()
        batches = self._collect_batches(loader, max_batches, samples_per_class, num_classes)
        self._forward_order_and_shapes(batches[0][0][:2].to(self.device))
        if self.ablation == "mean":
            self.compute_means(batches)

        t1 = time.perf_counter()
        if method == "exact":
            scores, counts = self._node_scores_exact(batches, num_classes)
        else:
            scores, counts = self._node_scores_eapig(batches, num_classes)
        t2 = time.perf_counter()

        top = {}
        for L in self.layers:
            k = min(self.top_k, L.n_units)
            top[L.name] = scores[L.name].abs().topk(k, dim=1).indices  # (C, k)

        edges = self._edge_scores(batches, top, num_classes, method) if compute_edges else {}
        t3 = time.perf_counter()
        self.timing = {"collect": t1 - t0, "nodes": t2 - t1, "edges": t3 - t2, "total": t3 - t0}
        if was_training:
            self.model.train()
        return CircuitSet(self.layers, scores, top, edges, counts, self.edge_threshold,
                          meta={"method": method, "ig_steps": self.ig_steps,
                                "edge_ig_steps": self.edge_ig_steps, "top_k": self.top_k,
                                "ablation": self.ablation, "edge_pairs": self.edge_pairs})


# --------------------------------------------------------------------------
# Result container and converters
# --------------------------------------------------------------------------


class CircuitSet:
    """Per-class circuits plus the full node-score matrices.

    Attributes:
        scores: {layer: (C, U)} importance of every unit for every class.
        top: {layer: (C, k)} indices of the selected units.
        edges: {(l1, l2): (C, k1, k2)} edge weights between selected units.
        counts: (C,) samples per class used.
    """

    def __init__(self, layers, scores, top, edges, counts, edge_threshold, meta=None):
        self.layers = layers
        self.layer_names = [L.name for L in layers]
        self.fmt = {L.name: L.node_fmt for L in layers}
        self.kind = {L.name: L.kind for L in layers}
        self.scores = scores
        self.top = top
        self.edges = edges
        self.counts = counts
        self.edge_threshold = edge_threshold
        self.meta = meta or {}

    @property
    def classes(self) -> List[int]:
        return [c for c in range(len(self.counts)) if self.counts[c] > 0]

    def node_name(self, layer: str, unit: int) -> str:
        return self.fmt[layer].format(layer=layer, unit=int(unit))

    def to_networkx(self) -> Dict[int, "nx.DiGraph"]:
        """Same format as the original tracers: {cls: nx.DiGraph}.

        Nodes carry ``importance`` and ``layer``; edges carry ``weight``.
        """
        if nx is None:
            raise ImportError("networkx is required")
        out = {}
        for c in self.classes:
            G = nx.DiGraph()
            for layer in self.layer_names:
                for u in self.top[layer][c].tolist():
                    G.add_node(self.node_name(layer, u), layer=layer, kind=self.kind[layer],
                               unit=int(u), importance=float(self.scores[layer][c, u]))
            for (l1, l2), W in self.edges.items():
                for i, u1 in enumerate(self.top[l1][c].tolist()):
                    for j, u2 in enumerate(self.top[l2][c].tolist()):
                        w = float(W[c, i, j])
                        if abs(w) > self.edge_threshold:
                            G.add_edge(self.node_name(l1, u1), self.node_name(l2, u2), weight=w)
            out[c] = G
        return out

    def to_ace_dicts(self, num_classes: Optional[int] = None,
                     layer_key: Callable = lambda name: int(name) if str(name).isdigit() else name,
                     unit_type: Optional[Dict[str, str]] = None) -> List[Dict]:
        """Format used by analysis/evaluation.py: list of
        {"nodes": [(layer, type, id)], "edges": [...], "importance": {node: imp}}."""
        unit_type = unit_type or {}
        C = num_classes or len(self.counts)
        res = []
        for c in range(C):
            if c >= len(self.counts) or self.counts[c] == 0:
                res.append({"nodes": [], "edges": [], "importance": {}})
                continue
            nodes, imp, edges = [], {}, []
            for layer in self.layer_names:
                t = unit_type.get(layer, "attn" if self.kind[layer] == "head" else "mlp")
                for u in self.top[layer][c].tolist():
                    n = (layer_key(layer), t, int(u))
                    nodes.append(n)
                    imp[n] = float(self.scores[layer][c, u])
            for (l1, l2), W in self.edges.items():
                t1 = unit_type.get(l1, "attn" if self.kind[l1] == "head" else "mlp")
                t2 = unit_type.get(l2, "attn" if self.kind[l2] == "head" else "mlp")
                for i, u1 in enumerate(self.top[l1][c].tolist()):
                    for j, u2 in enumerate(self.top[l2][c].tolist()):
                        w = float(W[c, i, j])
                        if abs(w) > self.edge_threshold:
                            edges.append({"source": (layer_key(l1), t1, int(u1)),
                                          "target": (layer_key(l2), t2, int(u2)),
                                          "weight": w})
            res.append({"nodes": nodes, "edges": edges, "importance": imp})
        return res

    def state_dict(self) -> Dict:
        """Picklable summary (no module references)."""
        return {"layer_names": self.layer_names, "fmt": self.fmt, "kind": self.kind,
                "scores": {k: v.cpu() for k, v in self.scores.items()},
                "top": {k: v.cpu() for k, v in self.top.items()},
                "edges": {k: v.cpu() for k, v in self.edges.items()},
                "counts": self.counts.cpu(), "edge_threshold": self.edge_threshold,
                "meta": self.meta}

    @classmethod
    def from_state_dict(cls, d: Dict) -> "CircuitSet":
        obj = cls.__new__(cls)
        obj.layers = None
        obj.layer_names = d["layer_names"]
        obj.fmt, obj.kind = d["fmt"], d["kind"]
        obj.scores, obj.top, obj.edges = d["scores"], d["top"], d["edges"]
        obj.counts, obj.edge_threshold, obj.meta = d["counts"], d["edge_threshold"], d["meta"]
        return obj


# --------------------------------------------------------------------------
# Node-layer builders for the architectures in this repository
# --------------------------------------------------------------------------


def _first_relu(module: nn.Module) -> nn.Module:
    for m in module.modules():
        if isinstance(m, (nn.ReLU, nn.GELU)):
            return m
    raise ValueError("adapter has no ReLU/GELU to hook for hidden units")


def adapter_layers(model: nn.Module, kind: str = "channel", positions: str = "all",
                   names: Optional[Iterable[str]] = None) -> List[NodeLayer]:
    """Node layers on ``model.adapters`` (an nn.ModuleDict).

    kind="channel": units are the adapter's output channels/dims (the nodes of
        circuits/circuit_{resnet,vgg,mobilenet}.py and the ViT "mlp" nodes).
    kind="hidden": units are the adapter's bottleneck neurons (the nodes of
        analysis/evaluation.py, which ablates columns of ``adapter.up``).
    """
    layers = []
    for name, ad in model.adapters.items():
        if names is not None and name not in names:
            continue
        if kind == "hidden":
            # MLPAdapter applies Linear layers to the last dim, so hidden units are
            # always on the last axis (also for channels-last 4-D tensors, e.g. Swin)
            layers.append(NodeLayer(name=name, module=_first_relu(ad), kind="hidden",
                                    unit_axis=-1, positions=positions, node_fmt="{layer}_hid{unit}"))
        elif kind == "channel":
            fmt = "{layer}_mlp_{unit}" if positions == "cls" else "{layer}_ch{unit}"
            layers.append(NodeLayer(name=name, module=ad, kind="channel",
                                    positions=positions, node_fmt=fmt))
        else:
            raise ValueError(kind)
    return layers


def torchvision_vit_head_layers(blocks: Sequence[nn.Module], names=None) -> List[NodeLayer]:
    """Head nodes on torchvision ViT encoder blocks (``block.self_attention``).

    Matches circuits/circuit_vit.py: a head is a contiguous slice of the
    attention module's output, zeroed at all positions. (torchvision fuses the
    output projection, so this slices the projected output.)
    """
    layers = []
    for i, b in enumerate(blocks):
        key = str(i)
        if names is not None and key not in names:
            continue
        att = b.self_attention
        layers.append(NodeLayer(name=f"attn{key}", module=att, kind="head", n_heads=att.num_heads,
                                node_fmt=key + "_head_{unit}"))
    return layers


def timm_vit_head_layers(blocks: Sequence[nn.Module], names=None, prefix="attn") -> List[NodeLayer]:
    """True per-head nodes on timm ViT blocks: the input of ``attn.proj``
    (concatenated head outputs before the output projection). Zeroing one slice
    equals zeroing that head's Q/K/V as in analysis/evaluation.py."""
    layers = []
    for i, b in enumerate(blocks):
        key = str(i)
        if names is not None and key not in names:
            continue
        att = b.attn
        layers.append(NodeLayer(name=f"{prefix}{key}", module=att.proj, kind="head", hook="input",
                                n_heads=att.num_heads, node_fmt=key + "_head_{unit}"))
    return layers
