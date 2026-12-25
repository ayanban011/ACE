"""Learner construction, seeded training, evaluation and caching.

Builds on analysis/evaluation.py (AdapterWrappedModel, train_learner,
extract_circuits_ace) so the TPAMI experiments use exactly the conference
pipeline, with seeds controlled explicitly.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "circuits"))
import evaluation as ev  # noqa: E402
from eap_ig import CircuitSet  # noqa: E402

from experiments.common.data import DomainData, set_global_seed  # noqa: E402

REGULARIZATIONS = {"none": (0.0, 0.0), "dropout": (0.5, 0.0), "weight_decay": (0.0, 1e-4)}


def build_learner(arch: str, num_classes: int, reg: str = "none", s_init: int = 0,
                  pretrained: bool = True) -> "ev.AdapterWrappedModel":
    """Adapters and head are initialised from ``s_init``; the frozen backbone
    is the same pretrained network for every seed."""
    dropout, _ = REGULARIZATIONS[reg]
    set_global_seed(s_init)
    return ev.AdapterWrappedModel(arch=arch, num_classes=num_classes, bottleneck_ratio=4,
                                  num_adapter_layers=4, dropout_rate=dropout,
                                  pretrained=pretrained)


def trainable_state(model) -> Dict[str, torch.Tensor]:
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    keep = {n for n in keep if n.startswith(("adapters.", "head."))}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}


class Run:
    """One trained learner: (dataset, target, arch, objective, reg, s_init, s_data)."""

    def __init__(self, out_dir, dataset, target, arch, objective, reg="none",
                 s_init=0, s_data=0, pretrained=True):
        self.dataset, self.target, self.arch = dataset, target, arch
        self.objective, self.reg = objective, reg
        self.s_init, self.s_data, self.pretrained = s_init, s_data, pretrained
        tag = f"{arch}_{objective}_{reg}_i{s_init}_d{s_data}"
        self.dir = Path(out_dir) / dataset / f"target_{target}" / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.info: Dict = {}

    # ---------------- training ----------------

    def train_or_load(self, data: DomainData, epochs: int, lr: float, device):
        ckpt, meta = self.dir / "trainable.pt", self.dir / "info.json"
        self.model = build_learner(self.arch, data.num_classes, self.reg, self.s_init,
                                   self.pretrained).to(device)
        if ckpt.exists() and meta.exists():
            self.model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
            self.info = json.loads(meta.read_text())
            return self
        _, wd = REGULARIZATIONS[self.reg]
        set_global_seed(10_000 + self.s_data)  # dropout masks, DANN discriminator init
        ev.train_learner(self.model, data.train_loaders(self.s_data), self.objective,
                         num_epochs=epochs, lr=lr, weight_decay=wd, device=device)
        self.info = self.evaluate(data, device)
        torch.save(trainable_state(self.model), ckpt)
        meta.write_text(json.dumps(self.info, indent=2))
        return self

    def evaluate(self, data: DomainData, device) -> Dict:
        src = {d: ev.evaluate_domain(self.model, dl, device) for d, dl in data.eval_loaders().items()}
        return {"ood_acc": ev.evaluate_domain(self.model, data.test_loader(), device),
                "id_acc": float(np.mean(list(src.values()))), "id_acc_per_domain": src,
                "arch": self.arch, "objective": self.objective, "reg": self.reg,
                "s_init": self.s_init, "s_data": self.s_data}

    # ---------------- circuits ----------------

    def circuits(self, data: DomainData, device, s_ace=0, top_k=5, samples_per_class=64,
                 ig_steps=5, edge_ig_steps=1, method="eap-ig", edge_threshold=1e-4):
        """{domain: (ace_dicts, CircuitSet)} for every source domain (cached)."""
        out = {}
        for d, loader in data.eval_loaders(shuffle_seed=s_ace).items():
            f = self.dir / f"circuits_{d}_a{s_ace}_k{top_k}_{method}_S{ig_steps}.pt"
            if f.exists():
                blob = torch.load(f, weights_only=False)
                out[d] = (blob["ace"], CircuitSet.from_state_dict(blob["cs"]))
                continue
            ace, cs = ev.extract_circuits_ace(
                self.model, loader, num_classes=data.num_classes, top_k=top_k,
                edge_threshold=edge_threshold, num_samples_per_class=samples_per_class,
                device=device, method=method, ig_steps=ig_steps, edge_ig_steps=edge_ig_steps,
                return_circuit_set=True)
            torch.save({"ace": ace, "cs": cs.state_dict()}, f)
            out[d] = (ace, cs)
        return out
