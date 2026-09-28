#!/usr/bin/env python3
"""
run_officehome.py
-----------------
End-to-end pipeline for the drift diagnostics on Office-Home + MobileNetV2.

THE CONCEPTUAL FIX
------------------
Your current script trains THREE SEPARATE MODELS (Art, Clipart, Real_World)
and compares their circuits. That is not drift. Comparing circuits across
independently trained models conflates three things:

    domain shift  +  training stochasticity  +  different converged solutions

and you cannot attribute the difference to the shift. It is also not the
adaptation setting: at deployment you have ONE model meeting a new domain,
not two models.

Drift is:  one fixed theta, two data distributions.

    model trained on Art
      |-- extract circuit on Art  data   -> C_source
      |-- extract circuit on Clipart data -> C_target      <- SAME WEIGHTS
      drift = delta(C_source, C_target)

That is what this script does. The multi-model comparison is still useful,
but as a SEPARATE control that upper-bounds how much of the observed
difference is training noise rather than shift -- run with --control.

Usage
    python run_officehome.py --train --source Art
    python run_officehome.py --extract --source Art --targets Clipart Real_World
    python run_officehome.py --diagnose --source Art --targets Clipart Real_World
    python run_officehome.py --all --source Art --targets Clipart Real_World
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

from drift_diagnostics import Circuit, run_all, summarize, save, drift_scores
from officehome_circuits import (
    DEFAULT_GRAPH, DenseAdapterTracer, channel_fisher, channel_entropy_grad,
    channel_magnitude, project_to_edges, save_circuit, load_circuit,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "./OfficeHomeDataset_10072016"
SAVE_DIR = "./outputs_officehome_try"
NUM_CLASSES = 65
BATCH_SIZE = 256
SEED = 42


# --------------------------------------------------------------------------
# Model (unchanged from yours)
# --------------------------------------------------------------------------

class MLPAdapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))

    def forward(self, x):
        B, C, H, W = x.shape
        out = self.mlp(x.permute(0, 2, 3, 1).reshape(-1, C))
        return x + out.view(B, H, W, C).permute(0, 3, 1, 2)


class MobileNetV2_Adapter(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        base = models.mobilenet_v2(weights="IMAGENET1K_V1")
        for p in base.features.parameters():
            p.requires_grad = False
        self.features = base.features
        self.adapters = nn.ModuleDict({
            "6": MLPAdapter(32), "13": MLPAdapter(96), "17": MLPAdapter(320)})
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        for name, layer in self.features._modules.items():
            x = layer(x)
            if name in self.adapters:
                x = self.adapters[name](x)
        return self.classifier(torch.flatten(self.pool(x), 1))


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

TRANSFORM_TRAIN = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# NOTE: no augmentation for extraction. RandomHorizontalFlip would inject
# variance into the circuit and inflate apparent drift.
TRANSFORM_EVAL = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def get_loaders(domain: str, train_tf=True, batch_size=BATCH_SIZE):
    ds = datasets.ImageFolder(f"{DATA_ROOT}/{domain}",
                              transform=TRANSFORM_TRAIN if train_tf else TRANSFORM_EVAL)
    g = torch.Generator().manual_seed(SEED)
    ntr = int(0.8 * len(ds))
    tr, te = random_split(ds, [ntr, len(ds) - ntr], generator=g)
    return (DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=4),
            DataLoader(te, batch_size=batch_size, num_workers=4))


# --------------------------------------------------------------------------
# Training  (early stopping FIXED)
# --------------------------------------------------------------------------

def train(source: str, epochs: int = 200, patience: int = 10, lr: float = 1e-3):
    """
    Your loop had:

        if val_acc > best_val: ... else: break

    which exits the moment a single epoch fails to improve -- with best_val
    initialised to 0 the model trains for roughly one or two epochs. The
    patience_counter was declared but never incremented or tested. Circuits
    from an undertrained model are close to meaningless for drift analysis,
    so this matters more than it looks.
    """
    torch.manual_seed(SEED)
    model = MobileNetV2_Adapter().to(DEVICE)
    tr, te = get_loaders(source, train_tf=True)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best, bad = 0.0, 0
    ckpt = Path(SAVE_DIR) / f"model_{source}.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(epochs):
        model.train()
        corr = tot = 0
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            crit(out, y).backward()
            opt.step()
            corr += (out.argmax(1) == y).sum().item(); tot += y.size(0)
        train_acc = corr / tot

        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for x, y in te:
                x, y = x.to(DEVICE), y.to(DEVICE)
                corr += (model(x).argmax(1) == y).sum().item(); tot += y.size(0)
        val_acc = corr / tot

        print(f"epoch {ep+1:3d}  train {train_acc:.3f}  val {val_acc:.3f}"
              + ("  *" if val_acc > best else ""))

        if val_acc > best:
            best, bad = val_acc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop: {patience} epochs without improvement")
                break

    print(f"best val acc {best:.3f} -> {ckpt}")
    return ckpt


def load_model(source: str):
    m = MobileNetV2_Adapter().to(DEVICE)
    m.load_state_dict(torch.load(Path(SAVE_DIR) / f"model_{source}.pth",
                                 map_location=DEVICE))
    m.eval()
    return m


@torch.no_grad()
def accuracy(model, loader):
    corr = tot = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        corr += (model(x).argmax(1) == y).sum().item(); tot += y.size(0)
    return corr / max(tot, 1)


# --------------------------------------------------------------------------
# Extraction: ONE model, MANY domains
# --------------------------------------------------------------------------

def extract(source: str, targets: list, max_batches: int = 3,
            n_replicates: int = 3, ablation: str = "mean"):
    model = load_model(source)
    tracer = DenseAdapterTracer(model, DEFAULT_GRAPH, ablation=ablation,
                                device=DEVICE)
    out = Path(SAVE_DIR) / "circuits"
    out.mkdir(parents=True, exist_ok=True)

    domains = [source] + list(targets)
    accs = {}

    for dom in domains:
        _, eval_loader = get_loaders(dom, train_tf=False)
        accs[dom] = accuracy(model, eval_loader)
        print(f"\n[{dom}] acc of {source}-trained model: {accs[dom]:.3f}")

        # replicates = independent data batches, SAME weights.
        # This is what the stability diagnostic needs: repeated noisy
        # estimates of one quantity, not different quantities.
        for r in range(n_replicates):
            torch.manual_seed(SEED + r)
            loader, _ = get_loaders(dom, train_tf=False,
                                    batch_size=BATCH_SIZE)
            print(f"  replicate {r}")
            ew, nw, meta = tracer.extract(loader, max_batches=max_batches)
            meta.update(domain=dom, source_model=source, replicate=r,
                        acc=accs[dom])
            save_circuit(out / f"{source}__{dom}__r{r}.npz",
                         tracer.edges, ew, DEFAULT_GRAPH.n_nodes, nw, meta)

    # per-parameter baselines on the SOURCE domain
    src_loader, _ = get_loaders(source, train_tf=False)
    np.savez_compressed(
        out / f"{source}__baselines.npz",
        fisher=channel_fisher(model, src_loader, DEFAULT_GRAPH, DEVICE, max_batches),
        entropy_grad=channel_entropy_grad(model, src_loader, DEFAULT_GRAPH, DEVICE, max_batches),
        magnitude=channel_magnitude(model, DEFAULT_GRAPH))

    (out / f"{source}__acc.json").write_text(json.dumps(accs, indent=2))
    print(f"\nwrote circuits to {out}")
    return accs


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def diagnose(source: str, targets: list, top_frac: float = 0.05,
             drift_kind: str = "rank", n_replicates: int = 3):
    cdir = Path(SAVE_DIR) / "circuits"
    b = np.load(cdir / f"{source}__baselines.npz")
    src = load_circuit(cdir / f"{source}__{source}__r0.npz")

    baselines = {
        "fisher": project_to_edges(b["fisher"], src.edges),
        "entropy_grad": project_to_edges(b["entropy_grad"], src.edges),
        "weight_magnitude": project_to_edges(b["magnitude"], src.edges),
    }

    all_res = {}
    for tgt_dom in targets:
        print("\n" + "#" * 74)
        print(f"# DRIFT: {source} (train) -> {tgt_dom} (target), one fixed model")
        print("#" * 74)
        tgt = load_circuit(cdir / f"{source}__{tgt_dom}__r0.npz")

        reps = []
        for r in range(n_replicates):
            a = load_circuit(cdir / f"{source}__{source}__r{r}.npz")
            c = load_circuit(cdir / f"{source}__{tgt_dom}__r{r}.npz")
            reps.append(drift_scores(a, c, kind=drift_kind))

        res = run_all(src, tgt, baselines=baselines, replicates=reps,
                      drift_kind=drift_kind, top_frac=top_frac)
        print(summarize(res))
        save(res, Path(SAVE_DIR) / f"diagnostics_{source}_to_{tgt_dom}.json")
        all_res[tgt_dom] = res

    # in-domain control: source vs source, different batches.
    # Whatever drift you see here is pure estimation noise -- the real
    # cross-domain drift has to clear this floor to mean anything.
    print("\n" + "#" * 74)
    print(f"# CONTROL: {source} -> {source} (no shift; this is the noise floor)")
    print("#" * 74)
    src_b = load_circuit(cdir / f"{source}__{source}__r1.npz")
    ctrl = run_all(src, src_b, baselines=baselines, drift_kind=drift_kind,
                   top_frac=top_frac)
    print(summarize(ctrl))
    save(ctrl, Path(SAVE_DIR) / f"diagnostics_{source}_control.json")

    _compare(all_res, ctrl, source, targets)
    return all_res


def _compare(all_res, ctrl, source, targets):
    print("\n" + "=" * 74)
    print("SUMMARY: cross-domain drift vs in-domain noise floor")
    print("=" * 74)
    cg = ctrl["concentration"]["gini"]
    ca = ctrl["connectivity"]["adjacency_z"]
    print(f"{'domain':<16}{'gini':>8}{'top1%':>9}{'chain_z':>10}{'churn%':>9}")
    print(f"{'CONTROL':<16}{cg:>8.3f}"
          f"{ctrl['concentration']['top_mass'][0.01]*100:>8.1f}%"
          f"{ca:>10.1f}"
          f"{ctrl['rerouting']['topological_churn_frac']*100:>8.2f}")
    for d in targets:
        r = all_res[d]
        print(f"{d:<16}{r['concentration']['gini']:>8.3f}"
              f"{r['concentration']['top_mass'][0.01]*100:>8.1f}%"
              f"{r['connectivity']['adjacency_z']:>10.1f}"
              f"{r['rerouting']['topological_churn_frac']*100:>8.2f}")
    print("\nIf cross-domain rows do not clearly exceed CONTROL, the measured")
    print("drift is extraction noise and nothing downstream is interpretable.")
    print("=" * 74)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", default="Art")
    ap.add_argument("--targets", nargs="*", default=["Clipart", "Real_World"])
    ap.add_argument("--max-batches", type=int, default=3)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--drift-kind", default="rank",
                    choices=["rank", "magnitude", "topological"])
    ap.add_argument("--ablation", default="mean", choices=["mean", "zero"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    a = ap.parse_args()

    if a.train or a.all:
        train(a.source, epochs=a.epochs, patience=a.patience)
    if a.extract or a.all:
        extract(a.source, a.targets, a.max_batches, a.replicates, a.ablation)
    if a.diagnose or a.all:
        diagnose(a.source, a.targets, a.top_frac, a.drift_kind, a.replicates)
    if not any([a.train, a.extract, a.diagnose, a.all]):
        ap.print_help()


if __name__ == "__main__":
    main()