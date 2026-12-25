"""
Validate EAP-IG circuit extraction against exact zero-ablation patching.

Runs on CPU in a few minutes with small randomly initialised backbones (no
downloads, no datasets): a ResNet-18 at 64x64 and a 4-block timm ViT at 32x32,
each with residual MLP adapters, trained briefly on a synthetic 5-class task.

For every node layer it reports, averaged over classes:
  * Spearman rho between EAP-IG and exact importance over all units,
  * overlap of the top-k sets,
  * Spearman rho between EAP-IG and exact edge weights (top-k nodes),
  * wall-clock time of both methods.

Usage:
    python tests/validate_eap_ig.py            # full check
    python tests/validate_eap_ig.py --quick    # smaller, for CI
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "circuits"))
from eap_ig import EAPIGTracer, adapter_layers, timm_vit_head_layers  # noqa: E402


# ---------------- synthetic data ----------------

def synthetic_images(n, num_classes, size, seed):
    """Class-dependent colour blobs + noise, so the task is learnable."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = 0.5 * torch.randn(n, 3, size, size, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    for c in range(num_classes):
        ang = 2 * np.pi * c / num_classes
        cx, cy = 0.5 * np.cos(ang), 0.5 * np.sin(ang)
        blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.1)
        idx = y == c
        x[idx, c % 3] += 2.0 * blob
    return x, y


# ---------------- tiny models (same adapter designs as the repo) ----------------

class ConvAdapter(nn.Module):
    """circuits/circuit_*.py style: MLP over channels of a 4-D map, residual."""
    def __init__(self, c):
        super().__init__()
        h = max(c // 4, 16)
        self.mlp = nn.Sequential(nn.Linear(c, h), nn.ReLU(), nn.Linear(h, c))

    def forward(self, x):
        B, C, H, W = x.shape
        o = self.mlp(x.permute(0, 2, 3, 1).reshape(-1, C)).view(B, H, W, C).permute(0, 3, 1, 2)
        return x + o


class TinyResNetAdapter(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        from torchvision.models import resnet18
        b = resnet18(weights=None)  # trained end-to-end here: a frozen random backbone does not learn
        self.stem = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.adapters = nn.ModuleDict({"layer2": ConvAdapter(128), "layer3": ConvAdapter(256),
                                       "layer4": ConvAdapter(512)})
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.layer1(self.stem(x))
        x = self.adapters["layer2"](self.layer2(x))
        x = self.adapters["layer3"](self.layer3(x))
        x = self.adapters["layer4"](self.layer4(x))
        return self.classifier(F.adaptive_avg_pool2d(x, 1).flatten(1))


class TokenAdapter(nn.Module):
    """analysis/evaluation.py style: down -> ReLU -> up, residual."""
    def __init__(self, d, r=4):
        super().__init__()
        self.down = nn.Linear(d, d // r, bias=False)
        self.up = nn.Linear(d // r, d, bias=False)
        self.act = nn.ReLU()

    def forward(self, z):
        return self.up(self.act(self.down(z))) + z


class TinyViTAdapter(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=32,
                                     patch_size=8, depth=4, num_classes=0)
        for p in self.vit.parameters():
            p.requires_grad = False
        d = self.vit.embed_dim
        self.adapters = nn.ModuleDict({str(i): TokenAdapter(d) for i in (1, 2, 3)})
        self.head = nn.Linear(d, num_classes)

    def forward(self, x):
        v = self.vit
        z = v.patch_embed(x)
        z = v._pos_embed(z)
        for i, blk in enumerate(v.blocks):
            z = blk(z)
            if str(i) in self.adapters:
                z = self.adapters[str(i)](z)
        z = v.norm(z)
        return self.head(z[:, 0])


def train(model, loader, epochs, lr=3e-3):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = np.mean([(model(x).argmax(1) == y).float().mean().item() for x, y in loader])
    return acc


# ---------------- comparison ----------------

def compare(name, model, layers_fn, loader, num_classes, top_k, ig_steps_list, n_batches):
    print(f"\n=== {name} ===")
    exact_tr = EAPIGTracer(model, layers_fn(), top_k=top_k)
    t0 = time.perf_counter()
    ex = exact_tr.extract(loader, num_classes, max_batches=n_batches, method="exact")
    t_exact = time.perf_counter() - t0
    print(f"exact patching: {t_exact:.1f}s  (nodes {exact_tr.timing['nodes']:.1f}s, "
          f"edges {exact_tr.timing['edges']:.1f}s)")

    rows = []
    for S in ig_steps_list:
        tr = EAPIGTracer(model, layers_fn(), top_k=top_k, ig_steps=S, edge_ig_steps=S)
        t0 = time.perf_counter()
        ap = tr.extract(loader, num_classes, max_batches=n_batches, method="eap-ig")
        t_ap = time.perf_counter() - t0
        for L in ex.layer_names:
            rhos, overlaps = [], []
            for c in ex.classes:
                a = ap.scores[L][c].numpy()
                e = ex.scores[L][c].numpy()
                rhos.append(spearmanr(a, e)[0])
                overlaps.append(len(set(ap.top[L][c].tolist()) & set(ex.top[L][c].tolist())) / top_k)
            rows.append((S, L, np.nanmean(rhos), np.mean(overlaps)))
        # edges: compare on the exact top-k node sets (re-run EAP-IG edges with exact tops)
        e_rhos = []
        tr_edges = EAPIGTracer(model, layers_fn(), top_k=top_k, edge_ig_steps=S)
        tr_edges._forward_order_and_shapes(next(iter(loader))[0][:2])
        batches = tr_edges._collect_batches(loader, n_batches)
        ap_e = tr_edges._edge_scores(batches, ex.top, num_classes, "eap-ig")
        for key, W in ex.edges.items():
            for c in ex.classes:
                r = spearmanr(ap_e[key][c].flatten().numpy(), W[c].flatten().numpy())[0]
                e_rhos.append(r)
        print(f"EAP-IG (S={S}): {t_ap:.1f}s  -> {t_exact / t_ap:.1f}x faster; "
              f"edge Spearman vs exact = {np.nanmean(e_rhos):.3f}")
    print(f"{'IG steps':>8} | {'layer':>8} | {'node Spearman':>13} | {'top-%d overlap' % top_k:>13}")
    for S, L, r, o in rows:
        print(f"{S:>8} | {L:>8} | {r:>13.3f} | {o:>13.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    C = 5
    n = 320 if args.quick else 640
    steps = [1, 5] if args.quick else [1, 5, 10]
    nb = 1 if args.quick else 2

    x, y = synthetic_images(n, C, 32, seed=0)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=False)
    m = TinyResNetAdapter(C)
    print("ResNet-18 + channel adapters, train acc:", round(train(m, loader, 3 if args.quick else 5), 3))
    compare("ResNet-18, adapter output channels (circuits/circuit_resnet.py nodes)", m,
            lambda: adapter_layers(m, kind="channel"), loader, C, 5, steps, nb)

    x2, y2 = synthetic_images(n, C, 32, seed=1)
    loader2 = DataLoader(TensorDataset(x2, y2), batch_size=64, shuffle=False)
    v = TinyViTAdapter(C)
    print("\nViT-4 + token adapters, train acc:", round(train(v, loader2, 3 if args.quick else 6), 3))
    compare("ViT, adapter hidden neurons + attention heads (analysis/evaluation.py nodes)", v,
            lambda: adapter_layers(v, kind="hidden") + timm_vit_head_layers(v.vit.blocks, names={"2", "3"}),
            loader2, C, 3, steps, nb)


if __name__ == "__main__":
    main()
