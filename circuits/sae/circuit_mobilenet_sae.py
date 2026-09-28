import os
import pickle
import math
 
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from tqdm import tqdm
from pyvis.network import Network
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

# -----------------------------
# CONFIG
# -----------------------------
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE  = 64
NUM_CLASSES = 7
EPOCHS      = 10000
TOPK        = 5
SAVE_DIR    = "./outputs_pacs_sae"
os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------------
# DATA
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset    = datasets.ImageFolder("/home/aban/circuit_tracing/pacs/pacs_data/pacs_data/sketch", transform=transform)
generator  = torch.Generator().manual_seed(42)
train_size = int(0.8 * len(dataset))
train_dataset, test_dataset = random_split(
    dataset, [train_size, len(dataset) - train_size], generator=generator
)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# -----------------------------
# MODEL
# -----------------------------
class MLPAdapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels)
        )
 
    def forward(self, x):
        B, C, H, W = x.shape
        out = self.mlp(x.permute(0, 2, 3, 1).reshape(-1, C))
        return x + out.view(B, H, W, C).permute(0, 3, 1, 2)
 
 
class MobileNetV2_Adapter(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        base = models.mobilenet_v2(weights="IMAGENET1K_V1")
        for p in base.features.parameters():
            p.requires_grad = False
        self.features = base.features
        self.adapter_layers = ["6", "13", "17"]
        self.adapters = nn.ModuleDict({
            "6":  MLPAdapter(32),
            "13": MLPAdapter(96),
            "17": MLPAdapter(320),
        })
        self.pool       = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)
 
    def forward(self, x):
        for name, layer in self.features._modules.items():
            x = layer(x)
            if name in self.adapters:
                x = self.adapters[name](x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))
    

# -----------------------------
# TRAINING
# -----------------------------
model     = MobileNetV2_Adapter(NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
best_val  = 0

def train_epoch():
    model.train()
    total, correct = 0, 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        correct += (out.argmax(1) == y).sum().item()
        total   += y.size(0)
    return correct / total

@torch.no_grad()
def evaluate():
    model.eval()
    total, correct = 0, 0
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total   += y.size(0)
    return correct / total

print("=== TRAINING ===")
for e in range(EPOCHS):
    train_acc = train_epoch()
    val_acc   = evaluate()
    print(f"Epoch {e+1}: Train {train_acc:.3f} | Val {val_acc:.3f}")
    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model_mobilenet_sketch.pth"))
        print("✅ Model saved")
    else:
        break
 
model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "best_model_mobilenet_sketch.pth")))
model.eval()

# =====================================================================
# SAE EXTENSION — monosemantic circuit extraction
# =====================================================================
# NOTE: an SAE does not guarantee monosemanticity. Sparsity reduces
# superposition but "monosemantic" is an empirical, measured property
# (class selectivity, firing rate, top-activating examples) not a theorem.
# =====================================================================
 
def _flatten_spatial(o):
    B, C, H, W = o.shape
    return o.permute(0, 2, 3, 1).reshape(-1, C), (B, H, W)
 
 
def _unflatten_spatial(flat, shape, C):
    B, H, W = shape
    return flat.view(B, H, W, C).permute(0, 3, 1, 2)
 
 
class SparseAutoencoder(nn.Module):
    def __init__(self, d_in, d_hidden, l1_coeff=1e-3):
        super().__init__()
        self.d_in     = d_in
        self.d_hidden = d_hidden
        self.l1_coeff = l1_coeff
        self.W_enc = nn.Parameter(torch.randn(d_in, d_hidden) / math.sqrt(d_in))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.W_dec = nn.Parameter(torch.randn(d_hidden, d_in) / math.sqrt(d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("act_mean", torch.zeros(d_in))
        self.register_buffer("act_std",  torch.ones(d_in))
 
    def set_norm_stats(self, mean, std):
        self.act_mean.copy_(mean.view(-1).to(self.act_mean.device))
        self.act_std.copy_(std.clamp_min(1e-6).view(-1).to(self.act_std.device))
 
    def normalize_decoder_(self):
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))
 
    def encode(self, x):
        return F.relu(((x - self.act_mean) / self.act_std - self.b_dec) @ self.W_enc + self.b_enc)
 
    def decode(self, feats):
        return feats @ self.W_dec * self.act_std + self.act_mean + self.b_dec * self.act_std
 
    def forward(self, x):
        feats = self.encode(x)
        return self.decode(feats), feats
 
    def loss(self, x):
        recon, feats = self(x)
        recon_loss   = F.mse_loss(recon, x)
        l1_loss      = feats.abs().mean()
        return recon_loss + self.l1_coeff * l1_loss, recon_loss.item(), l1_loss.item(), feats
 
 
def train_sae(activations, d_hidden_mult=4, l1_coeff=1e-3, epochs=150,
              lr=1e-3, batch_size=256, device=DEVICE, verbose=True):
    activations = activations.to(device)
    d_in = activations.shape[1]
    sae  = SparseAutoencoder(d_in, d_in * d_hidden_mult, l1_coeff).to(device)
    sae.set_norm_stats(activations.mean(0), activations.std(0))
    sae.normalize_decoder_()
    opt  = torch.optim.Adam(sae.parameters(), lr=lr)
    n    = activations.shape[0]
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_recon = 0.0
        for i in range(0, n, batch_size):
            batch = activations[perm[i:i + batch_size]]
            opt.zero_grad()
            total, recon_l, _, _ = sae.loss(batch)
            total.backward()
            opt.step()
            sae.normalize_decoder_()
            epoch_recon += recon_l * batch.shape[0]
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"  [SAE {d_in}d] epoch {epoch:4d}  recon={epoch_recon/n:.5f}")
    return sae
 
 
def collect_adapter_activations(model, layer_name, loader, max_batches=5, device=DEVICE):
    acts = []
    def hook(m, i, o):
        flat, _ = _flatten_spatial(o.detach())
        acts.append(flat.cpu())
    handle = model.adapters[layer_name].register_forward_hook(hook)
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            model(x.to(device))
            if i >= max_batches: break
    handle.remove()
    return torch.cat(acts)
 
 
def collect_pixel_labels(model, layer_name, loader, max_batches=5, device=DEVICE):
    labels, shapes = [], []
    def hook(m, i, o): shapes.append(o.shape)
    handle = model.adapters[layer_name].register_forward_hook(hook)
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            model(x.to(device))
            B, C, H, W = shapes[-1]
            labels.append(y.repeat_interleave(H * W))
            if i >= max_batches: break
    handle.remove()
    return torch.cat(labels)
 
 
class SAECircuitTracer:
    def __init__(self, model, saes, device=DEVICE):
        self.model  = model
        self.saes   = saes
        self.device = device
 
    def _encode_cache(self, raw_cache):
        return {
            layer: self.saes[layer].encode(_flatten_spatial(act)[0])
            for layer, act in raw_cache.items() if layer in self.saes
        }
 
    def run_with_cache(self, x):
        raw_cache, hooks = {}, []
        for name, module in self.model.adapters.items():
            hooks.append(module.register_forward_hook(
                lambda m, i, o, n=name: raw_cache.update({n: o.detach()})
            ))
        out = self.model(x)
        for h in hooks: h.remove()
        return out, raw_cache, self._encode_cache(raw_cache)
 
    def patch_and_run(self, x, layer_name, feat_idx):
        raw_cache, hooks = {}, []
        sae = self.saes[layer_name]
 
        def patch_hook(m, i, o):
            flat, shp = _flatten_spatial(o)
            feats = sae.encode(flat).clone()
            feats[:, feat_idx] = 0.0
            return _unflatten_spatial(sae.decode(feats), shp, flat.shape[1])
 
        patch_handle = self.model.adapters[layer_name].register_forward_hook(patch_hook)
        for name, module in self.model.adapters.items():
            if name != layer_name:
                hooks.append(module.register_forward_hook(
                    lambda m, i, o, n=name: raw_cache.update({n: o.detach()})
                ))
        out = self.model(x)
        patch_handle.remove()
        for h in hooks: h.remove()
        return out, raw_cache, self._encode_cache(raw_cache)
 
    def compute_circuits(self, loader, max_batches=1, topk=TOPK):
        circuits = {}
        for i, (x, y) in tqdm(enumerate(loader), total=max_batches + 1, desc="SAE batches"):
            x, y = x.to(self.device), y.to(self.device)
            out, _, feat_cache = self.run_with_cache(x)
            for cls in tqdm(y.unique().tolist(), desc=f"batch {i} classes", leave=False):
                idx  = (y == cls)
                base = out[idx, cls].mean()
                if cls not in circuits:
                    circuits[cls] = nx.DiGraph()
                layer_topk = {}
                for layer, feats in feat_cache.items():
                    scores = []
                    for f in tqdm(range(feats.shape[1]),
                                   desc=f"cls {cls} layer {layer}", leave=False):
                        patched_out, _, _ = self.patch_and_run(x, layer, f)
                        scores.append((f, (base - patched_out[idx, cls].mean()).item()))
                    scores = sorted(scores, key=lambda s: abs(s[1]), reverse=True)[:topk]
                    layer_topk[layer] = scores
                    for f, eff in scores:
                        circuits[cls].add_node(f"{layer}_feat{f}", importance=eff,
                                               layer=layer, feat_idx=f)
                layers = list(feat_cache.keys())
                for l1, l2 in zip(layers[:-1], layers[1:]):
                    for f1, _ in layer_topk[l1]:
                        _, _, p_cache = self.patch_and_run(x, l1, f1)
                        for f2, _ in layer_topk[l2]:
                            eff = (feat_cache[l2][:, f2].mean() - p_cache[l2][:, f2].mean()).item()
                            if abs(eff) > 0.001:
                                circuits[cls].add_edge(f"{l1}_feat{f1}", f"{l2}_feat{f2}", weight=eff)
            if i >= max_batches:
                break
        return circuits
 
 
# -----------------------------
# MONOSEMANTICITY DIAGNOSTICS
# -----------------------------
def class_conditional_entropy(feat_activations, labels, n_classes, eps=1e-8):
    F_ = feat_activations.shape[1]
    mass = torch.zeros(F_, n_classes, device=feat_activations.device)
    for c in range(n_classes):
        idx = (labels == c)
        if idx.sum() > 0:
            mass[:, c] = feat_activations[idx].clamp_min(0).sum(0)
    total = mass.sum(1)
    ent   = torch.full((F_,), float("nan"), device=feat_activations.device)
    alive = total > eps
    if alive.any():
        p = mass[alive] / total[alive].unsqueeze(1)
        ent[alive] = -(p * p.clamp_min(eps).log()).sum(1) / math.log(n_classes)
    return ent
 
 
def activation_sparsity(feat_activations, threshold=1e-6):
    active = (feat_activations.abs() > threshold).float()
    dead   = (active.mean(0) == 0).sum().item()
    return 1.0 - active.mean().item(), active.mean(0), dead
 
 
def decoder_feature_similarity(sae, feat_indices):
    W = sae.W_dec[feat_indices]
    return W @ W.T
 
 
def sae_hyperparameter_sweep(activations, labels, n_classes,
                              l1_coeffs=(1e-4, 1e-3, 1e-2),
                              d_hidden_mults=(2, 4),
                              epochs=150, device=DEVICE):
    results = []
    activations = activations.to(device)
    labels      = labels.to(device)
    for mult in d_hidden_mults:
        for l1 in l1_coeffs:
            sae = train_sae(activations, d_hidden_mult=mult, l1_coeff=l1,
                             epochs=epochs, device=device, verbose=False)
            with torch.no_grad():
                recon, feats = sae(activations)
                recon_mse    = F.mse_loss(recon, activations).item()
            ent  = class_conditional_entropy(feats, labels, n_classes)
            _, _, dead = activation_sparsity(feats)
            alive_ent  = ent[~torch.isnan(ent)]
            mean_ent   = alive_ent.mean().item() if alive_ent.numel() > 0 else float("nan")
            results.append({
                "l1_coeff": l1, "d_hidden_mult": mult, "sae": sae,
                "recon_mse": recon_mse, "mean_entropy": mean_ent,
                "dead_feature_frac": dead / feats.shape[1],
            })
            print(f"  [sweep] mult={mult} l1={l1:.0e}  "
                  f"recon_mse={recon_mse:.4f}  mean_entropy={mean_ent:.3f}  "
                  f"dead_frac={dead/feats.shape[1]:.2f}")
    return results
 
 
# -----------------------------
# DIAGNOSTIC PLOTS
# -----------------------------
def plot_class_entropy_histogram(ent, save_path=None):
    vals  = ent.detach().cpu().numpy()
    alive = vals[~np.isnan(vals)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(alive, bins=40, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Normalized class-conditional entropy")
    ax.set_ylabel("# SAE features")
    ax.set_title(f"Class selectivity (alive only; {np.isnan(vals).sum()} dead excluded)")
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150)
    return fig
 
 
def plot_feature_class_heatmap(feat_activations, labels, n_classes, feat_indices, save_path=None):
    mat = np.zeros((len(feat_indices), n_classes))
    for row, f in enumerate(feat_indices):
        for c in range(n_classes):
            idx = (labels == c)
            if idx.sum() > 0:
                mat[row, c] = feat_activations[idx, f].clamp_min(0).mean().item()
    fig, ax = plt.subplots(figsize=(max(4, n_classes * 0.5), max(3, len(feat_indices) * 0.35)))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(feat_indices)))
    ax.set_yticklabels([f"feat {f}" for f in feat_indices])
    ax.set_xlabel("Class")
    ax.set_title("Mean feature activation by class")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150)
    return fig
 
 
def plot_dead_and_firing_rate(firing_rate, save_path=None):
    rates = firing_rate.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(rates, bins=40, color="#55A868", edgecolor="white")
    ax.set_xlabel("Firing rate")
    ax.set_ylabel("# SAE features")
    ax.set_title(f"Feature firing rates ({(rates == 0).sum()} dead)")
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150)
    return fig
 
 
def plot_decoder_similarity(sim_matrix, feat_indices, save_path=None):
    fig, ax = plt.subplots(figsize=(max(4, len(feat_indices) * 0.4),) * 2)
    im = ax.imshow(sim_matrix.detach().cpu().numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feat_indices))); ax.set_xticklabels(feat_indices, rotation=90)
    ax.set_yticks(range(len(feat_indices))); ax.set_yticklabels(feat_indices)
    ax.set_title("Decoder direction cosine similarity\n(off-diagonal ±1 = feature splitting)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150)
    return fig
 
 
def plot_monosemanticity_tradeoff(sweep_results, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap    = plt.get_cmap("tab10")
    for i, mult in enumerate(sorted(set(r["d_hidden_mult"] for r in sweep_results))):
        pts = [r for r in sweep_results if r["d_hidden_mult"] == mult]
        ax.scatter([r["mean_entropy"] for r in pts], [r["recon_mse"] for r in pts],
                    s=[40 + 400 * r["dead_feature_frac"] for r in pts],
                    color=cmap(i), alpha=0.7, label=f"dict x{mult}")
        for r in pts:
            ax.annotate(f"l1={r['l1_coeff']:.0e}", (r["mean_entropy"], r["recon_mse"]),
                         fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Mean entropy (lower = more class-selective)")
    ax.set_ylabel("Reconstruction MSE")
    ax.set_title("Monosemanticity/fidelity tradeoff\n(point size = dead-feature fraction)")
    ax.legend(); fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=150)
    return fig
 
 
# -----------------------------
# SAE TRAINING + CIRCUIT RUN
# Per-layer because MobileNetV2 adapter dims differ: 32 / 96 / 320
# -----------------------------
print("\n=== SAE TRAINING ===")
ADAPTER_DIMS = {"6": 32, "13": 96, "17": 320}
LAYER_FOR_SAE = "13"   # start with the middle layer; most semantically rich
 
acts   = collect_adapter_activations(model, LAYER_FOR_SAE, train_loader, max_batches=5)
labels = collect_pixel_labels(model, LAYER_FOR_SAE, train_loader, max_batches=5)
 
sweep  = sae_hyperparameter_sweep(acts, labels, NUM_CLASSES)
plot_monosemanticity_tradeoff(
    sweep, save_path=os.path.join(SAVE_DIR, f"tradeoff_layer{LAYER_FOR_SAE}.png")
)
 
candidates = [r for r in sweep if r["dead_feature_frac"] < 0.3 and not math.isnan(r["mean_entropy"])]
best = min(candidates or sweep, key=lambda r: r["mean_entropy"])
print(f"Selected: l1={best['l1_coeff']:.0e}  dict_mult={best['d_hidden_mult']}  "
      f"mean_entropy={best['mean_entropy']:.3f}  dead_frac={best['dead_feature_frac']:.2f}")
sae = best["sae"]
 
with torch.no_grad():
    _, feats = sae(acts.to(DEVICE))
 
ent = class_conditional_entropy(feats, labels.to(DEVICE), NUM_CLASSES)
_, firing_rate, _ = activation_sparsity(feats)
 
plot_class_entropy_histogram(
    ent, save_path=os.path.join(SAVE_DIR, f"entropy_layer{LAYER_FOR_SAE}.png")
)
plot_dead_and_firing_rate(
    firing_rate, save_path=os.path.join(SAVE_DIR, f"firing_rate_layer{LAYER_FOR_SAE}.png")
)
 
alive_idx    = (~torch.isnan(ent)).nonzero(as_tuple=True)[0]
ranked       = alive_idx[torch.argsort(ent[alive_idx])]
top_features = ranked[:min(20, ranked.numel())].tolist()
 
plot_feature_class_heatmap(
    feats, labels.to(DEVICE), NUM_CLASSES, top_features,
    save_path=os.path.join(SAVE_DIR, f"heatmap_layer{LAYER_FOR_SAE}.png")
)
plot_decoder_similarity(
    decoder_feature_similarity(sae, top_features), top_features,
    save_path=os.path.join(SAVE_DIR, f"decoder_sim_layer{LAYER_FOR_SAE}.png")
)
 
# train SAEs for remaining layers using the best config found above
saes = {LAYER_FOR_SAE: sae}
for layer_name in model.adapters.keys():
    if layer_name == LAYER_FOR_SAE:
        continue
    acts_l = collect_adapter_activations(model, layer_name, train_loader, max_batches=5)
    saes[layer_name] = train_sae(acts_l, d_hidden_mult=best["d_hidden_mult"],
                                  l1_coeff=best["l1_coeff"], epochs=150)
 
print("\n=== SAE CIRCUIT EXTRACTION ===")
sae_tracer   = SAECircuitTracer(model, saes)
sae_circuits = sae_tracer.compute_circuits(train_loader, max_batches=1)
 
with open(os.path.join(SAVE_DIR, "sae_circuits_mobilenet_sketch.pkl"), "wb") as f:
    pickle.dump(sae_circuits, f)
print("✅ SAE circuits saved")
 
cls0 = list(sae_circuits.keys())[0]
#visualize_layered(sae_circuits[cls0], file=os.path.join(SAVE_DIR, "sae_circuit_mobilenet.html"))