"""
Experiment A1 -- Reinitialization versus domain shift (Table A1, Figure A1).

For every architecture x objective x seed, a learner is trained on the source
domains of a leave-one-domain-out split, and ACE circuits (EAP-IG) are
extracted on every source domain. CAS is then computed for every pair of
(seed, domain) cells, and pairs are grouped as

    dD   same seed, different domain      (domain-shift effect)
    dS   different seed, same domain      (reinitialization effect)
    dSD  different seed, different domain

with dissimilarity Delta = 1 - CAS = (1 - Coh) + Conf.

Statistics are computed over paired units (configuration, seed): each unit
contributes its mean dD and its mean dS. CIs are seed-level bootstrap
percentile intervals; the test of dS > dD is a paired sign-flip permutation
test, Holm-corrected over the rows of each table.

Outputs (stdout and <out_dir>/A1_<dataset>.md): learner summary, Table A1 per
kernel, and the data behind Figure A1 (block matrix, per-type distributions).
A PNG of Figure A1 and a JSON of all pair-level values are saved as well.

Example:
    python -m experiments.a1_reinit_vs_domain --data_root /data --dataset PACS \
        --target sketch --seeds 0 1 2 3 4 --kernels wl rw
    # (defaults: all 7 architectures x erm, irm, coral, dann)

    # offline smoke test (tiny random backbone, synthetic domains, CPU):
    python -m experiments.a1_reinit_vs_domain --synthetic
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.common import report
from experiments.common.cas import INVARIANT_KERNELS, cas_terms, similarity_matrix
from experiments.common.data import DATASETS, DomainData
from experiments.common.models import Run
from experiments.common.stats import bootstrap_ci, holm, signflip_test

PAIR_TYPES = ("dD", "dS", "dSD")


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data_root", default=None)
    p.add_argument("--dataset", default="PACS", choices=list(DATASETS))
    p.add_argument("--target", default=None, help="held-out domain (default: last domain)")
    p.add_argument("--archs", nargs="+", default=["mlp", "resnet50", "mobilenet_v2", "vit_base",
                                                 "swin_tiny", "dinov2_base", "clip_base"])
    p.add_argument("--objectives", nargs="+", default=["erm", "irm", "coral", "dann"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=5e-5, help="adapters + head of pretrained backbones")
    p.add_argument("--lr_mlp", type=float, default=1e-3, help="the MLP is trained from scratch")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_train_per_domain", type=int, default=None)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--samples_per_class", type=int, default=64)
    p.add_argument("--ig_steps", type=int, default=5)
    p.add_argument("--s_ace", type=int, default=0)
    p.add_argument("--kernels", nargs="+", default=["wl", "rw"])
    p.add_argument("--figure_arch", default=None)
    p.add_argument("--out_dir", default="./outputs_tpami")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--synthetic", action="store_true", help="offline smoke test")
    a = p.parse_args()
    if a.synthetic:
        a.dataset, a.archs, a.objectives = "PACS", ["resnet18"], ["erm"]
        a.seeds, a.epochs, a.lr = [0, 1, 2], 2, 1e-3
        a.samples_per_class, a.batch_size, a.num_workers = 16, 32, 0
        a.kernels, a.out_dir = ["wl", "rw"], a.out_dir + "_synthetic"
    if a.target is None:
        a.target = "dD" if a.synthetic else DATASETS[a.dataset][-1]
    return a


# ---------------------------------------------------------------- collect


def collect(args, data):
    """families[(arch, obj)][seed][domain] = ACE circuit family; info per run."""
    families, infos = defaultdict(dict), []
    for arch, obj, seed in itertools.product(args.archs, args.objectives, args.seeds):
        run = Run(args.out_dir, args.dataset, args.target, arch, obj, "none",
                  s_init=seed, s_data=seed, pretrained=not args.synthetic)
        lr = args.lr_mlp if arch == "mlp" else args.lr
        run.train_or_load(data, args.epochs, lr, args.device)
        circ = run.circuits(data, args.device, s_ace=args.s_ace, top_k=args.top_k,
                            samples_per_class=args.samples_per_class, ig_steps=args.ig_steps)
        families[(arch, obj)][seed] = {d: ace for d, (ace, _) in circ.items()}
        infos.append(run.info)
        print(f"[A1] {arch}/{obj}/seed {seed}: ID {run.info['id_acc']:.3f}  "
              f"OOD {run.info['ood_acc']:.3f}", flush=True)
    return families, infos


# ---------------------------------------------------------------- analysis


def pair_table(fams, seeds, domains, kernel):
    """All pairs of (seed, domain) cells -> CAS terms, plus the full block matrix."""
    cells = [(s, d) for s in seeds for d in domains]
    n = len(cells)
    M = np.full((n, n), np.nan)
    pairs = []
    for i, j in itertools.combinations_with_replacement(range(n), 2):
        (s1, d1), (s2, d2) = cells[i], cells[j]
        t = cas_terms(similarity_matrix(fams[s1][d1], fams[s2][d2], kernel))
        M[i, j] = M[j, i] = t["cas"]
        if i == j:
            continue
        typ = "dD" if s1 == s2 else ("dS" if d1 == d2 else "dSD")
        pairs.append({"s1": s1, "d1": d1, "s2": s2, "d2": d2, "type": typ, **t})
    return cells, M, pairs


def seed_units(pairs, seeds, config):
    """Per (config, seed) means of each pair type."""
    units = []
    for s in seeds:
        u = {"config": config, "seed": s}
        for typ in PAIR_TYPES:
            sel = [p for p in pairs if p["type"] == typ and s in (p["s1"], p["s2"])]
            u[typ] = float(np.mean([p["delta"] for p in sel])) if sel else np.nan
            u[typ + "_coh_loss"] = float(np.mean([p["coh_loss"] for p in sel])) if sel else np.nan
            u[typ + "_conf"] = float(np.mean([p["conf"] for p in sel])) if sel else np.nan
        units.append(u)
    return units


def summarize(units):
    m = lambda key: (lambda us: float(np.nanmean([u[key] for u in us])))
    ratio = lambda us: float(np.nanmean([u["dS"] for u in us]) / np.nanmean([u["dD"] for u in us]))
    row = {k: bootstrap_ci(units, m(k)) for k in
           ("dD", "dS", "dSD", "dS_coh_loss", "dS_conf")}
    row["ratio"] = bootstrap_ci(units, ratio)
    row["p"] = signflip_test([u["dS"] - u["dD"] for u in units], "greater")
    row["n_units"] = len(units)
    return row


# ---------------------------------------------------------------- figure


def figure_a1(path, cells, M, by_arch_pairs, kernel, title_arch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    im = ax[0].imshow(M, vmin=np.nanmin(M), vmax=np.nanmax(M), cmap="viridis")
    labels = [f"s{s}:{d[:2]}" for s, d in cells]
    ax[0].set_xticks(range(len(cells)), labels, rotation=90, fontsize=5)
    ax[0].set_yticks(range(len(cells)), labels, fontsize=5)
    nd = len({d for _, d in cells})
    for b in range(nd, len(cells), nd):
        ax[0].axhline(b - 0.5, color="w", lw=0.6)
        ax[0].axvline(b - 0.5, color="w", lw=0.6)
    ax[0].set_title(f"(a) CAS, {title_arch} ({kernel})", fontsize=7)
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)

    colors = {"dD": "#2b6cb0", "dS": "#dd6b20", "dSD": "#6b46c1"}
    archs = list(by_arch_pairs)
    w = 0.25
    for k, typ in enumerate(PAIR_TYPES):
        data = [[p["delta"] for p in by_arch_pairs[a] if p["type"] == typ] for a in archs]
        pos = np.arange(len(archs)) + (k - 1) * w
        bp = ax[1].boxplot(data, positions=pos, widths=w * 0.8, patch_artist=True,
                           showfliers=False, medianprops={"color": "k", "lw": 0.8})
        for b in bp["boxes"]:
            b.set_facecolor(colors[typ])
            b.set_alpha(0.75)
        for x, d in zip(pos, data):
            ax[1].scatter(np.full(len(d), x) + np.random.uniform(-w / 4, w / 4, len(d)), d,
                          s=3, color=colors[typ], alpha=0.6, lw=0)
    ax[1].set_xticks(range(len(archs)), archs, fontsize=6)
    ax[1].set_ylabel("1 - CAS", fontsize=7)
    ax[1].tick_params(labelsize=6)
    ax[1].set_title("(b) circuit dissimilarity by pair type", fontsize=7)
    for typ in PAIR_TYPES:
        ax[1].plot([], [], "s", color=colors[typ], label=typ)
    ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    args = parse()
    torch.backends.cudnn.benchmark = False
    data = DomainData(args.data_root, args.dataset, args.target, args.batch_size,
                      size=32 if args.synthetic else 224, num_workers=args.num_workers,
                      max_train_per_domain=args.max_train_per_domain, synthetic=args.synthetic)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    families, infos = collect(args, data)
    domains = data.sources

    md = [f"# A1 -- {args.dataset}, target domain: {data.target}\n",
          f"Seeds per configuration: {len(args.seeds)}; objectives: {', '.join(args.objectives)}; "
          f"ACE: EAP-IG (S={args.ig_steps}), top-k={args.top_k}, {args.samples_per_class} samples/class, "
          f"s_ace={args.s_ace}.\n"]

    md.append(report.table(
        ["Architecture", "Objective", "Seed", "ID acc", "OOD acc"],
        [[i["arch"], i["objective"], i["s_init"], f"{i['id_acc']:.3f}", f"{i['ood_acc']:.3f}"]
         for i in infos],
        title="Learners used (check before reading Table A1)"))

    dump = {"args": vars(args), "learners": infos, "kernels": {}}
    for kernel in args.kernels:
        if kernel not in INVARIANT_KERNELS:
            md.append(f"> Kernel '{kernel}' compares unit identities, which are arbitrary across "
                      f"random seeds for adapter hidden neurons: dS and dSD are not interpretable "
                      f"with it. Use 'wl' or 'rw' for Table A1.\n")
        rows, pvals, by_arch_pairs, fig_data = {}, {}, {}, None
        for arch in args.archs:
            units, arch_pairs = [], []
            for obj in args.objectives:
                fams = families[(arch, obj)]
                cells, M, pairs = pair_table(fams, args.seeds, domains, kernel)
                units += seed_units(pairs, args.seeds, f"{arch}/{obj}")
                arch_pairs += pairs
                if fig_data is None and arch == (args.figure_arch or args.archs[0]):
                    fig_data = (cells, M, f"{arch}/{obj}")
            rows[arch] = summarize(units)
            pvals[arch] = rows[arch]["p"]
            by_arch_pairs[arch] = arch_pairs
        padj = holm(pvals)

        body = []
        for arch in args.archs:
            r = rows[arch]
            body.append([args.dataset, arch, report.ci(*r["dD"]), report.ci(*r["dS"]),
                         report.ci(*r["dSD"]),
                         f"{r['ratio'][0]:.2f} [{r['ratio'][1]:.2f}, {r['ratio'][2]:.2f}]"
                         + report.star(padj[arch]),
                         f"{r['dS_coh_loss'][0]:.3f}", f"{r['dS_conf'][0]:.3f}",
                         f"{padj[arch]:.4f}", r["n_units"]])
        mean = lambda k: np.mean([rows[a][k][0] for a in args.archs])
        body.append([args.dataset, "**Mean**", f"{mean('dD'):.3f}", f"{mean('dS'):.3f}",
                     f"{mean('dSD'):.3f}", f"{mean('dS') / mean('dD'):.2f}",
                     f"{mean('dS_coh_loss'):.3f}", f"{mean('dS_conf'):.3f}", "", ""])
        md.append(report.table(
            ["Dataset", "Architecture", "ΔD", "ΔS", "ΔS+D", "Ratio ΔS/ΔD", "Coh↓ (ΔS)",
             "Conf↑ (ΔS)", "p (Holm)", "n units"],
            body,
            title=f"Table A1 ({kernel} kernel)",
            caption="Reinitialization changes circuits more than domain shift. Circuit "
                    "dissimilarity (1 − CAS) for pairs that differ only in domain (ΔD), only in "
                    "seed (ΔS), or both (ΔS+D). Mean ± half-width of the 95% seed-level bootstrap "
                    "CI; ratio with its 95% CI. Coh↓ = 1 − coherence and Conf↑ = confusion of ΔS "
                    "pairs (ΔS = Coh↓ + Conf↑). ★ p < 0.01, one-sided paired sign-flip test of "
                    "ΔS > ΔD over (configuration, seed) units, Holm-corrected."))
        if min(r["n_units"] for r in rows.values()) < 7:
            md.append("> Fewer than 7 paired units per row: a sign-flip test cannot reach "
                      "p < 0.01 (smallest attainable p = 2^-n). Add seeds or configurations.\n")

        cells, M, lab = fig_data
        md.append(report.matrix([f"s{s}:{d[:2]}" for s, d in cells], M,
                                title=f"Figure A1(a) data -- CAS block matrix, {lab}, {kernel} kernel "
                                      f"(rows/cols ordered seed-major)"))
        fb = []
        for arch in args.archs:
            for typ in PAIR_TYPES:
                v = np.array([p["delta"] for p in by_arch_pairs[arch] if p["type"] == typ])
                if len(v):
                    q1, med, q3 = np.percentile(v, [25, 50, 75])
                    fb.append([arch, typ, len(v), f"{v.mean():.3f}", f"{med:.3f}",
                               f"{q1:.3f}", f"{q3:.3f}", f"{v.min():.3f}", f"{v.max():.3f}"])
        md.append(report.table(["Architecture", "Pair type", "n pairs", "mean", "median", "Q1",
                                "Q3", "min", "max"], fb,
                               title=f"Figure A1(b) data -- distribution of 1 − CAS ({kernel} kernel)"))
        png = out / f"A1_{args.dataset}_{data.target}_{kernel}.png"
        figure_a1(png, cells, M, by_arch_pairs, kernel, lab)
        md.append(f"Figure A1 saved to `{png}`.\n")
        dump["kernels"][kernel] = {"rows": rows, "p_holm": padj,
                                   "pairs": {a: v for a, v in by_arch_pairs.items()}}

    text = "\n".join(md)
    print("\n" + text)
    (out / f"A1_{args.dataset}_{data.target}.md").write_text(text)
    (out / f"A1_{args.dataset}_{data.target}.json").write_text(json.dumps(dump, indent=1, default=str))


if __name__ == "__main__":
    main()
