# TPAMI extension experiments

Each experiment is one script that trains (or loads cached) learners, extracts
ACE circuits with EAP-IG, and prints its results **as the tables and figure
data of the paper**, in Markdown. Paste the printed block back to check it.
Every script also writes `<out_dir>/<EXP>_<dataset>_<target>.md`, a JSON with
all raw values, and the figure as a PNG.

Run from the repository root:

```bash
pip install -r requirements.txt
python -m experiments.a1_reinit_vs_domain --synthetic          # 2-minute CPU smoke test
python -m experiments.a1_reinit_vs_domain --data_root /data --dataset PACS --target sketch \
    --archs resnet50 mobilenet_v2 vit_base --objectives erm coral --seeds 0 1 2 3 4
```

Data layout: `<data_root>/<dataset>/<domain>/<class>/*.jpg`
(`PACS`, `OfficeHome`, `DomainNet`, same domain names as in `experiments/common/data.py`).

## Status

| ID | Experiment | Script | Paper exhibits | Status |
| --- | --- | --- | --- | --- |
| A1 | Reinitialization versus domain shift | `a1_reinit_vs_domain.py` | Table A1, Figure A1 | ready |
| A2–A9, B1–B9, C1 | see the experiment plan | – | – | to do, one at a time |

## Shared pieces

| File | What it does |
| --- | --- |
| `circuits/eap_ig.py` | EAP-IG circuit extraction for any adapter model (nodes, edges, IG); `method="exact"` gives true patching |
| `analysis/evaluation.py` | conference pipeline; `extract_circuits_ace` now uses EAP-IG, the old version is `extract_circuits_ace_legacy` |
| `experiments/common/data.py` | datasets, leave-one-domain-out splits, seeded loaders (`s_data`, `s_ace`) |
| `experiments/common/models.py` | learner construction (`s_init`), training, evaluation, caching of checkpoints and circuits |
| `experiments/common/cas.py` | CAS from real kernel values: `wl`, `rw` (permutation-invariant), `jaccard` (conference default) |
| `experiments/common/stats.py` | seed-level bootstrap CIs, paired sign-flip tests, Holm correction |
| `experiments/common/report.py` | Markdown tables and matrices in the paper's layout |
| `tests/validate_eap_ig.py` | EAP-IG vs exact patching (agreement and speed) |

## Seeds

`s_init` (adapters and head), `s_data` (data order, augmentation, dropout) and
`s_ace` (samples used for circuit extraction) are separate. A1 uses
`s_init = s_data = seed` and fixed `s_ace`; A2 varies them one at a time.

## Kernel choice for reinitialization experiments

Adapter hidden neurons have no fixed identity across random seeds: neuron 17 of
seed 0 and neuron 17 of seed 1 are unrelated. The `jaccard` kernel compares
neuron identities, so it reports large circuit differences between seeds even
for two copies of the *same* network with permuted neurons. Use `wl` or `rw`
(permutation-invariant, verified in `experiments/common/cas.py`) for every
comparison across seeds.

## EAP-IG validation (CPU, tiny models, `tests/validate_eap_ig.py --quick`)

| Model and nodes | IG steps | Node Spearman vs exact | Top-k overlap | Edge Spearman | Speed-up |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, adapter channels | 1 | 0.99–1.00 | 0.84–1.00 | 0.985 | 146× |
| ResNet-18, adapter channels | 5 | 0.93–1.00 | 0.80–1.00 | 0.951 | 37× |
| ViT, adapter neurons + heads | 1 | 0.88–1.00 | 0.60–1.00 | 0.996 | 21× |
| ViT, adapter neurons + heads | 5 | 0.90–1.00 | 0.93–1.00 | 0.996 | 4× |

Defaults follow this: 1 step for the channel tracers in `circuits/`, 5 steps for
the ACE pipeline (adapter neurons). Speed-ups grow with layer width, since
exact patching costs one forward pass per unit and class.
