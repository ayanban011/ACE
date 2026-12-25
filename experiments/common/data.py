"""Datasets, seeded loaders and leave-one-domain-out splits.

Every source of randomness is controlled by its own seed:
    s_init  adapter and head initialisation          (see models.build_learner)
    s_data  data order, augmentation, dropout masks   (loaders below)
    s_ace   which samples are used for circuit extraction
"""

import functools
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torchvision.datasets as tvd
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, TensorDataset

DATASETS: Dict[str, List[str]] = {
    "PACS": ["art_painting", "cartoon", "photo", "sketch"],
    "OfficeHome": ["Art", "Clipart", "Product", "Real_World"],
    "DomainNet": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
}

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def transforms(train: bool, size: int = 224):
    """DomainBed-style transforms (same as analysis/evaluation.py)."""
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.3, 0.3, 0.3, 0.3),
            T.RandomGrayscale(p=0.1),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def domain_dir(data_root: str, dataset: str, domain: str) -> str:
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"--data_root does not exist: {data_root}")
    for cand in (os.path.join(data_root, dataset, domain), os.path.join(data_root, domain)):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"{dataset}/{domain} not found under {data_root} "
                            f"(expected <root>/{dataset}/{domain}/<class>/*.jpg)")


def load_domain(data_root, dataset, domain, train, size=224, max_items=None, subset_seed=0):
    ds = tvd.ImageFolder(domain_dir(data_root, dataset, domain), transform=transforms(train, size))
    if max_items is not None and len(ds) > max_items:
        g = torch.Generator().manual_seed(subset_seed)
        idx = torch.randperm(len(ds), generator=g)[:max_items].tolist()
        ds = Subset(ds, idx)
    return ds


def num_classes_of(ds) -> int:
    base = ds.dataset if isinstance(ds, Subset) else ds
    if hasattr(base, "classes"):
        return len(base.classes)
    return int(base.tensors[1].max()) + 1


def _seed_worker(seed, worker_id):
    s = seed * 1000 + worker_id
    np.random.seed(s % 2**32)
    random.seed(s)
    torch.manual_seed(s)


def _worker_init(seed):
    # Module-level function + partial so it pickles under spawn/forkserver
    # (the default start method on Linux since Python 3.14).
    return functools.partial(_seed_worker, seed)


def make_loader(ds, batch_size, shuffle, seed, num_workers=4):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, worker_init_fn=_worker_init(seed),
                      pin_memory=torch.cuda.is_available(), drop_last=False)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DomainData:
    """Loaders for one leave-one-domain-out split."""

    def __init__(self, data_root, dataset, target, batch_size=32, size=224,
                 num_workers=4, max_train_per_domain=None, synthetic=False):
        self.dataset, self.target = dataset, target
        self.batch_size, self.num_workers = batch_size, num_workers
        if synthetic:
            self._synthetic(size)
            return
        domains = DATASETS[dataset]
        assert target in domains, f"{target} not in {domains}"
        self.sources = [d for d in domains if d != target]
        self.train_ds = {d: load_domain(data_root, dataset, d, True, size, max_train_per_domain)
                         for d in self.sources}
        self.eval_ds = {d: load_domain(data_root, dataset, d, False, size, max_train_per_domain)
                        for d in self.sources}
        self.test_ds = load_domain(data_root, dataset, target, False, size)
        self.num_classes = num_classes_of(self.test_ds)

    def _synthetic(self, size):
        """Tiny offline stand-in with 4 domains (colour/contrast shifts)."""
        from experiments.common.synthetic import synthetic_domain
        names = ["dA", "dB", "dC", "dD"]
        self.sources = [d for d in names if d != self.target] if self.target in names else names[:3]
        self.target = self.target if self.target in names else "dD"
        self.num_classes = 5
        mk = lambda i, n, s: TensorDataset(*synthetic_domain(n, self.num_classes, size, domain=i, seed=s))
        self.train_ds = {d: mk(names.index(d), 192, 1) for d in self.sources}
        self.eval_ds = {d: mk(names.index(d), 128, 2) for d in self.sources}
        self.test_ds = mk(names.index(self.target), 128, 3)

    def train_loaders(self, s_data):
        return {d: make_loader(ds, self.batch_size, True, s_data + 17 * i, self.num_workers)
                for i, (d, ds) in enumerate(self.train_ds.items())}

    def eval_loaders(self, shuffle_seed: Optional[int] = None):
        """Eval-transform loaders of the source domains. If shuffle_seed is
        given, the order is shuffled with it (s_ace: which samples are used)."""
        return {d: make_loader(ds, self.batch_size, shuffle_seed is not None,
                               0 if shuffle_seed is None else shuffle_seed, self.num_workers)
                for d, ds in self.eval_ds.items()}

    def test_loader(self):
        return make_loader(self.test_ds, self.batch_size, False, 0, self.num_workers)
