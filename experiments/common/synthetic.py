"""Synthetic multi-domain data for offline smoke tests (no downloads)."""

import numpy as np
import torch


def synthetic_domain(n, num_classes, size, domain=0, seed=0):
    """Class = position of a blob; domain = colour channel mix + contrast."""
    g = torch.Generator().manual_seed(1000 * domain + seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = 0.5 * torch.randn(n, 3, size, size, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    mix = torch.roll(torch.tensor([1.0, 0.4, 0.1]), shifts=domain)
    contrast = 1.0 + 0.5 * domain
    for c in range(num_classes):
        ang = 2 * np.pi * c / num_classes
        blob = torch.exp(-((xx - 0.5 * np.cos(ang)) ** 2 + (yy - 0.5 * np.sin(ang)) ** 2) / 0.1)
        idx = y == c
        x[idx] += contrast * mix.view(3, 1, 1) * blob
    return x, y
