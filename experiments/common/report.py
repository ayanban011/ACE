"""Plain-text (Markdown) tables in the layout of the paper.

Every experiment prints its tables to stdout and writes them to
``<out_dir>/<experiment>.md`` so the block can be pasted back for checking.
"""

from typing import List, Sequence


def ci(point, lo, hi, digits=3) -> str:
    """'0.412 ± 0.031' with the half-width of the (possibly asymmetric) CI."""
    return f"{point:.{digits}f} ± {(hi - lo) / 2:.{digits}f}"


def star(p: float, thr: float = 0.01) -> str:
    return "★" if p < thr else ""


def table(header: Sequence[str], rows: List[Sequence], title: str = "", caption: str = "") -> str:
    out = []
    if title:
        out.append(f"**{title}**\n")
    if caption:
        out.append(f"*{caption}*\n")
    out.append("| " + " | ".join(map(str, header)) + " |")
    out.append("| " + " | ".join("---" for _ in header) + " |")
    for r in rows:
        out.append("| " + " | ".join(map(str, r)) + " |")
    return "\n".join(out) + "\n"


def matrix(labels: Sequence[str], M, title: str = "", digits: int = 2) -> str:
    """Compact text dump of a square matrix (for figure data)."""
    out = [f"**{title}**\n"] if title else []
    w = max(len(l) for l in labels)
    out.append("```")
    out.append(" " * (w + 1) + " ".join(f"{l:>{max(5, len(l))}}" for l in labels))
    for l, row in zip(labels, M):
        out.append(f"{l:>{w}} " + " ".join(f"{v:>{max(5, len(lb))}.{digits}f}" for v, lb in zip(row, labels)))
    out.append("```")
    return "\n".join(out) + "\n"
