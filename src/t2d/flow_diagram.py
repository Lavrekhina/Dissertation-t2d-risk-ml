"""Participant flow diagram (TRIPOD+AI item 20a) from the exclusion counts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from . import config


def _fmt(c: dict) -> str:
    cycles = "  |  ".join(f"{k}: {c[k]:,}" for k in config.CYCLES)
    return f"n = {c['n']:,}\n{cycles}"


def draw(flow: list[dict], out_stem: Path) -> list[Path]:
    """Save ``<out_stem>.png`` and ``.svg``. Returns the paths."""
    steps = [flow[0]] + [s for s in flow[1:] if s["step"].startswith("Excluded")]
    n_rows = len(steps)
    fig, ax = plt.subplots(figsize=(10, 1.55 * n_rows))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n_rows * 1.55)
    ax.axis("off")

    def box(x, y, w, h, text, fc, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec="#4a4a4a", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9,
                fontweight="bold" if bold else "normal", wrap=True)

    bw, bh, x_main = 4.6, 0.95, 0.3
    y = n_rows * 1.55 - 1.2
    box(x_main, y, bw, bh, f"{flow[0]['step']}\n{_fmt(flow[0])}", "#e8eef7", bold=True)
    for s in steps[1:]:
        y_next = y - 1.55
        ax.annotate("", xy=(x_main + bw / 2, y_next + bh), xytext=(x_main + bw / 2, y),
                    arrowprops=dict(arrowstyle="-|>", color="#4a4a4a"))
        ax.annotate("", xy=(5.25, y - 0.3), xytext=(x_main + bw / 2, y - 0.3),
                    arrowprops=dict(arrowstyle="-|>", color="#4a4a4a"))
        label = s["step"].replace("Excluded: ", "")
        box(5.25, y - 0.75, 4.45, 0.9, f"Excluded: {label}\n{_fmt(s['excluded'])}", "#fbe9e7")
        is_last = s is steps[-1]
        title = "Analytic cohort" if is_last else "Remaining"
        extra = ""
        if is_last:
            final = flow[-1]
            extra = (f"\nHbA1c ≥ {config.HBA1C_THRESHOLD}%: {final['diabetes_cases']:,} "
                     f"({final['prevalence_unweighted']:.1%}, unweighted)")
        grow = 0.3 if is_last else 0.0   # extra line for the outcome count
        box(x_main, y_next - grow, bw, bh + grow,
            f"{title}\n{_fmt(s)}{extra}", "#e6f4ea" if is_last else "#f5f5f5", bold=is_last)
        y = y_next
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def draw_slide(flow: list[dict], path: Path, size: tuple[float, float] = (5.4, 3.7)) -> Path:
    """Compact flow diagram drawn at slide size (text read at its real point size).

    Main boxes run down the left; each exclusion leaves from the connector between two
    main boxes (CONSORT style), so no arrow crosses any text.
    """
    steps = [flow[0]] + [s for s in flow[1:] if s["step"].startswith("Excluded")]
    cyc = list(config.CYCLES)
    n = len(steps)
    fig, ax = plt.subplots(figsize=size)
    W, H = size
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    mx, mw = 0.02, 2.62
    ex, ew = 2.95, W - 2.97
    box_h, last_h = 0.36, 0.52
    gap = (H - (n - 1) * box_h - last_h) / (n - 1)
    grey, txt = "#6b7b80", "#1B2A30"

    def box(x, y, w, h, lines, fc, ec, colour=txt, size_pt=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=0.8))
        for k, t in enumerate(lines):
            ax.text(x + 0.08, y + h * (1 - (k + 0.5) / len(lines)), t, ha="left",
                    va="center", fontsize=size_pt, color=colour,
                    fontweight="bold" if k == 0 else "normal")

    def counts(s):
        return "   ".join(f"{c.replace('-', '–')}: {s[c]:,}" for c in cyc)

    y_top = H
    tops = []
    for i, s in enumerate(steps):
        last = i == n - 1
        h = last_h if last else box_h
        y = y_top - h
        tops.append((y, y_top))
        if last:
            fin = flow[-1]
            box(mx, y, mw, h, [f"Analytic cohort: n = {s['n']:,}", counts(s),
                               f"HbA1c ≥ {config.HBA1C_THRESHOLD}%: {fin['diabetes_cases']:,} "
                               f"({fin['prevalence_unweighted']:.1%})"],
                "#0B3C49", "#0B3C49", colour="white")
        else:
            label = "All NHANES participants" if i == 0 else "Remaining"
            box(mx, y, mw, h, [f"{label}: n = {s['n']:,}", counts(s)],
                "#E7F1F1" if i == 0 else "#F5F8F8", "#9fb7bb")
        y_top = y - gap
    cx = mx + mw / 2
    for i in range(1, n):
        y_from = tops[i - 1][0]           # bottom of previous box
        y_to = tops[i][1]                 # top of this box
        ax.annotate("", xy=(cx, y_to), xytext=(cx, y_from),
                    arrowprops=dict(arrowstyle="-|>", color=grey, lw=0.8, shrinkA=0, shrinkB=0))
        ym = (y_from + y_to) / 2
        e = steps[i]["excluded"]
        eh = 0.34
        box(ex, ym - eh / 2, ew, eh, [steps[i]["step"].replace("Excluded: ", "")
                                      .replace("Interviewed only, not examined", "Not examined (interview only)"),
                                      f"n = {e['n']:,}"], "#FBEAE6", "#E8B9AE", size_pt=7.2)
        ax.annotate("", xy=(ex, ym), xytext=(cx, ym),
                    arrowprops=dict(arrowstyle="-|>", color=grey, lw=0.8, shrinkA=0, shrinkB=0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path
