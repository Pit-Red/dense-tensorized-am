"""Manuscript style and figure saving, shared by the paper figures.

matplotlib's Agg backend is selected below, BEFORE pyplot is imported, because
the interactive default on macOS blocks on show() and will hang a test run.
"""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt          # noqa: E402  (must follow use("Agg"))

FIGURE_DIR = "figures"


def apply_paper_style():
    """Set rcParams for figures that go into a manuscript."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "figure.constrained_layout.use": True,
    })


def save_figure(fig, stem, directory=FIGURE_DIR):
    """Write a figure as PDF and 300-dpi PNG.

    Args:
        fig: the Figure.
        stem: filename without extension.
        directory: destination, created if absent.

    Returns:
        The paths written, PDF first.
    """
    os.makedirs(directory, exist_ok=True)
    paths = []
    for extension in ("pdf", "png"):
        path = os.path.join(directory, f"{stem}.{extension}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    return paths
