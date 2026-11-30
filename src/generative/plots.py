"""Figures for the generation experiment.

Metric figures are small multiples (rows beta, columns chi_max, K on a log
x axis; facet_metric_by_chi transposes this), one line per cutoff (seed
mean, band +-1 std). The fixed-width baseline is dashed gray and the dense
reference dotted ink. A cutoff's colour follows its position in the
config, so it is stable across figures. Dense parameter counts are drawn
in closed form (dense_params) without reference runs.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#4a3aa7", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
BASELINE = INK_SECONDARY
SEQUENTIAL = "Blues"
# Blue <-> red poles around a neutral gray: a signed difference, gray = none.
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", [SERIES[0], "#f0efec", SERIES[7]])
DENSE_LABEL = "DenseAM, no tensorization (K x D)"


def dense_params(cfg):
    """K -> the uncompressed DenseAM's parameter count, K x D.

    Exact for both energies: DenseAM and CircleAM store the (K, D) patterns
    and nothing else (their num_parameters), which is what a dense reference
    run records as n_params.
    """
    n_neurons = int(cfg.data.n_neurons)
    return lambda k: np.asarray(k) * n_neurons


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)


def cutoff_styles(cutoffs):
    """Line style per cutoff, by position in the config's cutoff list."""
    styles = {}
    numeric = [c for c in cutoffs if c is not None]
    if len(numeric) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} numeric cutoffs can be told "
                         "apart; facet the rest")
    for slot, cutoff in enumerate(numeric):
        styles[cutoff] = {"color": SERIES[slot], "marker": MARKERS[slot],
                          "linestyle": "-", "label": f"cutoff {cutoff:g}"}
    if None in cutoffs:
        styles[None] = {"color": BASELINE, "marker": "o", "linestyle": "--",
                        "label": "fixed width (chi_max)"}
    return styles


def _cutoff_mask(frame, cutoff):
    """Rows whose cutoff is `cutoff` (None selects the fixed-width rows)."""
    if cutoff is None:
        return frame["cutoff"].isna()
    return np.isclose(frame["cutoff"].fillna(-1.0), cutoff)


def _mean_std(frame, metric, by="n_patterns"):
    grouped = frame.groupby(by)[metric]
    stats = grouped.agg(["mean", "std", "count"]).sort_index()
    return stats.index.to_numpy(), stats["mean"].to_numpy(), \
        stats["std"].fillna(0.0).to_numpy()


def facet_metric(df, metric, cfg, *, reference=None, ylabel=None, hline=None,
                 hline_label=None, logy=False, dense_curve=None):
    """Small multiples of one metric against K: rows beta, columns chi_max.

    Args:
        df: load_points frame of the energy MPS experiment.
        metric: a column name.
        cfg: its ExperimentConfig (panel order and cutoff colours).
        reference: optional load_points frame of the dense reference.
        ylabel: axis label (default: the metric name).
        hline: optional constant reference line, with hline_label.
        logy: log y axis.
        dense_curve: optional K -> value of the dense AM in closed form
            (e.g. dense_params), drawn as a dotted line.

    Returns:
        The matplotlib Figure.
    """
    betas, chis = cfg.grid.betas, cfg.grid.chi_maxs
    styles = cutoff_styles(cfg.grid.cutoffs)
    fig, axes = plt.subplots(len(betas), len(chis), squeeze=False,
                             sharex=True, sharey=True,
                             figsize=(3.4 * len(chis), 2.6 * len(betas)),
                             facecolor=SURFACE, layout="constrained")
    for i, beta in enumerate(betas):
        for j, chi in enumerate(chis):
            ax = axes[i, j]
            _style(ax)
            panel = df[(df["beta"] == beta) & (df["chi_max"] == chi)]
            for cutoff, style in styles.items():
                rows = panel[_cutoff_mask(panel, cutoff)]
                rows = rows[rows[metric].notna()]
                if not len(rows):
                    continue
                x, mean, std = _mean_std(rows, metric)
                ax.plot(x, mean, color=style["color"],
                        linestyle=style["linestyle"], marker=style["marker"],
                        markersize=5, linewidth=2, label=style["label"])
                ax.fill_between(x, mean - std, mean + std,
                                color=style["color"], alpha=0.12, linewidth=0)
            if reference is not None and len(reference):
                rows = reference[(reference["beta"] == beta)
                                 & reference[metric].notna()]
                if len(rows):
                    x, mean, _ = _mean_std(rows, metric)
                    ax.plot(x, mean, color=INK, linestyle=":", linewidth=2,
                            marker="x", markersize=5,
                            label="dense reference")
            if dense_curve is not None:
                ks = np.array(sorted(cfg.ks()))
                ax.plot(ks, dense_curve(ks), color=INK, linestyle=":",
                        linewidth=2, marker="x", markersize=5,
                        label=DENSE_LABEL)
            if hline is not None:
                ax.axhline(hline, color=INK_SECONDARY, linewidth=1,
                           linestyle="-.", label=hline_label)
            ax.set_xscale("log")
            # Label exactly the grid's K values; log minor ticks would
            # otherwise print overlapping 6x10^0, 7x10^0, ... labels.
            ax.minorticks_off()
            ax.set_xticks(sorted(cfg.ks()),
                          [str(k) for k in sorted(cfg.ks())])
            if logy:
                ax.set_yscale("log")
            ax.set_title(f"beta={beta:g}, chi_max={chi}", fontsize=9,
                         color=INK)
            if i == len(betas) - 1:
                ax.set_xlabel("K (stored patterns)", color=INK_SECONDARY)
            if j == 0:
                ax.set_ylabel(ylabel or metric, color=INK_SECONDARY)
    _figure_legend(fig, axes)
    fig.suptitle(ylabel or metric, color=INK, fontsize=11)
    return fig


def _figure_legend(fig, axes):
    """One legend for the figure, each label once, outside on the right."""
    handles = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    if handles:
        fig.legend(list(handles.values()), list(handles), loc="outside right",
                   frameon=False, fontsize=8)


def facet_metric_by_chi(df, metric, cfg, *, reference=None, ylabel=None,
                        hline=None, hline_label=None, logy=False,
                        dense_curve=None, sharey=True):
    """Small multiples of one metric against chi_max: rows K, columns beta.

    The dense reference is a level line across the chi_max axis.

    Args:
        df, metric, cfg, reference, ylabel, hline, hline_label, logy,
        dense_curve: as in facet_metric.
        sharey: passed to plt.subplots.

    Returns:
        The matplotlib Figure.
    """
    ks, betas = sorted(cfg.ks()), cfg.grid.betas
    chis = sorted(c for c in cfg.grid.chi_maxs if c is not None)
    styles = cutoff_styles(cfg.grid.cutoffs)
    fig, axes = plt.subplots(len(ks), len(betas), squeeze=False,
                             sharex=True, sharey=sharey,
                             figsize=(3.4 * len(betas), 2.6 * len(ks)),
                             facecolor=SURFACE, layout="constrained")
    for i, k in enumerate(ks):
        for j, beta in enumerate(betas):
            ax = axes[i, j]
            _style(ax)
            panel = df[np.isclose(df["beta"], beta) & (df["n_patterns"] == k)]
            for cutoff, style in styles.items():
                rows = panel[_cutoff_mask(panel, cutoff)]
                rows = rows[rows[metric].notna()]
                if not len(rows):
                    continue
                x, mean, std = _mean_std(rows, metric, by="chi_max")
                ax.plot(x, mean, color=style["color"],
                        linestyle=style["linestyle"], marker=style["marker"],
                        markersize=4, linewidth=1.6, label=style["label"])
                ax.fill_between(x, mean - std, mean + std,
                                color=style["color"], alpha=0.12, linewidth=0)
            level, label = None, None
            if reference is not None and len(reference):
                rows = reference[np.isclose(reference["beta"], beta)
                                 & (reference["n_patterns"] == k)
                                 & reference[metric].notna()]
                if len(rows):
                    level, label = rows[metric].mean(), "dense reference"
            if dense_curve is not None:
                level, label = float(dense_curve(np.array([k]))[0]), \
                    DENSE_LABEL
            if level is not None:
                ax.plot([chis[0], chis[-1]], [level, level], color=INK,
                        linestyle=":", linewidth=2, label=label)
            if hline is not None:
                ax.axhline(hline, color=INK_SECONDARY, linewidth=1,
                           linestyle="-.", label=hline_label)
            if logy:
                ax.set_yscale("log")
            ax.set_title(f"K={k}, beta={beta:g}", fontsize=9, color=INK)
            if i == len(ks) - 1:
                ax.set_xlabel("chi_max", color=INK_SECONDARY)
            if j == 0:
                ax.set_ylabel(ylabel or metric, color=INK_SECONDARY)
    _figure_legend(fig, axes)
    fig.suptitle(ylabel or metric, color=INK, fontsize=11)
    return fig


def alpha_styles(alphas):
    """Line style per pattern-weight exponent, by position in `alphas`."""
    if len(alphas) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} alphas can be told apart")
    return {alpha: {"color": SERIES[slot], "marker": MARKERS[slot],
                    "label": f"alpha {alpha:g}"}
            for slot, alpha in enumerate(alphas)}


def _alpha_lines(ax, df, ref, metric, by, alphas, bounds, dense_span=None):
    """One line per alpha (mean over seeds, band = +-1 std clipped to
    bounds) and its dense twin dashed in the same colour: against `by` when
    dense_span is None, else as a level line across dense_span."""
    for alpha, style in alpha_styles(alphas).items():
        rows = df[(df["alpha"] == alpha) & df[metric].notna()]
        if len(rows):
            x, mean, std = _mean_std(rows, metric, by=by)
            low, high = mean - std, mean + std
            if bounds is not None:
                low, high = np.clip(low, *bounds), np.clip(high, *bounds)
            ax.plot(x, mean, color=style["color"], marker=style["marker"],
                    markersize=4, linewidth=1.8, label=style["label"])
            ax.fill_between(x, low, high, color=style["color"], alpha=0.12,
                            linewidth=0)
        twin = ref[(ref["alpha"] == alpha) & ref[metric].notna()]
        if not len(twin):
            continue
        label = f"dense, {style['label']}"
        if dense_span is None:
            x, mean, _ = _mean_std(twin, metric, by=by)
            ax.plot(x, mean, color=style["color"], linestyle="--",
                    marker="x", markersize=5, linewidth=1.4, label=label)
        else:
            level = twin[metric].mean()
            ax.plot(dense_span, [level, level], color=style["color"],
                    linestyle="--", linewidth=1.4, label=label)


def _decorate(ax, extra):
    if extra.get("hline") is not None:
        ax.axhline(extra["hline"], color=INK_SECONDARY, linewidth=1,
                   linestyle="-.", label=extra.get("hline_label"))
    if extra.get("logy"):
        ax.set_yscale("log")


def alpha_overview(df, ref, metrics, *, k, chi_max, cutoff, alphas,
                   columns=3):
    """One panel per metric against beta, one line per alpha.

    At one (K, chi_max, cutoff); each alpha's dense twin dashed in its colour.

    Args:
        df, ref: load_sweep frames with an "alpha" column.
        metrics: (column, label, extra) triples; extra may hold hline,
            hline_label, logy and bounds.
        k, chi_max, cutoff: the MPS slice shown.
        alphas: the sweep's alphas, fixing the colours.

    Returns:
        The matplotlib Figure.
    """
    rows = int(np.ceil(len(metrics) / columns))
    cols = min(columns, len(metrics))
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(3.8 * cols, 3.0 * rows),
                             facecolor=SURFACE, layout="constrained")
    mps = df[(df["n_patterns"] == k) & (df["chi_max"] == chi_max)
             & _cutoff_mask(df, cutoff)]
    dense = ref[ref["n_patterns"] == k] if len(ref) else ref
    for ax, (metric, label, extra) in zip(axes.flat, metrics):
        _style(ax)
        _alpha_lines(ax, mps, dense, metric, "beta", alphas,
                     extra.get("bounds"))
        # Unlabelled: the figure has one legend, and every panel's hline
        # would share its dash-dot style there; the title names the metric.
        _decorate(ax, {**extra, "hline_label": None})
        ax.set_title(label, fontsize=9, color=INK)
        ax.set_xlabel("beta", color=INK_SECONDARY)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    _figure_legend(fig, axes)
    fig.suptitle(f"K={k}, chi_max={chi_max}, cutoff {cutoff:g}", color=INK,
                 fontsize=11)
    return fig


def facet_alpha_by_chi(df, ref, metric, *, k, cutoff, betas, alphas,
                       ylabel=None, hline=None, hline_label=None, logy=False,
                       bounds=None):
    """One metric against chi_max, one panel per beta, one line per alpha,
    at one (K, cutoff); each alpha's dense twin a dashed level line in its
    colour.

    Returns:
        The matplotlib Figure.
    """
    fig, axes = plt.subplots(1, len(betas), squeeze=False, sharey=True,
                             figsize=(3.4 * len(betas), 3.0),
                             facecolor=SURFACE, layout="constrained")
    mps = df[(df["n_patterns"] == k) & _cutoff_mask(df, cutoff)]
    chis = sorted(mps["chi_max"].dropna().unique()) or [0, 1]
    extra = dict(hline=hline, hline_label=hline_label, logy=logy)
    for ax, beta in zip(axes.flat, betas):
        _style(ax)
        dense = (ref[np.isclose(ref["beta"], beta) & (ref["n_patterns"] == k)]
                 if len(ref) else ref)
        _alpha_lines(ax, mps[np.isclose(mps["beta"], beta)], dense, metric,
                     "chi_max", alphas, bounds,
                     dense_span=[chis[0], chis[-1]])
        _decorate(ax, extra)
        ax.set_title(f"beta={beta:g}", fontsize=9, color=INK)
        ax.set_xlabel("chi_max", color=INK_SECONDARY)
    axes[0, 0].set_ylabel(ylabel or metric, color=INK_SECONDARY)
    _figure_legend(fig, axes)
    fig.suptitle(f"{ylabel or metric}  (K={k}, cutoff {cutoff:g})",
                 color=INK, fontsize=11)
    return fig


def sample_gallery(states, side, n=32, title="samples", columns=8,
                   titles=None):
    """Up to n states as side x side images (+1 ink dark, -1 paper light).

    titles: optional label per state (e.g. its nearest digit's class).
    """
    states = np.asarray(states)[:n]
    rows = max(1, int(np.ceil(len(states) / columns)))
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(1.1 * columns, 1.1 * rows + 0.4),
                             facecolor=SURFACE, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    if not len(states):
        axes[0, 0].text(0, 0.5, "none", color=INK_SECONDARY, fontsize=10)
    for slot, (ax, state) in enumerate(zip(axes.flat, states)):
        ax.imshow(state.reshape(side, side), cmap="Greys", vmin=-1, vmax=1)
        if titles is not None:
            ax.set_title(str(titles[slot]), fontsize=7, color=INK_SECONDARY)
    fig.suptitle(title, color=INK, fontsize=10)
    return fig


def paired_samples(columns, side, n=8, title="same noise, start by start",
                   captions=None):
    """Rows = starts, columns = models (or the noise, or nearest digits).

    Args:
        columns: {label: (n_starts, D) states}, in the same start order.
        side: image side.
        n: how many starts (rows) to show.
        captions: optional {label: per-start strings} under each tile.
    """
    labels = list(columns)
    captions = captions or {}
    n = min(n, *(len(v) for v in columns.values()))
    fig, axes = plt.subplots(n, len(labels), squeeze=False,
                             figsize=(1.3 * len(labels),
                                      (1.45 if captions else 1.2) * n + 0.5),
                             facecolor=SURFACE, layout="constrained")
    for row in range(n):
        for col, label in enumerate(labels):
            ax = axes[row, col]
            # Bare tile, but unlike axis("off") the x-label still shows.
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.imshow(np.asarray(columns[label][row]).reshape(side, side),
                      cmap="Greys", vmin=-1, vmax=1)
            if label in captions:
                ax.set_xlabel(captions[label][row], fontsize=7,
                              color=INK_SECONDARY, labelpad=1)
            if row == 0:
                ax.set_title(label, fontsize=8, color=INK)
    fig.suptitle(title, color=INK, fontsize=10)
    return fig


def minima_by_cluster(artifact, side, per_cluster=8):
    """Spurious minima, one row per cluster, titled by their dominant class."""
    kinds = artifact["kinds"]
    minima = artifact["minima"][kinds == "spurious"]
    if "clusters" not in artifact or not len(minima):
        return sample_gallery(minima, side, title="spurious minima "
                              "(too few to cluster)")
    clusters = artifact["clusters"]
    dominant = artifact.get("dominant")
    ids = np.unique(clusters)
    fig, axes = plt.subplots(len(ids), per_cluster, squeeze=False,
                             figsize=(1.1 * per_cluster, 1.2 * len(ids) + 0.4),
                             facecolor=SURFACE, layout="constrained")
    for row, cluster in enumerate(ids):
        members = np.flatnonzero(clusters == cluster)
        for col in range(per_cluster):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(members):
                m = members[col]
                ax.imshow(minima[m].reshape(side, side), cmap="Greys",
                          vmin=-1, vmax=1)
                if dominant is not None:
                    ax.set_title(f"{dominant[m]}", fontsize=7,
                                 color=INK_SECONDARY)
        axes[row, 0].set_title(f"cluster {cluster} (n={len(members)})",
                               fontsize=8, color=INK, loc="left")
    fig.suptitle("spurious minima by cluster (title: dominant class)",
                 color=INK, fontsize=10)
    return fig


def cluster_contents(artifact, side, n=36, columns=12, rng=None,
                     n_classes=10):
    """One figure per cluster: its class make-up and a sample of its members.

    Left, the share of the cluster's spurious minima per dominant class; right,
    up to `n` members drawn at random (`rng`, an np.random.Generator), each
    titled by its dominant class. A cluster that is one digit shows a single
    bar and a gallery of that digit.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    minima = artifact["minima"][artifact["kinds"] == "spurious"]
    clusters, dominant = artifact["clusters"], artifact["dominant"]
    figs = []
    for cluster in np.unique(clusters):
        members = np.flatnonzero(clusters == cluster)
        shown = np.sort(rng.choice(members, min(n, len(members)),
                                   replace=False))
        rows = -(-len(shown) // columns)
        fig = plt.figure(figsize=(1.0 * columns + 2.6,
                                  1.05 * max(rows, 2) + 0.9),
                         facecolor=SURFACE, layout="constrained")
        grid = fig.add_gridspec(rows, columns + 3)
        bar = fig.add_subplot(grid[:, :3])
        _style(bar)
        counts = np.bincount(dominant[members], minlength=n_classes)
        share = counts / counts.sum()
        top = int(np.argmax(counts))
        bar.barh(np.arange(len(counts)), share,
                 color=[SERIES[0] if c == top else GRID
                        for c in range(len(counts))])
        bar.set_yticks(np.arange(len(counts)))
        bar.invert_yaxis()
        bar.set_xlim(0, 1)
        bar.set_xlabel("share of cluster", color=INK_SECONDARY, fontsize=8)
        bar.set_ylabel("dominant class", color=INK_SECONDARY, fontsize=8)
        for slot, m in enumerate(shown):
            ax = fig.add_subplot(grid[slot // columns, 3 + slot % columns])
            ax.imshow(minima[m].reshape(side, side), cmap="Greys",
                      vmin=-1, vmax=1)
            ax.axis("off")
            ax.set_title(f"{dominant[m]}", fontsize=7,
                         color=INK if dominant[m] == top else INK_SECONDARY)
        fig.suptitle(f"cluster {cluster}: n={len(members)}, "
                     f"{share[top]:.0%} class {top} "
                     f"(showing {len(shown)})", color=INK, fontsize=10)
        figs.append(fig)
    return figs


def bond_image(bond_dims, permutation, side):
    """(D,) image: the bond to the right of each chain site, on its neuron.

    The last site has no right bond and repeats its left one.
    """
    bond_dims = np.asarray(bond_dims, dtype=float)
    image = np.zeros(side * side)
    image[np.asarray(permutation)] = np.append(bond_dims, bond_dims[-1])
    return image


def width_map(bond_dims, permutation, side, title="bond dimension"):
    """The bond to the right of each chain site, painted on its neuron."""
    image = bond_image(bond_dims, permutation, side)
    fig, ax = plt.subplots(figsize=(3.4, 3.0), facecolor=SURFACE,
                           layout="constrained")
    shown = ax.imshow(image.reshape(side, side), cmap=SEQUENTIAL)
    ax.axis("off")
    fig.colorbar(shown, ax=ax, shrink=0.8)
    ax.set_title(title, color=INK, fontsize=10)
    return fig


def chain_profiles(artifacts):
    """Bond dimension and entanglement entropy along the chain, per label."""
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.4),
                                      facecolor=SURFACE, layout="constrained")
    for ax in (top, bottom):
        _style(ax)
    for slot, (label, artifact) in enumerate(artifacts.items()):
        color = SERIES[slot % len(SERIES)]
        top.plot(artifact["bond_dims"], color=color, linewidth=2, label=label)
        bottom.plot(artifact["entropy"], color=color, linewidth=2,
                    label=label)
    top.set_ylabel("bond dim", color=INK_SECONDARY)
    bottom.set_ylabel("entropy (nats)", color=INK_SECONDARY)
    bottom.set_xlabel("bond along the chain", color=INK_SECONDARY)
    top.legend(frameon=False, fontsize=8)
    return fig


IMAGE_KINDS = ("state", "sequential", "diverging")


def image_grid(images, side, *, kind="state", row_labels=None,
               col_labels=None, title="", limit=None, colorbar_label=None):
    """A grid of (D,) pixel maps on one shared colour scale.

    Args:
        images: rows x columns nested list of (D,) arrays; None = empty.
        side: image side.
        kind: "state" (values in [-1, 1], ink dark), "sequential" (a
            magnitude from 0) or "diverging" (signed, symmetric about 0).
        row_labels, col_labels: optional labels along the left and top.
        limit: the scale's end; default the largest |value| over the cells.
        colorbar_label: text for the shared colour bar (not for "state").
    """
    if kind not in IMAGE_KINDS:
        raise ValueError(f"kind must be one of {IMAGE_KINDS}, got {kind!r}")
    cells = [np.asarray(c, dtype=float) for row in images for c in row
             if c is not None]
    peak = max((float(np.abs(c).max()) for c in cells), default=1.0)
    top = float(limit) if limit is not None else (peak or 1.0)
    scale = {"state": ("Greys", -1.0, 1.0),
             "sequential": (SEQUENTIAL, 0.0, top),
             "diverging": (DIVERGING, -top, top)}[kind]
    n_rows, n_cols = len(images), max(len(row) for row in images)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(1.35 * n_cols + 1.0, 1.35 * n_rows + 0.5),
                             facecolor=SURFACE, layout="constrained")
    shown = None
    for r, row in enumerate(images):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            cell = row[c] if c < len(row) else None
            if cell is not None:
                shown = ax.imshow(np.asarray(cell).reshape(side, side),
                                  cmap=scale[0], vmin=scale[1],
                                  vmax=scale[2])
            if r == 0 and col_labels is not None:
                ax.set_title(col_labels[c], fontsize=8, color=INK)
            if c == 0 and row_labels is not None:
                ax.set_ylabel(row_labels[r], fontsize=8, color=INK)
    if shown is not None and kind != "state":
        bar = fig.colorbar(shown, ax=axes, shrink=0.8)
        bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY)
        if colorbar_label:
            bar.set_label(colorbar_label, fontsize=8, color=INK_SECONDARY)
    if title:
        fig.suptitle(title, color=INK, fontsize=10)
    return fig


def class_table(counts, row_labels, *, col_labels=None, title=""):
    """Rows (models) x classes as a heatmap of each row's share, counts
    written in the cells: which classes a model produces, and which never."""
    counts = np.asarray(counts)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.55 * counts.shape[1] + 2.0,
                                    0.45 * counts.shape[0] + 1.0),
                           facecolor=SURFACE, layout="constrained")
    shown = ax.imshow(share, cmap=SEQUENTIAL, vmin=0.0, vmax=1.0,
                      aspect="auto")
    peak = share.max() or 1.0
    for (r, c), value in np.ndenumerate(counts):
        dark = share[r, c] > 0.55 * max(peak, 0.5)
        ax.text(c, r, str(value), ha="center", va="center", fontsize=8,
                color=SURFACE if dark else INK)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8, color=INK)
    labels = col_labels if col_labels is not None else range(counts.shape[1])
    ax.set_xticks(range(counts.shape[1]), labels, fontsize=8, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(shown, ax=ax, shrink=0.8)
    bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY)
    bar.set_label("share of the row", fontsize=8, color=INK_SECONDARY)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    return fig


FIELD_KINDS = ("energy", "diverging")


def field_panels(xs, ys, fields, *, titles, kind="energy", points=None,
                 background=None, labels=None, limit=None,
                 colorbar_label=None, columns=None, title=""):
    """Fields over a 2-D plane, side by side on one shared colour scale.

    Args:
        xs, ys: the grid axes; each field is (len(ys), len(xs)).
        kind: "energy" (darker = lower) or "diverging" (signed).
        points: per panel, None or (n, 2) coordinates drawn as rings.
        background: (m, 2) coordinates drawn faintly in every panel.
        labels: {text: (x, y)} written on every panel.
        limit: diverging only, the scale's end; default the largest |value|.
    """
    from matplotlib import patheffects
    if kind not in FIELD_KINDS:
        raise ValueError(f"kind must be one of {FIELD_KINDS}, got {kind!r}")
    finite = np.concatenate([np.asarray(f, float)[np.isfinite(f)].ravel()
                             for f in fields])
    if kind == "energy":
        cmap, vmin, vmax = f"{SEQUENTIAL}_r", finite.min(), finite.max()
    else:
        top = float(limit) if limit is not None else float(
            np.abs(finite).max() or 1.0)
        cmap, vmin, vmax = DIVERGING, -top, top
    columns = columns or len(fields)
    rows = int(np.ceil(len(fields) / columns))
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(3.6 * columns + 0.8, 3.4 * rows + 0.4),
                             facecolor=SURFACE, layout="constrained")
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    halo = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
    shown = None
    for slot, ax in enumerate(axes.flat):
        if slot >= len(fields):
            ax.axis("off")
            continue
        shown = ax.imshow(fields[slot], origin="lower", extent=extent,
                          aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        if background is not None:
            ax.scatter(*np.asarray(background).T, s=2, color=INK, alpha=0.18,
                       linewidths=0)
        if points is not None and points[slot] is not None:
            ax.scatter(*np.asarray(points[slot]).T, s=26, facecolors="none",
                       edgecolors=SERIES[1], linewidths=1.2)
        for text, (x, y) in (labels or {}).items():
            ax.text(x, y, str(text), ha="center", va="center", fontsize=11,
                    fontweight="bold", color=INK, path_effects=halo)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(ys[0], ys[-1])
        ax.set_title(titles[slot], fontsize=9, color=INK)
        ax.tick_params(labelsize=7, colors=INK_SECONDARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(shown, ax=axes, shrink=0.8)
    bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY)
    if colorbar_label:
        bar.set_label(colorbar_label, fontsize=8, color=INK_SECONDARY)
    if title:
        fig.suptitle(title, fontsize=10, color=INK)
    return fig


def spread_labels(positions, extent, gap=0.05):
    """{text: (x, y)} with colliding labels pushed apart vertically.

    Labels are placed in order; one closer than `gap` (a fraction of the
    axes, scaled by extent = (x range, y range)) to a placed label moves
    down until clear. A label's offset is then a reading aid, not data.
    """
    sx, sy = extent
    placed = {}
    for text, (x, y) in positions.items():
        while any(np.hypot((x - px) / sx, (y - py) / sy) < gap
                  for px, py in placed.values()):
            y -= gap * sy / 2
        placed[text] = (x, y)
    return placed
