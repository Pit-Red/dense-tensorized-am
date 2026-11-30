"""The paper's figures for the chi / K generation sweep.

Each function takes run frames (as load_runs returns them) and returns a
Figure. Curves are seed means with 95% t intervals
(src.generative.paper.seed_summary). The dense AM is drawn at chi / K = 1;
a hollow marker flags an MPS point whose cutoff kept fewer modes than
chi_max allowed.
"""

import json
import sqlite3

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.analysis.figures import apply_paper_style, plt, save_figure
from src.generative.config import ExperimentConfig
from src.generative.paper import seed_summary, with_chi_fraction
from src.generative.plots import (INK, INK_SECONDARY, MARKERS, SERIES,
                                  _style)
from src.generative.results import load_artifact, load_points
from src.metrics.attractors import effective_attractors

DENSE_COLOUR = INK
MPS_COLOUR = SERIES[0]
LABELS = {
    "gen_ratio_median": "distance ratio (median)",
    "gen_memorised_frac": "memorised fraction",
    "gen_knn_vs_real": "kNN distance / real digits'",
    "gen_precision": "precision",
    "gen_recall": "recall",
    "relative_error": r"relative error $\|\Psi-\Psi_\chi\|/\|\Psi\|$",
    "gen_proto_overlap": "prototype overlap",
    "attr_purity_mean": "purity of spurious minima",
    "attr_ari_readout": "ARI (clusters vs readout class)",
    "attr_n_eff": "effective no. of attractors",
    "attr_n_minima": "no. of attractors",
    "attr_n_spurious": "no. of spurious attractors",
    "attr_spurious_pct": "distinct spurious minima (% of samples)",
    "attr_memory_pct": "distinct memories reached (% of samples)",
    "attr_spurious_frac": "distinct spurious minima / samples",
    "attr_memory_frac": "distinct memories reached / samples",
    "n_params_frac": r"parameters / $(K N)$",
}


def config_from_db(hash_prefix, db="generation.db"):
    """The config an experiment was run with, as the store recorded it.

    For runs whose YAML is gone or has changed since (the grid is not part of
    the hash, so the recorded grid may list fewer values than were run).
    """
    conn = sqlite3.connect(db)
    try:
        found = conn.execute("SELECT config_json FROM experiments WHERE "
                             "hash LIKE ?", (f"{hash_prefix}%",)).fetchall()
    finally:
        conn.close()
    if len(found) != 1:
        raise ValueError(f"{len(found)} experiments in {db} have a hash "
                         f"starting {hash_prefix!r}; need exactly one")
    return ExperimentConfig.from_dict(json.loads(found[0][0]))


def load_runs(config, db="generation.db"):
    """Done runs of a config (matched by hash), with derived columns."""
    cfg = ExperimentConfig.from_yaml(config) if isinstance(config, str) \
        else config
    rows = load_points(db, status="done", latest=False)
    rows = rows[rows["hash"] == cfg.compute_hash()].copy()
    rows["gen_knn_vs_real"] = (rows["gen_knn_dist_mean"]
                               / rows["gen_knn_dist_patterns"])
    rows["n_params_frac"] = rows["n_params"] / (rows["n_patterns"]
                                                * cfg.data.n_neurons)
    if cfg.model.type == "energy_mps":
        rows = with_chi_fraction(rows)
    return rows


def with_effective_attractors(frame, load=load_artifact):
    """frame with attr_n_eff filled from the artifacts where it is missing.

    Runs stored before attr_n_eff was recorded (src.generative.evaluate)
    have it NULL or have no column; their artifacts keep basin_counts, so it
    is recomputed rather than re-run. A missing artifact is fetched from the
    cluster by `load` (src.generative.results.load_artifact), one per run.
    """
    frame = frame.copy()
    if "attr_n_eff" not in frame:
        frame["attr_n_eff"] = np.nan
    missing = frame["attr_n_eff"].isna()
    for i in frame.index[missing]:
        counts = np.asarray(load(frame.at[i, "artifact_path"])
                            ["basin_counts"])
        frame.at[i, "attr_n_eff"] = (effective_attractors(counts)
                                     if counts.sum() else np.nan)
    frame["attr_n_eff"] = frame["attr_n_eff"].astype(float)
    return frame


def _band(ax, x, s, metric, colour, marker, label, hollow=None):
    ax.fill_between(x, s[f"{metric}_lo"], s[f"{metric}_hi"], color=colour,
                    alpha=0.18, linewidth=0)
    ax.plot(x, s[f"{metric}_mean"], color=colour, label=label)
    face = np.where(hollow, "none", colour) if hollow is not None else colour
    ax.scatter(x, s[f"{metric}_mean"], marker=marker, s=18, zorder=3,
               edgecolors=colour, facecolors=face, linewidths=1.0)


def _dense_point(ax, dense, metric, beta, k, colour, marker, at=1.0):
    """The dense twin at x = `at` (chi / K = 1, or chi = K), with its
    interval as an error bar."""
    s = seed_summary(dense[(dense["beta"] == beta)
                           & (dense["n_patterns"] == k)], ["n_patterns"],
                     [metric])
    if not len(s) or not np.isfinite(s[f"{metric}_mean"].iloc[0]):
        return
    m, lo, hi = (s[f"{metric}_{q}"].iloc[0] for q in ("mean", "lo", "hi"))
    err = None if not np.isfinite(lo) else [[m - lo], [hi - m]]
    ax.errorbar([at], [m], yerr=err, color=colour, marker=marker,
                markersize=5, markerfacecolor="white", capsize=2,
                linewidth=1.0)


def transition(mps, dense, metrics, beta, *, x="chi_frac", max_frac=1.0):
    """Fig 2: metrics against chi / K at one beta, one line per K.

    x is "chi_frac" (chi / K), "chi_eff_frac" or "chi_max". The dense model
    of each K sits at chi / K = 1 (chi = K on the chi axis). Widths beyond
    max_frac * K are dropped.
    """
    apply_paper_style()
    mps = mps[mps["chi_frac"] <= max_frac + 1e-9]
    ks = sorted(mps["n_patterns"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics),
                                                       2.6), squeeze=False)
    at = mps[mps["beta"] == beta]
    for ax, metric in zip(axes[0], metrics):
        _style(ax)
        for i, k in enumerate(ks):
            rows = at[at["n_patterns"] == k]
            if not len(rows):
                continue
            s = seed_summary(rows, ["chi_max"], [metric, x, "saturated"])
            s = s.sort_values(f"{x}_mean")
            colour, marker = SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]
            _band(ax, s[f"{x}_mean"], s, metric, colour, marker, f"K = {k}",
                  hollow=s["saturated_mean"] > 0.5)
            if metric != "relative_error" and dense is not None:
                _dense_point(ax, dense, metric, beta, k, colour, marker,
                             at=k if x == "chi_max" else 1.0)
        ax.set_xscale("log")
        ax.set_xlabel({"chi_frac": r"$\chi/K$", "chi_max": r"$\chi$"}.get(
            x, r"$\chi_{\mathrm{eff}}/K$"))
        ax.set_ylabel(LABELS.get(metric, metric))
    axes[0][0].legend(frameon=False)
    where = r"$\chi=K$" if x == "chi_max" else r"$\chi/K=1$"
    fig.suptitle(rf"$\beta = {beta:g}$ (open: dense AM at {where}; "
                 "hollow: cutoff-limited)", fontsize=9, color=INK_SECONDARY)
    return fig


def heatmaps(mps, dense, metric, chi_frac=None, *, chi_max=None,
             cmap="viridis"):
    """Fig 3: the metric over (K, beta), dense beside MPS at one width.

    The width is either a fraction chi / K (matched within 35%, as
    chi_for rounds) or one chi_max for every K; give exactly one.
    """
    apply_paper_style()
    if (chi_frac is None) == (chi_max is None):
        raise ValueError("give one of chi_frac or chi_max")
    if chi_max is None:
        at = mps[np.isclose(mps["chi_frac"], chi_frac, rtol=0.35)]
        title = rf"MPS, $\chi/K \approx {chi_frac:g}$"
    else:
        at = mps[mps["chi_max"] == chi_max]
        title = rf"MPS, $\chi = {chi_max}$"
    panels = [("dense AM", dense), (title, at)]
    ks = sorted(set(mps["n_patterns"]) | set(dense["n_patterns"]))
    betas = sorted(set(mps["beta"]) | set(dense["beta"]))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    vmin, vmax = 0.0, max(1.0, float(np.nanmax(
        [f[metric].max() for _, f in panels if len(f)] + [0.0])))
    for ax, (title, frame) in zip(axes, panels):
        grid = np.full((len(betas), len(ks)), np.nan)
        s = seed_summary(frame, ["beta", "n_patterns"], [metric])
        for _, row in s.iterrows():
            grid[betas.index(row["beta"]), ks.index(row["n_patterns"])] = \
                row[f"{metric}_mean"]
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap,
                          vmin=vmin, vmax=vmax)
        for (i, j), value in np.ndenumerate(grid):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if value < 0.5 else INK)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
        ax.set_xlabel("K")
        ax.set_title(title)
    axes[0].set_ylabel(r"$\beta$")
    fig.colorbar(image, ax=axes, label=LABELS.get(metric, metric),
                 shrink=0.9)
    return fig


def quality_vs_novelty(mps, dense, quality="gen_precision"):
    """Fig 4: quality against the memorisation ratio, one point per run."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    _style(ax)
    # Dense last, so its points (all near ratio 0) are not hidden.
    for frame, colour, marker, label in ((mps, MPS_COLOUR, "o", "MPS"),
                                         (dense, DENSE_COLOUR, "s",
                                          "dense AM")):
        ax.scatter(frame["gen_ratio_median"], frame[quality], s=8,
                   color=colour, marker=marker, alpha=0.5, linewidths=0,
                   label=label)
    ax.set_xlabel(LABELS["gen_ratio_median"])
    ax.set_ylabel(LABELS.get(quality, quality))
    ax.legend(frameon=False)
    return fig


def spurious_minima(artifact):
    """(minima, dominant class) of an artifact's spurious minima.

    The artifact keeps `dominant` for the spurious minima only, in order
    (src.generative.evaluate); None when it has none.
    """
    keep = np.asarray(artifact["kinds"]) == "spurious"
    minima = np.asarray(artifact["minima"])[keep]
    dominant = artifact.get("dominant") if hasattr(artifact, "get") else None
    return minima, None if dominant is None else np.asarray(dominant)


def nearest_pairs(samples, patterns, side, n=12, title=None, columns=None,
                  labels=None, heldout=None):
    """Fig 4 gallery: each sample above its nearest stored digit.

    Under each pair, the Hamming distance in pixels; over each sample, its
    label if given. With `heldout`, a third row shows the nearest unseen
    digit. Groups wrap after `columns` (default: one row).
    """
    apply_paper_style()
    samples = np.asarray(samples, dtype=float)[:n]
    references = [("nearest\nstored", np.asarray(patterns, dtype=float))]
    if heldout is not None:
        references.append(("nearest\nheld-out",
                           np.asarray(heldout, dtype=float)))
    matches = []
    for _, reference in references:
        overlaps = samples @ reference.T
        matches.append((reference[overlaps.argmax(axis=1)],
                        (samples.shape[1] - overlaps.max(axis=1)) / 2))
    per = 1 + len(references)
    columns = int(columns or len(samples))
    rows = -(-len(samples) // columns)
    fig, axes = plt.subplots(per * rows, columns,
                             figsize=(0.8 * columns, 0.95 * per * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    for n_, sample in enumerate(samples):
        r, j = divmod(n_, columns)
        images = [sample] + [nearest[n_] for nearest, _ in matches]
        for i, image in enumerate(images):
            ax = axes[per * r + i][j]
            ax.set_frame_on(True)
            ax.imshow(-np.asarray(image).reshape(side, side), cmap="gray",
                      vmin=-1, vmax=1)
        for i, (_, pixels) in enumerate(matches, start=1):
            axes[per * r + i][j].set_xlabel(f"{int(round(pixels[n_]))} px",
                                            fontsize=7)
        if labels is not None:
            axes[per * r][j].set_title(str(labels[n_]), fontsize=7)
    for r in range(rows):
        axes[per * r][0].set_ylabel("sample", fontsize=7)
        for i, (name, _) in enumerate(references, start=1):
            axes[per * r + i][0].set_ylabel(name, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    return fig


def sample_grid(samples, patterns, side, n=50, columns=10, title=None):
    """The first n samples as they come, each titled with its Hamming
    distance in pixels to the nearest stored pattern (0 px: a copy)."""
    apply_paper_style()
    samples = np.asarray(samples, dtype=float)[:n]
    patterns = np.asarray(patterns, dtype=float)
    pixels = (samples.shape[1] - (samples @ patterns.T).max(axis=1)) / 2
    columns = min(int(columns), len(samples))
    rows = -(-len(samples) // columns)
    fig, axes = plt.subplots(rows, columns,
                             figsize=(0.8 * columns, 0.95 * rows),
                             squeeze=False)
    for ax in axes.flat[len(samples):]:
        ax.remove()
    for ax, sample, d in zip(axes.flat, samples, pixels):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.imshow(-sample.reshape(side, side), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"{int(round(d))} px", fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    return fig


def _mosaic(samples, side, n_grid):
    """The first n_grid^2 samples tiled n_grid x n_grid, one blank pixel
    between them; ink is black (drawn -1 under the gray map)."""
    cell = side + 1
    tiles = np.ones((n_grid * cell - 1, n_grid * cell - 1))   # white gaps
    for i, sample in enumerate(np.asarray(samples, float)[:n_grid ** 2]):
        r, c = divmod(i, n_grid)
        tiles[r * cell:r * cell + side, c * cell:c * cell + side] = \
            -sample.reshape(side, side)
    return tiles


def curve_with_samples(runs, x, metric, insets, side, *, reference=None,
                       reference_label="dense AM", stored=None,
                       n_distance=None, inset_labels=None, inset_side=None,
                       n_grid=4, group=None, inset_group=None, ax=None,
                       xlabel=None, log_x=True, colour=None, title=None):
    """Metrics against x (chi_max or n_patterns), with sample mosaics.

    Seed means with 95% intervals, plus insets of generated samples at
    chosen points with an arrow to the curve.

    Args:
        runs: one row per (x, seed), cut to one beta, cutoff and other axis.
        metric: a column, or a list of columns drawn in one frame.
        insets: {x value: (n, D) samples}; the first n_grid^2 are drawn.
        stored: {x value: (K, D) stored patterns}; titles each inset with
            the mean Hamming distance of its samples to them.
        n_distance: samples that mean is over; None: those drawn.
        inset_labels: {x value: text} titles, overriding the distance.
        inset_side: "above" or "below" the curve; None picks.
        reference: a dashed line: a number or {x value: number}; with
            several metrics, {metric: such a line}.
        colour: the (first) metric's colour.
        group: a column splitting the runs into series with their own line
            style (ORDER_STYLES); reference is then keyed by group value.
        inset_group: the group the insets come from; None: the first.
        ax: axes to draw into; None: a new figure.

    Raises:
        ValueError: for an inset at an x with no run, or a reference not
            keyed by metric when there are several.
    """
    apply_paper_style()
    groups = _groups(runs, group)
    grouped = len(groups) > 1
    if inset_group is None:
        inset_group = groups[0][0]
    inset_rows = dict(groups).get(inset_group)
    if inset_rows is None:
        raise ValueError(f"no runs with {group} = {inset_group!r} for the "
                         "insets")
    missing = sorted(set(insets) - set(inset_rows[x]))
    if missing:
        raise ValueError(f"no run at {x} = {missing} for an inset")
    metrics = [metric] if isinstance(metric, str) else list(metric)
    several = len(metrics) > 1
    refs = (reference if grouped else {None: reference}) \
        if reference is not None else {}
    for line in refs.values():
        if several and line is not None and not (
                isinstance(line, dict) and set(line) <= set(metrics)):
            raise ValueError("with several metrics, reference must be "
                             "{metric: number or {x: number}}")
    colours = [colour or SERIES[3]] + [c for c in SERIES if c != SERIES[3]]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
    else:
        fig = ax.figure
    for gi, (g, rows) in enumerate(groups):
        style, marker = ORDER_STYLES[gi % len(ORDER_STYLES)]
        summary = seed_summary(rows, [x], metrics).sort_values(x)
        for m, c in zip(metrics, colours):
            ax.fill_between(summary[x], summary[f"{m}_lo"],
                            summary[f"{m}_hi"], color=c,
                            alpha=0.18 if gi == 0 else 0.10, linewidth=0)
            ax.plot(summary[x], summary[f"{m}_mean"], color=c, ls=style,
                    marker=marker, markersize=7 if gi == 0 else 5,
                    linewidth=1.5,
                    label=LABELS.get(m, m) if several and gi == 0 else None)
        line_of = refs.get(g)
        lines = ((line_of if several else {metric: line_of})
                 if line_of is not None else {})
        ref_style = "--" if not grouped else REF_STYLES[gi % len(REF_STYLES)]
        for m, line in lines.items():
            # Several metrics (or groups): each in its metric's colour,
            # named once in the legend by a gray proxy below.
            c = (colours[metrics.index(m)] if several or grouped
                 else INK_SECONDARY)
            label = None if several or grouped else reference_label
            if isinstance(line, dict):
                xs = sorted(line)
                ax.plot(xs, [line[k] for k in xs], ls=ref_style, color=c,
                        linewidth=1.5, label=label)
            else:
                ax.axhline(line, ls=ref_style, color=c, linewidth=1.5,
                           label=label)
    s = seed_summary(inset_rows, [x], metrics).sort_values(x)
    handles, names = ax.get_legend_handles_labels()
    if grouped:
        for gi, (g, _) in enumerate(groups):
            handles.append(Line2D([], [], ls=ORDER_STYLES[gi][0],
                                  marker=ORDER_STYLES[gi][1],
                                  color=INK_SECONDARY, linewidth=1.5))
            names.append(_group_label(g))
        for gi, (g, _) in enumerate(groups):
            if refs.get(g) is not None:
                handles.append(Line2D([], [], ls=REF_STYLES[gi],
                                      color=INK_SECONDARY, linewidth=1.5))
                names.append(f"{reference_label}, "
                             f"{_group_label(g, short=True)}")
    elif refs and several:
        handles.append(Line2D([], [], ls="--", color=INK_SECONDARY,
                              linewidth=1.5))
        names.append(reference_label)
    ncol = min(len(handles), 3) if grouped else len(handles)
    if handles:
        # Above the frame, where neither the insets nor the curve are; the
        # title goes above it.
        ax.legend(handles, names, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), ncol=ncol,
                  frameon=False, fontsize=8, handlelength=1.8,
                  columnspacing=1.2)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or {"chi_max": r"$\chi$",
                             "n_patterns": r"$K$"}.get(x, x))
    ax.set_ylabel(" / ".join(LABELS.get(m, m) for m in metrics))
    if title:
        rows_up = -(-len(handles) // ncol) if handles else 0
        ax.set_title(title, fontsize=9, color=INK_SECONDARY,
                     pad=6 + 14 * rows_up)

    # Insets in evenly spaced slots, in x order so no arrows cross, all on
    # the side of the curve with more room; the y range grows on that side
    # so the curve and its band stay clear of them.
    frame = s.set_index(x)
    columns = [f"{m}_mean" for m in metrics]
    n = len(insets)
    width = min(0.3, 0.96 / max(n, 1) - 0.02)
    height = 0.42 * width / 0.3
    lo, hi = ax.get_ylim()
    if inset_side not in (None, "above", "below"):
        raise ValueError(f"inset_side must be 'above', 'below' or None, "
                         f"got {inset_side!r}")
    below = (inset_side == "below" if inset_side else
             bool(insets) and (frame.loc[sorted(insets), columns]
                               .to_numpy().mean() - lo) > (hi - lo) / 2)
    # The curve nearest the insets is the one the arrows point at.
    means = (frame[columns].min(axis=1) if below
             else frame[columns].max(axis=1))
    # The title over each inset: the given text, or the mean distance to
    # the stored patterns (its first line split when the insets are narrow).
    narrow = width < 0.25
    titles = {}
    for at, samples in insets.items():
        if inset_labels is not None:
            if at in inset_labels:
                titles[at] = str(inset_labels[at])
        elif stored is not None and at in stored:
            counted = np.asarray(samples, float)[:n_distance or n_grid ** 2]
            pixels = (counted.shape[1] - (counted @ np.asarray(
                stored[at], float).T).max(axis=1)) / 2
            gap = "\n" if narrow else " "
            titles[at] = (f"mean distance{gap}{pixels.mean():.3g} px\n"
                          f"over {len(counted)} samples")
    lines_up = max((t.count("\n") + 1 for t in titles.values()), default=0)
    label = 0.045 * lines_up
    span, room = hi - lo, height + 0.06 + label
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    if below:
        ax.set_ylim(lo - span * room / (1 - room), hi)
    else:
        ax.set_ylim(lo, hi + span * room / (1 - room))
    if insets:
        ax.set_yticks(ticks)        # no labels in the room made for insets
    slots = (np.linspace(0.01, 0.99 - width, n) if n > 1
             else [0.5 - width / 2])
    bottom = 0.03 if below else 0.98 - height - label
    for left, (at, samples) in zip(slots, sorted(insets.items())):
        left = float(left)
        inset = ax.inset_axes([left, bottom, width, height])
        inset.imshow(_mosaic(samples, side, n_grid), cmap="gray",
                     vmin=-1, vmax=1, interpolation="nearest")
        inset.set_xticks([])
        inset.set_yticks([])
        if at in titles:
            inset.set_title(titles[at], fontsize=6,
                            color=INK_SECONDARY, pad=2)
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_color("0.75")
        titled = at in titles
        # From above the title when the inset is below the curve.
        tail = (left + width / 2,
                bottom + height + (0.1 if titled else 0.0) if below
                else bottom)
        ax.annotate("", xy=(at, means[at]), xycoords="data",
                    xytext=tail, textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="0.7",
                                    linewidth=1.2, shrinkA=0, shrinkB=4))
    return fig


def twin_curve(runs, x, left, right, *, reference=None,
               reference_label="dense AM", right_label=None, group=None,
               xlabel=None, log_x=True, colours=None, title=None):
    """Metrics on two y axes against x (chi_max or n_patterns).

    curve_with_samples without insets: `left` on its own axis, `right` (one
    or more metrics in the same units) on a twin axis.

    Args:
        runs: one row per (x, seed), cut to one beta, cutoff and other axis.
        left: the metric on the left axis.
        right: a column, or a list of columns sharing the right axis.
        reference: {metric: number or {x value: number}}, dashed.
        right_label: the right axis label; default the metric's.
        colours: the left colour, then one per right metric.
        group: a column splitting the runs into series with their own line
            style (ORDER_STYLES); reference is then keyed by group value.

    Raises:
        ValueError: for a reference not keyed by the plotted metrics.
    """
    apply_paper_style()
    rights = [right] if isinstance(right, str) else list(right)
    metrics = [left, *rights]
    groups = _groups(runs, group)
    grouped = len(groups) > 1
    refs = (reference if grouped else {None: reference}) \
        if reference is not None else {}
    for line in refs.values():
        if line is not None and not (
                isinstance(line, dict) and set(line) <= set(metrics)):
            raise ValueError("reference must be {metric: number or "
                             "{x: number}} for the plotted metrics (per "
                             "group value when grouped)")
    colours = colours or (SERIES[3], SERIES[0], SERIES[2], SERIES[1])
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    twin = ax.twinx()
    handles = []
    for gi, (g, frame) in enumerate(groups):
        style, marker = ORDER_STYLES[gi % len(ORDER_STYLES)]
        s = seed_summary(frame, [x], metrics).sort_values(x)
        for i, (m, c) in enumerate(zip(metrics, colours)):
            axis = ax if i == 0 else twin
            axis.fill_between(s[x], s[f"{m}_lo"], s[f"{m}_hi"], color=c,
                              alpha=0.18 if gi == 0 else 0.10, linewidth=0)
            drawn = axis.plot(s[x], s[f"{m}_mean"], color=c, ls=style,
                              marker=marker, markersize=7 if gi == 0 else 5,
                              linewidth=1.5, label=LABELS.get(m, m))
            if gi == 0:
                handles += drawn
            line = (refs.get(g) or {}).get(m)
            ref_style = REF_STYLES[gi % len(REF_STYLES)]
            if isinstance(line, dict):
                xs = sorted(line)
                axis.plot(xs, [line[k] for k in xs], ls=ref_style, color=c,
                          linewidth=1.5)
            elif line is not None:
                axis.axhline(line, ls=ref_style, color=c, linewidth=1.5)
    # An axis carrying one metric takes its colour; a shared one stays ink.
    for axis, label, c in (
            (ax, LABELS.get(left, left), colours[0]),
            (twin, right_label or LABELS.get(rights[0], rights[0]),
             colours[1] if len(rights) == 1 else INK_SECONDARY)):
        axis.set_ylabel(label, color=c)
        axis.tick_params(axis="y", colors=c)
        axis.yaxis.set_major_locator(MaxNLocator(5))
    if reference and not grouped:
        handles.append(Line2D([], [], ls="--", color=INK_SECONDARY,
                              linewidth=1.5, label=reference_label))
    # One column above the frame, the title above it: two of the paper's
    # labels side by side are wider than the figure, and constrained layout
    # then collapses the axes to make room.
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=1, frameon=False, fontsize=8, handlelength=1.8)
    if grouped:
        # The styles' key in a row under the frame, clear of the curves.
        key = [Line2D([], [], ls=ORDER_STYLES[gi][0],
                      marker=ORDER_STYLES[gi][1], color=INK_SECONDARY,
                      linewidth=1.5, label=_group_label(g))
               for gi, (g, _) in enumerate(groups)]
        key += [Line2D([], [], ls=REF_STYLES[gi], color=INK_SECONDARY,
                       linewidth=1.5, label=f"{reference_label}, "
                       f"{_group_label(g, short=True)}")
                for gi, (g, _) in enumerate(groups) if refs.get(g)]
        fig.legend(handles=key, loc="outside lower center", ncol=len(key),
                   frameon=False, fontsize=7, handlelength=2.4,
                   columnspacing=1.2)
    twin.spines["right"].set_visible(True)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or {"chi_max": r"$\chi$",
                             "n_patterns": r"$K$"}.get(x, x))
    if title:
        ax.set_title(title, fontsize=9, color=INK_SECONDARY,
                     pad=8 + 14 * len(handles))
    return fig


STYLES = ("-", ":", "-.")
# A series split by `group` (the chain ordering): line style and marker per
# value, and the dense reference's line style per value.
ORDER_STYLES = (("-", "+"), (":", "x"), ("-.", "1"))
REF_STYLES = ("--", "-.", (0, (1, 1)))
GROUP_LABELS = {"snake": ("snake row", "row"),
                "snake_column": ("snake column", "column")}


def _groups(runs, group):
    """[(value, rows)] of runs split by the group column, snake row first;
    [(None, runs)] with no group (or a column absent or single-valued)."""
    if group is None or group not in runs:
        return [(None, runs)]
    order = list(GROUP_LABELS)
    values = sorted(runs[group].unique(),
                    key=lambda v: (order.index(v) if v in order
                                   else len(order), str(v)))
    return [(v, runs[runs[group] == v]) for v in values]


def _group_label(value, short=False):
    """'snake row' (short: 'row') for a group value, else the value."""
    names = GROUP_LABELS.get(value)
    return names[short] if names else str(value)


def curves_by_k(runs, x, metric, *, reference=None,
                reference_label="dense AM", ylabel=None, group=None,
                ylim=None, fontsize=None, xlabel=None, log_x=True,
                title=None):
    """Metrics against x (usually chi_max), one curve per K.

    Args:
        runs: one row per (K, x, seed), cut to one beta and cutoff.
        metric: a column, or a list of columns: colour is K, line style the
            metric.
        reference: {K: number} for one metric, {metric: {K: number}} for
            several; dashed in that K's colour.
        ylabel: the y label; default the (first) metric's.
        group: a column splitting the runs (e.g. "ordering") into panels
            (_curves_by_k_grouped).
        ylim: (bottom, top) of every panel; None: auto.
        fontsize: tick, title and legend size for the grouped figure;
            None: the paper style's.
    """
    apply_paper_style()
    if len(_groups(runs, group)) > 1:
        return _curves_by_k_grouped(runs, x, metric, group,
                                    reference=reference,
                                    reference_label=reference_label,
                                    ylabel=ylabel, ylim=ylim,
                                    fontsize=fontsize, xlabel=xlabel,
                                    log_x=log_x, title=title)
    metrics = [metric] if isinstance(metric, str) else list(metric)
    several = len(metrics) > 1
    lines = ((reference if several else {metric: reference})
             if reference is not None else {})
    ks = sorted(runs["n_patterns"].unique())
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for i, k in enumerate(ks):
        c = SERIES[i % len(SERIES)]
        s = seed_summary(runs[runs["n_patterns"] == k], [x],
                         metrics).sort_values(x)
        for m, style in zip(metrics, STYLES):
            ax.fill_between(s[x], s[f"{m}_lo"], s[f"{m}_hi"],
                            color=c, alpha=0.18, linewidth=0)
            ax.plot(s[x], s[f"{m}_mean"], color=c, ls=style, marker="+",
                    markersize=7, linewidth=1.5,
                    label=f"K = {k}" if m == metrics[0] else None)
            if k in lines.get(m, {}):
                ax.axhline(lines[m][k], ls="--", color=c, linewidth=1.2)
    handles, names = ax.get_legend_handles_labels()
    # The line styles -- metrics and reference -- in their own key inside
    # the frame when there are several metrics, so the K row above stays
    # narrow; with one metric the reference joins that row.
    styles, style_names = [], []
    if several:
        for m, style in zip(metrics, STYLES):
            styles.append(Line2D([], [], ls=style, color=INK_SECONDARY,
                                 linewidth=1.5))
            style_names.append(LABELS.get(m, m))
    if any(lines.values()):
        styles.append(Line2D([], [], ls="--", color=INK_SECONDARY,
                             linewidth=1.5))
        style_names.append(reference_label)
    if not several:
        handles, names = handles + styles, names + style_names
    # Above the frame; the title goes above it.
    legend = ax.legend(handles, names, loc="lower left",
                       bbox_to_anchor=(0.0, 1.0),
                       ncol=min(len(handles), 3), frameon=False, fontsize=8,
                       handlelength=1.8, columnspacing=1.2)
    if several:
        ax.add_artist(legend)
        ax.legend(styles, style_names, loc="best", frameon=True,
                  framealpha=0.9, edgecolor="none", fontsize=7,
                  handlelength=2.2)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or {"chi_max": r"$\chi$",
                             "n_patterns": r"$K$"}.get(x, x))
    ax.set_ylabel(ylabel if ylabel is not None
                  else LABELS.get(metrics[0], metrics[0]))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if ylim is not None:
        ax.set_ylim(*ylim)
    if title:
        rows = -(-len(handles) // 3)
        ax.set_title(title, fontsize=9, color=INK_SECONDARY,
                     pad=8 + 14 * rows)
    return fig


def _curves_by_k_grouped(runs, x, metric, group, *, reference,
                         reference_label, ylabel, ylim, fontsize, xlabel,
                         log_x, title):
    """curves_by_k with the runs split by `group`: colour is K, line style
    and marker the group value (ORDER_STYLES), one panel per metric on a
    shared y axis. The dense reference -- {group value: {K: number}}, or
    {group value: {metric: {K: number}}} for several metrics -- is a marker
    on the right edge in its K's colour, filled for the first group value
    and hollow for the next, so ten references do not cross the curves."""
    metrics = [metric] if isinstance(metric, str) else list(metric)
    several = len(metrics) > 1
    groups = _groups(runs, group)
    size = 8 if fontsize is None else fontsize
    grow = size / 8                       # markers and panels grow with it
    refs = {g: (line if several else {metric: line})
            for g, line in (reference or {}).items()}
    ks = sorted(runs["n_patterns"].unique())
    fig, axes = plt.subplots(1, len(metrics), sharey=True, squeeze=False,
                             figsize=((4.2 * len(metrics) if several else 5.0)
                                      * grow ** 0.5, 3.6 * grow ** 0.5))
    for ax, m in zip(axes[0], metrics):
        for gi, (g, frame) in enumerate(groups):
            style, marker = ORDER_STYLES[gi % len(ORDER_STYLES)]
            for i, k in enumerate(ks):
                c = SERIES[i % len(SERIES)]
                s = seed_summary(frame[frame["n_patterns"] == k], [x],
                                 [m]).sort_values(x)
                ax.fill_between(s[x], s[f"{m}_lo"], s[f"{m}_hi"], color=c,
                                alpha=0.18 if gi == 0 else 0.10,
                                linewidth=0)
                ax.plot(s[x], s[f"{m}_mean"], color=c, ls=style,
                        marker=marker, markersize=7 if gi == 0 else 5,
                        linewidth=1.5)
                value = refs.get(g, {}).get(m, {}).get(k)
                if value is not None:
                    # x in axes fraction: on the right edge, the second
                    # group just outside the first.
                    ax.plot([1.0 + 0.035 * gi], [value], ls="none",
                            marker="<", markersize=6, color=c,
                            markerfacecolor=c if gi == 0 else "white",
                            transform=ax.get_yaxis_transform(),
                            clip_on=False, zorder=4)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel or {"chi_max": r"$\chi$",
                                 "n_patterns": r"$K$"}.get(x, x),
                      fontsize=size + 1)
        if several:
            ax.set_title(LABELS.get(m, m), fontsize=size,
                         color=INK_SECONDARY)
        ax.tick_params(labelsize=size)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if ylim is not None:
            ax.set_ylim(*ylim)
    axes[0][0].set_ylabel(ylabel if ylabel is not None
                          else LABELS.get(metrics[0], metrics[0]),
                          fontsize=size + 1)
    handles = [Line2D([], [], color=SERIES[i % len(SERIES)], linewidth=1.5,
                      label=f"K = {k}") for i, k in enumerate(ks)]
    handles += [Line2D([], [], ls=ORDER_STYLES[gi][0],
                       marker=ORDER_STYLES[gi][1], color=INK_SECONDARY,
                       linewidth=1.5, label=_group_label(g))
                for gi, (g, _) in enumerate(groups)]
    if any(refs.values()):
        handles.append(Line2D([], [], ls="none", marker="<", markersize=6,
                              color=INK_SECONDARY,
                              label=f"{reference_label} (filled: "
                              f"{_group_label(groups[0][0], short=True)})"))
    # The title heads the legend: a suptitle would sit on top of it.
    legend = fig.legend(handles=handles, loc="outside upper center",
                        ncol=min(len(handles), 8 if several else 4),
                        frameon=False, fontsize=size, handlelength=1.8,
                        columnspacing=1.2, title=title,
                        title_fontsize=size + 1)
    legend.get_title().set_color(INK_SECONDARY)
    return fig


def against(mps, metrics, x, beta=None):
    """Appendix: metrics against any run quantity x (e.g. relative_error),
    one point per run, coloured by K."""
    apply_paper_style()
    rows = mps if beta is None else mps[mps["beta"] == beta]
    ks = sorted(rows["n_patterns"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics),
                                                       2.6), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        _style(ax)
        for i, k in enumerate(ks):
            r = rows[rows["n_patterns"] == k]
            ax.scatter(r[x], r[metric], s=8, alpha=0.6, linewidths=0,
                       color=SERIES[i % len(SERIES)],
                       marker=MARKERS[i % len(MARKERS)], label=f"K = {k}")
        ax.set_xlabel(LABELS.get(x, x))
        ax.set_ylabel(LABELS.get(metric, metric))
    axes[0][0].legend(frameon=False)
    return fig


__all__ = ["config_from_db", "load_runs", "transition", "heatmaps",
           "quality_vs_novelty", "spurious_minima", "nearest_pairs",
           "curve_with_samples", "twin_curve", "curves_by_k",
           "against", "save_figure", "pd"]


def disjoint_agreement(summary, metric="agreement_hamming", beta=0.25,
                       orderings=("snake row", "snake column")):
    """A/B agreement of the disjoint-training-set test against chi_max.

    [Kadkhodaie et al. 2024]. One panel per ordering, one line per K (seed
    mean, +-1 sd band), the dense AM of the same K dashed. summary is
    src.generative.disjoint.summarise's table.
    """
    apply_paper_style()
    s = summary[summary["beta"] == beta]
    ks = sorted(s["K"].unique())
    fig, axes = plt.subplots(1, len(orderings), figsize=(4.2 * len(orderings),
                                                         3.4),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, ordering in zip(axes.flat, orderings):
        _style(ax)
        for i, k in enumerate(ks):
            colour = SERIES[i % len(SERIES)]
            rows = s[(s["ordering"] == ordering) & (s["K"] == k)]
            g = rows.groupby("chi")[metric].agg(["mean", "std"]).fillna(0.0)
            if len(g):
                ax.fill_between(g.index, g["mean"] - g["std"],
                                g["mean"] + g["std"], color=colour,
                                alpha=0.18, linewidth=0)
                ax.plot(g.index, g["mean"], color=colour, ls="-",
                        marker="o", ms=3, label=f"$K={k}$")
            dense = s[(s["ordering"] == f"{ordering} dense") & (s["K"] == k)]
            if len(dense):
                ax.axhline(dense[metric].mean(), color=colour, ls="--",
                           linewidth=1.2)
        ax.set_xscale("log")
        ax.set_title(ordering)
        ax.set_xlabel(r"$\chi$")
    axes.flat[0].set_ylabel("A/B agreement")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="--", color=INK_SECONDARY))
    labels.append("dense AM")
    axes.flat[0].legend(handles, labels, frameon=False, fontsize=8)
    return fig


MEMORISED = "#1db954"   # green cross: a sample landed on a stored digit


def _multiplicity(coords, decimals=6):
    """Distinct rows of `coords` and how many times each occurs, sorted by
    count so the most shared fixed points are drawn last (on top)."""
    rows, n = np.unique(np.round(np.asarray(coords, dtype=float), decimals),
                        axis=0, return_counts=True)
    order = np.argsort(n, kind="stable")
    return rows[order], n[order]


def _spread(points, gap, steps=200):
    """Nudge 2-d label positions apart until every pair is at least `gap`
    apart, each overlapping pair pushed symmetrically (the mean stays put)."""
    p = np.array(points, dtype=float)
    for _ in range(steps):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                d = p[j] - p[i]
                r = np.hypot(*d)
                if r < gap - 1e-12:
                    u = d / r if r > 0 else np.array([1.0, 0.0])
                    p[i] -= u * (gap - r) / 2
                    p[j] += u * (gap - r) / 2
                    moved = True
        if not moved:
            break
    return p


def landscape_shift(fields, k, beta, orderings=("snake row", "snake column"),
                    chis=(10, 100, 200), clip=99.0, limit=None, window=None,
                    field="shift"):
    """The energy shift F_mps - F_dense over the stored digits' PCA plane.

    One row per ordering, one column per chi_max
    (src.generative.landscape_shift), on a shared diverging scale: the
    `clip` percentile of |shift|, [-limit, limit], or a (low, high) pair.
    Red: compression raised the energy. Overlaid: stored digits, distinct
    converged samples coloured by how many samples reached them, and
    memorised fixed points (green crosses).

    fields maps (ordering, chi) to that point's arrays; window=(low, high)
    crops both PC axes. field="mps" draws E_mps itself on a sequential
    scale instead of the shift.
    """
    apply_paper_style()
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    if field == "shift":
        shifts = {key: f["F_mps_grid"] - f["F_dense_grid"]
                  for key, f in fields.items()}
        finite = np.concatenate([np.abs(s[np.isfinite(s)]).ravel()
                                 for s in shifts.values()])
        if limit is None:
            vmax = float(np.percentile(finite, clip)) if finite.size else 1.0
            limit = (-vmax, vmax)
        elif np.isscalar(limit):
            limit = (-limit, limit)
        norm = TwoSlopeNorm(vmin=limit[0], vcenter=0.0, vmax=limit[1])
        cmap, bar_label = "RdBu_r", r"$E_{\mathrm{MPS}} - E_{\mathrm{dense}}$"
        title = "energy shift under compression"
    elif field == "mps":
        shifts = {key: f["F_mps_grid"] for key, f in fields.items()}
        if limit is None:
            inside = []
            for key, f in fields.items():
                v = shifts[key]
                if window is not None:
                    mx = (f["xs"] >= window[0]) & (f["xs"] <= window[1])
                    my = (f["ys"] >= window[0]) & (f["ys"] <= window[1])
                    v = v[np.ix_(my, mx)]
                inside.append(v[np.isfinite(v)].ravel())
            inside = np.concatenate(inside) if inside else np.array([])
            limit = ((float(np.percentile(inside, 100 - clip)),
                      float(np.percentile(inside, clip)))
                     if inside.size else (0.0, 1.0))
        norm = Normalize(vmin=limit[0], vmax=limit[1])
        cmap, bar_label = "YlGnBu_r", r"$E_{\mathrm{MPS}}$"
        title = "energy landscape of the compressed model"
    else:
        raise ValueError(f"field: 'shift' or 'mps', not {field!r}")
    # Samples that converged to the same fixed point project to the same
    # coordinates: one dot per fixed point, coloured by how many share it.
    points = {key: _multiplicity(f["coords_generated"])
              for key, f in fields.items() if "coords_generated" in f}
    most = max((n.max() for _, n in points.values() if n.size), default=1)
    counts = LogNorm(vmin=1, vmax=max(most, 2))
    sample_cmap = plt.get_cmap("inferno").resampled(256)
    from matplotlib.colors import ListedColormap
    sample_cmap = ListedColormap(sample_cmap(np.linspace(0.0, 0.9, 256)))
    # Panels sized to the plane's own width / height, drawn at equal aspect
    # (one PC unit the same length on both axes) and sharing their axes.
    some = next(iter(fields.values()), None)
    ratio = (1.0 if some is None or window is not None else
             (some["xs"][-1] - some["xs"][0]) / (some["ys"][-1] - some["ys"][0]))
    side = 2.6
    fig, axes = plt.subplots(len(orderings), len(chis),
                             figsize=(side * ratio * len(chis) + 1.9,
                                      side * len(orderings) + 0.55),
                             squeeze=False, layout="constrained",
                             sharex=True, sharey=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01,
                                hspace=0.01)
    image = dots = None
    memorised = False
    for row, ordering in enumerate(orderings):
        for col, chi in enumerate(chis):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"$\\chi_{{\\max}}={chi}$")
            if col == 0:
                ax.set_ylabel(ordering, fontsize="medium")
            f = fields.get((ordering, chi))
            if f is None:
                ax.text(0.5, 0.5, "missing", transform=ax.transAxes,
                        ha="center", va="center", color=INK_SECONDARY)
                ax.set_axis_off()
                continue
            xs, ys = f["xs"], f["ys"]
            image = ax.imshow(shifts[(ordering, chi)], origin="lower",
                              extent=(xs[0], xs[-1], ys[0], ys[-1]),
                              cmap=cmap, norm=norm,
                              aspect="equal", interpolation="nearest")
            c = f["coords_stored"]
            ax.scatter(c[:, 0], c[:, 1], s=1.0, color=INK, alpha=0.12,
                       linewidths=0, zorder=2)
            if (ordering, chi) in points:
                g, n = points[(ordering, chi)]
                dots = ax.scatter(g[:, 0], g[:, 1], c=n, s=4 + 3 * np.log2(n),
                                  marker="o", cmap=sample_cmap, norm=counts,
                                  edgecolors="white", linewidths=0.2,
                                  zorder=3)
                # Fixed points that coincide with a stored digit (identical
                # states project to identical coordinates): memorised.
                stored = {tuple(r) for r in np.round(c, 6)}
                hit = np.array([tuple(r) in stored for r in g], dtype=bool)
                if hit.any():
                    ax.scatter(g[hit, 0], g[hit, 1], s=28, marker="x",
                               color=MEMORISED, linewidths=1.2, zorder=3.5)
                    memorised = True
            if "labels_stored" in f:
                labels = np.asarray(f["labels_stored"])
                classes = np.unique(labels)
                at = _spread([np.median(c[labels == label], axis=0)
                              for label in classes],
                             0.06 * (window[1] - window[0] if window else
                                     max(xs[-1] - xs[0], ys[-1] - ys[0])))
                for label, (x, y) in zip(classes, at):
                    ax.text(x, y, str(label), ha="center", va="center",
                            fontsize=12, fontweight="bold", color=INK,
                            zorder=4, clip_on=True,
                            path_effects=[patheffects.withStroke(
                                linewidth=2.5, foreground="white")])
            if window is not None:
                ax.set_xlim(window)
                ax.set_ylim(window)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.8, location="left", pad=0.025,
                     aspect=30,
                     label=bar_label)
    if dots is not None:
        fig.colorbar(dots, ax=axes, shrink=0.8, pad=0.01, aspect=30,
                     label="samples per fixed point")
    if memorised:
        fig.legend(handles=[Line2D([], [], marker="x", color=MEMORISED,
                                   linestyle="none", markersize=6,
                                   markeredgewidth=1.2,
                                   label="sample converged to a stored pattern")],
                   loc="outside lower center", frameon=False)
    fig.suptitle(f"$K={k}$, $\\beta={beta:g}$: {title}")
    return fig
