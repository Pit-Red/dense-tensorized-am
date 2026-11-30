import numpy as np
import pandas as pd
import pytest

from src.generative import paper_figures as pf
from src.generative.paper import with_chi_fraction


def runs(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for beta in (0.15, 0.2):
        for k in (128, 256):
            for f in (0.01, 0.1, 0.3):
                chi = max(2, round(f * k))
                for s in range(3):
                    rows.append({
                        "beta": beta, "n_patterns": k, "seed": s,
                        "chi_max": chi, "max_bond": chi - (f == 0.3),
                        "gen_ratio_median": rng.random(),
                        "relative_error": rng.random(),
                        "gen_precision": rng.random(),
                        "gen_proto_overlap": rng.random()})
    mps = with_chi_fraction(pd.DataFrame(rows))
    dense = (mps.drop_duplicates(["beta", "n_patterns", "seed"])
             .drop(columns=["chi_max", "max_bond"]).assign(relative_error=0.0))
    return mps, dense


def test_every_paper_figure_draws(tmp_path):
    mps, dense = runs()
    figures = {
        "fig2": pf.transition(mps, dense, ["gen_ratio_median",
                                           "relative_error"], 0.2),
        "fig3": pf.heatmaps(mps, dense, "gen_ratio_median", 0.1),
        "fig4": pf.quality_vs_novelty(mps, dense),
        "gallery": pf.nearest_pairs(
            np.sign(np.random.default_rng(1).standard_normal((4, 16))) + 0.0,
            np.ones((3, 16)), side=4),
        "appendix": pf.against(mps, ["gen_ratio_median"], "relative_error"),
    }
    for name, fig in figures.items():
        paths = pf.save_figure(fig, name, directory=str(tmp_path))
        assert paths[0].endswith(".pdf")


def test_the_gallery_pairs_each_sample_with_its_nearest_digit():
    patterns = np.array([[1.0] * 16, [-1.0] * 16])
    sample = np.array([[1.0] * 14 + [-1.0] * 2])
    fig = pf.nearest_pairs(sample, patterns, side=4)
    # 2 pixels from the all-ink digit, which is the one drawn below it.
    assert fig.axes[1].get_xlabel() == "2 px"


def test_the_gallery_can_add_the_nearest_held_out_digit():
    patterns = np.array([[1.0] * 16])
    heldout = np.array([[-1.0] * 16, [1.0] * 15 + [-1.0]])
    sample = np.array([[1.0] * 14 + [-1.0] * 2])
    fig = pf.nearest_pairs(sample, patterns, side=4, heldout=heldout)
    assert len(fig.axes) == 3        # sample, nearest stored, nearest held-out
    assert fig.axes[1].get_xlabel() == "2 px"
    # 1 pixel from the second held-out digit, the one drawn at the bottom.
    assert fig.axes[2].get_xlabel() == "1 px"
    assert fig.axes[2].images[0].get_array()[0, 0] == -1.0  # ink, drawn -1


def test_the_sample_grid_titles_each_sample_with_its_distance():
    patterns = np.array([[1.0] * 16, [-1.0] * 16])
    samples = np.array([[1.0] * 14 + [-1.0] * 2, [-1.0] * 16, [1.0] * 16])
    fig = pf.sample_grid(samples, patterns, side=4, n=2, columns=2)
    assert len(fig.axes) == 2                   # only the first n
    assert [ax.get_title() for ax in fig.axes] == ["2 px", "0 px"]


def test_the_curve_carries_a_sample_inset_at_each_chosen_point():
    runs = pd.DataFrame({"chi_max": [10, 10, 100, 100, 1000, 1000],
                         "seed": [0, 1] * 3,
                         "gen_precision": [0.1, 0.3, 0.5, 0.7, 0.9, 0.9]})
    rng = np.random.default_rng(0)
    insets = {10: np.where(rng.random((20, 16)) < 0.5, -1.0, 1.0),
              1000: np.ones((16, 16))}
    fig = pf.curve_with_samples(runs, "chi_max", "gen_precision", insets,
                                side=4, reference=0.95)
    ax = fig.axes[0]
    assert list(ax.lines[0].get_xdata()) == [10, 100, 1000]
    assert list(ax.lines[0].get_ydata()) == pytest.approx([0.2, 0.6, 0.9])
    assert len(ax.child_axes) == 2               # two insets
    # a 4 x 4 mosaic of 4 x 4 samples with a one-pixel gap: 19 x 19
    assert ax.child_axes[0].images[0].get_array().shape == (19, 19)
    assert len(ax.texts) == 2                    # one arrow per inset
    with pytest.raises(ValueError, match="no run"):
        pf.curve_with_samples(runs, "chi_max", "gen_precision",
                              {50: insets[10]}, side=4)


def test_each_inset_shows_the_mean_distance_of_its_samples():
    runs = pd.DataFrame({"chi_max": [10, 100], "seed": [0, 0],
                         "gen_precision": [0.2, 0.9]})
    stored = np.ones((2, 4))
    # 4 samples at 0, 1, 2 and 3 flipped pixels from the stored all-ones;
    # the fifth is past the 2 x 2 mosaic and must not count.
    samples = np.ones((5, 4))
    for i in range(4):
        samples[i, :i] = -1.0
    samples[4] = -1.0
    fig = pf.curve_with_samples(runs, "chi_max", "gen_precision",
                                {10: samples, 100: np.ones((4, 4))}, side=2,
                                n_grid=2, stored={10: stored, 100: stored})
    titles = [inset.get_title() for inset in fig.axes[0].child_axes]
    assert titles == ["mean distance 1.5 px\nover 4 samples",
                      "mean distance 0 px\nover 4 samples"]
    # n_distance reaches past the mosaic: the fifth, 4 px away, now counts.
    fig = pf.curve_with_samples(runs, "chi_max", "gen_precision",
                                {10: samples}, side=2, n_grid=2,
                                stored={10: stored}, n_distance=1000)
    assert fig.axes[0].child_axes[0].get_title() == \
        "mean distance 2 px\nover 5 samples"


def test_given_inset_labels_replace_the_mean_distance():
    runs = pd.DataFrame({"chi_max": [10, 100], "seed": [0, 0],
                         "gen_precision": [0.2, 0.9]})
    fig = pf.curve_with_samples(runs, "chi_max", "gen_precision",
                                {10: np.ones((4, 4)), 100: np.ones((4, 4))},
                                side=2, n_grid=2,
                                stored={10: np.ones((2, 4))},
                                inset_labels={10: "recall 0.12",
                                              100: "recall 0.34"})
    titles = [inset.get_title() for inset in fig.axes[0].child_axes]
    assert titles == ["recall 0.12", "recall 0.34"]


def test_the_insets_can_be_put_above_or_below_the_curve():
    runs = pd.DataFrame({"chi_max": [10, 100], "seed": [0, 0],
                         "gen_precision": [0.9, 0.95]})   # runs high
    insets = {100: np.ones((16, 16))}    # on the higher point

    def bottom(side):
        fig = pf.curve_with_samples(runs, "chi_max", "gen_precision", insets,
                                    side=4, inset_side=side)
        return fig.axes[0].child_axes[0].get_position().y0

    assert bottom("above") > bottom("below")
    assert bottom(None) == bottom("below")      # auto: away from the curve
    with pytest.raises(ValueError, match="inset_side"):
        bottom("left")


def test_several_metrics_share_one_frame_with_their_own_references():
    runs = pd.DataFrame({"chi_max": [10, 10, 100, 100], "seed": [0, 1] * 2,
                         "gen_precision": [0.8, 0.8, 0.9, 0.9],
                         "gen_recall": [0.1, 0.1, 0.5, 0.5]})
    fig = pf.curve_with_samples(
        runs, "chi_max", ["gen_precision", "gen_recall"],
        {100: np.ones((16, 16))}, side=4, inset_side="above",
        reference={"gen_precision": 0.95, "gen_recall": {10: 0.6, 100: 0.7}})
    ax = fig.axes[0]
    solid = [l for l in ax.lines if l.get_linestyle() == "-"]
    assert [list(l.get_ydata()) for l in solid] == [[0.8, 0.9], [0.1, 0.5]]
    assert solid[0].get_color() != solid[1].get_color()
    # One legend row: the metrics, then the reference once (its dashed lines
    # take their metric's colour).
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == ["precision", "recall", "dense AM"]
    dashed = [l for l in ax.lines if l.get_linestyle() == "--"]
    assert [l.get_color() for l in dashed] == [l.get_color() for l in solid]
    # Insets above: the arrow points at the upper curve, precision.
    assert ax.texts[0].xy == pytest.approx((100, 0.9))
    with pytest.raises(ValueError, match="reference"):
        pf.curve_with_samples(runs, "chi_max", ["gen_precision",
                                                "gen_recall"], {}, side=4,
                              reference=0.5)


def test_the_reference_line_is_named_in_a_legend():
    runs = pd.DataFrame({"n_patterns": [1000, 1000, 8000, 8000],
                         "seed": [0, 1] * 2,
                         "gen_precision": [0.5, 0.7, 0.8, 0.9]})
    fig = pf.curve_with_samples(runs, "n_patterns", "gen_precision", {},
                                side=4, reference={1000: 0.2, 8000: 0.3},
                                reference_label=r"MPS, $\chi = 180$")
    legend = fig.axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [r"MPS, $\chi = 180$"]
    plain = pf.curve_with_samples(runs, "n_patterns", "gen_precision", {},
                                  side=4)
    assert plain.axes[0].get_legend() is None


def test_heatmaps_can_fix_chi_instead_of_chi_over_k():
    mps, dense = runs()
    fig = pf.heatmaps(mps, dense, "gen_ratio_median", chi_max=13)
    # chi = 13 is chi/K = 0.1 at K = 128 only: one filled column of two.
    assert "13" in fig.axes[1].get_title()
    with __import__("pytest").raises(ValueError, match="one of"):
        pf.heatmaps(mps, dense, "gen_ratio_median")


def test_the_transition_drops_widths_beyond_k():
    mps, dense = runs()
    wide = mps.assign(chi_max=mps["chi_max"] * 4)
    fig = pf.transition(with_chi_fraction(wide), dense,
                        ["gen_ratio_median"], 0.2)
    xs = np.concatenate([line.get_xdata() for line in fig.axes[0].lines])
    assert xs.max() <= 1.0


def test_the_transition_can_be_drawn_against_chi_itself():
    mps, dense = runs()
    fig = pf.transition(mps, dense, ["gen_ratio_median"], 0.2, x="chi_max")
    ax = fig.axes[0]
    assert ax.get_xlabel() == r"$\chi$"
    xs = set(np.concatenate([line.get_xdata() for line in ax.lines]))
    assert {13, 128, 256} <= xs      # chi = 13 at K = 128; dense twins at K
    assert 0.1 not in xs


def test_spurious_minima_come_with_their_dominant_class():
    artifact = {"minima": np.arange(12.0).reshape(3, 4),
                "kinds": np.array(["stored", "spurious", "spurious"]),
                "dominant": np.array([3, 5])}    # one per spurious minimum
    minima, labels = pf.spurious_minima(artifact)
    assert minima.tolist() == [[4, 5, 6, 7], [8, 9, 10, 11]]
    assert labels.tolist() == [3, 5]


def test_the_gallery_wraps_into_rows_of_pairs():
    rng = np.random.default_rng(2)
    samples = np.where(rng.random((8, 16)) < 0.5, -1.0, 1.0)
    fig = pf.nearest_pairs(samples, samples[:3], side=4, n=8, columns=4,
                           labels=list("abcdefgh"))
    assert len(fig.axes) == 16       # 2 rows of 4 pairs
    assert fig.axes[0].get_title() == "a"


def test_a_config_is_read_back_from_the_database(tmp_path):
    from src.generative.config import ExperimentConfig
    from src.generative.runner import run
    from tests.generative.test_config import body
    cfg = ExperimentConfig.from_dict(body())
    db = str(tmp_path / "g.db")
    run(cfg, db_path=db, results_dir=str(tmp_path / "res"))
    back = pf.config_from_db(cfg.compute_hash()[:12], db)
    assert back.compute_hash() == cfg.compute_hash()
    assert len(pf.load_runs(back, db)) == 4


def test_effective_attractors_are_filled_from_artifacts_where_missing():
    frame = pd.DataFrame({"artifact_path": ["a.npz", "b.npz"],
                          "attr_n_eff": [7.0, np.nan]})
    loaded = []

    def load(path):
        loaded.append(path)
        return {"basin_counts": np.array([2, 2])}
    filled = pf.with_effective_attractors(frame, load=load)
    assert loaded == ["b.npz"]
    assert filled["attr_n_eff"].tolist() == pytest.approx([7.0, 2.0])


def test_effective_attractors_column_is_created_for_old_databases():
    frame = pd.DataFrame({"artifact_path": ["a.npz"]})
    filled = pf.with_effective_attractors(
        frame, load=lambda _: {"basin_counts": np.array([1, 1, 1])})
    assert filled["attr_n_eff"].tolist() == pytest.approx([3.0])


def test_the_twin_curve_puts_each_metric_on_its_own_axis():
    runs = pd.DataFrame({"n_patterns": [1000, 1000, 8000, 8000],
                         "seed": [0, 1] * 2,
                         "gen_ratio_median": [0.1, 0.2, 0.6, 0.7],
                         "attr_n_minima": [900, 950, 300, 320]})
    fig = pf.twin_curve(runs, "n_patterns", "gen_ratio_median",
                        "attr_n_minima",
                        reference={"gen_ratio_median": {1000: 0.0,
                                                        8000: 0.5},
                                   "attr_n_minima": 1000},
                        reference_label="dense AM")
    left, right = fig.axes
    assert left.get_ylabel() == pf.LABELS["gen_ratio_median"]
    assert right.get_ylabel() == pf.LABELS["attr_n_minima"]
    assert max(right.get_ylim()) >= 950 and max(left.get_ylim()) < 10
    names = [t.get_text() for t in left.get_legend().get_texts()]
    assert names == [pf.LABELS["gen_ratio_median"],
                     pf.LABELS["attr_n_minima"], "dense AM"]
    assert not any(ax.child_axes for ax in fig.axes)       # no insets


def test_the_twin_curve_reference_is_keyed_by_metric():
    runs = pd.DataFrame({"n_patterns": [1, 1], "seed": [0, 1],
                         "a": [0.1, 0.2], "b": [3, 4]})
    with pytest.raises(ValueError, match="reference"):
        pf.twin_curve(runs, "n_patterns", "a", "b", reference=0.5)


def test_curves_by_k_draw_one_curve_and_one_reference_per_k():
    runs = pd.DataFrame({"n_patterns": [1000] * 4 + [8000] * 4,
                         "chi_max": [10, 10, 100, 100] * 2,
                         "seed": [0, 1] * 4,
                         "gen_ratio_median": np.linspace(0, 1, 8)})
    fig = pf.curves_by_k(runs, "chi_max", "gen_ratio_median",
                         reference={1000: 0.0, 8000: 0.4})
    ax, = fig.axes
    assert ax.get_ylabel() == pf.LABELS["gen_ratio_median"]
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert names == ["K = 1000", "K = 8000", "dense AM"]
    dashed = [l for l in ax.get_lines() if l.get_linestyle() == "--"]
    assert len(dashed) == 2


def test_curves_by_k_tell_several_metrics_apart_by_line_style():
    runs = pd.DataFrame({"n_patterns": [1000] * 4 + [8000] * 4,
                         "chi_max": [10, 10, 100, 100] * 2,
                         "seed": [0, 1] * 4,
                         "a": np.linspace(0, 1, 8),
                         "b": np.linspace(1, 2, 8)})
    fig = pf.curves_by_k(runs, "chi_max", ["a", "b"],
                         reference={"a": {1000: 0.0}, "b": {1000: 1.5}},
                         ylabel="% of samples")
    ax, = fig.axes
    assert ax.get_ylabel() == "% of samples"
    from matplotlib.legend import Legend
    above, = [a for a in ax.artists if isinstance(a, Legend)]
    assert [t.get_text() for t in above.get_texts()] == ["K = 1000",
                                                         "K = 8000"]
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert names == ["a", "b", "dense AM"]
    styles = {l.get_linestyle() for l in ax.get_lines()
              if l.get_marker() == "+"}
    assert styles == {"-", ":"}


def test_the_twin_curve_can_share_its_right_axis_between_metrics():
    runs = pd.DataFrame({"n_patterns": [1000, 1000, 8000, 8000],
                         "seed": [0, 1] * 2, "r": [0.1, 0.2, 0.6, 0.7],
                         "s": [10, 12, 40, 42], "m": [30, 31, 5, 6]})
    fig = pf.twin_curve(runs, "n_patterns", "r", ["s", "m"],
                        reference={"m": 35.0}, right_label="% of samples")
    left, right = fig.axes
    assert right.get_ylabel() == "% of samples"
    names = [t.get_text() for t in left.get_legend().get_texts()]
    assert names == ["r", "s", "m", "dense AM"]


def two_orderings(**metrics):
    """Runs of both chain orders, one row per (ordering, K, chi, seed)."""
    rows = []
    for o, shift in (("snake", 0.0), ("snake_column", 0.1)):
        for k in (1000, 8000):
            for chi in (10, 100):
                for s in (0, 1):
                    rows.append({"ordering": o, "n_patterns": k,
                                 "chi_max": chi, "seed": s,
                                 **{m: v + shift + 0.01 * s
                                    for m, v in metrics.items()}})
    return pd.DataFrame(rows)


def test_curves_by_k_tell_the_orderings_apart_by_line_style():
    runs = two_orderings(a=0.2, b=0.5)
    reference = {o: {m: {1000: 0.3, 8000: 0.4} for m in ("a", "b")}
                 for o in ("snake", "snake_column")}
    fig = pf.curves_by_k(runs, "chi_max", ["a", "b"], group="ordering",
                         reference=reference, ylabel="% of samples")
    assert len(fig.axes) == 2                         # one panel per metric
    for ax in fig.axes:
        curves = [l for l in ax.get_lines() if l.get_marker() in "+x"]
        assert {l.get_linestyle() for l in curves} == {"-", ":"}
        edge = [l for l in ax.get_lines() if l.get_marker() == "<"]
        assert len(edge) == 4                         # 2 K x 2 orderings
    names = [t.get_text() for t in fig.legends[0].get_texts()]
    assert names == ["K = 1000", "K = 8000", "snake row", "snake column",
                     "dense AM (filled: row)"]


def test_the_twin_curve_draws_each_ordering_in_its_own_style():
    runs = two_orderings(r=0.2, s=10.0)
    runs = runs[runs["chi_max"] == 10]
    reference = {o: {"s": 12.0} for o in ("snake", "snake_column")}
    fig = pf.twin_curve(runs, "n_patterns", "r", "s", group="ordering",
                        reference=reference)
    left, right = fig.axes
    curves = [l for ax in fig.axes for l in ax.get_lines()
              if l.get_marker() in "+x"]
    assert {l.get_linestyle() for l in curves} == {"-", ":"}
    above = [t.get_text() for t in left.get_legend().get_texts()]
    assert above == ["r", "s"]
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    assert key == ["snake row", "snake column", "dense AM, row",
                   "dense AM, column"]



def test_curves_by_k_can_fix_the_y_range_of_every_panel():
    runs = two_orderings(a=0.2, b=0.5, c=0.1)
    fig = pf.curves_by_k(runs, "chi_max", ["a", "b", "c"], group="ordering",
                         ylim=(0, 1), ylabel="")
    assert len(fig.axes) == 3
    assert all(ax.get_ylim() == (0, 1) for ax in fig.axes)
    assert fig.axes[0].get_ylabel() == ""



def test_curves_by_k_scale_their_text_with_fontsize():
    runs = two_orderings(a=0.2, b=0.5)
    fig = pf.curves_by_k(runs, "chi_max", ["a", "b"], group="ordering",
                         fontsize=12, title="t")
    ax = fig.axes[0]
    assert ax.title.get_fontsize() == 12
    assert ax.xaxis.label.get_fontsize() == 13
    assert ax.get_xticklabels()[0].get_fontsize() == 12
    assert fig.legends[0].get_texts()[0].get_fontsize() == 12



def test_the_sample_curve_draws_both_orderings_with_insets_of_one():
    runs = two_orderings(gen_precision=0.8, gen_recall=0.3)
    runs = runs[runs["n_patterns"] == 1000]
    insets = {10: np.ones((16, 16)), 100: -np.ones((16, 16))}
    reference = {o: {"gen_precision": 0.85, "gen_recall": 0.7}
                 for o in ("snake", "snake_column")}
    fig = pf.curve_with_samples(runs, "chi_max",
                                ["gen_precision", "gen_recall"], insets,
                                side=4, group="ordering",
                                reference=reference)
    ax = fig.axes[0]
    assert len(ax.child_axes) == 2
    curves = [l for l in ax.get_lines() if l.get_marker() in ("+", "x")]
    assert {l.get_linestyle() for l in curves} == {"-", ":"}
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert names == ["precision", "recall", "snake row", "snake column",
                     "dense AM, row", "dense AM, column"]
    with pytest.raises(ValueError, match="inset"):
        pf.curve_with_samples(runs, "chi_max", "gen_precision", {10: None},
                              side=4, group="ordering", inset_group="hilbert")



def test_the_sample_curve_can_draw_into_a_given_panel():
    import matplotlib.pyplot as plt
    runs = pd.DataFrame({"chi_max": [10, 10, 100, 100], "seed": [0, 1] * 2,
                         "gen_precision": [0.5, 0.6, 0.7, 0.8]})
    fig, (left, right) = plt.subplots(1, 2)
    out = pf.curve_with_samples(runs, "chi_max", "gen_precision",
                                {10: np.ones((16, 16))}, side=4, ax=right)
    assert out is fig
    assert len(right.child_axes) == 1 and not left.child_axes


def _disjoint_summary():
    rows = []
    for ordering in ("snake row", "snake column"):
        for k in (1000, 2000):
            for seed in (0, 1):
                for chi in (10, 100, 400):
                    rows.append(dict(ordering=ordering, dense=False, K=k,
                                     chi=float(chi), seed=seed, beta=0.25,
                                     agreement_hamming=chi / 400 - seed / 10,
                                     agreement_embed=0.5))
                rows.append(dict(ordering=f"{ordering} dense", dense=True,
                                 K=k, chi=np.nan, seed=seed, beta=0.25,
                                 agreement_hamming=0.05, agreement_embed=0.1))
    return pd.DataFrame(rows)


def test_disjoint_agreement_has_a_panel_per_ordering():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import disjoint_agreement
    fig = disjoint_agreement(_disjoint_summary())
    axes = [ax for ax in fig.axes if ax.get_title()]
    assert [ax.get_title() for ax in axes] == ["snake row", "snake column"]
    for ax in axes:
        assert ax.get_xscale() == "log"
        solid = [l for l in ax.get_lines() if l.get_linestyle() == "-"]
        dashed = [l for l in ax.get_lines() if l.get_linestyle() == "--"]
        assert len(solid) == 2 and len(dashed) == 2      # one per K
        assert np.allclose(sorted(l.get_ydata()[0] for l in dashed), 0.05)
    plt.close(fig)


def _shift_fields(scale):
    rng = np.random.default_rng(0)
    xs = ys = np.linspace(-1, 1, 6)
    dense = rng.normal(size=(6, 6))
    return {"xs": xs, "ys": ys, "F_dense_grid": dense,
            "F_mps_grid": dense + scale * rng.normal(size=(6, 6)),
            "coords_stored": rng.normal(size=(10, 2)),
            "coords_generated": rng.normal(size=(8, 2))}


def test_landscape_shift_shares_one_symmetric_scale():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fields = {(o, c): _shift_fields(c / 10)
              for o in ("snake row", "snake column") for c in (10, 100, 200)}
    fig = landscape_shift(fields, k=1000, beta=0.25)
    panels = [ax for ax in fig.axes if ax.images]
    assert len(panels) == 6
    clims = {ax.images[0].get_clim() for ax in panels}
    assert len(clims) == 1
    lo, hi = clims.pop()
    assert lo == -hi > -np.inf
    plt.close(fig)


def test_landscape_shift_takes_a_fixed_limit():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fields = {("snake row", 10): _shift_fields(500.0)}
    fig = landscape_shift(fields, k=1000, beta=0.25, limit=100)
    panels = [ax for ax in fig.axes if ax.images]
    assert panels[0].images[0].get_clim() == (-100, 100)
    plt.close(fig)


def test_landscape_shift_takes_an_asymmetric_limit_centred_on_zero():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fields = {("snake row", 10): _shift_fields(500.0)}
    fig = landscape_shift(fields, k=1000, beta=0.25, limit=(-50, 100))
    image = [ax for ax in fig.axes if ax.images][0].images[0]
    assert image.get_clim() == (-50, 100)
    assert image.norm(0.0) == 0.5          # white sits at zero shift
    plt.close(fig)


def test_landscape_shift_marks_each_class_at_its_median_and_samples_on_top():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    f = _shift_fields(1.0)
    f["coords_stored"] = np.array([[0., 0.], [0., 2.], [4., 4.], [6., 4.]])
    f["labels_stored"] = np.array([3, 3, 7, 7])
    fig = landscape_shift({("snake row", 10): f}, k=1000, beta=0.25)
    ax = [a for a in fig.axes if a.images][0]
    marks = {t.get_text(): t.get_position() for t in ax.texts}
    assert marks == {"3": (0.0, 1.0), "7": (5.0, 4.0)}
    stored, generated = ax.collections
    assert generated.get_zorder() > stored.get_zorder()
    assert generated.get_sizes()[0] > stored.get_sizes()[0]
    assert all(t.get_zorder() > generated.get_zorder() for t in ax.texts)
    plt.close(fig)


def test_landscape_shift_pushes_overlapping_class_marks_apart():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    f = _shift_fields(1.0)                    # plane spans [-1, 1]
    f["coords_stored"] = np.array([[0., 0.], [0.01, 0.], [0.02, 0.]])
    f["labels_stored"] = np.array([2, 5, 8])
    fig = landscape_shift({("snake row", 10): f}, k=1000, beta=0.25)
    ax = [a for a in fig.axes if a.images][0]
    xy = np.array([t.get_position() for t in ax.texts])
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1:]]
    assert min(gaps) >= 0.06 * 2 - 1e-9       # 6% of the plane's span
    assert np.allclose(xy.mean(axis=0), [0.01, 0.0], atol=1e-9)
    plt.close(fig)


def test_landscape_shift_colours_samples_by_how_many_share_a_fixed_point():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    f = _shift_fields(1.0)
    f["coords_generated"] = np.array([[0.5, 0.5]] * 3 + [[-0.5, 0.2]])
    g = _shift_fields(1.0)
    g["coords_generated"] = np.array([[0.1, 0.1]] * 5)
    fig = landscape_shift({("snake row", 10): f, ("snake row", 100): g},
                          k=1000, beta=0.25)
    panels = [a for a in fig.axes if a.images]
    one = panels[0].collections[1]
    assert one.get_offsets().shape == (2, 2)          # one dot per fixed point
    assert sorted(one.get_array()) == [1, 3]           # drawn rarest first
    assert list(one.get_array()) == [1, 3]
    assert panels[1].collections[1].get_clim() == one.get_clim() == (1, 5)
    labels = [a.get_ylabel() for a in fig.axes if not a.images]
    assert "samples per fixed point" in labels
    plt.close(fig)


def test_landscape_shift_hides_the_axes_of_a_missing_panel():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fig = landscape_shift({("snake row", 10): _shift_fields(1.0)},
                          k=1000, beta=0.25)
    missing = [a for a in fig.axes
               if any(t.get_text() == "missing" for t in a.texts)]
    assert missing and all(not a.axison for a in missing)
    plt.close(fig)


def test_landscape_shift_crosses_samples_that_landed_on_a_stored_pattern():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    f = _shift_fields(1.0)
    f["coords_stored"] = np.array([[0.5, 0.5], [0.9, -0.9], [-0.3, 0.3]])
    f["coords_generated"] = np.array([[0.5, 0.5]] * 4 + [[-0.3, 0.3],
                                                         [0.1, 0.0]])
    fig = landscape_shift({("snake row", 10): f}, k=1000, beta=0.25)
    ax = [a for a in fig.axes if a.images][0]
    crosses = ax.collections[2]
    assert sorted(map(tuple, crosses.get_offsets())) == [(-0.3, 0.3), (0.5, 0.5)]
    assert crosses.get_zorder() > ax.collections[1].get_zorder()
    assert fig.legends and "stored pattern" in fig.legends[0].texts[0].get_text()
    plt.close(fig)


def test_landscape_shift_puts_the_energy_colourbar_on_the_left():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fig = landscape_shift({("snake row", 10): _shift_fields(1.0)},
                          k=1000, beta=0.25)
    fig.canvas.draw()
    panel = [a for a in fig.axes if a.images][0]
    energy = [a for a in fig.axes if "E_" in a.get_ylabel()][0]
    assert energy.get_position().x1 < panel.get_position().x0
    plt.close(fig)


def test_landscape_shift_labels_rows_by_ordering_and_columns_by_chi():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    fields = {(o, c): _shift_fields(1.0)
              for o in ("snake row", "snake column") for c in (10, 100, 200)}
    fig = landscape_shift(fields, k=1000, beta=0.25)
    panels = [a for a in fig.axes if a.images]
    assert [a.get_title() for a in panels] == [
        r"$\chi_{\max}=10$", r"$\chi_{\max}=100$", r"$\chi_{\max}=200$",
        "", "", ""]
    assert [a.get_ylabel() for a in panels] == [
        "snake row", "", "", "snake column", "", ""]
    assert all(a.get_xlabel() == "" for a in panels)
    bar = [a for a in fig.axes if not a.images and "E_" in a.get_ylabel()]
    assert bar[0].get_ylabel() == r"$E_{\mathrm{MPS}} - E_{\mathrm{dense}}$"
    plt.close(fig)


def test_landscape_shift_keeps_the_plane_undistorted_with_shared_outer_ticks():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    wide = _shift_fields(1.0)
    wide["xs"] = np.linspace(-20, 10, 6)          # 30 wide...
    wide["ys"] = np.linspace(-10, 10, 6)          # ...20 tall
    fields = {(o, c): wide for o in ("snake row", "snake column")
              for c in (10, 100)}
    fig = landscape_shift(fields, k=1000, beta=0.25, chis=(10, 100))
    panels = [a for a in fig.axes if a.images]
    assert all(a.get_aspect() == 1.0 for a in panels)      # 1 unit = 1 unit
    w, h = fig.get_size_inches()
    assert w > h                                            # wide plane, wide figure
    fig.canvas.draw()
    top_right, bottom_left = panels[1], panels[2]
    assert not any(t.get_visible() and t.get_text()
                   for t in top_right.get_yticklabels())
    assert not any(t.get_visible() and t.get_text()
                   for t in top_right.get_xticklabels())
    assert any(t.get_text() for t in bottom_left.get_xticklabels())
    plt.close(fig)


def test_landscape_shift_crops_every_panel_to_a_fixed_window():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    wide = _shift_fields(1.0)
    wide["xs"] = np.linspace(-20, 10, 6)
    wide["ys"] = np.linspace(-12, 12, 6)
    fields = {(o, c): wide for o in ("snake row", "snake column")
              for c in (10, 100)}
    fig = landscape_shift(fields, k=1000, beta=0.25, chis=(10, 100),
                          window=(-10, 10))
    for ax in (a for a in fig.axes if a.images):
        assert ax.get_xlim() == (-10, 10) and ax.get_ylim() == (-10, 10)
    plt.close(fig)


def test_landscape_shift_can_draw_the_compressed_energy_itself():
    import matplotlib.pyplot as plt
    from src.generative.paper_figures import landscape_shift
    f = _shift_fields(1.0)
    f["F_mps_grid"] = np.linspace(-800, -600, 36).reshape(6, 6)
    fig = landscape_shift({("snake row", 10): f}, k=1000, beta=0.25,
                          field="mps")
    image = [a for a in fig.axes if a.images][0].images[0]
    assert np.allclose(image.get_array(), f["F_mps_grid"])
    lo, hi = image.get_clim()
    assert -800 <= lo < hi <= -600                      # percentile range
    bar = [a for a in fig.axes if not a.images and "E_" in a.get_ylabel()]
    assert bar[0].get_ylabel() == r"$E_{\mathrm{MPS}}$"
    assert "energy landscape" in fig.get_suptitle()
    plt.close(fig)
    fig = landscape_shift({("snake row", 10): f}, k=1000, beta=0.25,
                          field="mps", limit=(-750, -650))
    image = [a for a in fig.axes if a.images][0].images[0]
    assert image.get_clim() == (-750, -650)
    plt.close(fig)


def test_the_twin_curve_legend_does_not_squeeze_the_frame():
    # The paper's labels are long: two of them side by side are wider than
    # the figure, and constrained layout collapsed the axes to fit them.
    metrics = ("gen_ratio_median", "attr_spurious_pct", "attr_memory_pct")
    runs = two_orderings(**dict(zip(metrics, (0.9, 10.0, 5.0))))
    runs = runs[runs["n_patterns"] == 8000]
    reference = {o: {"attr_memory_pct": 20.0}
                 for o in ("snake", "snake_column")}
    fig = pf.twin_curve(runs, "chi_max", metrics[0], list(metrics[1:]),
                        group="ordering", reference=reference,
                        right_label="% of samples", title="K = 8000")
    fig.canvas.draw()
    assert fig.axes[0].get_position().width > 0.5
