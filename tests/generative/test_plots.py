"""Plots run on a tiny synthetic experiment and return figures."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.generative import plots
from src.generative.config import ExperimentConfig
from src.generative.results import load_artifact, load_points
from src.generative.runner import run
from tests.generative.test_config import body


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("plots")
    db, res = str(tmp / "g.db"), str(tmp / "res")
    cfg = ExperimentConfig.from_dict(body(**{"grid.n_patterns": [6, 9]}))
    run(cfg, db_path=db, results_dir=res)
    d = body(**{"model.type": "dense_am", "grid.n_patterns": [6, 9]})
    d["name"] = "t_dense"
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    ref = ExperimentConfig.from_dict(d)
    run(ref, db_path=db, results_dir=res)
    return cfg, load_points(db, name="t"), load_points(db, name="t_dense")


def test_cutoff_colours_follow_the_config_not_the_data(experiment):
    cfg, _, _ = experiment
    styles = plots.cutoff_styles(cfg.grid.cutoffs)
    assert styles[None]["color"] == plots.BASELINE
    assert styles[1e-3]["color"] == plots.SERIES[0]


def test_facet_metric_draws_one_panel_per_beta_and_chi(experiment):
    cfg, df, ref = experiment
    fig = plots.facet_metric(df, "gen_memorised_frac", cfg, reference=ref,
                             ylabel="memorised")
    assert len(fig.axes) == len(cfg.grid.betas) * len(cfg.grid.chi_maxs)
    assert fig.axes[0].get_legend() is not None or fig.legends


def test_facet_metric_tolerates_an_all_null_metric(experiment):
    cfg, df, _ = experiment
    df = df.assign(attr_ari_mixture=np.nan)
    plots.facet_metric(df, "attr_ari_mixture", cfg, ylabel="ARI")


def test_galleries_and_maps(experiment, tmp_path):
    cfg, df, _ = experiment
    artifact = load_artifact(df.artifact_path.iloc[0])
    side = 4
    fig = plots.sample_gallery(artifact["samples"], side=side, n=4)
    fig.savefig(tmp_path / "gallery.png")
    plots.minima_by_cluster(artifact, side=side)
    perm = np.arange(16)
    plots.width_map(artifact["bond_dims"], perm, side=side)
    plots.chain_profiles({"a": artifact, "b": artifact})



def test_paired_samples_draws_one_column_per_model(tmp_path):
    states = np.random.default_rng(0).choice([-1.0, 1.0], size=(5, 16))
    columns = {"noise": states, "mps": states, "dense": -states}
    fig = plots.paired_samples(columns, side=4, n=3)
    assert len(fig.axes) == 3 * 3
    fig.savefig(tmp_path / "paired.png")


def test_paired_samples_captions_each_tile_under_its_image():
    """A caption per (model, start), e.g. the distance to the nearest stored
    pattern; a model without captions is drawn bare."""
    states = np.random.default_rng(0).choice([-1.0, 1.0], size=(5, 16))
    columns = {"noise": states, "mps": states}
    captions = {"mps": [f"{i} px" for i in range(5)]}
    fig = plots.paired_samples(columns, side=4, n=3, captions=captions)
    axes = np.array(fig.axes).reshape(3, 2)
    assert [ax.get_xlabel() for ax in axes[:, 1]] == ["0 px", "1 px", "2 px"]
    assert all(ax.get_xlabel() == "" for ax in axes[:, 0])


def test_cluster_contents_draws_one_figure_per_cluster():
    rng = np.random.default_rng(0)
    side, n_spurious = 4, 30
    minima = np.where(rng.random((n_spurious + 2, side * side)) < 0.5, -1, 1)
    artifact = {
        "minima": minima.astype(np.int8),
        "kinds": np.array(["memory"] * 2 + ["spurious"] * n_spurious),
        "clusters": np.repeat([0, 1, 2], 10),
        "dominant": rng.integers(0, 10, n_spurious),
    }
    figs = plots.cluster_contents(artifact, side=side, n=12, columns=6,
                                  rng=np.random.default_rng(1))
    assert len(figs) == 3
    # one composition panel plus one panel per shown member (10 < n)
    assert len(figs[0].axes) == 1 + 10


def test_dense_params_is_what_a_dense_run_records(experiment):
    """K x D is exact: the dense reference runs record the same count."""
    cfg, _, ref = experiment
    curve = plots.dense_params(cfg)
    np.testing.assert_array_equal(curve(ref["n_patterns"].to_numpy()),
                                  ref["n_params"].to_numpy())


def test_n_params_shows_the_dense_line_without_reference_runs(experiment):
    cfg, df, _ = experiment
    fig = plots.facet_metric(df, "n_params", cfg, logy=True,
                             dense_curve=plots.dense_params(cfg))
    ks = np.array(sorted(cfg.grid.n_patterns))
    for ax in fig.axes:
        lines = [l for l in ax.get_lines()
                 if l.get_label() == plots.DENSE_LABEL]
        assert len(lines) == 1
        np.testing.assert_array_equal(lines[0].get_xdata(), ks)
        np.testing.assert_array_equal(lines[0].get_ydata(),
                                      ks * cfg.data.n_neurons)
    labels = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
    assert plots.DENSE_LABEL in labels


def test_bond_image_paints_each_bond_on_its_site_neuron():
    """Site k's right bond lands on neuron permutation[k]; the last site,
    which has no right bond, repeats its left one."""
    perm = np.array([2, 0, 3, 1])
    image = plots.bond_image([5, 6, 7], perm, side=2)
    np.testing.assert_array_equal(image, [6, 7, 5, 7])


@pytest.mark.parametrize("kind", ["state", "sequential", "diverging"])
def test_image_grid_draws_rows_by_columns_and_leaves_none_blank(kind):
    rng = np.random.default_rng(0)
    cell = lambda: rng.uniform(-1, 1, 16)
    fig = plots.image_grid([[cell(), None, cell()], [cell(), cell(), None]],
                           side=4, kind=kind, row_labels=["a", "b"],
                           col_labels=["x", "y", "z"])
    images = [ax for ax in fig.axes if ax.images]
    assert len(images) == 4


def test_image_grid_diverging_scale_is_symmetric_and_shared():
    a, b = np.full(16, 0.2), np.full(16, -0.5)
    fig = plots.image_grid([[a, b]], side=4, kind="diverging")
    for ax in fig.axes:
        if ax.images:
            assert ax.images[0].get_clim() == (-0.5, 0.5)


def test_image_grid_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        plots.image_grid([[np.zeros(4)]], side=2, kind="rainbow")


def test_sample_gallery_titles_each_tile():
    fig = plots.sample_gallery(np.ones((3, 4)), side=2, n=3,
                               titles=["1", "7", "7"])
    shown = [ax.get_title() for ax in fig.axes if ax.images]
    assert shown == ["1", "7", "7"]


def test_class_table_annotates_every_count():
    counts = np.array([[3, 0, 7], [5, 5, 0]])
    fig = plots.class_table(counts, ["a", "b"], col_labels=["0", "1", "2"])
    ax = fig.axes[0]
    texts = sorted(t.get_text() for t in ax.texts)
    assert texts == sorted(["3", "0", "7", "5", "5", "0"])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b"]
    # shares per row: the colour scale is 0..1
    assert ax.images[0].get_clim() == (0.0, 1.0)


@pytest.mark.parametrize("kind", ["energy", "diverging"])
def test_field_panels_share_one_scale(kind):
    xs, ys = np.linspace(0, 1, 4), np.linspace(0, 2, 5)
    fields = [np.arange(20.0).reshape(5, 4), -np.arange(20.0).reshape(5, 4)]
    fig = plots.field_panels(xs, ys, fields, titles=["p", "q"], kind=kind,
                             points=[np.zeros((3, 2)), None],
                             background=np.ones((6, 2)),
                             labels={7: (0.5, 1.0)})
    panels = [ax for ax in fig.axes if ax.images]
    assert len(panels) == 2
    assert panels[0].images[0].get_clim() == panels[1].images[0].get_clim()
    low, high = panels[0].images[0].get_clim()
    if kind == "diverging":
        assert low == -high
    assert any(t.get_text() == "7" for t in panels[0].texts)


def test_spread_labels_separates_colliding_labels_only():
    spread = plots.spread_labels({"a": (0.0, 0.0), "b": (0.01, 0.0),
                                  "c": (5.0, 5.0)}, extent=(10.0, 10.0),
                                 gap=0.05)
    assert spread["a"] == (0.0, 0.0) and spread["c"] == (5.0, 5.0)
    (ax, ay), (bx, by) = spread["a"], spread["b"]
    assert np.hypot((bx - ax) / 10, (by - ay) / 10) >= 0.05 - 1e-12


def test_facet_by_chi_draws_one_panel_per_k_and_beta(experiment):
    """Rows are K, columns beta, and chi_max runs along x."""
    cfg, df, ref = experiment
    fig = plots.facet_metric_by_chi(df, "gen_memorised_frac", cfg,
                                    reference=ref, ylabel="memorised")
    assert len(fig.axes) == len(cfg.grid.n_patterns) * len(cfg.grid.betas)
    assert fig.legends
    cutoff_lines = [l for l in fig.axes[0].get_lines()
                    if l.get_label().startswith("cutoff")]
    np.testing.assert_array_equal(cutoff_lines[0].get_xdata(),
                                  sorted(cfg.grid.chi_maxs))


def test_facet_by_chi_draws_the_dense_value_flat_across_chi(experiment):
    """The DenseAM has no chi_max: its value at (beta, K) is a level line."""
    cfg, df, ref = experiment
    fig = plots.facet_metric_by_chi(df, "n_params", cfg, reference=ref)
    for ax, k in zip(fig.axes, sorted(cfg.grid.n_patterns)):
        dense = [l for l in ax.get_lines()
                 if l.get_label() == "dense reference"]
        assert len(dense) == 1
        assert set(dense[0].get_ydata()) == {k * cfg.data.n_neurons}


def test_facet_by_chi_tolerates_an_all_null_metric(experiment):
    cfg, df, _ = experiment
    df = df.assign(attr_ari_mixture=np.nan)
    plots.facet_metric_by_chi(df, "attr_ari_mixture", cfg, ylabel="ARI")


@pytest.fixture(scope="module")
def sweep(experiment):
    """The experiment as two alphas; only alpha 1 has a dense twin."""
    cfg, df, ref = experiment
    shifted = df.assign(alpha=1.0, gen_memorised_frac=df["gen_memorised_frac"]
                        - 0.5)
    both = pd.concat([df.assign(alpha=0.0), shifted], ignore_index=True)
    return cfg, both, ref.assign(alpha=1.0)


def test_alpha_colours_follow_the_list_not_the_data():
    styles = plots.alpha_styles([0.0, 1.0, 2.0])
    assert styles[2.0]["color"] == plots.SERIES[2]
    assert styles[1.0]["label"] == "alpha 1"


def test_alpha_overview_draws_one_panel_per_metric_against_beta(sweep):
    cfg, df, ref = sweep
    metrics = [("gen_memorised_frac", "memorised", {}),
               ("gen_ratio_median", "ratio", dict(hline=1.0))]
    fig = plots.alpha_overview(df, ref, metrics, k=6, chi_max=4,
                               cutoff=1e-3, alphas=[0.0, 1.0])
    assert len(fig.axes) == len(metrics)
    labels = [l.get_label() for l in fig.axes[0].get_lines()]
    assert "alpha 0" in labels and "alpha 1" in labels
    assert "dense, alpha 1" in labels and "dense, alpha 0" not in labels
    line = next(l for l in fig.axes[0].get_lines()
                if l.get_label() == "alpha 0")
    np.testing.assert_array_equal(line.get_xdata(), cfg.grid.betas)


def test_alpha_bands_stay_inside_the_bounds(sweep):
    """A fraction's +-1 std band must not dip below 0."""
    _, df, ref = sweep
    fig = plots.alpha_overview(df, ref, [("gen_memorised_frac", "m",
                                          dict(bounds=(0.0, 1.0)))],
                               k=6, chi_max=4, cutoff=1e-3, alphas=[0.0, 1.0])
    for band in fig.axes[0].collections:
        y = np.concatenate([p.vertices[:, 1] for p in band.get_paths()])
        assert y.min() >= 0.0 and y.max() <= 1.0


def test_facet_alpha_by_chi_draws_one_panel_per_beta(sweep):
    cfg, df, ref = sweep
    fig = plots.facet_alpha_by_chi(df, ref, "gen_memorised_frac", k=6,
                                   cutoff=1e-3, betas=cfg.grid.betas,
                                   alphas=[0.0, 1.0])
    assert len(fig.axes) == len(cfg.grid.betas)
    dense = [l for l in fig.axes[0].get_lines()
             if l.get_label() == "dense, alpha 1"]
    assert len(dense) == 1 and len(set(dense[0].get_ydata())) == 1


def test_alpha_plots_tolerate_an_all_null_metric(sweep):
    cfg, df, ref = sweep
    df = df.assign(attr_k=np.nan)
    plots.alpha_overview(df, ref, [("attr_k", "clusters", {})], k=6,
                         chi_max=4, cutoff=1e-3, alphas=[0.0, 1.0])
    plots.facet_alpha_by_chi(df, ref, "attr_k", k=6, cutoff=1e-3,
                             betas=cfg.grid.betas, alphas=[0.0, 1.0])
