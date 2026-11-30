import pytest
import yaml

from src.generative.config import ExperimentConfig, Point


def body(**overrides):
    d = {
        "name": "t",
        "data": {"source": "synthetic", "n_neurons": 16},
        "model": {"type": "energy_mps", "ordering": "row", "n_sweeps": 3},
        "descent": {"max_sweeps": 10},
        "generation": {"n_samples": 5, "readout_size": 12, "readout_k": 3,
                       "cluster_k_max": 4},
        "grid": {"betas": [0.5], "n_patterns": [6], "chi_maxs": [4],
                 "cutoffs": [None, 1e-3], "seeds": [0, 1]},
    }
    for path, value in overrides.items():
        section, key = path.split(".")
        d[section][key] = value
    return d


def test_points_and_groups_cover_the_grid():
    cfg = ExperimentConfig.from_dict(body())
    assert len(cfg.points()) == 4
    assert cfg.groups() == {(0.5, 6, 0): [(4, None), (4, 1e-3)],
                            (0.5, 6, 1): [(4, None), (4, 1e-3)]}


def test_the_hash_ignores_the_grid():
    a = ExperimentConfig.from_dict(body())
    b = ExperimentConfig.from_dict(body(**{"grid.seeds": [0, 1, 2]}))
    c = ExperimentConfig.from_dict(body(**{"descent.max_sweeps": 11}))
    assert a.compute_hash() == b.compute_hash() != c.compute_hash()


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(body()))
    assert ExperimentConfig.from_yaml(str(path)).to_dict() == \
        ExperimentConfig.from_dict(body()).to_dict()


@pytest.mark.parametrize("override, match", [
    ({"model.colour": "red"}, "unknown"),
    ({"model.type": "hopfield"}, "model.type"),
    ({"grid.betas": [0.0]}, "betas"),
    ({"grid.chi_maxs": [None]}, "chi_maxs"),
    ({"grid.cutoffs": [-1.0]}, "cutoffs"),
    ({"grid.n_patterns": []}, "n_patterns"),
    ({"generation.readout_k": 20}, "readout_k"),
    ({"model.ordering": "snake", "data.n_neurons": 15}, "square"),
    ({"model.ordering": "hilbert", "data.n_neurons": 15}, "square"),
    ({"model.weight_alpha": -0.5}, "weight_alpha"),
    ({"model.weight_alpha": 0.5, "model.states": "circle"}, "weight_alpha"),
    ({"data.source": "letters"}, "source"),
])
def test_invalid_configs_name_the_field(override, match):
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict(body(**override))


def test_dense_am_needs_null_widths():
    d = body(**{"model.type": "dense_am"})
    with pytest.raises(ValueError, match="dense_am"):
        ExperimentConfig.from_dict(d)
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    assert len(ExperimentConfig.from_dict(d).points()) == 2


def test_point_keys_are_distinct_and_filename_safe():
    keys = {p.key() for p in ExperimentConfig.from_dict(body()).points()}
    assert len(keys) == 4
    assert all("/" not in k and " " not in k for k in keys)
    assert Point(0.5, 6, None, None, 0).key() == \
        "beta0.5_K6_chinone_cutnone_seed0"


@pytest.mark.parametrize("point", [
    Point(0.25, 300, 128, 1e-05, 0), Point(0.5, 6, None, None, 2),
    Point(0.75, 5000, 16, 5e-05, 1), Point(1.0, 10, 32, None, 0)])
def test_a_point_key_round_trips(point):
    assert Point.from_key(point.key()) == point


def test_a_malformed_key_is_rejected():
    with pytest.raises(ValueError, match="key"):
        Point.from_key("not_a_point")


def test_artifact_paths_are_name_hash_key(tmp_path):
    cfg = ExperimentConfig.from_dict(body())
    p = cfg.points()[0]
    assert cfg.artifact_path(p, "res") == (
        f"res/t/{cfg.compute_hash()[:12]}/{p.key()}.npz")


from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED_HASHES = {
    "configs/gen_paper_mnist_large.yaml":
        "95df7059a64f67d9d4bfe5dd42709e3ccea4465e5a71e3b77df458598c9f1375",
    "configs/gen_paper_mnist_large_dense.yaml":
        "de20436cc358277c647d33209dcdfae05188f3517522833a5dc94fe12c51b36e",
    "configs/gen_paper_mnist_large_snake.yaml":
        "b41abd7d7a706268e6ae8a077aaed145b0bc02b86ca8e675b8854515c5242b8f",
}


@pytest.mark.parametrize("path, digest", sorted(PINNED_HASHES.items()))
def test_existing_configs_keep_their_hash(path, digest):
    assert ExperimentConfig.from_yaml(str(ROOT / path)).compute_hash() == digest


def test_new_fields_default_to_todays_behaviour():
    cfg = ExperimentConfig.from_dict(body())
    assert (cfg.data.grey, cfg.model.states, cfg.generation.starts,
            cfg.generation.memory_tol) == (False, "binary", "binary", 0.0)


def test_new_fields_at_their_default_leave_the_hash_alone():
    plain = ExperimentConfig.from_dict(body())
    explicit = ExperimentConfig.from_dict(body(**{
        "model.states": "binary", "generation.starts": "binary",
        "generation.memory_tol": 0.0}))
    assert plain.compute_hash() == explicit.compute_hash()


@pytest.mark.parametrize("override", [
    {"model.states": "circle"},
    {"model.states": "circle", "generation.starts": "uniform"},
    {"model.states": "circle", "generation.memory_tol": 0.005},
])
def test_new_fields_off_their_default_change_the_hash(override):
    assert (ExperimentConfig.from_dict(body(**override)).compute_hash()
            != ExperimentConfig.from_dict(body()).compute_hash())


def test_heldout_defaults_to_the_split_and_keeps_the_hash():
    plain = ExperimentConfig.from_dict(body())
    explicit = ExperimentConfig.from_dict(body(**{"data.heldout": "split"}))
    assert plain.data.heldout == "split"
    assert plain.compute_hash() == explicit.compute_hash()


def test_heldout_from_the_train_rest_changes_the_hash():
    mnist = {"data.source": "mnist", "data.n_neurons": 16}
    a = ExperimentConfig.from_dict(body(**mnist))
    b = ExperimentConfig.from_dict(body(**mnist,
                                        **{"data.heldout": "train_rest"}))
    assert a.compute_hash() != b.compute_hash()


@pytest.mark.parametrize("override, match", [
    ({"data.heldout": "test"}, "data.heldout"),
    ({"data.heldout": "train_rest"}, "synthetic"),
])
def test_invalid_heldout_names_the_field(override, match):
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict(body(**override))


def test_grey_changes_the_hash():
    mnist = {"data.source": "mnist", "data.n_neurons": 16,
             "model.states": "circle"}
    a = ExperimentConfig.from_dict(body(**mnist))
    b = ExperimentConfig.from_dict(body(**mnist, **{"data.grey": True}))
    assert a.compute_hash() != b.compute_hash()


@pytest.mark.parametrize("override, match", [
    ({"model.states": "grey"}, "model.states"),
    ({"generation.starts": "gauss", "model.states": "circle"},
     "generation.starts"),
    ({"generation.memory_tol": 1.5}, "memory_tol"),
    ({"data.source": "mnist", "data.grey": True}, "grey"),
    ({"generation.starts": "uniform"}, "starts"),
    ({"data.grey": True, "model.states": "circle"}, "synthetic"),
    ({"data.grey": "yes"}, "data.grey"),
])
def test_invalid_circle_configs_name_the_field(override, match):
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict(body(**override))


def test_hash_tolerates_a_config_without_the_later_fields(monkeypatch):
    # A notebook kernel started before the fields existed reloads
    # compute_hash (autoreload) but keeps the old dataclasses, whose
    # to_dict() lacks them: same experiment, so the same hash.
    cfg = ExperimentConfig.from_dict(body())
    expected = cfg.compute_hash()
    old = cfg.to_dict()
    for section, key in [("data", "grey"), ("model", "states"),
                         ("generation", "starts"),
                         ("generation", "memory_tol")]:
        del old[section][key]
    monkeypatch.setattr(cfg, "to_dict", lambda: old)
    assert cfg.compute_hash() == expected


@pytest.mark.parametrize("grey, states", [(False, "binary"), (True, "circle")])
def test_fashion_mnist_is_a_source_in_both_versions(grey, states):
    cfg = ExperimentConfig.from_dict(body(**{
        "data.source": "fashion_mnist", "data.n_neurons": 16,
        "data.grey": grey, "model.states": states}))
    assert cfg.data.source == "fashion_mnist" and cfg.data.grey is grey


def test_weight_alpha_off_keeps_the_hash_and_on_moves_the_artifacts():
    plain = ExperimentConfig.from_dict(body())
    off = ExperimentConfig.from_dict(body(**{"model.weight_alpha": 0.0}))
    on = ExperimentConfig.from_dict(body(**{"model.weight_alpha": 0.5}))
    assert plain.compute_hash() == off.compute_hash() != on.compute_hash()
    point = plain.points()[0]
    assert plain.artifact_path(point, "r") != on.artifact_path(point, "r")


def fractions(**overrides):
    d = body(**overrides)
    d["grid"] = {"betas": [0.5], "n_patterns": [128, 1024],
                 "chi_fractions": [0.01, 0.1], "cutoffs": [1e-5],
                 "seeds": [0]}
    return d


def test_chi_fractions_set_chi_per_k_with_a_floor_of_two():
    cfg = ExperimentConfig.from_dict(fractions())
    chis = {(p.n_patterns, p.chi_max) for p in cfg.points()}
    # round(0.01 * 128) = 1 -> floor 2; round(0.1 * 128) = 13;
    # round(0.01 * 1024) = 10; round(0.1 * 1024) = 102.
    assert chis == {(128, 2), (128, 13), (1024, 10), (1024, 102)}
    assert all(p.cutoff == 1e-5 for p in cfg.points())


def test_chi_fractions_leave_the_hash_alone():
    a = ExperimentConfig.from_dict(fractions())
    b = ExperimentConfig.from_dict(body(**{"grid.cutoffs": [1e-5]}))
    assert a.compute_hash() == b.compute_hash()


def test_chi_fractions_groups_follow_the_points():
    cfg = ExperimentConfig.from_dict(fractions())
    assert cfg.groups()[(0.5, 128, 0)] == [(2, 1e-5), (13, 1e-5)]


@pytest.mark.parametrize("grid, match", [
    ({"chi_fractions": [0.1], "chi_maxs": [4]}, "not both"),
    ({"chi_fractions": [0.0]}, "chi_fractions"),
    ({"chi_fractions": [1.5]}, "chi_fractions"),
])
def test_invalid_chi_fractions_name_the_field(grid, match):
    d = fractions()
    d["grid"].update(grid)
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict(d)


def test_checkpoint_seeds_default_to_all_and_keep_the_hash():
    plain = ExperimentConfig.from_dict(body())
    some = ExperimentConfig.from_dict(body(**{"grid.checkpoint_seeds": [0]}))
    assert plain.grid.checkpoint_seeds is None
    assert plain.saves_checkpoint(plain.points()[0])
    assert some.compute_hash() == plain.compute_hash()
    assert [some.saves_checkpoint(p) for p in some.points()] == \
        [p.seed == 0 for p in some.points()]


def test_checkpoint_seeds_must_be_grid_seeds():
    with pytest.raises(ValueError, match="checkpoint_seeds"):
        ExperimentConfig.from_dict(body(**{"grid.checkpoint_seeds": [7]}))


def test_dense_am_refuses_chi_fractions():
    d = fractions(**{"model.type": "dense_am"})
    d["grid"]["cutoffs"] = [None]
    with pytest.raises(ValueError, match="dense_am"):
        ExperimentConfig.from_dict(d)


def test_precision_recall_is_off_by_default_and_keeps_the_hash():
    plain = ExperimentConfig.from_dict(body())
    explicit = ExperimentConfig.from_dict(
        body(**{"generation.precision_recall": False}))
    assert plain.generation.precision_recall is False
    assert plain.compute_hash() == explicit.compute_hash()
    on = ExperimentConfig.from_dict(
        body(**{"generation.precision_recall": True}))
    assert on.compute_hash() != plain.compute_hash()


def test_precision_recall_needs_binary_states():
    with pytest.raises(ValueError, match="precision_recall"):
        ExperimentConfig.from_dict(body(**{
            "data.source": "mnist", "model.states": "circle",
            "generation.precision_recall": True}))


def bas(**overrides):
    """A 4 x 4 bars-and-stripes config: 30 valid patterns."""
    d = body(**{"data.source": "bars_stripes", "data.n_neurons": 16,
                "generation.readout_k": 3, **overrides})
    d["grid"] = {"betas": [0.5], "pattern_fractions": [0.1, 0.5, 1.0],
                 "chi_maxs": [4], "cutoffs": [1e-5], "seeds": [0]}
    return d


def test_pattern_fractions_store_a_share_of_the_valid_patterns():
    cfg = ExperimentConfig.from_dict(bas())
    # round(0.1 * 30) = 3, round(0.5 * 30) = 15, all 30.
    assert cfg.ks() == [3, 15, 30]
    assert sorted({p.n_patterns for p in cfg.points()}) == [3, 15, 30]


def test_pattern_fractions_combine_with_chi_fractions():
    d = bas()
    d["grid"]["chi_fractions"] = [0.5]
    del d["grid"]["chi_maxs"]
    cfg = ExperimentConfig.from_dict(d)
    assert {(p.n_patterns, p.chi_max) for p in cfg.points()} == {
        (3, 2), (15, 8), (30, 15)}


def test_fractions_that_round_to_one_k_give_one_point():
    d = bas()
    d["grid"]["pattern_fractions"] = [0.5, 0.51]
    assert ExperimentConfig.from_dict(d).ks() == [15]


def test_bars_stripes_can_take_k_directly():
    d = bas()
    del d["grid"]["pattern_fractions"]
    d["grid"]["n_patterns"] = [6]
    assert ExperimentConfig.from_dict(d).ks() == [6]


def test_ks_are_the_n_patterns_list_for_other_sources():
    assert ExperimentConfig.from_dict(body()).ks() == [6]


def test_bars_stripes_is_its_own_experiment():
    assert ExperimentConfig.from_dict(bas()).compute_hash() != \
        ExperimentConfig.from_dict(body()).compute_hash()


@pytest.mark.parametrize("change, match", [
    ({"grid.n_patterns": [6]}, "not both"),
    ({"grid.pattern_fractions": [0.0]}, "pattern_fractions"),
    ({"grid.pattern_fractions": [1.5]}, "pattern_fractions"),
    ({"data.n_neurons": 12}, "square"),
    ({"generation.readout_k": 31}, "readout_k"),
])
def test_invalid_bars_stripes_configs_name_the_field(change, match):
    d = bas()
    for path, value in change.items():
        section, key = path.split(".")
        d[section][key] = value
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_dict(d)


def test_more_patterns_than_exist_is_rejected():
    d = bas()
    del d["grid"]["pattern_fractions"]
    d["grid"]["n_patterns"] = [31]
    with pytest.raises(ValueError, match="30 valid"):
        ExperimentConfig.from_dict(d)


def test_pattern_fractions_need_the_bars_stripes_source():
    d = body()
    d["grid"]["pattern_fractions"] = [0.5]
    del d["grid"]["n_patterns"]
    with pytest.raises(ValueError, match="bars_stripes"):
        ExperimentConfig.from_dict(d)


def test_subset_defaults_to_first_and_leaves_the_hash_alone():
    plain = ExperimentConfig.from_dict(body())
    assert plain.data.subset == "first"
    assert plain.compute_hash() == ExperimentConfig.from_dict(
        body(**{"data.subset": "first"})).compute_hash()


def test_second_subset_changes_the_hash():
    second = ExperimentConfig.from_dict(body(**{"data.subset": "second"}))
    assert second.compute_hash() != ExperimentConfig.from_dict(
        body()).compute_hash()


def test_subset_is_validated():
    with pytest.raises(ValueError, match="data.subset"):
        ExperimentConfig.from_dict(body(**{"data.subset": "third"}))
    # The second half and train_rest's held-out digits are the same draw.
    with pytest.raises(ValueError, match="data.subset"):
        ExperimentConfig.from_dict(body(**{"data.subset": "second",
                                           "data.heldout": "train_rest"}))
