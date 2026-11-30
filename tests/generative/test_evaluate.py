import pytest
import numpy as np

from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential
from src.generative.config import ExperimentConfig
from src.generative.data import draw_starts, load_group
from src.generative.evaluate import METRICS, evaluate, model_fields
from src.generative.model import build_init, compress
from tests.generative.test_config import body


def setup():
    cfg = ExperimentConfig.from_dict(body())
    return cfg, load_group(cfg, 6, seed=0), draw_starts(cfg, seed=0)


def test_every_generation_field_is_filled_for_a_converging_model():
    cfg, data, starts = setup()
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, artifact = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    for name in ("gen_converged_frac", "gen_memorised_frac",
                 "gen_ratio_median", "gen_n_eff_mean",
                 "gen_readout_conf_mean", "gen_knn_dist_mean",
                 "gen_knn_dist_patterns", "gen_n_distinct", "gen_diversity",
                 "attr_n_minima", "attr_n_spurious", "attr_n_eff",
                 "descend_s", "eval_s"):
        assert name in fields and fields[name] is not None, name
    assert set(fields) <= set(METRICS)
    assert 1.0 <= fields["attr_n_eff"] <= fields["attr_n_minima"]
    assert artifact["samples"].dtype == np.int8
    assert artifact["samples"].shape == (5, 16)


def test_no_converged_sample_leaves_generation_fields_null():
    cfg, data, starts = setup()

    class NeverSettles:
        n_neurons = 16

        def batch_sweep(self, states, order=None):
            return -states, np.ones(len(states), dtype=bool)

        def energy(self, sigma):
            return 0.0

    fields, artifact = evaluate(NeverSettles(), data, starts, beta=0.5,
                                cfg=cfg)
    assert fields["gen_converged_frac"] == 0.0
    assert fields["gen_memorised_frac"] is None
    assert fields["attr_n_minima"] == 0
    assert fields["attr_n_eff"] is None
    assert fields["attr_k"] is None


def test_model_fields_for_an_mps():
    cfg, data, _ = setup()
    model = compress(data.patterns, 0.5, build_init(data.patterns, 0.5, 4),
                     chi_max=4, cutoff=1e-3, n_sweeps=3)
    fields, artifact = model_fields(model)
    assert fields["n_params"] == model.num_parameters()
    assert fields["max_bond"] <= 4
    assert 0.0 <= fields["relative_error"] <= 1.0
    assert len(artifact["bond_dims"]) == 15


def test_two_spurious_minima_are_too_few_to_cluster():
    cfg, data, starts = setup()
    a = np.tile([1.0, -1.0], 8)
    b = np.tile([1.0, 1.0, -1.0, -1.0], 4)
    assert not any((p == a).all() or (p == b).all() for p in data.patterns)

    class TwoMinima:
        n_neurons = 16

        def batch_sweep(self, states, order=None):
            out = np.where(np.arange(len(states))[:, None] % 2 == 0, a, b)
            return out, np.zeros(len(states), dtype=bool)

        def energy(self, sigma):
            return 0.0

    fields, _ = evaluate(TwoMinima(), data, starts, beta=0.5, cfg=cfg)
    assert fields["attr_n_spurious"] == 2
    assert fields["attr_k"] is None and fields["attr_ari_mixture"] is None


def test_a_weighted_models_shares_carry_its_weights():
    from src.energy.pattern_weights import memory_log_terms
    from src.metrics.generalisation import effective_patterns
    cfg, data, starts = setup()
    beta = 0.1
    log_w = np.random.default_rng(7).normal(scale=3.0, size=6)
    model = DenseAM(data.patterns, Exponential(beta=beta), log_weights=log_w)
    fields, artifact = evaluate(model, data, starts, beta=beta, cfg=cfg)
    samples = artifact["samples"].astype(float)
    sep = Exponential(beta=beta)
    weighted = effective_patterns(data.patterns, sep, samples,
                                  log_weights=memory_log_terms(
                                      data.patterns, beta, samples, log_w))
    plain = effective_patterns(data.patterns, sep, samples)
    assert fields["gen_n_eff_mean"] == float(np.mean(weighted))
    assert fields["gen_n_eff_mean"] != float(np.mean(plain))


def test_prototype_overlap_of_samples_and_of_the_stored_copies():
    from src.metrics.generalisation import prototype_overlap
    cfg, data, starts = setup()
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, _ = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    batch_states = _converged_samples(model, starts, cfg)
    assert fields["gen_proto_overlap"] == pytest.approx(
        prototype_overlap(batch_states, data.prototypes).mean())
    assert fields["gen_proto_overlap_patterns"] == pytest.approx(
        prototype_overlap(data.patterns, data.prototypes).mean())


def _converged_samples(model, starts, cfg):
    from src.dynamics.descent import descend
    batch = descend.run_batch(model, starts,
                              max_sweeps=cfg.descent.max_sweeps)
    return batch.states[batch.converged]


def test_prototype_overlap_is_null_without_prototypes():
    import dataclasses
    cfg, data, starts = setup()
    data = dataclasses.replace(data, prototypes=None)
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, _ = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    assert fields["gen_proto_overlap"] is None
    assert fields["gen_proto_overlap_patterns"] is None


def test_synthetic_precision_recall_is_measured_in_hamming_space():
    from src.metrics.precision_recall import precision_recall
    cfg = ExperimentConfig.from_dict(body(**{
        "generation.precision_recall": True, "generation.n_samples": 8}))
    data, starts = load_group(cfg, 6, seed=0), draw_starts(cfg, seed=0)
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, _ = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    samples = _converged_samples(model, starts, cfg)
    p, r = precision_recall(data.readout, samples, k=3, metric="hamming")
    assert (fields["gen_precision"], fields["gen_recall"]) == (p, r)


def test_precision_recall_is_null_when_switched_off():
    cfg, data, starts = setup()
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, _ = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    assert fields["gen_precision"] is None and fields["gen_recall"] is None


def test_bars_stripes_evaluates_without_a_held_out_set():
    from tests.generative.test_config import bas
    cfg = ExperimentConfig.from_dict(bas())
    data, starts = load_group(cfg, 15, seed=0), draw_starts(cfg, seed=0)
    model = DenseAM(data.patterns, Exponential(beta=0.5))
    fields, _ = evaluate(model, data, starts, beta=0.5, cfg=cfg)
    assert fields["gen_ratio_median"] is None
    for name in ("gen_memorised_frac", "gen_readout_conf_mean",
                 "gen_n_distinct", "attr_n_eff"):
        assert fields[name] is not None, name
