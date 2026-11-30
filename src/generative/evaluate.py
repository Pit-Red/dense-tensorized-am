"""Evaluate one model: descend from the shared noise, then measure.

The converged end states of one batched descent are both the samples
(src.metrics.generalisation) and the minima (src.metrics.attractors).
A metric without data (no converged sample, fewer than 3 spurious minima
to cluster) is None, stored as NULL.
"""

import time

import numpy as np

from src.dynamics.descent import descend
from src.energy.circle_am import CircleAM
from src.energy.pattern_weights import memory_log_terms
from src.energy.separation import Exponential
from src.metrics.attractors import (attractors_from_states,
                                    cluster_label_agreement, cluster_minima,
                                    effective_attractors, label_mixture)
from src.metrics.precision_recall import precision_recall
from src.metrics.generalisation import (class_readout, effective_patterns,
                                        memorisation_ratio, memorised,
                                        prototype_overlap, sample_diversity)

METRICS = (
    "init_s", "build_s", "descend_s", "eval_s",
    "n_params", "max_bond", "relative_error",
    "gen_converged_frac", "gen_memorised_frac", "gen_ratio_median",
    "gen_n_eff_mean", "gen_readout_conf_mean", "gen_knn_dist_mean",
    "gen_knn_dist_patterns", "gen_n_distinct", "gen_diversity",
    "attr_n_minima", "attr_n_spurious", "attr_purity_mean", "attr_k",
    "attr_ari_mixture", "attr_nmi_mixture", "attr_ari_readout",
    "attr_nmi_readout", "gen_contrast",
    "gen_proto_overlap", "gen_proto_overlap_patterns",
    "gen_precision", "gen_recall", "attr_n_eff",
)

GENERATION = ("gen_memorised_frac", "gen_ratio_median", "gen_n_eff_mean",
              "gen_readout_conf_mean", "gen_knn_dist_mean", "gen_n_distinct",
              "gen_diversity", "gen_contrast", "gen_proto_overlap",
              "gen_precision", "gen_recall")
# The neighbour that sets each ball's radius in precision/recall, as in
# [Kynkäänniemi et al. 2019].
PR_K = 3

CLUSTERING = ("attr_k", "attr_ari_mixture", "attr_nmi_mixture",
              "attr_ari_readout", "attr_nmi_readout")


def model_fields(model):
    """Size and compression fields; None where the model has no such notion."""
    fields = {"n_params": int(model.num_parameters()), "max_bond": None,
              "relative_error": None}
    artifact = {}
    if hasattr(model, "bond_dims"):
        bonds = np.asarray(model.bond_dims(), dtype=int)
        fields["max_bond"] = int(bonds.max())
        fields["relative_error"] = float(model.relative_error())
        artifact["bond_dims"] = bonds
        artifact["entropy"] = np.asarray(model.entropy(), dtype=float)
    return fields, artifact


def evaluate(model, data, starts, *, beta, cfg, order=None):
    """Descend from `starts`, then measure novelty, quality and minima.

    Args:
        model: provides batch_sweep and energy.
        data: the group's GroupData.
        starts: (n, D) shared noise.
        beta: the exponential separation's beta, for the memory weights.
        cfg: the ExperimentConfig.
        order: visit order for the descent (DenseAM only).

    For circle models the states are grey: cosine distances, CircleAM
    memory shares, and minima merged within GREY_MERGE_TOL.

    Returns:
        (fields, artifact): metric values named as in METRICS, and the
        arrays for the per-point .npz.
    """
    gen = cfg.generation
    separation = Exponential(beta=beta)
    circle = cfg.model.states == "circle"
    # The circle energy's memory shares are its own terms, uncompressed --
    # as the binary path reads them from the separation.
    oracle = CircleAM(data.patterns, beta) if circle else None
    # A weighted model's shares carry its pattern weights
    # (src.energy.pattern_weights); both DenseAM and EnergyMPS hold them.
    pattern_log_w = getattr(model, "log_weights", None)

    def memory_terms(states):
        """log_weights for the share metrics: None reads the separation."""
        if circle:
            return oracle.memory_log_weights(states)
        if pattern_log_w is not None:
            return memory_log_terms(data.patterns, beta, states,
                                    pattern_log_w)
        return None
    t0 = time.perf_counter()
    batch = descend.run_batch(model, starts,
                              max_sweeps=cfg.descent.max_sweeps, order=order)
    states, converged, sweeps = batch.states, batch.converged, batch.n_sweeps
    t1 = time.perf_counter()
    fields: dict = {name: None for name in GENERATION + CLUSTERING}
    fields.update({"descend_s": t1 - t0,
                   "gen_converged_frac": float(converged.mean()),
                   "gen_knn_dist_patterns": data.knn_dist_patterns,
                   "gen_proto_overlap_patterns": (
                       None if data.prototypes is None else float(
                           prototype_overlap(data.patterns,
                                             data.prototypes).mean())),
                   "attr_purity_mean": None})
    samples = states[converged]
    if len(samples):
        _, conf, knn = class_readout(samples, data.readout,
                                     data.readout_labels, k=gen.readout_k,
                                     continuous=circle)
        diversity = sample_diversity(samples, continuous=circle)
        fields.update({
            "gen_memorised_frac": float(memorised(
                samples, data.patterns, tau=gen.tau,
                continuous=circle).mean()),
            # No held-out set (bars_stripes): validity is exact instead.
            "gen_ratio_median": (None if data.heldout is None else float(
                np.median(memorisation_ratio(samples, data.patterns,
                                             data.heldout,
                                             continuous=circle)))),
            "gen_n_eff_mean": float(np.mean(effective_patterns(
                data.patterns, separation, samples,
                log_weights=memory_terms(samples)))),
            "gen_readout_conf_mean": float(conf.mean()),
            "gen_knn_dist_mean": float(knn.mean()),
            "gen_n_distinct": int(diversity["n_distinct"]),
            "gen_diversity": float(diversity["mean_pairwise"]),
            "gen_contrast": (float(np.abs(samples).mean()) if circle
                             else None),
            "gen_proto_overlap": (
                None if data.prototypes is None else float(
                    prototype_overlap(samples, data.prototypes).mean())),
        })
        if gen.precision_recall and len(samples) > PR_K:
            if data.embed is not None:
                pr = precision_recall(data.readout_features,
                                      data.embed(samples), k=PR_K)
            else:
                pr = precision_recall(data.readout, samples, k=PR_K,
                                      metric="hamming")
            fields["gen_precision"], fields["gen_recall"] = map(float, pr)

    found = attractors_from_states(model, data.patterns, states, converged,
                                   continuous=circle, tol=gen.memory_tol)
    spurious = found["kind"] == "spurious"
    minima = found["states"][spurious]
    fields["attr_n_minima"] = int(len(found["kind"]))
    fields["attr_n_spurious"] = int(spurious.sum())
    # Diversity weighted by basin size: n_minima counts a minimum one sample
    # reached as much as one that took the rest.
    fields["attr_n_eff"] = (effective_attractors(found["basin_counts"])
                            if len(found["kind"]) else None)
    stored = np.float16 if circle else np.int8
    artifact = {
        "samples": states.astype(stored), "converged": converged,
        "n_sweeps": sweeps, "minima": found["states"].astype(stored),
        "kinds": found["kind"], "basin_counts": found["basin_counts"],
    }
    if len(minima):
        mixture = label_mixture(
            data.patterns, data.labels, separation, minima,
            log_weights=memory_terms(minima))
        fields["attr_purity_mean"] = float(mixture["purity"].mean())
        artifact["dominant"] = mixture["dominant"]
    if len(minima) >= 3:
        clusters = cluster_minima(minima,
                                  k_range=range(2, gen.cluster_k_max + 1),
                                  continuous=circle)
        readout = class_readout(minima, data.readout, data.readout_labels,
                                k=gen.readout_k, continuous=circle)[0]
        by_mixture = cluster_label_agreement(clusters["labels"],
                                             mixture["dominant"])
        by_readout = cluster_label_agreement(clusters["labels"], readout)
        fields.update({
            "attr_k": int(clusters["k"]),
            "attr_ari_mixture": by_mixture["ari"],
            "attr_nmi_mixture": by_mixture["nmi"],
            "attr_ari_readout": by_readout["ari"],
            "attr_nmi_readout": by_readout["nmi"],
        })
        artifact["clusters"] = clusters["labels"]
    fields["eval_s"] = time.perf_counter() - t1
    return fields, artifact
