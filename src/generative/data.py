"""Everything a (beta, K, seed) group needs, drawn once and shared.

Stored patterns and labels; a held-out set of the same size K (for the
memorisation ratio); a larger labelled readout reference; and the
distance of the stored patterns to that reference. For MNIST the stored
digits come from the train split and the held-out sets from the test
split; data.heldout: train_rest takes the held-out set from the next K
train digits instead. fashion_mnist [Xiao et al. 2017] is the same
pipeline; data.grey keeps the greyscale. bars_stripes has no held-out
set (validity is exact); the synthetic source is for tests.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from src.metrics.generalisation import class_readout
from src.patterns.bars_stripes import bars_and_stripes
from src.patterns.fashion_mnist import THRESHOLD as FASHION_THRESHOLD
from src.patterns.mnist import mnist_patterns, mnist_reference
from src.patterns.patterns import cluster_assignments, clustered_patterns

# The image sources and their binary cuts (data.grey: false).
IMAGE_CUTS = {"mnist": 0.5, "fashion_mnist": FASHION_THRESHOLD}


@dataclass
class GroupData:
    patterns: np.ndarray
    labels: np.ndarray
    heldout: Optional[np.ndarray]      # None for bars_stripes
    readout: np.ndarray
    readout_labels: np.ndarray
    knn_dist_patterns: float
    # The synthetic source's hidden prototypes (its cluster centroids), which
    # the model never stores; None for image sources.
    prototypes: Optional[np.ndarray] = None
    # generation.precision_recall on an image source: the feature net's
    # embedding of the readout reference, and the map that embeds samples.
    readout_features: Optional[np.ndarray] = None
    embed: Optional[Callable] = None


def load_group(cfg, n_patterns, seed):
    """The patterns, held-out sets and calibration for one group."""
    d, gen = cfg.data, cfg.generation
    k, r = int(n_patterns), int(gen.readout_size)
    prototypes = None
    if d.source in IMAGE_CUTS:
        threshold = None if d.grey else IMAGE_CUTS[d.source]
        # train_rest: the held-out digits are the next k of the stored draw.
        # The balanced draw pops each class pool without replacement, so its
        # first k are the stored digits of the default design and the next k
        # are disjoint from them.
        # subset second: the stored digits are that same next k instead,
        # and the held-out set stays the split's (config rules out both).
        rest = d.heldout == "train_rest"
        second = d.subset == "second"
        patterns, labels = mnist_patterns(2 * k if rest or second else k,
                                          n_neurons=d.n_neurons, seed=seed,
                                          return_labels=True,
                                          split=d.train_split,
                                          threshold=threshold,
                                          dataset=d.source)
        if rest:
            heldout, patterns, labels = patterns[k:], patterns[:k], labels[:k]
        else:
            if second:
                patterns, labels = patterns[k:], labels[k:]
            heldout, _ = mnist_reference(k, n_neurons=d.n_neurons,
                                         split=d.heldout_split, seed=seed,
                                         threshold=threshold,
                                         dataset=d.source)
        readout, readout_labels = mnist_reference(
            r, n_neurons=d.n_neurons, split=d.heldout_split, seed=seed + 1,
            threshold=threshold, dataset=d.source)
    elif d.subset != "first":
        raise ValueError(f"data.subset: images only, not {d.source!r}")
    elif d.source == "bars_stripes":
        readout, readout_labels = bars_and_stripes(
            round(d.n_neurons ** 0.5))
        if k > len(readout):
            raise ValueError(f"K={k} exceeds the {len(readout)} "
                             "bars-and-stripes patterns")
        stored = np.random.default_rng(seed).permutation(len(readout))[:k]
        patterns, labels = readout[stored], readout_labels[stored]
        heldout = None
    else:
        total = 2 * k + r
        spins, prototypes = clustered_patterns(
            total, d.n_neurons, d.concentration, n_clusters=d.n_clusters,
            seed=seed, return_centroids=True)
        classes = cluster_assignments(total, d.n_clusters)
        patterns, labels = spins[:k], classes[:k]
        heldout = spins[k:2 * k]
        readout, readout_labels = spins[2 * k:], classes[2 * k:]
    continuous = cfg.model.states == "circle"
    knn = class_readout(patterns, readout, readout_labels, k=gen.readout_k,
                        continuous=continuous)[2]
    readout_features = embed = None
    if gen.precision_recall and d.source in IMAGE_CUTS:
        from src.generative import features
        net = features.net_for(cfg)

        def embed(states):
            return features.embed(net, states)
        readout_features = embed(readout)
    return GroupData(patterns, np.asarray(labels), heldout, readout,
                     np.asarray(readout_labels), float(knn.mean()),
                     prototypes, readout_features, embed)


def draw_starts(cfg, seed):
    """The shared noise: every model at this seed descends from these.

    +-1 coin flips, or (generation.starts: uniform) uniform on [-1, 1].
    """
    rng = np.random.default_rng(seed)
    shape = (cfg.generation.n_samples, cfg.data.n_neurons)
    if cfg.generation.starts == "uniform":
        return rng.uniform(-1.0, 1.0, size=shape)
    return rng.choice([-1.0, 1.0], size=shape)
