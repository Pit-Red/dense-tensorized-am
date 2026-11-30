"""Fashion-MNIST as stored patterns, binary or grey.

[Xiao et al. 2017]: ten garment classes in the same format as MNIST, so
this is src.patterns.mnist with dataset="fashion_mnist", cached under
data/fashion_mnist/. threshold=None keeps the greyscale in [-1, 1].
Garments span the whole grey range, so the default cut is THRESHOLD =
0.1 (keeping about 90% of each silhouette) rather than MNIST's 0.5.
"""

from src.patterns.mnist import (load_mnist, mnist_labels, mnist_patterns,
                                mnist_reference)

DATASET = "fashion_mnist"
THRESHOLD = 0.1
CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")


def load_fashion(cache_dir=None, split="test"):
    """A cached Fashion-MNIST split: (N, 28, 28) uint8 images, (N,) labels."""
    return load_mnist(cache_dir, split=split, dataset=DATASET)


def fashion_patterns(n_patterns, n_neurons=196, threshold=THRESHOLD, seed=0,
                     cache_dir=None, classes=None, return_labels=False,
                     split="test"):
    """Class-balanced garments as a (K, D) array.

    Arguments as for src.patterns.mnist.mnist_patterns; classes index
    CLASS_NAMES. threshold=None returns the greyscale in [-1, 1], a number
    the +-1 spins cut there on the [0, 1] scale.
    """
    return mnist_patterns(n_patterns, n_neurons=n_neurons,
                          threshold=threshold, seed=seed, cache_dir=cache_dir,
                          classes=classes, return_labels=return_labels,
                          split=split, dataset=DATASET)


def fashion_labels(n_patterns, n_neurons=196, seed=0, cache_dir=None,
                   classes=None, split="test"):
    """The (K,) class of each garment fashion_patterns would return."""
    return mnist_labels(n_patterns, n_neurons=n_neurons, seed=seed,
                        cache_dir=cache_dir, classes=classes, split=split,
                        dataset=DATASET)


def fashion_reference(n, n_neurons=196, split="test", seed=0, classes=None,
                      cache_dir=None, threshold=THRESHOLD):
    """A labelled held-out set: (spins, labels), as mnist_reference."""
    return mnist_reference(n, n_neurons=n_neurons, split=split, seed=seed,
                           classes=classes, cache_dir=cache_dir,
                           threshold=threshold, dataset=DATASET)
