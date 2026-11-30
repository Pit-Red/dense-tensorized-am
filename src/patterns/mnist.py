"""MNIST as stored patterns, resizable to control the neuron count.

Digits are the classical correlated-pattern benchmark for associative
memory [Amit et al. 1985; Krotov & Hopfield 2016]. Images are resized to
sqrt(n_neurons) a side, so D must be a perfect square (49, 196, 784).
Patterns are drawn round-robin over the ten classes, so the class plays
the role of a cluster.

Both splits are downloaded once and cached under data/mnist/; experiments
store digits from "train" and compare samples with "test"
(mnist_reference). Fashion-MNIST [Xiao et al. 2017] uses the same loader
with dataset="fashion_mnist" (see src.patterns.fashion_mnist).
"""

import functools
import gzip
import os
import struct
import urllib.request

import numpy as np

# Two mirrors: yann.lecun.com has been unreliable for years.
MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
# (images, labels) file names per split. "test" is the default and the split
# every experiment before the generalisation work used; "train" holds the 60k
# digits a generalisation experiment stores, keeping "test" as held-out data.
SPLIT_FILES = {
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
}
SPLITS = tuple(SPLIT_FILES)
CACHE_DIR = os.path.join("data", "mnist")
N_CLASSES = 10

# Every dataset in the MNIST file layout: (mirrors, default cache directory).
DATASETS = {
    "mnist": (MIRRORS, CACHE_DIR),
    "fashion_mnist": (
        ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
         "master/data/fashion/",
         "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"),
        os.path.join("data", "fashion_mnist")),
}


def _resolve(dataset, cache_dir):
    """(mirrors, cache_dir) for a dataset; cache_dir None is its default."""
    if dataset not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset!r}. Choose one of {list(DATASETS)}.")
    mirrors, default = DATASETS[dataset]
    return mirrors, default if cache_dir is None else cache_dir


def _download(name, cache_dir, mirrors=MIRRORS):
    """Return the local path to a cached MNIST file, fetching it if absent."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    errors = []
    for mirror in mirrors:
        try:
            with urllib.request.urlopen(mirror + name, timeout=30) as response:
                payload = response.read()
            with open(path, "wb") as handle:
                handle.write(payload)
            return path
        except Exception as exc:                       # noqa: BLE001
            errors.append(f"{mirror}: {exc}")
    raise RuntimeError(
        f"could not download {name} from any mirror; tried " + "; ".join(errors)
    )


def _read_idx(path):
    """Parse an IDX file (the MNIST container format) into a numpy array."""
    with gzip.open(path, "rb") as handle:
        magic, n_items = struct.unpack(">II", handle.read(8))
        dims = struct.unpack(f">{magic % 256 - 1}I",
                             handle.read(4 * (magic % 256 - 1)))
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    return data.reshape((n_items,) + dims)


def load_mnist(cache_dir=None, split="test", dataset="mnist"):
    """A cached MNIST split, read-only and memoised in-process.

    Args:
        cache_dir: where the files live; None for the dataset's default.
        split: "test" (10k, default) or "train" (60k).
        dataset: "mnist" (default) or "fashion_mnist".

    Returns:
        (images, labels): an (N, 28, 28) uint8 array and (N,) classes.

    Raises:
        ValueError: for an unknown split or dataset.
    """
    if split not in SPLIT_FILES:
        raise ValueError(
            f"Unknown split: {split!r}. Choose one of {list(SPLITS)}.")
    _, cache_dir = _resolve(dataset, cache_dir)
    return _load_split(cache_dir, split, dataset)


@functools.lru_cache(maxsize=None)
def _load_split(cache_dir, split, dataset="mnist"):
    """Read one split once per process; np.frombuffer arrays are read-only,
    so every caller shares them safely."""
    mirrors, _ = _resolve(dataset, cache_dir)
    image_file, label_file = SPLIT_FILES[split]
    images = _read_idx(_download(image_file, cache_dir, mirrors))
    labels = _read_idx(_download(label_file, cache_dir, mirrors))
    images.setflags(write=False)
    labels.setflags(write=False)
    return images, labels


def _side_of(n_neurons):
    """side = sqrt(D), rejecting a D that is not a perfect square."""
    side = int(round(float(n_neurons) ** 0.5))
    if side < 1 or side * side != int(n_neurons):
        raise ValueError(
            f"mnist needs n_neurons to be a perfect square (the image is "
            f"side x side), got {n_neurons}; try {side * side} or "
            f"{(side + 1) ** 2}"
        )
    return side


def _check_classes(classes):
    """Normalise a class list (ints or strings) to ints, or None for all ten.

    Returns:
        None, or a list of ints in [0, 9] in the order given.

    Raises:
        ValueError: if classes is not a sequence, is empty, repeats a class,
            or names something that is not a digit class.
    """
    if classes is None:
        return None
    if isinstance(classes, (str, bytes, int, np.integer)):
        raise ValueError(
            f"classes must be a list of digit classes, e.g. [3, 8]; got "
            f"{classes!r}"
        )
    out = []
    for item in classes:
        try:
            digit = int(item)
        except (TypeError, ValueError):
            raise ValueError(
                f"{item!r} is not a digit class; classes takes ints or their "
                f"string forms, e.g. [3, 8] or ['3', '8']"
            ) from None
        if not 0 <= digit < N_CLASSES:
            raise ValueError(
                f"digit class {digit} is out of range: classes run "
                f"from 0 to 9"
            )
        out.append(digit)
    if not out:
        raise ValueError("classes must name at least one digit class")
    if len(set(out)) != len(out):
        raise ValueError(f"classes has duplicate entries: {out}")
    return out


def _balanced_indices(labels, n_patterns, rng, classes=None):
    """Indices of n_patterns digits, cycling round-robin over classes.

    Seeded random choice within each class. Pools are drawn for all ten
    classes either way, so a class subset is a slice of the full draw.

    Args:
        labels: the (N,) class of every cached image.
        n_patterns: K.
        rng: a numpy Generator.
        classes: the classes to cycle over, or None for all ten.

    Returns:
        A (K,) int array of indices into the cached split.

    Raises:
        ValueError: if a class runs out of digits, or classes is malformed.
    """
    classes = _check_classes(classes)
    pools = [rng.permutation(np.flatnonzero(labels == digit)).tolist()
             for digit in range(N_CLASSES)]
    cycle = list(range(N_CLASSES)) if classes is None else classes
    chosen = []
    for position in range(int(n_patterns)):
        digit = cycle[position % len(cycle)]
        if not pools[digit]:
            raise ValueError(
                f"the cached split has no digits left for class {digit}"
            )
        chosen.append(pools[digit].pop())
    return np.array(chosen, dtype=int)


def _to_spins(images, side, threshold):
    """Resize to side x side and binarise to +-1 (threshold None: grey)."""
    from scipy.ndimage import zoom

    scaled = images.astype(float) / 255.0
    if side != scaled.shape[1]:
        factor = side / scaled.shape[1]
        scaled = zoom(scaled, (1.0, factor, factor), order=1)
    flat = scaled.reshape(len(scaled), -1)
    if threshold is None:
        return np.clip(2.0 * flat - 1.0, -1.0, 1.0)
    return np.where(flat > threshold, 1.0, -1.0)


def mnist_patterns(n_patterns, n_neurons=196, threshold=0.5, seed=0,
                   cache_dir=None, classes=None, return_labels=False,
                   split="test", dataset="mnist"):
    """Class-balanced MNIST digits as (K, D) +-1 spins.

    Args:
        n_patterns: K.
        n_neurons: D, a perfect square.
        threshold: binarisation cut on the [0, 1] greyscale, or None to keep
            the greyscale mapped to [-1, 1] (src.energy.circle_am).
        seed: chooses which digit of each class is taken.
        cache_dir: where the downloaded split lives.
        classes: restrict to these classes, round-robin in the order given,
            or None for all ten.
        return_labels: also return the (K,) int classes.
        split: "test" (default) or "train".
        dataset: "mnist" (default) or "fashion_mnist".

    Returns:
        A (K, D) float64 array of +-1 spins, or (spins, labels).

    Raises:
        ValueError: if n_neurons is not a perfect square, classes is
            malformed, or K exceeds the digits available in some class.
        RuntimeError: if the split is not cached and no mirror is reachable.
    """
    side = _side_of(n_neurons)
    images, labels = load_mnist(cache_dir, split=split, dataset=dataset)
    rng = np.random.default_rng(seed)
    index = _balanced_indices(labels, n_patterns, rng, classes=classes)
    spins = _to_spins(images[index], side, threshold)
    if return_labels:
        return spins, labels[index].astype(int)
    return spins


def mnist_labels(n_patterns, n_neurons=196, seed=0, cache_dir=None,
                 classes=None, split="test", dataset="mnist"):
    """The class of each pattern mnist_patterns would return.

    Takes the same arguments as mnist_patterns, which must match.

    Returns:
        A (K,) int array of classes.
    """
    _side_of(n_neurons)
    _, labels = load_mnist(cache_dir, split=split, dataset=dataset)
    rng = np.random.default_rng(seed)
    index = _balanced_indices(labels, n_patterns, rng, classes=classes)
    return labels[index].astype(int)


def mnist_reference(n, n_neurons=196, split="test", seed=0, classes=None,
                    cache_dir=None, threshold=0.5, dataset="mnist"):
    """A class-balanced, labelled set of digits to compare samples against.

    Args:
        n: how many digits.
        n_neurons: D, a perfect square.
        split: "test" (default) or "train".
        seed: chooses which digits of each class.
        classes: restrict to these classes, as for mnist_patterns.
        cache_dir: where the downloaded split lives.
        threshold: as for mnist_patterns.
        dataset: as for mnist_patterns.

    Returns:
        (spins, labels): an (n, D) float64 +-1 array and (n,) int classes.
    """
    return mnist_patterns(n, n_neurons=n_neurons, seed=seed, classes=classes,
                          return_labels=True, split=split,
                          cache_dir=cache_dir, threshold=threshold,
                          dataset=dataset)
