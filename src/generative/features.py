"""The feature space of the precision/recall metric: a small MNIST classifier.

As in Kynkäänniemi et al. 2019, precision and recall are measured in a
network embedding rather than pixel space. The network is a small CNN
trained on the binarised train split (src.patterns.mnist._to_spins);
the embedding is its 64-unit penultimate layer. One net per (dataset,
side, threshold), cached under cache/features/:

    python -m src.generative.features CONFIG
"""

import argparse
import os
import sys

import numpy as np

CACHE = os.path.join("cache", "features")
WIDTH = 64


def feature_path(dataset, side, threshold, root=CACHE):
    """Where the net for this dataset, resolution and cut is stored."""
    return os.path.join(root, f"{dataset}_side{int(side)}_cut{threshold:g}.pt")


def _net():
    import torch.nn as nn

    class FeatureNet(nn.Module):
        """Two conv blocks, a 64-unit embedding, a 10-way head."""

        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                nn.Linear(32 * 16, WIDTH), nn.ReLU())
            self.head = nn.Linear(WIDTH, 10)

        def forward(self, x):
            return self.head(self.body(x))

    return FeatureNet()


def _images(states):
    import torch
    states = np.asarray(states, dtype=np.float32)
    side = int(round(states.shape[1] ** 0.5))
    return torch.from_numpy(states.reshape(-1, 1, side, side))


def _split(dataset, side, threshold, split, limit=None):
    from src.patterns.mnist import _to_spins, load_mnist
    images, labels = load_mnist(split=split, dataset=dataset)
    if limit is not None:
        images, labels = images[:limit], labels[:limit]
    return _to_spins(images, side, threshold), np.asarray(labels, dtype=int)


def train_net(dataset, side, threshold, path, epochs=3, limit=None, seed=0,
              batch=128):
    """Train the classifier and save it to `path`.

    Args:
        dataset: "mnist" or "fashion_mnist".
        side: image side, sqrt(n_neurons).
        threshold: the binarisation cut the stored patterns use.
        path: where to save it (feature_path).
        epochs: passes over the train split.
        limit: use only the first `limit` images (tests).
        seed: seeds the initialisation and the batch order.

    Returns:
        dict with test_accuracy.
    """
    import torch
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    x, y = _split(dataset, side, threshold, "train", limit)
    net = _net()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss = torch.nn.CrossEntropyLoss()
    images, targets = _images(x), torch.from_numpy(y)
    net.train()
    for _ in range(int(epochs)):
        order = torch.from_numpy(rng.permutation(len(x)))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            optimiser.zero_grad()
            loss(net(images[idx]), targets[idx]).backward()
            optimiser.step()
    net.eval()
    xt, yt = _split(dataset, side, threshold, "test", limit)
    with torch.no_grad():
        predicted = net(_images(xt)).argmax(1).numpy()
    info = {"test_accuracy": float((predicted == yt).mean()),
            "dataset": dataset, "side": int(side),
            "threshold": float(threshold), "epochs": int(epochs),
            "seed": int(seed)}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "info": info}, path)
    return info


def load_net(path):
    """The trained net at `path`, in eval mode.

    Raises:
        FileNotFoundError: if it has not been trained, naming the command.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no feature net at {path}; train it first with\n"
            "    python -m src.generative.features CONFIG")
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = _net()
    net.load_state_dict(saved["state_dict"])
    net.eval()
    return net


def embed(net, states, batch=1024):
    """(n, 64) embeddings of (n, D) +-1 states."""
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(states), batch):
            out.append(net.body(_images(states[start:start + batch])).numpy())
    return np.concatenate(out).astype(float)


def net_for(cfg):
    """The feature net for a config's image source, or FileNotFoundError."""
    from src.generative.data import IMAGE_CUTS
    d = cfg.data
    return load_net(feature_path(d.source, round(d.n_neurons ** 0.5),
                                 IMAGE_CUTS[d.source]))


def main(argv=None):
    from src.generative.config import ExperimentConfig
    from src.generative.data import IMAGE_CUTS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--force", action="store_true",
                        help="retrain even if a net is cached")
    args = parser.parse_args(argv)
    d = ExperimentConfig.from_yaml(args.config).data
    if d.source not in IMAGE_CUTS:
        print(f"{d.source}: no feature net needed (Hamming space)")
        return 0
    side, cut = round(d.n_neurons ** 0.5), IMAGE_CUTS[d.source]
    path = feature_path(d.source, side, cut)
    if os.path.isfile(path) and not args.force:
        print(f"{path} exists; --force to retrain")
        return 0
    info = train_net(d.source, side, cut, path, epochs=args.epochs)
    print(f"{path}: test accuracy {info['test_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
