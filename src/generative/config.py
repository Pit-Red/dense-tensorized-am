"""The generation experiment: one schema, built for this purpose only.

A config is the experiment's identity -- data, model, descent, generation
settings -- plus a grid of (beta, K, chi_max, cutoff, seed) points. The hash
covers everything but the grid, so widening the grid resumes the same
experiment; every grid point is one row of the store.
"""

import dataclasses
import hashlib
import itertools
import json
import os
import re
from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional

import yaml

from src.patterns.bars_stripes import n_bars_stripes
from src.patterns.mnist import SPLITS
from src.tn.neuron_mps import ORDERINGS

SOURCES = ("mnist", "fashion_mnist", "synthetic", "bars_stripes")
MODEL_TYPES = ("energy_mps", "dense_am")
STATES = ("binary", "circle")      # +-1 spins, or grey pixels (circle energy)
STARTS = ("binary", "uniform")     # +-1 coin flips, or uniform on [-1, 1]
# Where the held-out set comes from: heldout_split, or the train digits the
# stored draw left over (src.generative.data.load_group).
HELDOUT = ("split", "train_rest")
# Which K of a 2K balanced train draw are stored: the first (every experiment
# so far) or the disjoint second half, for the disjoint-training-set test
# (src.generative.disjoint).
SUBSETS = ("first", "second")

# Fields added after experiments were recorded. compute_hash leaves each out
# while it holds this default, so configs written before them keep their
# hash and resume as the same experiment.
LATER_FIELDS = {("data", "grey"): False, ("model", "states"): "binary",
                ("generation", "starts"): "binary",
                ("generation", "memory_tol"): 0.0,
                ("model", "weight_alpha"): 0.0,
                ("data", "heldout"): "split",
                ("generation", "precision_recall"): False,
                ("data", "subset"): "first"}


def _fail(field_name, message):
    raise ValueError(f"{field_name}: {message}")


@dataclass
class DataConfig:
    # mnist | fashion_mnist | synthetic (tests) | bars_stripes (the
    # sqrt(n_neurons)-sided grid, src.patterns.bars_stripes)
    source: str = "mnist"
    n_neurons: int = 196
    train_split: str = "train"     # images: the stored patterns
    heldout_split: str = "test"    # images: held-out and readout sets
    heldout: str = "split"         # split | train_rest (held-out set only)
    n_clusters: int = 3            # synthetic only
    concentration: float = 2.0     # synthetic only
    grey: bool = False             # images only: keep the greyscale in [-1, 1]
    subset: str = "first"          # images only: first | second K of a 2K draw

    def __post_init__(self):
        if self.source not in SOURCES:
            _fail("data.source", f"must be one of {list(SOURCES)}, got "
                  f"{self.source!r}")
        if int(self.n_neurons) < 2:
            _fail("data.n_neurons", f"must be >= 2, got {self.n_neurons}")
        for name in ("train_split", "heldout_split"):
            if getattr(self, name) not in SPLITS:
                _fail(f"data.{name}", f"must be one of {list(SPLITS)}")
        if int(self.n_clusters) < 1:
            _fail("data.n_clusters", "must be >= 1")
        if float(self.concentration) < 0:
            _fail("data.concentration", "must be >= 0")
        if self.heldout not in HELDOUT:
            _fail("data.heldout", f"must be one of {list(HELDOUT)}, got "
                  f"{self.heldout!r}")
        if self.subset not in SUBSETS:
            _fail("data.subset", f"must be one of {list(SUBSETS)}, got "
                  f"{self.subset!r}")
        if self.subset == "second" and self.heldout == "train_rest":
            _fail("data.subset", "second is the draw train_rest holds out; "
                  "use heldout: split")
        if not isinstance(self.grey, bool):
            _fail("data.grey", f"must be true or false, got {self.grey!r}")
        self.n_neurons = int(self.n_neurons)


@dataclass
class ModelConfig:
    type: str = "energy_mps"       # energy_mps | dense_am
    ordering: str = "snake"
    ordering_seed: int = 0
    n_sweeps: int = 8              # variational refinement sweeps
    batch_size: Optional[int] = None
    construction_seed: int = 0
    states: str = "binary"         # binary | circle
    weight_alpha: float = 0.0      # pattern weights rho^-alpha; 0 = off

    def __post_init__(self):
        if self.states not in STATES:
            _fail("model.states", f"must be one of {list(STATES)}, got "
                  f"{self.states!r}")
        if self.type not in MODEL_TYPES:
            _fail("model.type", f"must be one of {list(MODEL_TYPES)}, got "
                  f"{self.type!r}")
        if self.ordering not in ORDERINGS:
            _fail("model.ordering", f"must be one of {list(ORDERINGS)}")
        if int(self.n_sweeps) < 1:
            _fail("model.n_sweeps", "must be >= 1")
        if self.batch_size is not None and int(self.batch_size) < 1:
            _fail("model.batch_size", "must be >= 1 or null")
        self.weight_alpha = float(self.weight_alpha)
        if not self.weight_alpha >= 0.0:
            _fail("model.weight_alpha", "must be >= 0 (0 turns weights off)")


@dataclass
class DescentConfig:
    max_sweeps: int = 30

    def __post_init__(self):
        if int(self.max_sweeps) < 1:
            _fail("descent.max_sweeps", "must be >= 1")


@dataclass
class GenerationConfig:
    n_samples: int = 100
    readout_size: int = 2000
    readout_k: int = 10
    tau: float = 0.02
    cluster_k_max: int = 20
    starts: str = "binary"         # binary | uniform (circle only)
    memory_tol: float = 0.0        # a minimum this close to a digit is a memory
    precision_recall: bool = False  # [Kynkäänniemi et al. 2019] P&R; images need a feature net

    def __post_init__(self):
        if self.starts not in STARTS:
            _fail("generation.starts", f"must be one of {list(STARTS)}, got "
                  f"{self.starts!r}")
        self.memory_tol = float(self.memory_tol)
        if not 0.0 <= self.memory_tol <= 1.0:
            _fail("generation.memory_tol", "must be in [0, 1]")
        if int(self.n_samples) < 1:
            _fail("generation.n_samples", "must be >= 1")
        if not 1 <= int(self.readout_k) <= int(self.readout_size):
            _fail("generation.readout_k",
                  f"must be in [1, readout_size={self.readout_size}]")
        if not 0.0 <= float(self.tau) <= 1.0:
            _fail("generation.tau", "must be in [0, 1]")
        if int(self.cluster_k_max) < 2:
            _fail("generation.cluster_k_max", "must be >= 2")


@dataclass
class GridConfig:
    betas: List[float] = field(default_factory=list)
    n_patterns: List[int] = field(default_factory=list)
    chi_maxs: List[Optional[int]] = field(default_factory=list)
    cutoffs: List[Optional[float]] = field(default_factory=list)
    seeds: List[int] = field(default_factory=list)
    # chi as a fraction of K, instead of chi_maxs: each point's chi_max is
    # chi_for(f, K). The grid is outside the hash, so either form of the
    # same experiment resumes the same rows.
    chi_fractions: List[float] = field(default_factory=list)
    # bars_stripes only, instead of n_patterns: K as a share of the grid's
    # 2^(n+1) - 2 valid patterns (ExperimentConfig.ks).
    pattern_fractions: List[float] = field(default_factory=list)
    # Seeds whose MPS points save a checkpoint (the train itself, up to
    # ~0.5 GB at K = 1024, chi = 307); None saves every one. Storage only, so
    # outside the hash like the rest of the grid.
    checkpoint_seeds: Optional[List[int]] = None

    def __post_init__(self):
        if self.chi_fractions and self.chi_maxs:
            _fail("grid.chi_fractions", "give chi_maxs or chi_fractions, "
                  "not both")
        self.chi_fractions = [float(f) for f in self.chi_fractions]
        if any(not 0.0 < f <= 1.0 for f in self.chi_fractions):
            _fail("grid.chi_fractions", "entries must be in (0, 1]")
        if self.pattern_fractions and self.n_patterns:
            _fail("grid.pattern_fractions", "give n_patterns or "
                  "pattern_fractions, not both")
        self.pattern_fractions = [float(f) for f in self.pattern_fractions]
        if any(not 0.0 < f <= 1.0 for f in self.pattern_fractions):
            _fail("grid.pattern_fractions", "entries must be in (0, 1]")
        required = ["betas", "cutoffs", "seeds"]
        if not self.pattern_fractions:
            required.append("n_patterns")
        if not self.chi_fractions:
            required.append("chi_maxs")
        for name in required:
            if not getattr(self, name):
                _fail(f"grid.{name}", "must list at least one value")
        self.betas = [float(b) for b in self.betas]
        if any(b <= 0 for b in self.betas):
            _fail("grid.betas", "entries must be > 0")
        self.n_patterns = [int(k) for k in self.n_patterns]
        if any(k < 1 for k in self.n_patterns):
            _fail("grid.n_patterns", "entries must be >= 1")
        self.chi_maxs = [None if c is None else int(c) for c in self.chi_maxs]
        if any(c is not None and c < 1 for c in self.chi_maxs):
            _fail("grid.chi_maxs", "entries must be >= 1 or null")
        self.cutoffs = [None if c is None else float(c) for c in self.cutoffs]
        if any(c is not None and c < 0 for c in self.cutoffs):
            _fail("grid.cutoffs", "entries must be >= 0 or null")
        self.seeds = [int(s) for s in self.seeds]
        if self.checkpoint_seeds is not None:
            self.checkpoint_seeds = [int(s) for s in self.checkpoint_seeds]
            if not set(self.checkpoint_seeds) <= set(self.seeds):
                _fail("grid.checkpoint_seeds", "entries must be grid seeds")


MIN_CHI = 2


def chi_for(fraction, n_patterns):
    """chi_max for chi/K = fraction: round(fraction * K), at least MIN_CHI."""
    return max(MIN_CHI, int(round(float(fraction) * int(n_patterns))))


class Point(NamedTuple):
    """One grid point: one model, one row of the store."""
    beta: float
    n_patterns: int
    chi_max: Optional[int]
    cutoff: Optional[float]
    seed: int

    def key(self):
        """A filename-safe identifier."""
        chi = "none" if self.chi_max is None else str(self.chi_max)
        cut = "none" if self.cutoff is None else f"{self.cutoff:g}"
        return (f"beta{self.beta:g}_K{self.n_patterns}_chi{chi}_cut{cut}"
                f"_seed{self.seed}")

    @classmethod
    def from_key(cls, key):
        """The Point a key() names -- e.g. read back from an artifact name.

        Raises:
            ValueError: if the string is not a point key.
        """
        match = _KEY.match(key)
        if not match:
            raise ValueError(f"not a point key: {key!r}")
        beta, k, chi, cut, seed = match.groups()
        return cls(float(beta), int(k), None if chi == "none" else int(chi),
                   None if cut == "none" else float(cut), int(seed))


_KEY = re.compile(r"^beta([^_]+)_K(\d+)_chi(none|\d+)_cut(none|[^_]+)"
                  r"_seed(-?\d+)$")


SECTIONS = {"data": DataConfig, "model": ModelConfig,
            "descent": DescentConfig, "generation": GenerationConfig,
            "grid": GridConfig}


@dataclass
class ExperimentConfig:
    name: str
    data: DataConfig
    model: ModelConfig
    descent: DescentConfig
    generation: GenerationConfig
    grid: GridConfig

    def __post_init__(self):
        if self.model.type == "dense_am":
            if self.grid.chi_fractions:
                _fail("grid.chi_fractions", "dense_am has no bond dimension")
            if self.grid.chi_maxs != [None] or self.grid.cutoffs != [None]:
                _fail("grid", "dense_am has no bond dimension: chi_maxs and "
                      "cutoffs must both be [null]")
        elif any(c is None for c in self.grid.chi_maxs):
            _fail("grid.chi_maxs", "energy_mps needs an integer chi_max")
        if self.model.ordering in ("snake", "snake_column", "hilbert"):
            side = int(round(self.data.n_neurons ** 0.5))
            if side * side != self.data.n_neurons:
                _fail("model.ordering", f"{self.model.ordering} needs a "
                      f"square image; n_neurons={self.data.n_neurons}")
        circle = self.model.states == "circle"
        if self.model.weight_alpha and (circle or self.data.grey):
            _fail("model.weight_alpha", "pattern weights need +-1 memories "
                  "(model.states: binary, data.grey: false)")
        if self.data.grey and not circle:
            _fail("data.grey", "grey memories need model.states: circle")
        if self.data.heldout != "split" and self.data.source == "synthetic":
            _fail("data.heldout", "the synthetic source draws its held-out "
                  "set itself; train_rest is for image sources")
        if self.data.grey and self.data.source == "synthetic":
            _fail("data.grey", "the synthetic source is +-1 by construction")
        if not isinstance(self.generation.precision_recall, bool):
            _fail("generation.precision_recall", "must be true or false")
        if self.generation.precision_recall and circle:
            _fail("generation.precision_recall", "the feature net and the "
                  "Hamming space both need +-1 states (model.states: binary)")
        if self.generation.starts == "uniform" and not circle:
            _fail("generation.starts", "uniform starts need model.states: "
                  "circle")
        if self.data.source == "bars_stripes":
            self._check_bars_stripes()
        elif self.grid.pattern_fractions:
            _fail("grid.pattern_fractions", "a share of the valid patterns "
                  "needs data.source: bars_stripes")

    def _check_bars_stripes(self):
        side = int(round(self.data.n_neurons ** 0.5))
        if side * side != self.data.n_neurons:
            _fail("data.n_neurons", "bars_stripes needs a square grid, got "
                  f"n_neurons={self.data.n_neurons}")
        total = n_bars_stripes(side)
        if self.grid.n_patterns and max(self.grid.n_patterns) > total:
            _fail("grid.n_patterns", f"a {side} x {side} grid has {total} "
                  f"valid patterns; got K={max(self.grid.n_patterns)}")
        # The read-out reference is the whole dataset (src.generative.data).
        if self.generation.readout_k > total:
            _fail("generation.readout_k", f"must be <= the {total} valid "
                  f"patterns of a {side} x {side} grid")
        for name in ("grey", "heldout"):
            if getattr(self.data, name) != getattr(DataConfig, name):
                _fail(f"data.{name}", "bars_stripes is +-1 and has no "
                      "held-out set")

    def ks(self):
        """The grid's K values: n_patterns, or pattern_fractions of the
        2^(n+1) - 2 bars-and-stripes patterns (at least 1; duplicates from
        rounding dropped, order kept)."""
        g = self.grid
        if not g.pattern_fractions:
            return list(g.n_patterns)
        total = n_bars_stripes(round(self.data.n_neurons ** 0.5))
        ks = [max(1, int(round(f * total))) for f in g.pattern_fractions]
        return list(dict.fromkeys(ks))

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        unknown = set(d) - {"name", *SECTIONS}
        if unknown:
            _fail("config", f"unknown key(s) {sorted(unknown)}")
        if "name" not in d:
            _fail("name", "is required")
        sections = {}
        for name, section_cls in SECTIONS.items():
            values = dict(d.get(name) or {})
            known = {f.name for f in dataclasses.fields(section_cls)}
            extra = set(values) - known
            if extra:
                _fail(name, f"unknown key(s) {sorted(extra)}")
            sections[name] = section_cls(**values)
        return cls(name=str(d["name"]), **sections)

    @classmethod
    def from_yaml(cls, path):
        with open(path) as handle:
            return cls.from_dict(yaml.safe_load(handle))

    def to_dict(self):
        return {"name": self.name,
                **{name: dataclasses.asdict(getattr(self, name))
                   for name in SECTIONS}}

    def compute_hash(self):
        """sha256 of the config except the grid and default LATER_FIELDS."""
        identity = self.to_dict()
        identity.pop("grid")
        # .get: a config object built before a field existed (an old
        # notebook kernel under autoreload) lacks the key; at its default
        # either way, so it hashes the same.
        for (section, key), default in LATER_FIELDS.items():
            if identity[section].get(key, default) == default:
                identity[section].pop(key, None)
        canonical = json.dumps(identity, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def artifact_path(self, point, results_dir):
        """Where a point's .npz lives: results_dir/name/hash[:12]/key.npz.

        The hash prefix keeps two configs that share a name (a recalibrated
        pilot, say) from overwriting each other's artifacts.
        """
        return os.path.join(results_dir, self.name, self.compute_hash()[:12],
                            point.key() + ".npz")

    def saves_checkpoint(self, point):
        """Whether this point's MPS train is saved (grid.checkpoint_seeds)."""
        seeds = self.grid.checkpoint_seeds
        return seeds is None or point.seed in seeds

    def points(self):
        g = self.grid
        if g.chi_fractions:
            return [Point(b, k, chi_for(f, k), x, s)
                    for b, k, s, f, x in itertools.product(
                        g.betas, self.ks(), g.seeds, g.chi_fractions,
                        g.cutoffs)]
        return [Point(b, k, c, x, s) for b, k, s, c, x in itertools.product(
            g.betas, self.ks(), g.seeds, g.chi_maxs, g.cutoffs)]

    def groups(self):
        """(beta, K, seed) -> [(chi_max, cutoff), ...], in grid order."""
        out = {}
        for p in self.points():
            out.setdefault((p.beta, p.n_patterns, p.seed), []).append(
                (p.chi_max, p.cutoff))
        return out
