"""A numerical fingerprint of a tensorized model, for the quimb migration.

The migration of src/tn onto quimb moves WHO computes the linear algebra. It
must not move any NUMBER. That is easy to say and hard to enforce: the
canonicalisation sweep, the truncation rule and the contraction all get
replaced, the unit tests for the old internals get deleted along with the
internals, and a silent change of the fifth decimal place in an entropy profile
would survive all of it.

So this module takes a fingerprint of the models as they behave TODAY --
energies, fields, bond dimensions, Schmidt spectra, entropy profiles -- and
tests/tn/test_quimb_equivalence.py asserts it never changes. The baseline is
generated once from the pre-migration code (python -m tests.tn.fingerprint) and
committed; from then on it is a fixed target that the implementation has to hit
whoever is doing the arithmetic underneath.

The configurations are chosen to cover what the migration touches rather than
to be exhaustive:

  * VARIANT A at D = 49 across the full cross product of ordering x beta x
    truncation policy, because ordering and beta are the two knobs whose
    interaction with canonicalisation is least obvious.
  * VARIANT A at D = 196, the geometry every real result in this repo uses,
    including beta = 2 where the dynamic range is largest.
  * VARIANT B at three interaction orders, because its train has a different
    shape (n sites of physical dimension D, not D sites of dimension 2) and
    quimb's boundary handling is the thing most likely to differ.

Each configuration contributes the quantities the two adapter classes expose,
because those are the public API the rest of the repo is written against.
"""

import zlib

import numpy as np

from src.energy.separation import Exponential, Polynomial
from src.energy.tensorized.energy_mps import EnergyMPS
from src.energy.tensorized.interaction_tt import InteractionTT
from src.patterns import get_patterns

# Where the committed baseline lives. Kept beside the test that reads it.
GOLDEN = "tests/tn/golden_tn_fingerprint.npz"

# Tolerances, per the migration plan. Spectra and bond dimensions are asserted
# exactly because a differing rank is a structural change, not a rounding one.
RTOL_VALUE = 1e-12        # energies, fields
RTOL_PROFILE = 1e-10      # entropy profiles, Schmidt spectra


def _seed_of(name):
    """A stable seed from a configuration name.

    crc32, not hash(): Python randomises string hashing per process unless
    PYTHONHASHSEED is set, so hash() would draw different probe states on every
    run and the baseline could never be reproduced.
    """
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def _states(n_neurons, seed, count=5):
    """Fixed probe states. Deterministic in (n_neurons, seed), never random."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(count, n_neurons))


def _pad(arrays, width):
    """Ragged per-bond spectra as one rectangular array, zero-padded."""
    out = np.zeros((len(arrays), width))
    for row, values in enumerate(arrays):
        values = np.asarray(values, dtype=float)
        out[row, :values.size] = values
    return out


def variant_a_cases():
    """(name, model factory) for every variant-A configuration fingerprinted."""
    cases = []
    small = get_patterns("mnist", n_patterns=8, n_neurons=49, seed=0)
    for ordering in ("row", "snake", "random"):
        for beta in (0.25, 0.5, 2.0):
            for policy, kwargs in (("exact", {}),
                                   ("chi4", {"bond_dim": 4}),
                                   ("delta1", {"delta": 1.0, "chi_max": 32})):
                name = f"A_d49_{ordering}_b{beta}_{policy}"
                cases.append((name, small, lambda p=small, o=ordering, b=beta,
                              k=kwargs: EnergyMPS(p, Exponential(beta=b),
                                                  ordering=o, ordering_seed=0,
                                                  **k)))
    # The geometry every real result uses, including the widest dynamic range.
    big = get_patterns("mnist", n_patterns=16, n_neurons=196, seed=0)
    for beta in (0.5, 2.0):
        for policy, kwargs in (("exact", {}),
                               ("chi4", {"bond_dim": 4}),
                               ("delta1", {"delta": 1.0, "chi_max": 32})):
            name = f"A_d196_row_b{beta}_{policy}"
            cases.append((name, big, lambda p=big, b=beta, k=kwargs:
                          EnergyMPS(p, Exponential(beta=b), ordering="row",
                                    **k)))
    return cases


def variant_b_cases():
    """(name, model factory) for every variant-B configuration fingerprinted."""
    patterns = get_patterns("random", n_patterns=5, n_neurons=12, seed=0)
    cases = []
    for order in (2, 3, 4):
        for policy, kwargs in (("exact", {}),
                               ("chi2", {"bond_dim": 2}),
                               ("delta", {"delta": 0.1, "chi_max": 32})):
            if order == 2 and policy == "delta":
                continue          # a single bond; the adaptive path adds nothing
            name = f"B_n{order}_{policy}"
            cases.append((name, patterns,
                          lambda p=patterns, n=order, k=kwargs:
                          InteractionTT(p, Polynomial(order=n), **k)))
    return cases


def fingerprint_model(name, model, patterns, is_variant_a):
    """Every number the adapter's public API exposes, as a dict of arrays."""
    n_neurons = patterns.shape[1]
    states = _states(n_neurons, seed=_seed_of(name))
    out = {}

    out[f"{name}/bond_dims"] = np.asarray(model.bond_dims(), dtype=float)
    out[f"{name}/n_params"] = np.asarray([model.num_parameters()], dtype=float)
    out[f"{name}/entropy"] = np.asarray(model.entropy(), dtype=float)
    out[f"{name}/site_entropy"] = np.asarray(model.site_entropy(), dtype=float)

    width = max((len(s) for s in model.exact_singular_values), default=1)
    out[f"{name}/exact_spectra"] = _pad(model.exact_singular_values, width)
    width = max((len(s) for s in model.singular_values), default=1)
    out[f"{name}/spectra"] = _pad(model.singular_values, width)

    out[f"{name}/energy"] = np.asarray([model.energy(s) for s in states])
    out[f"{name}/field"] = np.asarray([model.field(s) for s in states[:2]])

    if is_variant_a:
        # The log-domain accessors are the part quimb cannot provide, so they
        # are the part most in need of a fixed target.
        signs, logs = zip(*(model.log_partition(s) for s in states))
        out[f"{name}/log_partition_sign"] = np.asarray(signs, dtype=float)
        out[f"{name}/log_partition"] = np.asarray(logs, dtype=float)
        out[f"{name}/delta_log_energy"] = np.asarray(
            [[model.delta_log_energy(s, i) for i in range(n_neurons)]
             for s in states[:2]])
        swept, changed = model.local_sweep(states[0])
        out[f"{name}/local_sweep"] = np.asarray(swept, dtype=float)
        out[f"{name}/local_sweep_changed"] = np.asarray([changed], dtype=float)
        out[f"{name}/permutation"] = np.asarray(model.permutation, dtype=float)
    else:
        out[f"{name}/gradient"] = np.asarray(
            [model.gradient(s) for s in states[:2]])
    return out


def collect():
    """The whole fingerprint, as one flat dict of named arrays."""
    out = {}
    for name, patterns, build in variant_a_cases():
        out.update(fingerprint_model(name, build(), patterns, True))
    for name, patterns, build in variant_b_cases():
        out.update(fingerprint_model(name, build(), patterns, False))
    return out


def main():
    """Regenerate the committed baseline.

    Run this ONLY from a tree whose numbers you believe -- it overwrites the
    target the migration is measured against. Regenerating it to make a failing
    test pass would defeat the entire purpose of the file.
    """
    data = collect()
    np.savez_compressed(GOLDEN, **data)
    total = sum(v.size for v in data.values())
    print(f"wrote {GOLDEN}: {len(data)} arrays, {total:,} values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
