"""Entanglement entropy of a matrix product state [Vidal 2003, Schollwöck 2011]."""

import numpy as np
import pytest
import quimb.tensor as qtn

from src.metrics.entropy import (bipartite_entropy_profile,
                                 entropy_from_schmidt, site_entropy_profile)


def test_product_state_has_zero_entropy():
    assert entropy_from_schmidt([1.0]) == pytest.approx(0.0)


def test_maximally_entangled_pair_has_entropy_log_two():
    s = np.array([1.0, 1.0]) / np.sqrt(2)
    assert entropy_from_schmidt(s) == pytest.approx(np.log(2))


def test_entropy_is_invariant_to_overall_normalisation():
    s = np.array([3.0, 4.0])
    assert entropy_from_schmidt(s) == pytest.approx(entropy_from_schmidt(s / 7))


def test_zero_schmidt_values_are_ignored():
    s = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
    assert entropy_from_schmidt(s) == pytest.approx(np.log(2))


def test_bipartite_profile_length_is_n_sites_minus_one():
    mps = qtn.MPS_rand_state(6, bond_dim=4)
    profile = bipartite_entropy_profile(mps)
    assert len(profile) == 5
    assert all(s >= -1e-12 for s in profile)


def test_product_mps_has_a_flat_zero_profile():
    mps = qtn.MPS_rand_state(6, bond_dim=1)
    np.testing.assert_allclose(bipartite_entropy_profile(mps), 0.0, atol=1e-10)


def test_site_profile_length_is_n_sites():
    mps = qtn.MPS_rand_state(6, bond_dim=4)
    assert len(site_entropy_profile(mps)) == 6


def test_quimb_profiles_are_converted_to_natural_log():
    """Pins the base-2 -> natural-log conversion in entropy.py.

    quimb's ``mps.entropy(i)`` returns entropy in BITS (base-2 log), not
    natural log: for a maximally entangled (Bell) pair it returns exactly
    ``1.0``, not ``np.log(2)``. ``bipartite_entropy_profile`` and
    ``site_entropy_profile`` must convert that raw quimb value with
    ``* np.log(2)`` to honour this project's natural-log convention.

    This test is the guard for that conversion line: omitting it (leaving
    quimb's raw ``1.0``) or inverting it (``/ np.log(2)`` -> ``1.4427...``)
    both leave every OTHER test in this file green, since the other checks
    only exercise shape/non-negativity or call ``entropy_from_schmidt``
    directly without going through quimb. Only ground-truth values on a
    known maximally-entangled state can catch a flipped or missing
    conversion.
    """
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mps = qtn.MatrixProductState.from_dense(psi, dims=[2, 2])

    bipartite = bipartite_entropy_profile(mps)
    assert bipartite == pytest.approx([np.log(2)])

    site = site_entropy_profile(mps)
    assert site == pytest.approx([np.log(2), np.log(2)])


def test_gram_spectrum_is_descending_and_matches_the_overlaps():
    from src.metrics.entropy import gram_spectrum
    from src.patterns import get_patterns

    patterns = get_patterns("random", n_patterns=8, n_neurons=64, seed=0)
    spectrum = gram_spectrum(patterns)
    assert spectrum.shape == (8,)
    np.testing.assert_array_equal(spectrum, np.sort(spectrum)[::-1])
    # trace of the Gram matrix over D is K, since every pattern is +-1
    assert spectrum.sum() == pytest.approx(8.0)


def test_projecting_the_dc_mode_removes_the_shared_background():
    """The diagnostic that separates "these are images" from "these differ".

    Mostly-background patterns share a constant component that dominates the
    spectrum. Removing the uniform mode must shrink the top eigenvalue sharply
    for such data, and barely move it for zero-mean data.
    """
    from src.metrics.entropy import gram_spectrum

    rng = np.random.default_rng(0)
    background = np.full((8, 256), -1.0)          # 90% paper, 10% random ink
    ink = rng.random((8, 256)) < 0.1
    background[ink] = 1.0
    raw, projected = gram_spectrum(background), gram_spectrum(background, True)
    assert raw[0] > 4 * projected[0], "the DC mode should dominate raw data"

    balanced = rng.choice([-1.0, 1.0], size=(8, 256))
    raw_b, projected_b = gram_spectrum(balanced), gram_spectrum(balanced, True)
    assert projected_b[0] == pytest.approx(raw_b[0], rel=0.2)
