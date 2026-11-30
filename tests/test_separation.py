"""Separation functions F and their derivatives f = F'."""

import numpy as np
import pytest

from src.energy.separation import Exponential, Polynomial, get_separation


def test_polynomial_F_and_f():
    sep = Polynomial(order=3)
    a = np.array([-2.0, 0.5, 2.0])
    np.testing.assert_allclose(sep.F(a), a ** 3)
    np.testing.assert_allclose(sep.f(a), 3 * a ** 2)


def test_polynomial_f_is_the_numerical_derivative_of_F():
    sep = Polynomial(order=4)
    a = np.array([-1.3, 0.7, 2.1])
    h = 1e-6
    numerical = (sep.F(a + h) - sep.F(a - h)) / (2 * h)
    np.testing.assert_allclose(sep.f(a), numerical, rtol=1e-5)


def test_rectified_polynomial_is_zero_below_zero():
    sep = Polynomial(order=3, rectified=True)
    a = np.array([-2.0, 0.0, 2.0])
    np.testing.assert_allclose(sep.F(a), [0.0, 0.0, 8.0])
    np.testing.assert_allclose(sep.f(a), [0.0, 0.0, 12.0])


@pytest.mark.parametrize("order", [1, 2, 3])
def test_rectified_f_is_the_numerical_derivative_of_F(order):
    """The rectified branch must differentiate correctly too, not just the
    plain polynomial — order 1 is where 0 ** 0 would silently lie."""
    sep = Polynomial(order=order, rectified=True)
    a = np.array([-2.0, -0.7, 0.4, 1.9])   # away from the kink at a = 0
    h = 1e-6
    numerical = (sep.F(a + h) - sep.F(a - h)) / (2 * h)
    np.testing.assert_allclose(sep.f(a), numerical, atol=1e-6)


def test_exponential_F_and_f():
    sep = Exponential(beta=0.5)
    a = np.array([-1.0, 0.0, 2.0])
    np.testing.assert_allclose(sep.F(a), np.exp(0.5 * a) / 0.5)
    np.testing.assert_allclose(sep.f(a), np.exp(0.5 * a))


def test_exponential_sum_F_matches_the_naive_sum(denseam_prototype):
    """The stable sum must agree with the direct one where both are finite."""
    sep = Exponential(beta=denseam_prototype.BETA)
    overlaps = np.array([3.0, -7.0, 25.0])
    naive = float(np.sum(np.exp(denseam_prototype.BETA * overlaps)
                         / denseam_prototype.BETA))
    assert sep.sum_F(overlaps) == pytest.approx(naive, rel=1e-9)


def test_exponential_sum_F_returns_inf_when_unrepresentable():
    """exp(beta * max) can exceed float64; the honest answer is inf, not a
    saturated finite value that would compare equal to other overflows."""
    sep = Exponential(beta=1.0)
    assert np.isinf(sep.sum_F(np.array([900.0, 899.0])))


def test_registry_returns_the_right_types():
    assert isinstance(get_separation("polynomial", order=2), Polynomial)
    assert isinstance(get_separation("exponential", beta=1.0), Exponential)


def test_registry_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown separation"):
        get_separation("sigmoid")


def test_log_sum_exp_is_reserved_not_implemented():
    with pytest.raises(NotImplementedError, match="Ramsauer"):
        get_separation("log_sum_exp")
