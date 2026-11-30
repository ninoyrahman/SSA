import pytest
import numpy as np

from util_orbit_det import (
    gibbs,
    herrick_gibbs,
    lambert_battin,
    lambert_gauss,
    lambert_minimum_energy,
    lambert_universal,
)


def test_gibbs():
    """Example 7-3: Gibbs velocity from three position vectors (Vallado)."""
    r1 = (0.0, 0.0, 6378.137)
    r2 = (0.0, -4464.696, -5102.509)
    r3 = (0.0, 5740.323, 3189.068)
    mu_earth = 398600.4418  # km^3/s^2

    velocity = gibbs(r1, r2, r3, mu_earth)

    assert isinstance(velocity, np.ndarray)
    assert velocity[0] == pytest.approx(0.0, abs=1e-3)
    assert velocity[1] == pytest.approx(5.531148, abs=1e-3)
    assert velocity[2] == pytest.approx(-5.191806, abs=1e-3)


def test_herrick_gibbs():
    """Example 7-4: Herrick-Gibbs velocity from positions and times."""
    r1 = (3419.85564, 6019.82602, 2784.60022)
    r2 = (2935.91195, 6326.18324, 2660.59584)
    r3 = (2434.95202, 6597.38674, 2521.52311)
    mu_earth = 398600.4418  # km^3/s^2

    # The example gives t1 = 0, t2 = 76.48 s, and t3 = 153.04 s.
    jd1 = 0.0
    jd2 = jd1 + 76.48 / 86400
    jd3 = jd1 + 153.04 / 86400
    velocity = herrick_gibbs(r1, r2, r3, jd1, jd2, jd3, mu_earth)

    assert isinstance(velocity, np.ndarray)
    assert velocity[0] == pytest.approx(-6.441645, abs=1e-3)
    assert velocity[1] == pytest.approx(3.777634, abs=1e-3)
    assert velocity[2] == pytest.approx(-1.720587, abs=1e-3)


def _example_7_5_lambert_case():
    return ((15945.34, 0.0, 0.0),
            (12214.83899, 10249.46731, 0.0),
            76.0 * 60.0,
            398600.4418)


def _assert_velocity(actual, expected):
    assert isinstance(actual, np.ndarray)
    for component, reference in zip(actual, expected):
        assert component == pytest.approx(reference, abs=1e-2)


def test_lambert_minimum_energy():
    r0, r, _delta_t, mu = _example_7_5_lambert_case()
    _, _, _, _, v0, velocity = lambert_minimum_energy(r0, r, mu)
    print('v0 = ', v0)
    print('v = ', velocity)

    _assert_velocity(v0, (2.047409, 2.924003, 0.0))
    _assert_velocity(velocity, (-3.447919, 0.923867, 0.0))


def test_lambert_gauss():
    r0, r, delta_t, mu = _example_7_5_lambert_case()
    v0, velocity = lambert_gauss(r0, r, delta_t, 1, mu)
    print('v0 = ', v0)
    print('v = ', velocity)

    _assert_velocity(v0, (2.058925, 2.915956, 0.0))
    _assert_velocity(velocity, (-3.451569, 0.910301, 0.0))


def test_lambert_universal():
    r0, r, delta_t, mu = _example_7_5_lambert_case()
    v0, velocity = lambert_universal(r0, r, delta_t, 1, mu)
    print('v0 = ', v0)
    print('v = ', velocity)

    _assert_velocity(v0, (2.058913, 2.915965, 0.0))
    _assert_velocity(velocity, (-3.451565, 0.910315, 0.0))


def test_lambert_battin():
    r0, r, delta_t, mu = _example_7_5_lambert_case()
    v0, velocity = lambert_battin(r0, r, delta_t, 1, mu)
    print('v0 = ', v0)
    print('v = ', velocity)

    _assert_velocity(v0, (2.058913, 2.915965, 0.0))
    _assert_velocity(velocity, (-3.451565, 0.910315, 0.0))


if __name__ == "__main__":
    test_gibbs()
    test_herrick_gibbs()
    test_lambert_minimum_energy()
    test_lambert_gauss()
    test_lambert_universal()
    test_lambert_battin()
