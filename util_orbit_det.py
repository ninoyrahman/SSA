import math
import numpy as np

from util import kepler_universal
EARTH_RADIUS_KM = 6378.137
H_200 = 200 # km

class object():

    def __init__(self, a=EARTH_RADIUS_KM+H_200, e=0.0, i=0.0, raan=0.0, argw=0.0, nu=0.0):
        self.set_param(a, e, i, raan, argw, nu)
        return

    def set_param(self, a=EARTH_RADIUS_KM+H_200, e=0.0, i=0.0, raan=0.0, argw=0.0, nu=0.0):
        self.a = a
        self.e = e
        self.i = i
        self.raan = raan
        self.argw = argw
        self.nu = nu
        self.p = self.a*(1-self.e**2)
        return

    def get_param(self):
        return self.a, self.e, self.i, self.raan, self.argw, self.nu


def _dot(a, b):
    return float(np.dot(a, b))


def _cross(a, b):
    return np.cross(a, b)


def _magnitude(vector):
    return float(np.linalg.norm(vector))


def gibbs(r1, r2, r3, mu):
    """Determine the velocity at ``r2`` from three inertial positions.

    Implements Gibbs' method (Algorithm 54). Position units must be
    consistent with ``mu``, whose units are distance**3 / time**2. Returns
    the inertial velocity vector in matching distance/time units.

    The three position vectors must be nonzero, non-collinear, and coplanar.
    """
    try:
        positions = np.stack([np.asarray(r, dtype=float) for r in [r1, r2, r3]])
        mu = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError("r1, r2, r3 must be 3-vectors and mu must be numeric") from exc
    if (any(r.shape != (3,) for r in positions)
            or not all(np.all(np.isfinite(r)) for r in positions)
            or not math.isfinite(mu) or mu <= 0):
        raise ValueError("r1, r2, r3 must be finite 3-vectors and mu must be finite and positive")

    r1, r2, r3 = positions
    m1, m2, m3 = (_magnitude(r) for r in positions)
    if min(m1, m2, m3) == 0:
        raise ValueError("position vectors must be nonzero")

    z12 = _cross(r1, r2)
    z23 = _cross(r2, r3)
    z31 = _cross(r3, r1)
    n = m1 * z23 + m2 * z31 + m3 * z12
    d = z12 + z23 + z31
    s = (m2 - m3) * r1 + (m3 - m1) * r2 + (m1 - m2) * r3

    nmag, dmag = _magnitude(n), _magnitude(d)
    if nmag == 0 or dmag == 0:
        raise ValueError("Gibbs method is undefined for collinear position vectors")

    # The standard Gibbs solution assumes the observations lie in one plane.
    plane_error = abs(_dot(r3, z12)) / (m3 * _magnitude(z12)) if _magnitude(z12) else math.inf
    if plane_error > 1e-3:
        raise ValueError("position vectors must be coplanar")

    lg = math.sqrt(mu / (nmag * dmag))
    b = _cross(d, r2)
    return lg * b / m2 + lg * s


def herrick_gibbs(r1, r2, r3, jd1, jd2, jd3, mu):
    """Determine the velocity at ``r2`` using Herrick-Gibbs (Algorithm 55).

    ``jd1``, ``jd2``, and ``jd3`` are increasing Julian dates. Their
    differences are converted from days to seconds, so ``mu`` must use
    distance**3 / second**2 and the returned velocity uses distance/second.
    All position vectors must use the same distance unit.
    """
    try:
        positions = np.stack([np.asarray(r, dtype=float) for r in [r1, r2, r3]])
        jd1, jd2, jd3, mu = map(float, [jd1, jd2, jd3, mu])
    except (TypeError, ValueError) as exc:
        raise ValueError("positions, Julian dates, and mu must be numeric") from exc
    if (any(r.shape != (3,) for r in positions)
            or not all(np.all(np.isfinite(r)) for r in positions)
            or not all(math.isfinite(x) for x in [jd1, jd2, jd3, mu])
            or mu <= 0):
        raise ValueError("positions must be finite 3-vectors; dates and mu must be finite, with mu positive")
    if not jd1 < jd2 < jd3:
        raise ValueError("Julian dates must be strictly increasing")

    r1, r2, r3 = positions
    m1, m2, m3 = (_magnitude(r) for r in positions)
    if min(m1, m2, m3) == 0:
        raise ValueError("position vectors must be nonzero")

    seconds_per_day = 86400.0
    dt21 = (jd2 - jd1) * seconds_per_day
    dt32 = (jd3 - jd2) * seconds_per_day
    dt31 = (jd3 - jd1) * seconds_per_day
    c1 = -dt32 * (1 / (dt21 * dt31) + mu / (12 * m1**3))
    c2 = (dt32 - dt21) * (1 / (dt21 * dt32) + mu / (12 * m2**3))
    c3 = dt21 * (1 / (dt32 * dt31) + mu / (12 * m3**3))
    return c1 * r1 + c2 * r2 + c3 * r3


def lambert_minimum_energy(r0, r, mu, *, long_way=False):
    """Calculate the minimum-energy Lambert transfer between two positions.

    Implements Algorithm 56. Returns ``(a_min, e_min, t_min,
    t_min_absolute, v0, v)``: minimum-energy semimajor axis, eccentricity,
    transfer time on that ellipse, the absolute minimum transfer time, and
    the departure and arrival velocity vectors. Position and ``mu`` units
    must be consistent; time and velocity use the corresponding units.

    By default, computes the short-way transfer. Set ``long_way=True`` for
    the long-way branch. Collinear position vectors are rejected because
    the departure-velocity expression is singular for them.
    """
    try:
        r0, r = np.asarray(r0, dtype=float), np.asarray(r, dtype=float)
        mu = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError("r0 and r must be 3-vectors and mu must be numeric") from exc
    if (r0.shape != (3,) or r.shape != (3,)
            or not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r))
            or not math.isfinite(mu)
            or mu <= 0):
        raise ValueError("r0 and r must be finite 3-vectors and mu must be finite and positive")

    r0mag, rmag = _magnitude(r0), _magnitude(r)
    if r0mag == 0 or rmag == 0:
        raise ValueError("position vectors must be nonzero")
    cosine = max(-1.0, min(1.0, _dot(r0, r) / (r0mag * rmag)))
    delta_nu = math.acos(cosine)
    sine = math.sin(delta_nu)
    if abs(sine) <= 1e-12:
        raise ValueError("Lambert transfer is undefined for collinear position vectors")
    if long_way:
        delta_nu = 2 * math.pi - delta_nu
        sine = -sine

    chord = math.sqrt(max(0.0, r0mag**2 + rmag**2
                          - 2 * r0mag * rmag * cosine))
    if chord == 0:
        raise ValueError("initial and final positions must be distinct")
    semiperimeter = (r0mag + rmag + chord) / 2
    a_min = semiperimeter / 2
    p_min = r0mag * rmag / chord * (1 - cosine)
    e_min = math.sqrt(max(0.0, 1 - 2 * p_min / semiperimeter))

    beta = 2 * math.asin(math.sqrt(max(0.0, min(1.0,
                                                 (semiperimeter - chord) / semiperimeter))))
    beta_minus_sine = beta - math.sin(beta)
    time_scale = math.sqrt(a_min**3 / mu)
    t_min = time_scale * (math.pi + beta_minus_sine
                           if long_way else math.pi - beta_minus_sine)
    t_min_absolute = (2 / 3) / math.sqrt(mu) * (
        semiperimeter**1.5 - (semiperimeter - chord)**1.5
    )

    factor = math.sqrt(mu * p_min) / (r0mag * rmag * sine)
    one_minus_cosine = 1 - cosine
    f = 1 - rmag / p_min * one_minus_cosine
    gdot = 1 - r0mag / p_min * one_minus_cosine
    v0 = factor * (r - f * r0)
    v = factor * (gdot * r - r0)
    return a_min, e_min, t_min, t_min_absolute, v0, v


def lambert_gauss(r0, r, delta_t, tm, mu, *, tolerance=1e-10,
                  max_iterations=1000):
    """Solve Lambert's problem with Gauss' method (Algorithm 57).

    Args:
        r0, r: Initial and final position 3-vectors.
        delta_t: Positive transfer time, in units consistent with ``mu``.
        tm: Transfer branch, ``+1`` for short-way or ``-1`` for long-way.
        mu: Gravitational parameter (distance**3 / time**2).
        tolerance: Absolute convergence tolerance for the iteration on ``y``.
        max_iterations: Maximum number of ``y`` iterations.

    Returns:
        ``(v0, v)``: Initial and final velocity vectors in distance/time units.
    """
    try:
        r0, r = np.asarray(r0, dtype=float), np.asarray(r, dtype=float)
        delta_t, mu, tm = float(delta_t), float(mu), float(tm)
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("r0 and r must be 3-vectors and scalar arguments numeric") from exc
    if (r0.shape != (3,) or r.shape != (3,)
            or not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r))
            or not all(math.isfinite(x) for x in (delta_t, mu, tm, tolerance))
            or delta_t <= 0 or mu <= 0 or tolerance <= 0
            or tm not in (-1, 1) or max_iterations < 1):
        raise ValueError("vectors and scalars must be finite; delta_t, mu, tolerance must be positive, tm must be +/-1, and max_iterations at least 1")

    r0mag, rmag = _magnitude(r0), _magnitude(r)
    if r0mag == 0 or rmag == 0:
        raise ValueError("position vectors must be nonzero")
    cosine = _dot(r0, r) / (r0mag * rmag)
    sine_magnitude = math.sqrt(1 - cosine**2)
    if sine_magnitude <= 1e-12:
        raise ValueError("Gauss Lambert method is undefined for collinear position vectors")
    sine = tm * sine_magnitude
    cos_half = tm * math.sqrt((1 + cosine) / 2)

    # l uses cos^2(Delta-nu/2), while m retains the sign for the selected
    # short-way or long-way transfer branch.
    l_value = (r0mag + rmag) / (4 * math.sqrt(r0mag * rmag) * cos_half) - 0.5
    m_value = mu * delta_t**2 / (2 * math.sqrt(r0mag * rmag) * cos_half)**3

    y = 1.0
    for _ in range(max_iterations):
        x1 = m_value / y**2 - l_value
        # x2 = 4/3 * (1 + 6*x1/5 + 6*8*x1^2/(5*7) + ...).
        series = 1.0
        term = 6 * x1 / 5
        series += term
        for n in range(1, 10000):
            term *= ((2 * n + 6) / (2 * n + 5)) * x1
            series += term
            if abs(term) <= tolerance * max(1.0, abs(series)):
                break
        else:
            raise RuntimeError("Gauss Lambert power series did not converge")
        x2 = (4 / 3) * series
        y_next = 1 + x2 * (l_value + x1)
        if not math.isfinite(y_next) or y_next <= 0:
            raise RuntimeError("Gauss Lambert iteration produced an invalid y")
        if abs(y_next - y) <= tolerance:
            y = y_next
            break
        y = y_next
    else:
        raise RuntimeError("Gauss Lambert iteration did not converge")

    x1 = m_value / y**2 - l_value
    eccentric_argument = 1 - 2 * x1
    if -1 <= eccentric_argument <= 1:
        half_delta_e = math.acos(eccentric_argument)
        cos_half_anomaly = math.cos(half_delta_e)
    elif eccentric_argument > 1:
        half_delta_h = math.acosh(eccentric_argument)
        cos_half_anomaly = math.cosh(half_delta_h)
    else:
        raise RuntimeError("Gauss Lambert solution is outside elliptic and hyperbolic domains")

    p = (r0mag * rmag * (1 - cosine)
         / (r0mag + rmag - 2 * math.sqrt(r0mag * rmag)
            * cos_half * cos_half_anomaly))
    if not math.isfinite(p) or p <= 0:
        raise RuntimeError("Gauss Lambert solution produced an invalid semilatus rectum")
    f = 1 - rmag / p * (1 - cosine)
    g = r0mag * rmag * sine / math.sqrt(mu * p)
    fdot = (math.sqrt(mu / p) * math.tan(math.acos(cosine) * tm / 2)
            * ((1 - cosine) / p - 1 / rmag - 1 / r0mag))
    gdot = 1 - r0mag / p * (1 - cosine)
    if abs(g) <= 1e-14:
        raise RuntimeError("Gauss Lambert solution has a singular Lagrange g coefficient")
    v0 = (r - f * r0) / g
    v = (gdot * r - r0) / g
    return np.stack([v0, v])


def _stumpff_c2_c3(psi):
    """Return the Stumpff functions C2 and C3 for universal Lambert."""
    if psi > 1e-6:
        root = math.sqrt(psi)
        return np.array([(1 - math.cos(root)) / psi,
                         (root - math.sin(root)) / root**3])
    if psi < -1e-6:
        root = math.sqrt(-psi)
        return np.array([(1 - math.cosh(root)) / psi,
                         (math.sinh(root) - root) / root**3])
    return np.array([0.5, 1 / 6])


def lambert_universal(r0, r, delta_t, tm, mu, *, tolerance=1e-6,
                      max_iterations=1000):
    """Solve Lambert's problem with universal variables (Algorithm 58).

    ``tm`` is ``+1`` for the short-way transfer or ``-1`` for the long-way
    transfer. Returns ``(v0, v)``, the departure and arrival velocity vectors.
    Position, time, and ``mu`` units must be consistent. The iteration stops
    when its transfer-time error is below ``tolerance``.
    """
    try:
        r0, r = np.asarray(r0, dtype=float), np.asarray(r, dtype=float)
        delta_t, tm, mu = float(delta_t), float(tm), float(mu)
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("r0 and r must be 3-vectors and scalar arguments numeric") from exc
    if (r0.shape != (3,) or r.shape != (3,)
            or not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r))
            or not all(math.isfinite(x) for x in (delta_t, tm, mu, tolerance))
            or delta_t <= 0 or mu <= 0 or tolerance <= 0
            or tm not in (-1, 1) or max_iterations < 1):
        raise ValueError("vectors and scalars must be finite; delta_t, mu, tolerance must be positive, tm must be +/-1, and max_iterations at least 1")

    r0mag, rmag = _magnitude(r0), _magnitude(r)
    if r0mag == 0 or rmag == 0:
        raise ValueError("position vectors must be nonzero")
    cosine = max(-1.0, min(1.0, _dot(r0, r) / (r0mag * rmag)))
    if math.sqrt(max(0.0, 1 - cosine**2)) <= 1e-12:
        raise ValueError("universal Lambert method is undefined for collinear position vectors")
    a_param = tm * math.sqrt(r0mag * rmag * (1 + cosine))
    if abs(a_param) <= 1e-14:
        raise ValueError("Lambert transfer is undefined when A is zero")

    psi_low, psi_high = -4 * math.pi, 4 * math.pi**2
    psi = 0.0
    convergence = True
    for _ in range(max_iterations):
        c2, c3 = _stumpff_c2_c3(psi)
        if c2 <= 0 or not math.isfinite(c2) or not math.isfinite(c3):
            raise RuntimeError("Stumpff functions became invalid during Lambert iteration")
        y = r0mag + rmag + a_param * (psi * c3 - 1) / math.sqrt(c2)

        # For the short-way case, increase psi until y is positive.
        if a_param > 0 and y < 0:
            psi_low = psi
            psi = (psi_low + psi_high) / 2
            continue
        if y <= 0 or not math.isfinite(y):
            raise RuntimeError("universal Lambert iteration produced a nonpositive y")

        chi = math.sqrt(y / c2)
        delta_t_n = (chi**3 * c3 + a_param * math.sqrt(y)) / math.sqrt(mu)
        if not math.isfinite(delta_t_n):
            raise RuntimeError("universal Lambert iteration produced a nonfinite transfer time")
        if abs(delta_t_n - delta_t) < tolerance:
            break
        if delta_t_n <= delta_t:
            psi_low = psi
        else:
            psi_high = psi
        psi = (psi_low + psi_high) / 2
    else:
        convergence = False
        # raise RuntimeError("universal Lambert iteration did not converge")

    f = 1 - y / r0mag
    g = a_param * math.sqrt(y / mu)
    gdot = 1 - y / rmag
    if abs(g) <= 1e-14:
        raise RuntimeError("universal Lambert solution has a singular Lagrange g coefficient")
    v0 = (r - f * r0) / g
    v = (gdot * r - r0) / g
    return v0, v, convergence


def _battin_xi(x, max_terms):
    """Evaluate Battin's xi(x) continued fraction."""
    root = math.sqrt(1 + x)
    eta = x / (root + 1)**2
    tail = 0.0
    for n in range(max_terms + 3, 3, -1):
        coefficient = n**2 / (4 * n**2 - 1)
        tail = coefficient * eta / (1 + tail)
    inner = 1 + (16 / 63) * eta / (1 + tail)
    inner = 5 + eta + (9 / 7) * eta / inner
    return 8 * (root + 1) / (3 + 1 / inner)


def _battin_k(u, max_terms):
    """Evaluate Battin's K(U) continued fraction."""
    tail = 0.0
    # The continued fraction's remaining coefficients alternate between
    # odd and even n from the definitions in Algorithm 59.
    for n in range(2 * max_terms + 1, 1, -1):
        if n % 2:
            coefficient = (2 * (3 * n + 1) * (6 * n - 1)
                           / (9 * (4 * n - 1) * (4 * n + 1)))
        else:
            coefficient = (2 * (3 * n + 2) * (6 * n + 1)
                           / (9 * (4 * n + 1) * (4 * n + 3)))
        tail = coefficient * u / (1 + tail)
    denominator = 1 + (4 / 7) * u / (1 + (8 / 27) * u / (1 + tail))
    return (1 / 3) / denominator


def lambert_battin(r0, r, delta_t, tm, mu, *, tolerance=1e-10,
                   max_iterations=1000, max_fraction_terms=100):
    """Solve Lambert's problem with Battin's method (Algorithm 59).

    ``tm`` is ``+1`` for the short-way transfer and ``-1`` for the long-way
    transfer. Returns ``(v0, v)``, the departure and arrival velocity
    vectors. Position, time, and ``mu`` units must be consistent. ``tolerance``
    controls the Battin ``x`` iteration; ``max_fraction_terms`` sets the
    truncation depth for its continued fractions.
    """
    try:
        r0, r = np.asarray(r0, dtype=float), np.asarray(r, dtype=float)
        delta_t, tm, mu = float(delta_t), float(tm), float(mu)
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("r0 and r must be 3-vectors and scalar arguments numeric") from exc
    if (r0.shape != (3,) or r.shape != (3,)
            or not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r))
            or not all(math.isfinite(x) for x in (delta_t, tm, mu, tolerance))
            or delta_t <= 0 or mu <= 0 or tolerance <= 0
            or tm not in (-1, 1) or max_iterations < 1
            or max_fraction_terms < 1):
        raise ValueError("vectors and scalars must be finite; delta_t, mu, tolerance must be positive, tm must be +/-1, and iteration limits positive")

    r0mag, rmag = _magnitude(r0), _magnitude(r)
    if r0mag == 0 or rmag == 0:
        raise ValueError("position vectors must be nonzero")
    cosine = max(-1.0, min(1.0, _dot(r0, r) / (r0mag * rmag)))
    theta = math.acos(cosine)
    if abs(math.sin(theta)) <= 1e-12:
        raise ValueError("Battin Lambert method is undefined for collinear position vectors")
    delta_nu = theta if tm == 1 else 2 * math.pi - theta

    chord = math.sqrt(max(0.0, r0mag**2 + rmag**2 - 2 * r0mag * rmag * cosine))
    semiperimeter = (r0mag + rmag + chord) / 2
    epsilon = (rmag - r0mag) / r0mag
    ratio_sqrt = math.sqrt(rmag / r0mag)
    tan_2w_squared = epsilon**2 / (4 * (
        ratio_sqrt + (rmag / r0mag) * (2 + ratio_sqrt)
    ))
    r_op = math.sqrt(r0mag * rmag) * (
        math.cos(delta_nu / 4)**2 + tan_2w_squared
    )
    if r_op <= 0:
        raise RuntimeError("Battin method produced an invalid r_op")
    if delta_nu < math.pi:
        l_value = (math.sin(delta_nu / 4)**2 + tan_2w_squared) / (
            math.sin(delta_nu / 4)**2 + tan_2w_squared
            + math.cos(delta_nu / 2)
        )
    else:
        l_value = (math.cos(delta_nu / 4)**2 + tan_2w_squared
                   - math.cos(delta_nu / 2)) / (
            math.cos(delta_nu / 4)**2 + tan_2w_squared
        )
    m_value = mu * delta_t**2 / (8 * r_op**3)

    x = l_value
    for _ in range(max_iterations):
        xi = _battin_xi(x, max_fraction_terms)
        denominator = (1 + 2 * x + l_value) * (4 * x + xi * (3 + x))
        if denominator == 0 or not math.isfinite(denominator):
            raise RuntimeError("Battin method produced a singular iteration denominator")
        h1 = ((l_value + x)**2 * (1 + 3 * x + xi) / denominator)
        h2 = (m_value * (x - l_value + xi) / denominator)
        one_plus_h1 = 1 + h1
        if one_plus_h1 == 0:
            raise RuntimeError("Battin method produced a singular cubic parameter")
        b_value = 27 * h2 / (4 * one_plus_h1**3)
        if 1 + b_value < 0:
            raise RuntimeError("Battin method cubic approximation is not real")
        u_value = b_value / (2 * (math.sqrt(1 + b_value) + 1))
        k_value = _battin_k(u_value, max_fraction_terms)
        y_value = ((1 + h1) / 3) * (
            2 + math.sqrt(1 + b_value) / (1 + 2 * u_value * k_value**2)
        )
        radicand = ((1 - l_value)**2 / 4 + m_value / y_value**2)
        if y_value == 0 or radicand < 0 or not math.isfinite(radicand):
            raise RuntimeError("Battin method produced an invalid x iteration value")
        x_next = math.sqrt(radicand) - (1 + l_value) / 2
        if not math.isfinite(x_next):
            raise RuntimeError("Battin method iteration diverged")
        if abs(x_next - x) <= tolerance:
            x = x_next
            break
        x = x_next
    else:
        raise RuntimeError("Battin method did not converge")

    xi = _battin_xi(x, max_fraction_terms)
    denominator = (1 + 2 * x + l_value) * (4 * x + xi * (3 + x))
    h1 = ((l_value + x)**2 * (1 + 3 * x + xi) / denominator)
    h2 = (m_value * (x - l_value + xi) / denominator)
    b_value = 27 * h2 / (4 * (1 + h1)**3)
    if 1 + b_value < 0:
        raise RuntimeError("Battin method cubic approximation is not real")
    u_value = b_value / (2 * (math.sqrt(1 + b_value) + 1))
    k_value = _battin_k(u_value, max_fraction_terms)
    y_value = ((1 + h1) / 3) * (
        2 + math.sqrt(1 + b_value) / (1 + 2 * u_value * k_value**2)
    )
    semimajor_axis = mu * delta_t**2 / (16 * r_op**2 * x * y_value**2)

    if semimajor_axis > 0:
        beta_e = 2 * math.asin(math.sqrt(max(0.0,
            min(1.0, (semiperimeter - chord) / (2 * semimajor_axis)))))
        if delta_nu > math.pi:
            beta_e = -beta_e
        a_min = semiperimeter / 2
        beta_min = 2 * math.asin(math.sqrt(max(0.0,
            min(1.0, (semiperimeter - chord) / semiperimeter))))
        if delta_nu > math.pi:
            beta_min = -beta_min
        t_min = math.sqrt(a_min**3 / mu) * (
            math.pi - beta_min + math.sin(beta_min)
        )
        alpha_e = 2 * math.asin(math.sqrt(max(0.0,
            min(1.0, semiperimeter / (2 * semimajor_axis)))))
        if delta_t > t_min:
            alpha_e = 2 * math.pi - alpha_e
        delta_e = alpha_e - beta_e
        f = 1 - semimajor_axis / r0mag * (1 - math.cos(delta_e))
        g = delta_t - math.sqrt(semimajor_axis**3 / mu) * (
            delta_e - math.sin(delta_e)
        )
        gdot = 1 - semimajor_axis / rmag * (1 - math.cos(delta_e))
    else:
        alpha_h = 2 * math.asinh(math.sqrt(semiperimeter / (-2 * semimajor_axis)))
        beta_h = 2 * math.asinh(math.sqrt((semiperimeter - chord)
                                          / (-2 * semimajor_axis)))
        delta_h = alpha_h - beta_h
        f = 1 - semimajor_axis / r0mag * (1 - math.cosh(delta_h))
        g = delta_t - math.sqrt((-semimajor_axis)**3 / mu) * (
            math.sinh(delta_h) - delta_h
        )
        gdot = 1 - semimajor_axis / rmag * (1 - math.cosh(delta_h))

    if not math.isfinite(g) or abs(g) <= 1e-14:
        raise RuntimeError("Battin solution has a singular Lagrange g coefficient")
    v0 = (r - f * r0) / g
    v = (gdot * r - r0) / g
    return np.stack([v0, v])


def target(r_int, r_tgt, v_int, v_tgt, delta_t, tm, mu, battin=True):
    """Compute two rendezvous impulses using Algorithm 61.

    Propagates the target state by ``delta_t``, solves Lambert's problem from
    the interceptor's current position to the target's propagated position,
    then returns the departure and arrival velocity changes
    ``(delta_v_a, delta_v_b)``. ``tm`` is +1 for the short-way transfer or -1
    for the long-way transfer. Vector, time, and ``mu`` units must be
    consistent.
    """
    try:
        r_int, r_tgt, v_int, v_tgt = (
            np.asarray(vector, dtype=float)
            for vector in (r_int, r_tgt, v_int, v_tgt)
        )
        delta_t, tm, mu = float(delta_t), float(tm), float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError("state vectors must be 3-vectors and scalar inputs numeric") from exc

    vectors = (r_int, r_tgt, v_int, v_tgt)
    if (any(vector.shape != (3,) for vector in vectors)
            or not all(np.all(np.isfinite(vector)) for vector in vectors)
            or not all(math.isfinite(value) for value in (delta_t, tm, mu))
            or delta_t <= 0 or mu <= 0 or tm not in (-1, 1)):
        raise ValueError(
            "state vectors and scalars must be finite; delta_t and mu must "
            "be positive, and tm must be +/-1"
        )

    r_tgt_b, v_tgt_b = kepler_universal(r_tgt, v_tgt, delta_t, mu)
    if battin:
        v_trans_a, v_trans_b = lambert_battin(
            r_int, r_tgt_b, delta_t, tm, mu
        )
    else:
        v_trans_a, v_trans_b, _ = lambert_universal(
            r_int, r_tgt_b, delta_t, tm, mu
        )
    delta_v_a = v_trans_a - v_int
    delta_v_b = v_tgt_b - v_trans_b
    return delta_v_a, delta_v_b, r_tgt_b, v_tgt_b