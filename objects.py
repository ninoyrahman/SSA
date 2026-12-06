"""Composable mission objects for spacecraft and two-body trajectory design.

Orbital elements use kilometers for distance and degrees for angles, matching
``util_orbit_det.object``. State vectors use kilometers and kilometers/second;
propagation time is in seconds and ``mu`` is in km**3/s**2.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import count
import math

import numpy as np

import util
import util_orbit_det
from util_maneuvers import hohmann_transfer, bi_elliptic_transfer
from ssa_api import get_orbital_parameters


BODY_MU_KM3_S2 = {
    "Earth": 398600.4418,
    "Mars": 42828.375214,
    "Sun": 132712440018.0,
    "Moon": 4902.800066,
}
BODY_RADIUS_KM = {
    "Earth": 6378.137,
    "Mars": 3389.5,
    "Moon": 1737.4,
}
BODY_DEFAULT_ORBIT_A_KM = {
    **{body: radius + 200.0 for body, radius in BODY_RADIUS_KM.items()},
    "Sun": 149597870.7,
}
EARTH_RADIUS_KM = 6378.137
EARTH_ROTATION_RAD_S = 7.2921150e-5
TRANSFER_TIME_UNITS_S = {
    "sec": 1.0,
    "min": 60.0,
    "hour": 3600.0,
    "day (sidereal)": 86164.0,
    "year (365*24*3600 sec)": 365.0 * 24.0 * 3600.0,
}
SUN_MU_KM3_S2 = BODY_MU_KM3_S2["Sun"]


def _validate_central_body(value):
    if value not in BODY_MU_KM3_S2:
        choices = ", ".join(BODY_MU_KM3_S2)
        raise ValueError(f"central_body must be one of: {choices}")
    return value


def _positive_finite(value, label):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


@lru_cache(maxsize=512)
def _planetary_elements_at(epoch_text):
    """Get current Earth and Mars osculating elements from JPL Horizons."""
    return get_orbital_parameters(epoch_text, body_names=("Earth", "Mars"))


@lru_cache(maxsize=1024)
def _heliocentric_state(body, epoch_text):
    """Return an Earth or Mars Sun-centered state in the Horizons ecliptic frame."""
    if body not in ("Earth", "Mars"):
        raise ValueError(f"heliocentric conversion is not available for {body}")
    elements = _planetary_elements_at(epoch_text)[body]
    a = elements["semi_major_axis_km"]
    e = elements["eccentricity"]
    inc = elements["inclination_deg"]
    raan = elements["raan_deg"]
    argp = elements["argument_of_periapsis_deg"]
    nu = elements["true_anomaly_deg"]
    if any(value is None for value in (a, e, inc, raan, argp, nu)):
        raise ValueError(f"JPL Horizons returned incomplete orbital elements for {body}")
    r, v = util.coe_to_rv(
        p=a * (1 - e**2), e=e, inc=math.radians(inc), raan=math.radians(raan),
        argp=math.radians(argp), nu=math.radians(nu), mu=SUN_MU_KM3_S2,
    )
    return tuple(np.asarray(r, dtype=float)), tuple(np.asarray(v, dtype=float))


def _epoch_text(epoch):
    if epoch is None:
        epoch = datetime.now(timezone.utc)
    if epoch.tzinfo is not None:
        epoch = epoch.astimezone(timezone.utc).replace(tzinfo=None)
    return epoch.strftime("%Y-%m-%d %H:%M:%S")


def _convert_body_state(body, r, v, target_body, epoch):
    """Convert planet-centered Earth/Mars states to the Sun-centered frame."""
    if body == target_body:
        return np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    if target_body != "Sun":
        raise ValueError(
            f"cannot convert a {body}-centered endpoint to a {target_body}-centered transfer; "
            "cross-body transfers currently require the Sun as central body"
        )
    epoch_text = _epoch_text(epoch)
    center_r, center_v = _heliocentric_state(body, epoch_text)
    return center_r + np.asarray(r, dtype=float), center_v + np.asarray(v, dtype=float)


@dataclass
class Orbit:
    """A Keplerian orbit around a central body.

    ``a`` is semimajor axis in km; ``e`` is eccentricity; angles are degrees.
    For a parabolic orbit, provide ``p`` (semi-latus rectum) because ``a`` is
    undefined.
    """

    a: float
    e: float = 0.0
    i: float = 0.0
    raan: float = 0.0
    argw: float = 0.0
    nu: float = 0.0
    p: float | None = None
    epoch: datetime = field(default_factory=datetime.now)
    central_body: str = "Earth"
    satellite: object | None = field(default=None, repr=False, compare=False)
    propagation: object | None = field(default=None, repr=False, compare=False)
    _propagation_applied: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.a = float(self.a)
        self.e = float(self.e)
        self.i = float(self.i)
        self.raan = float(self.raan)
        self.argw = float(self.argw)
        self.nu = float(self.nu)
        if not all(math.isfinite(x) for x in (self.a, self.e, self.i, self.raan, self.argw, self.nu)):
            raise ValueError("orbit elements must be finite")
        if self.epoch is not None and not isinstance(self.epoch, datetime):
            raise TypeError("epoch must be a datetime or None")
        self.central_body = _validate_central_body(self.central_body)
        if self.propagation is not None and not isinstance(self.propagation, Propagation):
            raise TypeError("orbit propagation must be a Propagation or None")
        if self.propagation is not None and self.propagation.central_body != self.central_body:
            raise ValueError("orbit and propagation must use the same central body")
        if self.e < 0:
            raise ValueError("eccentricity must be nonnegative")
        if math.isclose(self.e, 1.0, abs_tol=1e-10):
            if self.p is None or not math.isfinite(float(self.p)) or float(self.p) <= 0:
                raise ValueError("a positive p is required for a parabolic orbit")
            self.p = float(self.p)
        else:
            if self.a == 0:
                raise ValueError("semimajor axis must be nonzero")
            if self.p is None:
                self.p = self.a * (1.0 - self.e**2)
            else:
                self.p = float(self.p)
            if not math.isfinite(self.p) or self.p <= 0:
                raise ValueError("semi-latus rectum must be finite and positive")

    def get_param(self):
        """Return ``(a, e, i, raan, argw, nu)`` in project conventions."""
        return self.a, self.e, self.i, self.raan, self.argw, self.nu

    def state(self, mu=None):
        """Return inertial ``(r, v)`` at this orbit's true anomaly."""
        mu = BODY_MU_KM3_S2[self.central_body] if mu is None else _positive_finite(mu, "mu")
        return util.coe_to_rv(
            p=self.p, e=self.e, inc=math.radians(self.i),
            raan=math.radians(self.raan), argp=math.radians(self.argw),
            nu=math.radians(self.nu), mu=mu,
        )

    def propagate(self, mu=None):
        """Propagate this orbit's state and update its elements and epoch in place."""
        if self.propagation is None or self._propagation_applied:
            return self.state(mu)
        mu = BODY_MU_KM3_S2[self.central_body] if mu is None else _positive_finite(mu, "mu")
        r0, v0 = self.state(mu)
        prop = self.propagation
        if prop.central_body != self.central_body:
            raise ValueError("orbit and propagation must use the same central body")
        r, v = util.kepler_universal(r0, v0, prop.duration_s, mu)
        a, p, e, inc, raan, argw, nu = util.rv_to_coe(r, v, mu)
        self.a = 0.0 if not math.isfinite(a) else a
        self.p = p
        self.e = e
        self.i, self.raan, self.argw, self.nu = map(math.degrees, (inc, raan, argw, nu))
        if self.epoch is not None:
            self.epoch += timedelta(seconds=prop.duration_s)
        self._propagation_applied = True
        return np.asarray(r), np.asarray(v)


@dataclass
class Satellite:
    """A spacecraft and its current orbit/state metadata."""

    name: str = "Satellite"
    orbit: Orbit | None = None
    epoch: datetime | None = field(default_factory=datetime.now)
    mass_kg: float | None = None
    connected_objects: list = field(default_factory=list, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("satellite name must be a nonempty string")
        if self.orbit is not None and not isinstance(self.orbit, Orbit):
            raise TypeError("orbit must be an Orbit")
        if self.epoch is not None and not isinstance(self.epoch, datetime):
            raise TypeError("epoch must be a datetime or None")
        if self.mass_kg is not None:
            self.mass_kg = _positive_finite(self.mass_kg, "mass_kg")

    def state(self, mu=None):
        if self.orbit is None:
            raise ValueError("satellite has no orbit")
        return self.orbit.state(mu)

    def update_from_state(self, r, v, mu, central_body, epoch=None):
        """Replace the current orbit with elements derived from an inertial state."""
        central_body = _validate_central_body(central_body)
        mu = _positive_finite(mu, "mu")
        a, p, e, inc, raan, argw, nu = util.rv_to_coe(r, v, mu)
        parabolic = math.isclose(e, 1.0, abs_tol=1e-10)
        self.orbit = Orbit(
            a=0.0 if not math.isfinite(a) else a,
            e=e,
            i=math.degrees(inc),
            raan=math.degrees(raan),
            argw=math.degrees(argw),
            nu=math.degrees(nu),
            p=p if parabolic else None,
            epoch=epoch or self.epoch or datetime.now(),
            central_body=central_body,
            satellite=self,
        )
        self.epoch = epoch or self.epoch or datetime.now()
        return self.orbit


@dataclass
class LaunchSite:
    """An Earth-fixed site with an inertial state that rotates with Earth.

    Latitude and longitude are degrees and altitude is kilometers. Longitude
    gives the site's inertial angle at ``epoch``; subsequent states advance at
    Earth's sidereal rotation rate.
    """

    latitude: float = 5.09847
    longitude: float = -52.63975
    altitude_km: float = 0.1062
    epoch: datetime | None = field(default_factory=datetime.now)
    name: str = "Kourou"

    def __post_init__(self):
        self.latitude = float(self.latitude)
        self.longitude = float(self.longitude)
        self.altitude_km = float(self.altitude_km)
        if not all(math.isfinite(x) for x in (self.latitude, self.longitude, self.altitude_km)):
            raise ValueError("launch-site coordinates must be finite")
        if not -90 <= self.latitude <= 90:
            raise ValueError("latitude must be between -90 and 90 degrees")
        if not -180 <= self.longitude <= 180:
            raise ValueError("longitude must be between -180 and 180 degrees")
        if self.epoch is not None and not isinstance(self.epoch, datetime):
            raise TypeError("epoch must be a datetime or None")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("launch-site name must be a nonempty string")

    def state(self, epoch=None):
        """Return Earth-centered inertial ``(r, v)`` at ``epoch`` in km and km/s."""
        epoch = epoch or self.epoch or datetime.now()
        base_epoch = self.epoch or epoch
        if not isinstance(epoch, datetime):
            raise TypeError("epoch must be a datetime")
        if (epoch.tzinfo is None) != (base_epoch.tzinfo is None):
            raise ValueError("site epoch and requested epoch must both be timezone-aware or naive")
        elapsed_s = (epoch - base_epoch).total_seconds()
        latitude = math.radians(self.latitude)
        longitude = math.radians(self.longitude) + EARTH_ROTATION_RAD_S * elapsed_s
        radius = EARTH_RADIUS_KM + self.altitude_km
        cos_latitude = math.cos(latitude)
        r = np.array([
            radius * cos_latitude * math.cos(longitude),
            radius * cos_latitude * math.sin(longitude),
            radius * math.sin(latitude),
        ])
        v = np.array([
            -EARTH_ROTATION_RAD_S * r[1],
            EARTH_ROTATION_RAD_S * r[0],
            0.0,
        ])
        return r, v


@dataclass
class Propagation:
    """Two-body propagation settings around the selected central body."""

    r0: object
    v0: object
    mu: float | None
    duration_s: float
    step_s: float
    epoch: datetime | None = field(default_factory=datetime.now)
    central_body: str = "Earth"
    satellite: Satellite | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.r0 = np.asarray(self.r0, dtype=float)
        self.v0 = np.asarray(self.v0, dtype=float)
        if self.r0.shape != (3,) or self.v0.shape != (3,):
            raise ValueError("r0 and v0 must be 3-vectors")
        if not np.all(np.isfinite(self.r0)) or not np.all(np.isfinite(self.v0)):
            raise ValueError("r0 and v0 must contain finite values")
        self.central_body = _validate_central_body(self.central_body)
        self.mu = (
            BODY_MU_KM3_S2[self.central_body]
            if self.mu is None else _positive_finite(self.mu, "mu")
        )
        self.duration_s = float(self.duration_s)
        self.step_s = _positive_finite(self.step_s, "step_s")
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative")
        if self.epoch is not None and not isinstance(self.epoch, datetime):
            raise TypeError("epoch must be a datetime or None")

    def run(self):
        """Return ``(times_s, positions_km, velocities_km_s)`` including endpoints."""
        times = np.arange(0.0, self.duration_s, self.step_s)
        if times.size == 0 or not math.isclose(times[-1], self.duration_s):
            times = np.append(times, self.duration_s)
        else:
            times[-1] = self.duration_s
        states = [util.kepler_universal(self.r0, self.v0, t, self.mu) for t in times]
        positions = np.asarray([state[0] for state in states])
        velocities = np.asarray([state[1] for state in states])
        self.r_final = positions[-1].copy()
        self.v_final = velocities[-1].copy()
        return times, positions, velocities

    def apply_to(self, satellite):
        """Propagate a satellite's current state and store its final orbit."""
        if not isinstance(satellite, Satellite):
            raise TypeError("satellite must be a Satellite")
        if satellite.orbit is None:
            raise ValueError("satellite must have an orbit before propagation")
        if satellite.orbit.central_body != self.central_body:
            raise ValueError("propagation and satellite orbit must use the same central body")
        self.satellite = satellite
        self.r0, self.v0 = satellite.state(self.mu)
        times, positions, velocities = self.run()
        start_epoch = satellite.epoch or self.epoch or datetime.now()
        satellite.update_from_state(
            positions[-1], velocities[-1], self.mu, self.central_body,
            epoch=start_epoch + timedelta(seconds=self.duration_s),
        )
        return times, positions, velocities


@dataclass
class Transfer:
    """A Lambert transfer around the selected central body."""

    r_start: object
    r_end: object
    transfer_time_s: float
    mu: float | None
    direction: int = 1
    name: str = "Lambert transfer"
    epoch: datetime | None = field(default_factory=datetime.now)
    central_body: str = "Earth"
    satellite: Satellite | None = field(default=None, repr=False, compare=False)
    time_unit: str = "sec"
    v_departure: object | None = field(default=None, repr=False, compare=False)
    v_arrival: object | None = field(default=None, repr=False, compare=False)
    delta_v_departure: object | None = field(default=None, repr=False, compare=False)
    delta_v_arrival: object | None = field(default=None, repr=False, compare=False)
    solutions: list = field(default_factory=list, repr=False, compare=False)
    transfer_time_start: float | None = None
    transfer_time_end: float | None = None
    number_entries: int = 1
    propagate_target_orbit: bool = False
    method: str = "Lambert"
    r_b: float | None = None
    r_b_start: float | None = None
    r_b_end: float | None = None
    r_b_number_entries: int = 1

    def __post_init__(self):
        self.r_start = np.asarray(self.r_start, dtype=float)
        self.r_end = np.asarray(self.r_end, dtype=float)
        if self.r_start.shape != (3,) or self.r_end.shape != (3,):
            raise ValueError("r_start and r_end must be 3-vectors")
        if not np.all(np.isfinite(self.r_start)) or not np.all(np.isfinite(self.r_end)):
            raise ValueError("transfer positions must contain finite values")
        self.transfer_time_s = _positive_finite(self.transfer_time_s, "transfer_time_s")
        self.transfer_time_start = self.transfer_time_s if self.transfer_time_start is None else _positive_finite(self.transfer_time_start, "transfer_time_start")
        self.transfer_time_end = self.transfer_time_s if self.transfer_time_end is None else _positive_finite(self.transfer_time_end, "transfer_time_end")
        if isinstance(self.number_entries, bool) or int(self.number_entries) != self.number_entries or self.number_entries < 1:
            raise ValueError("number_entries must be a positive integer")
        self.number_entries = int(self.number_entries)
        if not isinstance(self.propagate_target_orbit, (bool, np.bool_)):
            raise TypeError("propagate_target_orbit must be a boolean")
        self.propagate_target_orbit = bool(self.propagate_target_orbit)
        if self.method not in ("Lambert", "Hohmann", "Bi-elliptic"):
            raise ValueError("method must be Lambert, Hohmann, or Bi-elliptic")
        if self.r_b is not None:
            self.r_b = _positive_finite(self.r_b, "r_b")
        if self.method == "Bi-elliptic":
            default_r_b = self.r_b if self.r_b is not None else 20000.0
            self.r_b_start = _positive_finite(
                default_r_b if self.r_b_start is None else self.r_b_start, "r_b_start"
            )
            self.r_b_end = _positive_finite(
                self.r_b_start if self.r_b_end is None else self.r_b_end, "r_b_end"
            )
            if self.r_b_end < self.r_b_start:
                raise ValueError("r_b_end must be greater than or equal to r_b_start")
            if isinstance(self.r_b_number_entries, bool) or int(self.r_b_number_entries) != self.r_b_number_entries or self.r_b_number_entries < 1:
                raise ValueError("r_b_number_entries must be a positive integer")
            self.r_b_number_entries = int(self.r_b_number_entries)
            self.r_b = self.r_b_start
        self.central_body = _validate_central_body(self.central_body)
        if self.time_unit not in TRANSFER_TIME_UNITS_S:
            raise ValueError(f"time_unit must be one of: {', '.join(TRANSFER_TIME_UNITS_S)}")
        self.mu = (
            BODY_MU_KM3_S2[self.central_body]
            if self.mu is None else _positive_finite(self.mu, "mu")
        )
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 (short-way) or -1 (long-way)")
        if self.epoch is not None and not isinstance(self.epoch, datetime):
            raise TypeError("epoch must be a datetime or None")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("transfer name must be a nonempty string")

    def solve(self):
        """Return Lambert departure and arrival velocities in km/s."""
        return util_orbit_det.lambert_universal(
            self.r_start, self.r_end, self.transfer_time_s,
            self.direction, self.mu,
        )

    def apply_to(
        self, satellite, start_position=None, end_position=None,
        start_velocity=None, end_velocity=None, end_state_at_duration=None,
    ):
        """Solve from a satellite's current orbit and update it at arrival."""
        if not isinstance(satellite, Satellite):
            raise TypeError("satellite must be a Satellite")
        if satellite.orbit is None:
            raise ValueError("satellite must have an orbit before transfer")
        self.satellite = satellite
        if start_position is None:
            start_position, satellite_velocity = satellite.state(self.mu)
            if start_velocity is None:
                start_velocity = satellite_velocity
        if end_position is not None:
            end_position = np.asarray(end_position, dtype=float)
            if end_position.shape != (3,) or not np.all(np.isfinite(end_position)):
                raise ValueError("end_position must be a finite 3-vector")
            self.r_end = end_position
        self.r_start = np.asarray(start_position, dtype=float)
        if self.r_start.shape != (3,) or not np.all(np.isfinite(self.r_start)):
            raise ValueError("start_position must be a finite 3-vector")
        if start_velocity is None:
            _, start_velocity = satellite.state(self.mu)
        start_velocity = np.asarray(start_velocity, dtype=float)
        if start_velocity.shape != (3,) or not np.all(np.isfinite(start_velocity)):
            raise ValueError("start_velocity must be a finite 3-vector")
        if end_velocity is not None:
            end_velocity = np.asarray(end_velocity, dtype=float)
            if end_velocity.shape != (3,) or not np.all(np.isfinite(end_velocity)):
                raise ValueError("end_velocity must be a finite 3-vector")

        self.solutions = []
        durations = np.linspace(self.transfer_time_start, self.transfer_time_end, self.number_entries)
        selected = None
        for duration in durations:
            self.transfer_time_s = float(duration)
            try:
                candidate_end_position, candidate_end_velocity = (
                    end_state_at_duration(float(duration))
                    if end_state_at_duration is not None
                    else (self.r_end, end_velocity)
                )
                candidate_end_position = np.asarray(candidate_end_position, dtype=float)
                if candidate_end_position.shape != (3,) or not np.all(np.isfinite(candidate_end_position)):
                    raise ValueError("end_position must be a finite 3-vector")
                self.r_end = candidate_end_position
                if candidate_end_velocity is not None:
                    candidate_end_velocity = np.asarray(candidate_end_velocity, dtype=float)
                    if candidate_end_velocity.shape != (3,) or not np.all(np.isfinite(candidate_end_velocity)):
                        raise ValueError("end_velocity must be a finite 3-vector")
                departure_velocity, arrival_velocity, converged = self.solve()
                if not converged:
                    raise RuntimeError("Lambert solver did not converge")
                departure_velocity = np.asarray(departure_velocity, dtype=float)
                arrival_velocity = np.asarray(arrival_velocity, dtype=float)
                dv_departure = departure_velocity - start_velocity
                dv_arrival = None if candidate_end_velocity is None else candidate_end_velocity - arrival_velocity
                self.solutions.append({"transfer_time_s": float(duration), "delta_v_departure": dv_departure, "delta_v_arrival": dv_arrival, "error": None})
                if selected is None:
                    selected = (departure_velocity, arrival_velocity, dv_departure, dv_arrival, float(duration), candidate_end_position, candidate_end_velocity)
            except Exception as exc:
                self.solutions.append({"transfer_time_s": float(duration), "delta_v_departure": None, "delta_v_arrival": None, "error": str(exc)})
        if selected is None:
            self.transfer_time_s = float(durations[-1])
            return self.r_start.copy(), self.r_end.copy(), None
        self.v_departure, self.v_arrival, self.delta_v_departure, self.delta_v_arrival, self.transfer_time_s, self.r_end, selected_end_velocity = selected
        self.v_departure = np.asarray(self.v_departure, dtype=float)
        self.v_arrival = np.asarray(self.v_arrival, dtype=float)
        if self.delta_v_arrival is not None:
            velocity_after_arrival = selected_end_velocity
        else:
            self.delta_v_arrival = None
            velocity_after_arrival = self.v_arrival
        arrival_epoch = (satellite.epoch or self.epoch or datetime.now()) + timedelta(
            seconds=self.transfer_time_s
        )
        satellite.update_from_state(
            self.r_end, velocity_after_arrival, self.mu, self.central_body,
            epoch=arrival_epoch,
        )
        return self.r_start.copy(), self.r_end.copy(), self.v_arrival.copy()

    def apply_circular_transfer(self, satellite, start_orbit, target_orbit):
        """Apply a Hohmann or bi-elliptic transfer between circular coplanar orbits."""
        if self.method not in ("Hohmann", "Bi-elliptic"):
            raise ValueError("analytical circular transfer method is not selected")
        if start_orbit.central_body != target_orbit.central_body:
            raise ValueError("Hohmann and bi-elliptic transfers require the same central body")
        if start_orbit.central_body != self.central_body:
            raise ValueError("transfer and connected orbits must use the same central body")
        if not math.isclose(start_orbit.e, 0.0, abs_tol=1e-8) or not math.isclose(
            target_orbit.e, 0.0, abs_tol=1e-8
        ):
            raise ValueError("Hohmann and bi-elliptic transfers require circular endpoint orbits")
        r_start, v_start = start_orbit.state(self.mu)
        r_target, v_target = target_orbit.state(self.mu)
        h_start = np.cross(r_start, v_start)
        h_target = np.cross(r_target, v_target)
        h_start /= np.linalg.norm(h_start)
        h_target /= np.linalg.norm(h_target)
        if not np.allclose(h_start, h_target, rtol=0.0, atol=1e-6):
            raise ValueError("Hohmann and bi-elliptic transfers require coplanar, same-direction orbits")

        r1, r2 = start_orbit.a, target_orbit.a
        radial = r_start / np.linalg.norm(r_start)
        tangent = v_start / np.linalg.norm(v_start)
        if self.method == "Hohmann":
            _a, duration, dv1, dv2 = hohmann_transfer(r1, r2, self.mu)
            speed1 = np.linalg.norm(v_start) + dv1
            speed2 = math.sqrt(self.mu / r2) - dv2
            self.r_end = -radial * r2
            self.v_departure = tangent * speed1
            self.v_arrival = -tangent * speed2
            dv_departure = tangent * dv1
            dv_arrival = -tangent * dv2
            dv_intermediate = None
        else:
            solutions = []
            best = None
            for rb in np.linspace(self.r_b_start, self.r_b_end, self.r_b_number_entries):
                try:
                    if rb <= max(r1, r2):
                        raise ValueError("r_b must exceed both circular orbit radii")
                    (_a1, _a2, t1, t2, dv1, dv2, dv3, total) = bi_elliptic_transfer(
                        r1, float(rb), r2, self.mu
                    )
                    duration = t1 + t2
                    dv_departure = tangent * dv1
                    dv_intermediate = -tangent * dv2
                    dv_arrival = tangent * dv3
                    candidate = {
                        "transfer_time_s": duration,
                        "delta_v_departure": dv_departure,
                        "delta_v_intermediate": dv_intermediate,
                        "delta_v_arrival": dv_arrival,
                        "total_delta_v": total,
                        "r_b": float(rb),
                        "error": None,
                    }
                    solutions.append(candidate)
                    if best is None or total < best[0]:
                        speed1 = np.linalg.norm(v_start) + dv1
                        speed2 = math.sqrt(self.mu / r2) - dv3
                        best = (total, float(rb), duration, dv_departure,
                                dv_intermediate, dv_arrival, tangent * speed1,
                                tangent * speed2)
                except (ValueError, RuntimeError) as exc:
                    solutions.append({
                        "transfer_time_s": 0.0,
                        "delta_v_departure": None,
                        "delta_v_intermediate": None,
                        "delta_v_arrival": None,
                        "r_b": float(rb),
                        "error": str(exc),
                    })
            if best is None:
                raise ValueError("no bi-elliptic apoapsis entry exceeds both circular orbit radii")
            _total, self.r_b, duration, dv_departure, dv_intermediate, dv_arrival, self.v_departure, self.v_arrival = best
            self.r_end = radial * r2
            self.solutions = solutions

        if self.method == "Hohmann":
            self.transfer_time_s = duration
        else:
            self.transfer_time_s = duration
        self.delta_v_departure = dv_departure
        self.delta_v_arrival = dv_arrival
        self.r_start = np.asarray(r_start, dtype=float)
        inc = math.radians(target_orbit.i)
        raan = math.radians(target_orbit.raan)
        argp = math.radians(target_orbit.argw)
        p_axis = np.array([
            math.cos(raan) * math.cos(argp) - math.sin(raan) * math.sin(argp) * math.cos(inc),
            math.sin(raan) * math.cos(argp) + math.cos(raan) * math.sin(argp) * math.cos(inc),
            math.sin(argp) * math.sin(inc),
        ])
        q_axis = np.array([
            -math.cos(raan) * math.sin(argp) - math.sin(raan) * math.cos(argp) * math.cos(inc),
            -math.sin(raan) * math.sin(argp) + math.cos(raan) * math.cos(argp) * math.cos(inc),
            math.cos(argp) * math.sin(inc),
        ])
        target_orbit.nu = math.degrees(math.atan2(
            np.dot(self.r_end, q_axis), np.dot(self.r_end, p_axis)
        )) % 360.0
        if self.method == "Hohmann":
            self.solutions = [{
                "transfer_time_s": duration,
                "delta_v_departure": dv_departure,
                "delta_v_intermediate": None,
                "delta_v_arrival": dv_arrival,
                "error": None,
            }]
        arrival_epoch = (satellite.epoch or self.epoch or datetime.now()) + timedelta(seconds=duration)
        satellite.update_from_state(
            self.r_end, self.v_arrival, self.mu, self.central_body, epoch=arrival_epoch
        )
        return self.r_start.copy(), self.r_end.copy(), self.v_arrival.copy()


@dataclass(eq=False)
class MissionItem:
    """A named mission-graph node containing one mission object."""

    item_id: int
    label: str
    value: object


class Mission:
    """Ordered mission sequence whose neighboring items form connections."""

    _ids = count(1)
    _allowed_connections = {
        Satellite: (LaunchSite, Orbit, Propagation, Transfer),
        LaunchSite: (Transfer,),
        Orbit: (Transfer, Propagation),
        Propagation: (),
        Transfer: (Orbit,),
    }

    def __init__(self):
        self.items = []

    def add(self, label, value):
        if not isinstance(value, (Satellite, LaunchSite, Orbit, Transfer)):
            raise TypeError("Propagation belongs to an Orbit and cannot be added as a mission item")
        item = MissionItem(next(self._ids), str(label), value)
        self.items.append(item)
        try:
            self._validate_sequence()
        except ValueError:
            self.items.pop()
            raise
        self.bind_satellites()
        return item

    def get(self, item_id):
        for item in self.items:
            if item.item_id == item_id:
                return item
        raise KeyError(f"mission item {item_id} does not exist")

    def replace(self, item_id, value):
        item = self.get(item_id)
        if not isinstance(value, (Satellite, LaunchSite, Orbit, Transfer)):
            raise TypeError("Propagation belongs to an Orbit and cannot be added as a mission item")
        previous = item.value
        item.value = value
        try:
            self._validate_sequence()
        except ValueError:
            item.value = previous
            raise
        self.bind_satellites()
        return item

    def remove(self, item_id):
        item = self.get(item_id)
        index = self.items.index(item)
        self.items.pop(index)
        try:
            self._validate_sequence()
        except ValueError:
            self.items.insert(index, item)
            raise
        self.bind_satellites()

    def move(self, item_id, destination):
        item = self.get(item_id)
        original_index = self.items.index(item)
        self.items.remove(item)
        destination = max(0, min(int(destination), len(self.items)))
        self.items.insert(destination, item)
        try:
            self._validate_sequence()
        except ValueError:
            self.items.remove(item)
            self.items.insert(original_index, item)
            raise
        self.bind_satellites()

    @property
    def connections(self):
        """Return the directed edges implied by neighboring mission items."""
        return [
            (source.item_id, target.item_id)
            for source, target in zip(self.items, self.items[1:])
        ]

    def _validate_sequence(self):
        for source, target in zip(self.items, self.items[1:]):
            allowed = self._allowed_connections.get(type(source.value), ())
            if not isinstance(target.value, allowed):
                raise ValueError(
                    f"{source.label} ({type(source.value).__name__}) cannot connect to "
                    f"{target.label} ({type(target.value).__name__}); "
                    "reorder the mission objects to make a valid sequence"
                )

    def bind_satellites(self):
        """Associate each orbit/operation with the preceding spacecraft node."""
        for item in self.items:
            value = item.value
            if isinstance(value, Satellite):
                value.connected_objects.clear()
            elif isinstance(value, (Orbit, Transfer, Propagation)):
                value.satellite = None
        active_satellite = None
        for item in self.items:
            value = item.value
            if isinstance(value, Satellite):
                active_satellite = value
            elif isinstance(value, (Orbit, Transfer, Propagation)) and active_satellite is not None:
                value.satellite = active_satellite
                active_satellite.connected_objects.append(value)

    def run(self):
        """Execute connected orbit, transfer, and propagation steps in order."""
        self.bind_satellites()
        satellite = None
        results = []
        for index, item in enumerate(self.items):
            value = item.value
            if isinstance(value, Satellite):
                satellite = value
                results.append((item, satellite))
            elif isinstance(value, Orbit):
                if satellite is not None:
                    previous = self.items[index - 1].value if index > 0 else None
                    if value.propagation is not None and not (
                        isinstance(previous, Transfer) and not previous.propagate_target_orbit
                    ):
                        value.propagate()
                    satellite.orbit = value
                    if value.propagation is not None:
                        satellite.epoch = value.epoch
                    elif index > 0 and isinstance(self.items[index - 1].value, Transfer):
                        value.epoch = satellite.epoch
                    else:
                        satellite.epoch = value.epoch
                    results.append((item, satellite))
            elif isinstance(value, Transfer):
                if satellite is None:
                    raise ValueError("add a Satellite before a Transfer in the mission sequence")
                if index == 0 or index + 1 >= len(self.items):
                    raise ValueError("a Transfer needs a preceding and a following mission object")
                if value.method in ("Hohmann", "Bi-elliptic"):
                    start_orbit = self.items[index - 1].value
                    target_orbit = self.items[index + 1].value
                    if not isinstance(start_orbit, Orbit) or not isinstance(target_orbit, Orbit):
                        raise ValueError("Hohmann and bi-elliptic transfers must connect two Orbits")
                    value.apply_circular_transfer(satellite, start_orbit, target_orbit)
                    results.append((item, satellite))
                    continue
                start_state = self._state_for_transfer(
                    self.items[index - 1].value, value, is_preceding=True,
                    epoch=value.epoch,
                )
                end_item = self.items[index + 1].value
                dynamic_solar_endpoint = (
                    value.central_body == "Sun"
                    and getattr(end_item, "central_body", None) != "Sun"
                )
                end_state_at_duration = None
                if dynamic_solar_endpoint:
                    transfer_epoch = value.epoch or datetime.now()
                    end_state_at_duration = lambda duration, target=end_item, transfer=value, start=transfer_epoch: self._state_for_transfer(
                        target, transfer, is_preceding=False,
                        epoch=start + timedelta(seconds=duration),
                    )
                    end_position = end_velocity = None
                else:
                    end_state = self._state_for_transfer(
                        end_item, value, is_preceding=False,
                        epoch=(value.epoch or datetime.now()) + timedelta(seconds=value.transfer_time_start),
                    )
                    end_position, end_velocity = end_state
                value.apply_to(
                    satellite,
                    start_position=start_state[0], end_position=end_position,
                    start_velocity=start_state[1], end_velocity=end_velocity,
                    end_state_at_duration=end_state_at_duration,
                )
                results.append((item, satellite))
            elif isinstance(value, Propagation):
                if satellite is None:
                    raise ValueError("add a Satellite before Propagation in the mission sequence")
                value.apply_to(satellite)
                results.append((item, satellite))
            elif isinstance(value, LaunchSite):
                if satellite is not None:
                    r, v = value.state()
                    satellite.update_from_state(
                        r, v, BODY_MU_KM3_S2["Earth"], "Earth", epoch=value.epoch
                    )
                results.append((item, satellite))
        return results

    @staticmethod
    def _state_for_transfer(item, transfer, *, is_preceding, epoch=None):
        if isinstance(item, LaunchSite):
            r, v = item.state(epoch=epoch or transfer.epoch)
            return _convert_body_state("Earth", r, v, transfer.central_body, epoch or transfer.epoch)
        if isinstance(item, Orbit):
            if is_preceding:
                r, v = item.state()
            elif transfer.propagate_target_orbit:
                r, v = item.propagate()
            else:
                r, v = item.state()
            return _convert_body_state(item.central_body, r, v, transfer.central_body, epoch or transfer.epoch)
        if isinstance(item, Propagation):
            if item.central_body != transfer.central_body:
                raise ValueError("transfer and connected propagation must use the same central body")
            if is_preceding:
                position = getattr(item, "r_final", item.r0)
                velocity = getattr(item, "v_final", item.v0)
                return position, velocity
            return item.r0, item.v0
        if isinstance(item, Transfer):
            if is_preceding:
                velocity = item.v_arrival
                if velocity is None:
                    raise ValueError("preceding Transfer has no computed arrival velocity")
                return _convert_body_state(
                    item.central_body, item.r_end, velocity, transfer.central_body,
                    epoch or item.epoch,
                )
            if item.v_departure is None:
                raise ValueError("following Transfer has no computed departure velocity")
            return _convert_body_state(
                item.central_body, item.r_start, item.v_departure, transfer.central_body,
                epoch or item.epoch,
            )
        if isinstance(item, Satellite):
            if item.orbit is None:
                raise ValueError("transfer endpoint satellite must have an orbit")
            r, v = item.state()
            return _convert_body_state(
                item.orbit.central_body, r, v, transfer.central_body,
                epoch or item.epoch or transfer.epoch,
            )
        raise TypeError(f"{type(item).__name__} cannot provide a transfer endpoint")


__all__ = [
    "BODY_MU_KM3_S2", "LaunchSite", "Mission", "MissionItem", "Orbit",
    "Propagation", "Satellite", "Transfer",
]
