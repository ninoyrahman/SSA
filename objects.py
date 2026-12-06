"""Composable mission objects for spacecraft and two-body trajectory design.

Orbital elements use kilometers for distance and degrees for angles, matching
``util_orbit_det.object``. State vectors use kilometers and kilometers/second;
propagation time is in seconds and ``mu`` is in km**3/s**2.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import count
import math

import numpy as np

import util
import util_orbit_det


BODY_MU_KM3_S2 = {
    "Earth": 398600.4418,
    "Mars": 42828.375214,
    "Sun": 132712440018.0,
    "Moon": 4902.800066,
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

    def __post_init__(self):
        self.r_start = np.asarray(self.r_start, dtype=float)
        self.r_end = np.asarray(self.r_end, dtype=float)
        if self.r_start.shape != (3,) or self.r_end.shape != (3,):
            raise ValueError("r_start and r_end must be 3-vectors")
        if not np.all(np.isfinite(self.r_start)) or not np.all(np.isfinite(self.r_end)):
            raise ValueError("transfer positions must contain finite values")
        self.transfer_time_s = _positive_finite(self.transfer_time_s, "transfer_time_s")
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
        start_velocity=None, end_velocity=None,
    ):
        """Solve from a satellite's current orbit and update it at arrival."""
        if not isinstance(satellite, Satellite):
            raise TypeError("satellite must be a Satellite")
        if satellite.orbit is None:
            raise ValueError("satellite must have an orbit before transfer")
        if satellite.orbit.central_body != self.central_body:
            raise ValueError("transfer and satellite orbit must use the same central body")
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

        departure_velocity, arrival_velocity, converged = self.solve()
        if not converged:
            raise RuntimeError("Lambert solver did not converge for the connected endpoints")
        self.v_departure = np.asarray(departure_velocity, dtype=float)
        self.v_arrival = np.asarray(arrival_velocity, dtype=float)
        self.delta_v_departure = self.v_departure - start_velocity
        if end_velocity is not None:
            self.delta_v_arrival = end_velocity - self.v_arrival
            velocity_after_arrival = end_velocity
        else:
            self.delta_v_arrival = None
            velocity_after_arrival = self.v_arrival
        self.solutions = [{
            "transfer_time_s": self.transfer_time_s,
            "delta_v_departure": self.delta_v_departure,
            "delta_v_arrival": self.delta_v_arrival,
            "error": None,
        }]
        arrival_epoch = (satellite.epoch or self.epoch or datetime.now()) + timedelta(
            seconds=self.transfer_time_s
        )
        satellite.update_from_state(
            self.r_end, velocity_after_arrival, self.mu, self.central_body,
            epoch=arrival_epoch,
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
        Propagation: (Transfer, Orbit),
        Transfer: (Orbit, Propagation),
    }

    def __init__(self):
        self.items = []

    def add(self, label, value):
        if not isinstance(value, (Satellite, LaunchSite, Orbit, Propagation, Transfer)):
            raise TypeError("mission items must contain a supported mission object")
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
        if not isinstance(value, (Satellite, LaunchSite, Orbit, Propagation, Transfer)):
            raise TypeError("mission items must contain a supported mission object")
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
                    satellite.orbit = value
                    if index > 0 and isinstance(self.items[index - 1].value, Transfer):
                        value.epoch = satellite.epoch
                    else:
                        satellite.epoch = value.epoch
                    results.append((item, satellite))
            elif isinstance(value, Transfer):
                if satellite is None:
                    raise ValueError("add a Satellite before a Transfer in the mission sequence")
                if index == 0 or index + 1 >= len(self.items):
                    raise ValueError("a Transfer needs a preceding and a following mission object")
                start_state = self._state_for_transfer(
                    self.items[index - 1].value, value, is_preceding=True
                )
                end_state = self._state_for_transfer(
                    self.items[index + 1].value, value, is_preceding=False
                )
                value.apply_to(
                    satellite,
                    start_position=start_state[0], end_position=end_state[0],
                    start_velocity=start_state[1], end_velocity=end_state[1],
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
    def _state_for_transfer(item, transfer, *, is_preceding):
        if isinstance(item, LaunchSite):
            if transfer.central_body != "Earth":
                raise ValueError("a LaunchSite transfer must use Earth as its central body")
            return item.state(epoch=transfer.epoch)
        if isinstance(item, Orbit):
            if item.central_body != transfer.central_body:
                raise ValueError("transfer and connected orbit must use the same central body")
            return item.state(transfer.mu)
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
                return item.r_end, velocity
            if item.v_departure is None:
                raise ValueError("following Transfer has no computed departure velocity")
            return item.r_start, item.v_departure
        if isinstance(item, Satellite):
            if item.orbit is None or item.orbit.central_body != transfer.central_body:
                raise ValueError("transfer and connected satellite must use the same central body")
            return item.state(transfer.mu)
        raise TypeError(f"{type(item).__name__} cannot provide a transfer endpoint")


__all__ = [
    "BODY_MU_KM3_S2", "LaunchSite", "Mission", "MissionItem", "Orbit",
    "Propagation", "Satellite", "Transfer",
]
