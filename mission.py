"""Mission sequence orchestration."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import count
import math

from objects import (
    BODY_MU_KM3_S2, LaunchSite, Orbit, Propagation,
    Satellite, Transfer, _center_state_in_frame, _convert_body_state,
)
import util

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
                transfer_epoch = value.epoch or datetime.now()
                start_state = self._state_for_transfer(
                    self.items[index - 1].value, value, is_preceding=True,
                    epoch=transfer_epoch,
                )
                end_item = self.items[index + 1].value
                if isinstance(end_item, Orbit):
                    end_state = self._target_orbit_state(
                        end_item, value, transfer_epoch,
                        propagate=value.propagate_target_orbit,
                    )
                    end_position, end_velocity, target_r, target_v = end_state
                else:
                    end_state = self._state_for_transfer(
                        end_item, value, is_preceding=False,
                        epoch=transfer_epoch,
                    )
                    end_position, end_velocity = end_state
                transfer_result = value.apply_to(
                    satellite,
                    start_position=start_state[0], end_position=end_position,
                    start_velocity=start_state[1], end_velocity=end_velocity,
                )
                if (isinstance(end_item, Orbit) and value.propagate_target_orbit
                        and transfer_result[2] is not None):
                    self._advance_orbit(
                        end_item, target_r, target_v,
                        arrival_epoch=transfer_epoch + timedelta(seconds=value.transfer_time_s),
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
            center_r, center_v = _center_state_in_frame(
                "Earth", transfer.central_body, epoch or transfer.epoch
            )
            return center_r + r, center_v + v
        if isinstance(item, Orbit):
            r, v = item.state()
            center_r, center_v = _center_state_in_frame(
                item.central_body, transfer.central_body, epoch or transfer.epoch
            )
            return center_r + r, center_v + v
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
            center_r, center_v = _center_state_in_frame(
                item.orbit.central_body, transfer.central_body,
                epoch or item.epoch or transfer.epoch,
            )
            return center_r + r, center_v + v
        raise TypeError(f"{type(item).__name__} cannot provide a transfer endpoint")

    @staticmethod
    def _target_orbit_state(orbit, transfer, epoch, *, propagate):
        """Return the target orbit state expressed in the transfer frame."""
        r, v = orbit.state()
        center_r, center_v = _center_state_in_frame(
            orbit.central_body, transfer.central_body, epoch
        )
        if propagate:
            duration = transfer.transfer_time_s
            if orbit.central_body != transfer.central_body:
                center_r, center_v = util.kepler_universal(
                    center_r, center_v, duration, transfer.mu
                )
            r, v = util.kepler_universal(
                r, v, duration, BODY_MU_KM3_S2[orbit.central_body]
            )
        return center_r + r, center_v + v, r, v

    @staticmethod
    def _advance_orbit(orbit, r, v, *, arrival_epoch):
        """Update the target orbit to its propagated arrival state."""
        mu = BODY_MU_KM3_S2[orbit.central_body]
        a, p, e, inc, raan, argw, nu = util.rv_to_coe(r, v, mu)
        orbit.a = 0.0 if not math.isfinite(a) else a
        orbit.p = p
        orbit.e = e
        orbit.i, orbit.raan, orbit.argw, orbit.nu = map(
            math.degrees, (inc, raan, argw, nu)
        )
        orbit.epoch = arrival_epoch
        orbit._propagation_applied = True
