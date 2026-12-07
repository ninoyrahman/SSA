"""Mission sequence orchestration and grid optimization."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import count, product
from multiprocessing import Pool, cpu_count
import math

import numpy as np

from objects import (
    BODY_MU_KM3_S2, TRANSFER_TIME_UNITS_S, LaunchSite, Orbit, Propagation,
    Satellite, Transfer, _convert_body_state,
)


def _score_mission_candidate(mission, specs, values):
    """Run one optimization candidate and return its total Lambert Δv."""
    try:
        candidate_mission = deepcopy(mission)
        chosen = []
        for (item_index, parameter, _candidates, time_unit), candidate in zip(specs, values):
            obj = candidate_mission.items[item_index].value
            if isinstance(obj, Transfer):
                if parameter == "Epoch":
                    obj.epoch = candidate
                elif parameter == "Transfer time":
                    if time_unit not in TRANSFER_TIME_UNITS_S:
                        raise ValueError(f"time_unit must be one of: {', '.join(TRANSFER_TIME_UNITS_S)}")
                    seconds = float(candidate) * TRANSFER_TIME_UNITS_S[time_unit]
                    obj.transfer_time_s = obj.transfer_time_start = obj.transfer_time_end = seconds
                    obj.time_unit = time_unit
                    obj.number_entries = 1
                else:
                    raise ValueError(f"unsupported Transfer optimization parameter: {parameter}")
            elif isinstance(obj, Orbit):
                if parameter not in ("a", "e", "i", "raan", "argw", "nu"):
                    raise ValueError(f"unsupported Orbit optimization parameter: {parameter}")
                setattr(obj, parameter, float(candidate))
                if parameter in ("a", "e"):
                    if math.isclose(obj.e, 1.0, abs_tol=1e-10):
                        raise ValueError("Optimizing a/e through parabolic eccentricity requires an explicit p value")
                    obj.p = obj.a * (1.0 - obj.e**2)
                    if obj.p <= 0:
                        raise ValueError("Orbit parameter combination produces a nonpositive semi-latus rectum")
            else:
                raise ValueError("optimization parameters must target an Orbit or Transfer")
            shown_value = f"{candidate:g} {time_unit}" if parameter == "Transfer time" else candidate
            chosen.append((candidate_mission.items[item_index].label, parameter, shown_value))

        candidate_mission.run()
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return None

    transfer_totals = []
    for mission_item in candidate_mission.items:
        transfer = mission_item.value
        if not isinstance(transfer, Transfer) or transfer.method != "Lambert":
            continue
        valid_totals = [
            float(np.linalg.norm(solution["delta_v_departure"])
                  + np.linalg.norm(solution["delta_v_arrival"]))
            for solution in transfer.solutions
            if solution["error"] is None
            and solution["delta_v_departure"] is not None
            and solution["delta_v_arrival"] is not None
        ]
        if not valid_totals:
            return None
        transfer_totals.append(min(valid_totals))
    if not transfer_totals:
        return None
    return sum(transfer_totals), [
        (name, f"{parameter} = {value}") for name, parameter, value in chosen
    ]


def _optimize_mission_epoch_group(mission, specs, epoch_positions, epoch_values):
    """Evaluate all non-epoch values for one fixed epoch combination."""
    other_positions = [index for index in range(len(specs)) if index not in epoch_positions]
    other_ranges = [specs[index][2] for index in other_positions]
    best = None
    evaluated = 0
    for other_values in product(*other_ranges):
        evaluated += 1
        values = [None] * len(specs)
        for index, value in zip(epoch_positions, epoch_values):
            values[index] = value
        for index, value in zip(other_positions, other_values):
            values[index] = value
        result = _score_mission_candidate(mission, specs, values)
        if result is not None and (best is None or result[0] < best["total"]):
            best = {"total": result[0], "parameters": result[1]}
    return best, evaluated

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

    def optimize_mission(self, specs):
        """Grid-search mission parameters and minimize total Lambert Δv.

        Each spec is ``(item_index, parameter, values, time_unit)``. Transfer
        times are supplied in ``time_unit``; epoch values are datetimes.
        When epochs are among the optimized parameters, independent epoch
        combinations are evaluated in parallel.
        """
        epoch_positions = [
            index for index, spec in enumerate(specs) if spec[1] == "Epoch"
        ]
        evaluated = 0
        if epoch_positions:
            epoch_combinations = product(*(specs[index][2] for index in epoch_positions))
            args = [
                (self, specs, epoch_positions, epoch_values)
                for epoch_values in epoch_combinations
            ]
            if len(args) > 1:
                with Pool(min(cpu_count(), len(args))) as pool:
                    results = pool.starmap(_optimize_mission_epoch_group, args)
            else:
                results = [_optimize_mission_epoch_group(*args[0])]
        else:
            results = [_optimize_mission_epoch_group(
                self, specs, [], (),
            )]

        best = None
        for group_best, group_evaluated in results:
            evaluated += group_evaluated
            if group_best is not None and (best is None or group_best["total"] < best["total"]):
                best = group_best
        if best is not None:
            best["evaluated"] = evaluated
        return best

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
