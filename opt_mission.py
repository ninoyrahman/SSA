"""Grid-search optimization for mission transfer parameters.

Parameter ranges are supplied as ``{item_id: {attribute: values}}``. A range
may be an iterable of explicit values or a ``(minimum, maximum, sample_count)``
tuple, which includes both endpoints.
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from mission import Mission
from objects import Transfer


@dataclass
class OptimizationResult:
    """The best feasible mission found by :class:`MissionOptimizer`."""

    total_dv: float
    parameters: dict
    maneuver_delta_v: dict
    mission: Mission

    @property
    def individual_maneuver_delta_v(self):
        """Alias spelling out that ``maneuver_delta_v`` is grouped by transfer."""
        return self.maneuver_delta_v


class MissionOptimizer:
    """Exhaustively evaluate a mission over one or more parameter grids."""

    def __init__(self, existing_mission, parameter_ranges):
        if not isinstance(existing_mission, Mission):
            raise TypeError("existing_mission must be a Mission")
        self.existing_mission = deepcopy(existing_mission)
        self.parameter_ranges = self._normalize_ranges(parameter_ranges)

    @staticmethod
    def _normalize_ranges(parameter_ranges):
        if not hasattr(parameter_ranges, "items") or not parameter_ranges:
            raise ValueError("parameter_ranges must map mission item IDs to parameter ranges")
        normalized = []
        for item_id, parameters in parameter_ranges.items():
            if not hasattr(parameters, "items") or not parameters:
                raise ValueError(f"ranges for mission item {item_id!r} must be a nonempty mapping")
            for name, spec in parameters.items():
                if isinstance(spec, tuple) and len(spec) == 3:
                    minimum, maximum, count = spec
                    count = int(count)
                    minimum, maximum = float(minimum), float(maximum)
                    if (count < 1 or not math.isfinite(minimum)
                            or not math.isfinite(maximum) or minimum > maximum):
                        raise ValueError(f"invalid range for {name!r}")
                    values = (np.linspace(minimum, maximum, count).tolist()
                              if count > 1 else [minimum])
                else:
                    try:
                        values = list(spec)
                    except TypeError as exc:
                        raise TypeError(
                            f"range for {name!r} must be values or (min, max, count)"
                        ) from exc
                    if not values:
                        raise ValueError(f"range for {name!r} cannot be empty")
                normalized.append(((item_id, name), values))
        return normalized

    def optimize(self):
        """Return the lowest finite total-Δv feasible mission, or ``None``."""
        best_result = None
        keys = [key for key, _values in self.parameter_ranges]
        grids = [values for _key, values in self.parameter_ranges]
        for values in product(*grids):
            parameters = dict(zip(keys, values))
            candidate = deepcopy(self.existing_mission)
            try:
                for (item_id, name), value in parameters.items():
                    mission_item = candidate.get(item_id)
                    if not hasattr(mission_item.value, name):
                        raise AttributeError(
                            f"{type(mission_item.value).__name__} has no parameter {name!r}"
                        )
                    setattr(mission_item.value, name, value)
                result = self.evaluate(candidate, parameters)
            except Exception:
                # Invalid combinations and failed trajectory calculations are skipped.
                continue
            if result is not None and (
                best_result is None or result.total_dv < best_result.total_dv
            ):
                best_result = result
        return best_result

    def evaluate(self, candidate, parameters=None):
        """Run a candidate mission and collect every transfer maneuver vector."""
        candidate = deepcopy(candidate)
        candidate.run()
        maneuvers = {}
        total_dv = 0.0
        for item in candidate.items:
            transfer = item.value
            if not isinstance(transfer, Transfer):
                continue
            solutions = transfer.solutions
            if not solutions or solutions[-1].get("error"):
                return None
            solution = solutions[-1]
            vectors = {}
            for name in ("delta_v_departure", "delta_v_intermediate", "delta_v_arrival"):
                vector = solution.get(name)
                if vector is None:
                    # A missing arrival vector means Δv cannot be assessed.
                    if name != "delta_v_intermediate":
                        return None
                    continue
                vector = np.asarray(vector, dtype=float)
                if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                    return None
                magnitude = float(np.linalg.norm(vector))
                if not math.isfinite(magnitude):
                    return None
                vectors[name] = magnitude
                total_dv += magnitude
            maneuvers[item.item_id] = vectors
        if not math.isfinite(total_dv):
            return None
        return OptimizationResult(
            total_dv=total_dv,
            parameters=dict(parameters or {}),
            maneuver_delta_v=maneuvers,
            mission=candidate,
        )

    def evaluate_lambert(self, candidate, parameters=None):
        """Evaluate a mission containing Lambert transfers.

        ``Mission.run`` resolves endpoint states at their respective epochs and
        uses the transfer's Lambert solver, so this follows the same execution
        path as normal mission evaluation.
        """
        return self.evaluate(candidate, parameters)

    def evaluate_bi_elliptic(self, candidate, parameters=None):
        """Evaluate bi-elliptic transfers using their three maneuver vectors."""
        return self.evaluate(candidate, parameters)


__all__ = ["MissionOptimizer", "OptimizationResult"]
