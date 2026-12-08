"""Grid-search optimization for mission transfer parameters.

Parameter ranges are supplied as ``{item_id: {attribute: values}}``. A range
may be an iterable of explicit values or a ``(minimum, maximum, sample_count)``
tuple, which includes both endpoints.
"""

from copy import deepcopy
import csv
from dataclasses import dataclass
from itertools import product
import math
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from mission import Mission
from objects import LaunchSite, Orbit, Transfer, TRANSFER_TIME_UNITS_S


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
        self.evaluations = []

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
        self.evaluations = []
        keys = [key for key, _values in self.parameter_ranges]
        grids = [values for _key, values in self.parameter_ranges]
        for values in product(*grids):
            parameters = dict(zip(keys, values))
            candidate = deepcopy(self.existing_mission)
            result = None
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
            finally:
                # Include every grid combination, including invalid/infeasible ones.
                self.evaluations.append({"parameters": dict(parameters), "result": result})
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


class MissionOptimizationGUI:
    """Configure and run a grid search against a mission sequence."""

    PARAMS = {
        Orbit: ("a", "e", "i", "raan", "argw", "nu", "p"),
        LaunchSite: ("latitude", "longitude", "altitude_km"),
    }

    def __init__(self, parent, mission, on_result=None):
        self.mission, self.on_result = mission, on_result
        self.window = tk.Toplevel(parent)
        self.window.title("Optimize mission")
        self.window.geometry("760x520")
        self.entries = {}
        self.row_keys = {}
        self.key_rows = {}
        self.selected_item = tk.StringVar()
        self.selected_parameter = tk.StringVar()
        self.time_unit = tk.StringVar(value="day (sidereal)")
        self._build()

    def _build(self):
        frame = ttk.Frame(self.window, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        form = ttk.LabelFrame(frame, text="Optimization parameter", padding=8)
        form.pack(fill=tk.X)
        eligible_types = (Orbit, LaunchSite, Transfer)
        eligible_items = [
            (n, item) for n, item in enumerate(self.mission.items, 1)
            if isinstance(item.value, eligible_types)
        ]
        labels = [f"{n}. {item.label} ({type(item.value).__name__})" for n, item in eligible_items]
        self.item_to_label = dict(zip(labels, (item for _n, item in eligible_items)))
        self.item_combo = ttk.Combobox(form, textvariable=self.selected_item, values=labels, state="readonly", width=37)
        self.item_combo.grid(row=0, column=0, padx=4, pady=4, sticky="ew")
        self.item_combo.bind("<<ComboboxSelected>>", self._item_changed)
        self.parameter_combo = ttk.Combobox(form, textvariable=self.selected_parameter, state="readonly", width=24)
        self.parameter_combo.grid(row=0, column=1, padx=4, pady=4)
        for column, title in enumerate(("Min", "Max", "Entries")):
            ttk.Label(form, text=title).grid(row=1, column=column, sticky="w", padx=4)
        self.minimum, self.maximum, self.count = (ttk.Entry(form, width=17) for _ in range(3))
        for column, entry in enumerate((self.minimum, self.maximum, self.count)):
            entry.grid(row=2, column=column, padx=4, sticky="ew")
        self.count.insert(0, "5")
        ttk.Label(form, text="Lambert transfer time unit").grid(row=3, column=0, sticky="w", padx=4, pady=(6, 0))
        ttk.Combobox(form, textvariable=self.time_unit, values=tuple(TRANSFER_TIME_UNITS_S), state="readonly").grid(row=3, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Button(form, text="Add parameter", command=self._add_parameter).grid(row=3, column=2, padx=4, pady=(6, 0))
        self.parameter_combo.bind("<<ComboboxSelected>>", self._suggest_range)
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)

        self.tree = ttk.Treeview(frame, columns=("parameter", "range", "entries"), show="headings", height=11)
        for col, title in (("parameter", "Mission object / parameter"), ("range", "Range"), ("entries", "Entries")):
            self.tree.heading(col, text=title)
        self.tree.column("parameter", width=330)
        self.tree.column("range", width=230)
        self.tree.column("entries", width=80, anchor=tk.CENTER)
        self.tree.pack(fill=tk.BOTH, expand=True, pady=8)
        self.tree.bind("<Delete>", self._remove_parameter)
        controls = ttk.Frame(frame)
        controls.pack(fill=tk.X)
        self.total_var = tk.StringVar(value="Total mission evaluations: 0")
        ttk.Label(controls, textvariable=self.total_var).pack(side=tk.LEFT)
        ttk.Button(controls, text="Remove selected", command=self._remove_parameter).pack(side=tk.RIGHT, padx=4)
        ttk.Button(controls, text="Optimize", command=self._optimize).pack(side=tk.RIGHT)
        if labels:
            self.selected_item.set(labels[0])
            self._item_changed()

    def _item_changed(self, _event=None):
        item = self.item_to_label.get(self.selected_item.get())
        params = []
        if item:
            for cls, names in self.PARAMS.items():
                if isinstance(item.value, cls):
                    params.extend(names)
            if isinstance(item.value, Transfer):
                params.extend(("epoch", "transfer_time_s") if item.value.method == "Lambert" else (("r_b",) if item.value.method == "Bi-elliptic" else ()))
        self.parameter_combo["values"] = params
        if params:
            self.selected_parameter.set(params[0])
            self._suggest_range()

    def _suggest_range(self, _event=None):
        item = self.item_to_label.get(self.selected_item.get())
        if not item:
            return
        name, obj = self.selected_parameter.get(), item.value
        value = getattr(obj, name, 0)
        if name == "transfer_time_s":
            value /= TRANSFER_TIME_UNITS_S[self.time_unit.get()]
        elif isinstance(value, datetime):
            low = value.strftime("%Y-%m-%d %H:%M")
            high = value.strftime("%Y-%m-%d %H:%M")
            self.minimum.delete(0, tk.END)
            self.minimum.insert(0, low)
            self.maximum.delete(0, tk.END)
            self.maximum.insert(0, high)
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        span = max(abs(value) * 0.1, 1.0)
        for entry, content in ((self.minimum, value - span), (self.maximum, value + span)):
            entry.delete(0, tk.END)
            entry.insert(0, str(content))

    def _add_parameter(self):
        item, name = self.item_to_label.get(self.selected_item.get()), self.selected_parameter.get()
        try:
            if item is None or not name:
                raise ValueError("Choose a mission object and parameter.")
            count = int(self.count.get())
            if count < 1:
                raise ValueError("Entries must be a positive integer.")
            if name == "epoch":
                low = datetime.strptime(self.minimum.get().strip(), "%Y-%m-%d %H:%M")
                high = datetime.strptime(self.maximum.get().strip(), "%Y-%m-%d %H:%M")
                if low > high:
                    raise ValueError("Minimum epoch must not be later than maximum epoch.")
            else:
                low, high = float(self.minimum.get()), float(self.maximum.get())
                if not all(map(math.isfinite, (low, high))) or low > high:
                    raise ValueError("Bounds must be finite and min must not exceed max.")
        except ValueError as exc:
            messagebox.showerror("Invalid range", str(exc), parent=self.window)
            return
        key = (item.item_id, name)
        if key in self.key_rows:
            old_row = self.key_rows.pop(key)
            self.row_keys.pop(old_row, None)
            self.tree.delete(old_row)
        self.entries[key] = (low, high, count)
        row = str(len(self.row_keys))
        self.row_keys[row] = key
        self.key_rows[key] = row
        if name == "epoch":
            range_text = f"{low:%Y-%m-%d %H:%M} to {high:%Y-%m-%d %H:%M}"
        else:
            range_text = f"{low:g} to {high:g}"
        self.tree.insert("", tk.END, iid=row, values=(f"{item.label} ({type(item.value).__name__}) / {name}", range_text, count))
        total = math.prod(spec[2] for spec in self.entries.values())
        self.total_var.set(f"Total mission evaluations: {total}")

    def _remove_parameter(self, _event=None):
        for row in self.tree.selection():
            key = self.row_keys.pop(row)
            self.entries.pop(key, None)
            self.key_rows.pop(key, None)
            self.tree.delete(row)
        total = math.prod(spec[2] for spec in self.entries.values()) if self.entries else 0
        self.total_var.set(f"Total mission evaluations: {total}")

    def _optimize(self):
        if not self.entries:
            messagebox.showerror("No parameters", "Add at least one optimization parameter.", parent=self.window)
            return
        path = filedialog.asksaveasfilename(
            parent=self.window,
            title="Choose mission optimization results file",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        ranges = {}
        for (item_id, name), (low, high, count) in self.entries.items():
            value = (low, high, count)
            if name == "transfer_time_s":
                factor = TRANSFER_TIME_UNITS_S[self.time_unit.get()]
                value = (low * factor, high * factor, count)
            elif name == "epoch":
                timestamps = np.linspace(low.timestamp(), high.timestamp(), count)
                value = [datetime.fromtimestamp(v) for v in timestamps]
            ranges.setdefault(item_id, {})[name] = value
        optimizer = MissionOptimizer(self.mission, ranges)
        result = optimizer.optimize()
        if result is None:
            messagebox.showinfo("Optimization complete", "No feasible mission was found.", parent=self.window)
            self._save_result_csv(None, path, optimizer.evaluations)
            return
        if self.on_result:
            self.on_result(result)
        if not self._save_result_csv(result, path, optimizer.evaluations):
            return
        messagebox.showinfo("Optimization complete", f"Best total Δv: {result.total_dv:.6g} km/s", parent=self.window)

    def _save_result_csv(self, best_result, path, evaluations):
        """Append one CSV row for every parameter combination evaluated."""
        run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        parameter_keys = []
        for evaluation in evaluations:
            for key in evaluation["parameters"]:
                if key not in parameter_keys:
                    parameter_keys.append(key)
        parameter_columns = {
            key: f"Parameter: {self.mission.get(key[0]).label} / {key[1]}"
            for key in parameter_keys
        }
        transfer_items = [item for item in self.mission.items if isinstance(item.value, Transfer)]
        fieldnames = ["Run time", "Evaluation", "Status"]
        fieldnames.extend(parameter_columns.values())
        for item in transfer_items:
            fieldnames.extend((
                f"{item.label}: Δv 1 (km/s)",
                f"{item.label}: Δv 2 (km/s)",
                f"{item.label}: Δv 3 (km/s)",
                f"{item.label}: Transfer total Δv (km/s)",
            ))
        fieldnames.append("Total mission Δv (km/s)")
        rows = []
        for index, evaluation in enumerate(evaluations, 1):
            result = evaluation["result"]
            row = {
                "Run time": run_time,
                "Evaluation": index,
                "Status": "feasible" if result is not None else "infeasible",
            }
            for key, value in evaluation["parameters"].items():
                if isinstance(value, datetime):
                    value = value.strftime("%Y-%m-%d %H:%M")
                row[parameter_columns[key]] = value
            for item in transfer_items:
                maneuvers = result.maneuver_delta_v.get(item.item_id, {}) if result else {}
                ordinal = {"delta_v_departure": 1, "delta_v_intermediate": 2, "delta_v_arrival": 3}
                values = {number: magnitude for name, magnitude in maneuvers.items()
                          if (number := ordinal.get(name)) is not None}
                for number in (1, 2, 3):
                    row[f"{item.label}: Δv {number} (km/s)"] = values.get(number, "")
                row[f"{item.label}: Transfer total Δv (km/s)"] = sum(values.values()) if result else ""
            row["Total mission Δv (km/s)"] = result.total_dv if result else ""
            rows.append(row)
        try:
            existing_rows = []
            if os.path.exists(path) and os.path.getsize(path):
                with open(path, "r", newline="", encoding="utf-8-sig") as stream:
                    reader = csv.DictReader(stream)
                    old_fieldnames = list(reader.fieldnames or [])
                    existing_rows = list(reader)
                fieldnames = old_fieldnames + [name for name in fieldnames if name not in old_fieldnames]
            existing_rows.extend(rows)
            with open(path, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(existing_rows)
        except (OSError, csv.Error) as exc:
            messagebox.showerror("CSV save failed", str(exc), parent=self.window)
            return False
        return True


__all__.append("MissionOptimizationGUI")
