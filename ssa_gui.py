"""Tkinter interface for running util and maneuver tests interactively."""

import contextlib
import io
import inspect
import math
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime

import numpy as np

from PIL import Image, ImageTk

import test_maneuvers
import test_orbit_det
import test_propagate
import test_util
from lunar_transfer import lunar_transfer_gui
from mars_transfer import mars_transfer_gui
from objects import (
    BODY_DEFAULT_ORBIT_A_KM, BODY_MU_KM3_S2, TRANSFER_TIME_UNITS_S, LaunchSite, Orbit,
    Propagation, Satellite, Transfer,
)
from mission import Mission


EARTH_MU_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.137


class TestGUI:
    def __init__(self, root):
        self.root = root
        root._ssa_test_gui = self
        self.root.title("SSA Test Runner")
        self.root.geometry("800x520")
        self.gif_path = None
        self.gif_source = None
        self.gif_frame = 0
        self.gif_photo = None
        self.gif_duration = 100
        self.gif_after_id = None
        self.gif_animated = False

        menu_bar = tk.Menu(root)
        file_menu = tk.Menu(menu_bar, tearoff=False)
        file_menu.add_command(
            label="Open image...",
            command=self.open_gif,
            accelerator="Ctrl+O",
        )
        menu_bar.add_cascade(label="File", menu=file_menu)
        root.configure(menu=menu_bar)
        root.bind("<Control-o>", lambda _event: self.open_gif())
        self.test_groups = {
            "Util": self._get_tests(test_util),
            "Maneuvers": self._get_tests(test_maneuvers),
            "Orbit Determination": self._get_tests(test_orbit_det),
            "Propagate": self._get_tests(test_propagate),
        }
        action_menu = tk.Menu(menu_bar, tearoff=False)
        action_suites = (
            ("Util", "Util"),
            ("Maneuver", "Maneuvers"),
            ("Orbit Determination", "Orbit Determination"),
            ("Propagate", "Propagate"),
        )
        for menu_label, suite_name in action_suites:
            suite_menu = tk.Menu(action_menu, tearoff=False)
            suite_menu.add_command(
                label="All tests",
                command=lambda suite=suite_name:
                    self.run_named_test(suite, "All tests"),
            )
            suite_menu.add_separator()
            for test_name in self.test_groups[suite_name]:
                suite_menu.add_command(
                    label=test_name,
                    command=lambda suite=suite_name, name=test_name:
                        self.run_named_test(suite, name),
                )
            action_menu.add_cascade(label=menu_label, menu=suite_menu)
        menu_bar.add_cascade(label="Action", menu=action_menu)

        optimize_menu = tk.Menu(menu_bar, tearoff=False)
        optimize_menu.add_command(
            label="lunar_transfer",
            command=lambda: self.run_transfer_gui("Lunar transfer", lunar_transfer_gui),
        )
        optimize_menu.add_command(
            label="mars_transfer",
            command=lambda: self.run_transfer_gui("Mars transfer", mars_transfer_gui),
        )
        menu_bar.add_cascade(label="Optimize", menu=optimize_menu)

        objects_menu = tk.Menu(menu_bar, tearoff=False)
        object_templates = (
            ("Satellite", self._new_satellite),
            ("Launch site", self._new_launch_site),
            ("Orbit", self._new_orbit),
        )
        for label, factory in object_templates:
            objects_menu.add_command(
                label=label,
                command=lambda name=label, make=factory: self.add_mission_object(name, make()),
            )
        transfer_menu = tk.Menu(objects_menu, tearoff=False)
        for label, method in (
            ("Lambert transfer", "Lambert"),
            ("Hohmann transfer", "Hohmann"),
            ("Bi-elliptic transfer", "Bi-elliptic"),
        ):
            transfer_menu.add_command(
                label=label,
                command=lambda name=label, transfer_method=method:
                    self.add_mission_object(name, self._new_transfer(transfer_method)),
            )
        objects_menu.add_cascade(label="Transfer", menu=transfer_menu)
        menu_bar.add_cascade(label="Mission Objects", menu=objects_menu)

        self.suite_selection = tk.StringVar(value="Util")
        self.test_selection = tk.StringVar()

        output_frame = ttk.Frame(root, padding=(10, 0, 10, 10))
        output_frame.pack(fill=tk.BOTH, expand=True)
        self.output_tabs = ttk.Notebook(output_frame)
        self.output_tabs.pack(fill=tk.BOTH, expand=True)

        mission_frame = ttk.Frame(self.output_tabs, padding=10)
        self.output_tabs.add(mission_frame, text="Mission")
        ttk.Label(
            mission_frame,
            text="Mission sequence (each neighboring item is connected)",
        ).pack(anchor=tk.W)
        self.mission_list = tk.Listbox(
            mission_frame, activestyle="dotbox", exportselection=False, height=10
        )
        self.mission_list.pack(fill=tk.BOTH, expand=True, pady=(2, 8))
        mission_controls = ttk.Frame(mission_frame)
        mission_controls.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        ttk.Label(
            mission_controls,
            text="Add in sequence from Mission Objects; double-click to edit.",
        ).pack(side=tk.LEFT, anchor=tk.W)
        ttk.Button(
            mission_controls, text="Run mission", command=self.run_mission
        ).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            mission_controls, text="Move up", command=lambda: self.move_selected_mission_object(-1)
        ).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            mission_controls, text="Move down", command=lambda: self.move_selected_mission_object(1)
        ).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            mission_controls, text="Delete selected", command=self.delete_selected_mission_object
        ).pack(side=tk.RIGHT)
        self.mission_list.bind("<Delete>", self.delete_selected_mission_object)
        self.mission_list.bind("<Alt-Up>", lambda _event: self.move_selected_mission_object(-1))
        self.mission_list.bind("<Alt-Down>", lambda _event: self.move_selected_mission_object(1))
        self.mission_list.bind("<Double-Button-1>", self.edit_selected_mission_object)
        self.mission = Mission()

        text_frame = ttk.Frame(self.output_tabs)
        self.output_tabs.add(text_frame, text="Output")
        self.output = tk.Text(text_frame, wrap=tk.WORD, state=tk.DISABLED)
        output_controls = ttk.Frame(text_frame)
        output_controls.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=4)
        ttk.Button(
            output_controls, text="Clear output", command=self.clear_output
        ).pack(side=tk.RIGHT)
        scrollbar = ttk.Scrollbar(
            text_frame, orient=tk.VERTICAL, command=self.output.yview
        )
        self.output.configure(yscrollcommand=scrollbar.set)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        gif_frame = ttk.Frame(self.output_tabs)
        self.gif_preview_frame = gif_frame
        self.output_tabs.add(gif_frame, text="Preview")
        self.gif_canvas = tk.Canvas(gif_frame, background="white")
        gif_xscroll = ttk.Scrollbar(
            gif_frame, orient=tk.HORIZONTAL, command=self.gif_canvas.xview
        )
        gif_yscroll = ttk.Scrollbar(
            gif_frame, orient=tk.VERTICAL, command=self.gif_canvas.yview
        )
        self.gif_canvas.configure(
            xscrollcommand=gif_xscroll.set,
            yscrollcommand=gif_yscroll.set,
        )
        self.gif_canvas.bind("<Configure>", self._resize_gif_frame)
        self.gif_canvas.grid(row=0, column=0, sticky="nsew")
        gif_yscroll.grid(row=0, column=1, sticky="ns")
        gif_xscroll.grid(row=1, column=0, sticky="ew")
        gif_frame.rowconfigure(0, weight=1)
        gif_frame.columnconfigure(0, weight=1)

    @staticmethod
    def _new_satellite():
        return Satellite(
            name="Satellite",
            orbit=Orbit(a=BODY_DEFAULT_ORBIT_A_KM["Earth"]),
        )

    @staticmethod
    def _new_launch_site():
        return LaunchSite()

    @staticmethod
    def _new_orbit():
        return Orbit(a=BODY_DEFAULT_ORBIT_A_KM["Earth"])

    @staticmethod
    def _new_propagation():
        orbit = Orbit(a=EARTH_RADIUS_KM + 200.0)
        r0, v0 = orbit.state(EARTH_MU_KM3_S2)
        return Propagation(r0=r0, v0=v0, mu=EARTH_MU_KM3_S2,
                           duration_s=3600.0, step_s=60.0)

    @staticmethod
    def _new_transfer(method="Lambert"):
        return Transfer(
            r_start=(7000.0, 0.0, 0.0),
            r_end=(0.0, 8000.0, 0.0),
            transfer_time_s=1800.0,
            mu=EARTH_MU_KM3_S2,
            method=method,
            name=f"{method} transfer",
            r_b=20000.0 if method == "Bi-elliptic" else None,
            r_b_start=20000.0 if method == "Bi-elliptic" else None,
            r_b_end=100000.0 if method == "Bi-elliptic" else None,
            r_b_number_entries=10,
            time_unit=("sec" if method == "Lambert" else "day (sidereal)"),
        )

    def add_mission_object(self, label, mission_object):
        """Append a selected object template to the Mission tab."""
        try:
            self.mission.add(label, mission_object)
        except ValueError as exc:
            messagebox.showerror("Invalid mission sequence", str(exc), parent=self.root)
            return
        self._refresh_mission_list()
        self.output_tabs.select(self.mission_list.master)

    def delete_selected_mission_object(self, _event=None):
        """Remove the selected item from the mission and its object model."""
        selected = self.mission_list.curselection()
        if not selected:
            return
        index = selected[0]
        item = self.mission.items[index]
        try:
            self.mission.remove(item.item_id)
        except ValueError as exc:
            messagebox.showerror("Cannot delete object", str(exc), parent=self.root)
            return
        self._refresh_mission_list()
        if self.mission.items:
            self.mission_list.selection_set(min(index, len(self.mission.items) - 1))

    def move_selected_mission_object(self, offset):
        """Move the selected mission item up or down one position."""
        selected = self.mission_list.curselection()
        if not selected:
            return
        index = selected[0]
        destination = index + offset
        if destination < 0 or destination >= len(self.mission.items):
            return
        item = self.mission.items[index]
        try:
            self.mission.move(item.item_id, destination)
        except ValueError as exc:
            messagebox.showerror("Invalid mission sequence", str(exc), parent=self.root)
            return
        self._refresh_mission_list()
        self.mission_list.selection_set(destination)

    def _refresh_mission_list(self):
        self.mission_list.delete(0, tk.END)
        for row, item in enumerate(self.mission.items, start=1):
            self.mission_list.insert(row - 1, f"{row}. {item.label} — {item.value!r}")

    def run_mission(self):
        """Execute the mission sequence and refresh updated object parameters."""
        try:
            self.mission.run()
        except (TypeError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Mission execution failed", str(exc), parent=self.root)
            self._refresh_mission_list()
            return
        self._refresh_mission_list()
        self.output_tabs.select(1)
        self._write_output("\n> Mission run\n")
        for item in self.mission.items:
            transfer = item.value
            if not isinstance(transfer, Transfer):
                continue
            self._write_output(f"{item.label} method: {transfer.method}\n")
            best_solution = None
            for solution in transfer.solutions:
                duration = solution["transfer_time_s"] / TRANSFER_TIME_UNITS_S[transfer.time_unit]
                if solution["error"] is not None:
                    if "r_b" in solution:
                        self._write_output(
                            f"{item.label} (r_b={solution['r_b']:g} km): "
                            f"no solution — {solution['error']}\n"
                        )
                        continue
                    self._write_output(
                        f"{item.label} ({duration:g} {transfer.time_unit}): "
                        f"no solution — {solution['error']}\n"
                    )
                    continue
                departure = solution["delta_v_departure"]
                arrival = solution["delta_v_arrival"]
                intermediate = solution.get("delta_v_intermediate")
                departure_text = np.array2string(departure, precision=6)
                arrival_text = (
                    "unavailable" if arrival is None
                    else np.array2string(arrival, precision=6)
                )
                departure_mag = np.linalg.norm(departure)
                arrival_mag = None if arrival is None else np.linalg.norm(arrival)
                intermediate_mag = None if intermediate is None else np.linalg.norm(intermediate)
                total_dv = None if arrival_mag is None else departure_mag + arrival_mag + (intermediate_mag or 0.0)
                candidate_label = (
                    f", r_b={solution['r_b']:g} km" if "r_b" in solution else ""
                )
                self._write_output(
                    f"{item.label} ({duration:g} {transfer.time_unit}{candidate_label}):\n"
                    f"  Departure Δv: {departure_text} km/s "
                    f"(magnitude {departure_mag:.6f} km/s)\n"
                    f"  Arrival Δv:   {arrival_text}"
                    + ("\n" if arrival_mag is None else
                       f" km/s (magnitude {arrival_mag:.6f} km/s)\n")
                    + ("" if intermediate is None else
                       f"  Intermediate Δv: {np.array2string(intermediate, precision=6)} km/s "
                       f"(magnitude {intermediate_mag:.6f} km/s)\n")
                    + ("  Total Δv: unavailable (arrival Δv unavailable)\n" if total_dv is None else
                       f"  Total Δv: {total_dv:.6f} km/s\n")
                )
                if total_dv is not None and (best_solution is None or total_dv < best_solution[0]):
                    best_solution = (total_dv, duration, solution.get("r_b"))
            if best_solution is None:
                self._write_output(f"{item.label}: no complete Δv result available for minimum-total-Δv selection.\n")
            else:
                self._write_output(
                    f"{item.label}: minimum total Δv {best_solution[0]:.6f} km/s "
                    f"at {best_solution[1]:g} {transfer.time_unit}"
                    + ("" if best_solution[2] is None else f" (r_b={best_solution[2]:g} km)")
                    + ".\n"
                )
        messagebox.showinfo(
            "Mission complete",
            "Mission steps completed. Lambert velocity changes are shown in the Output tab.",
            parent=self.root,
        )

    def edit_selected_mission_object(self, _event=None):
        """Open a type-specific editor for the selected mission object."""
        selected = self.mission_list.curselection()
        if not selected:
            return
        index = selected[0]
        item = self.mission.items[index]
        label, obj = item.label, item.value
        fields = self._mission_object_fields(obj)
        if fields is None:
            messagebox.showerror(
                "Cannot edit object", f"No editor is available for {type(obj).__name__}.",
                parent=self.root,
            )
            return

        window = tk.Toplevel(self.root)
        window.title(f"Edit {label}")
        window.transient(self.root)
        window.grab_set()
        entries = {}
        form = ttk.Frame(window, padding=12)
        form.pack(fill=tk.BOTH, expand=True)
        for row, (key, caption, value) in enumerate(fields):
            ttk.Label(form, text=caption).grid(row=row, column=0, sticky=tk.W, padx=(0, 10), pady=3)
            if key == "propagate_target_orbit":
                entry = tk.BooleanVar(value=bool(value))
                control = ttk.Checkbutton(form, variable=entry)
                control.grid(row=row, column=1, sticky=tk.W, pady=3)
                entries[key] = entry
                continue
            elif key == "central_body":
                entry = ttk.Combobox(
                    form, values=tuple(BODY_MU_KM3_S2), state="readonly", width=33
                )
                entry.set(value)
                entry.bind("<<ComboboxSelected>>", lambda event, fields=entries: self._update_body_mu(event, fields))
                if isinstance(obj, (Orbit, Satellite)):
                    previous_body = [value]
                    entry.bind(
                        "<<ComboboxSelected>>",
                        lambda event, fields=entries, previous=previous_body:
                            self._update_orbit_default_radius(event, fields, previous),
                        add="+",
                    )
            elif key == "time_unit":
                entry = ttk.Combobox(
                    form, values=tuple(TRANSFER_TIME_UNITS_S), state="readonly", width=33
                )
                entry.set(value)
                previous_unit = [value]
                entry.bind(
                    "<<ComboboxSelected>>",
                    lambda event, fields=entries, previous=previous_unit:
                        self._update_transfer_time_unit(event, fields, previous),
                )
            else:
                entry = ttk.Entry(form, width=36)
                entry.insert(0, "" if value is None else str(value))
                if key == "mu" or (isinstance(obj, Transfer) and key in ("r_start", "r_end")):
                    entry.configure(state="readonly")
            entry.grid(row=row, column=1, sticky=tk.EW, pady=3)
            entries[key] = entry
        form.columnconfigure(1, weight=1)

        def save():
            try:
                updated = self._build_mission_object(obj, entries)
                self.mission.replace(item.item_id, updated)
            except (TypeError, ValueError) as exc:
                messagebox.showerror("Invalid parameter", str(exc), parent=window)
                return
            self._refresh_mission_list()
            self.mission_list.selection_set(index)
            window.destroy()

        buttons = ttk.Frame(form)
        buttons.grid(row=len(fields), column=0, columnspan=2, sticky=tk.E, pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(buttons, text="Save", command=save).pack(side=tk.RIGHT)

    @staticmethod
    def _mission_object_fields(obj):
        def field(key, caption, value):
            return key, caption, value

        if isinstance(obj, Satellite):
            orbit = obj.orbit
            return [
                field("name", "Name", obj.name),
                field("epoch", "Epoch (ISO, optional)", obj.epoch),
                field("central_body", "Central body", orbit.central_body if orbit else "Earth"),
                field("mass_kg", "Mass (kg, optional)", obj.mass_kg),
                field("a", "Orbit semimajor axis (km)", orbit.a if orbit else BODY_DEFAULT_ORBIT_A_KM["Earth"]),
                field("e", "Orbit eccentricity", orbit.e if orbit else 0),
                field("i", "Orbit inclination (deg)", orbit.i if orbit else 0),
                field("raan", "Orbit RAAN (deg)", orbit.raan if orbit else 0),
                field("argw", "Orbit argument of periapsis (deg)", orbit.argw if orbit else 0),
                field("nu", "Orbit true anomaly (deg)", orbit.nu if orbit else 0),
                field("orbit_epoch", "Orbit epoch (ISO, optional)", orbit.epoch if orbit else None),
            ]
        if isinstance(obj, Orbit):
            return [
                field("a", "Semimajor axis (km)", obj.a),
                field("e", "Eccentricity", obj.e),
                field("i", "Inclination (deg)", obj.i),
                field("raan", "RAAN (deg)", obj.raan),
                field("argw", "Argument of periapsis (deg)", obj.argw),
                field("nu", "True anomaly (deg)", obj.nu),
                field("p", "Semi-latus rectum (km, optional)", obj.p),
                field("epoch", "Epoch (ISO, optional)", obj.epoch),
                field("central_body", "Central body", obj.central_body),
                field("propagation_duration_s", "Child propagation duration (s, optional)", obj.propagation.duration_s if obj.propagation else None),
                field("propagation_step_s", "Child propagation step (s)", obj.propagation.step_s if obj.propagation else 60.0),
            ]
        if isinstance(obj, LaunchSite):
            return [
                field("name", "Name", obj.name),
                field("latitude", "Latitude (deg)", obj.latitude),
                field("longitude", "Longitude (deg)", obj.longitude),
                field("altitude_km", "Altitude (km)", obj.altitude_km),
                field("epoch", "Epoch (ISO, optional)", obj.epoch),
            ]
        if isinstance(obj, Propagation):
            return [
                field("r0", "Initial position r0 (km, x,y,z)", ", ".join(map(str, obj.r0))),
                field("v0", "Initial velocity v0 (km/s, x,y,z)", ", ".join(map(str, obj.v0))),
                field("mu", "Gravitational parameter (km³/s²)", obj.mu),
                field("central_body", "Central body", obj.central_body),
                field("duration_s", "Duration (s)", obj.duration_s),
                field("step_s", "Step (s)", obj.step_s),
                field("epoch", "Epoch (ISO, optional)", obj.epoch),
            ]
        if isinstance(obj, Transfer):
            fields = [
                field("r_start", "Start position (km; preceding item)", ", ".join(map(str, obj.r_start))),
                field("r_end", "End position (km; following item)", ", ".join(map(str, obj.r_end))),
            ]
            if obj.method == "Lambert":
                fields.extend([
                    field("transfer_time_start", "Start", obj.transfer_time_start / TRANSFER_TIME_UNITS_S[obj.time_unit]),
                    field("transfer_time_end", "End", obj.transfer_time_end / TRANSFER_TIME_UNITS_S[obj.time_unit]),
                    field("number_entries", "Number of entries", obj.number_entries),
                    field("time_unit", "Transfer time unit", obj.time_unit),
                    field("propagate_target_orbit", "Propagate target orbit during transfer", obj.propagate_target_orbit),
                ])
            if obj.method == "Bi-elliptic":
                fields[2:2] = [
                    field("r_b_start", "Bi-elliptic apoapsis minimum (km)", obj.r_b_start),
                    field("r_b_end", "Bi-elliptic apoapsis maximum (km)", obj.r_b_end),
                    field("r_b_number_entries", "Number of entries", obj.r_b_number_entries),
                ]
            fields.extend([
                field("mu", "Gravitational parameter (km³/s²)", obj.mu),
                field("central_body", "Central body", obj.central_body),
                field("name", "Name", obj.name),
                field("epoch", "Epoch (ISO, optional)", obj.epoch),
            ])
            if obj.method == "Lambert":
                fields.insert(-2, field("direction", "Direction (+1 short, -1 long)", obj.direction))
            return fields
        return None

    @staticmethod
    def _build_mission_object(obj, entries):
        def text(key):
            return str(entries[key].get()).strip()

        def optional_float(key):
            value = text(key)
            return None if not value else float(value)

        def epoch_value(key):
            value = text(key)
            return None if not value else datetime.fromisoformat(value)

        def vector(key):
            result = [float(part.strip()) for part in text(key).split(",")]
            if len(result) != 3:
                raise ValueError(f"{key} must contain three comma-separated numbers")
            return result

        if isinstance(obj, Satellite):
            orbit = Orbit(
                a=float(text("a")), e=float(text("e")), i=float(text("i")),
                raan=float(text("raan")), argw=float(text("argw")), nu=float(text("nu")),
                p=obj.orbit.p if obj.orbit and math.isclose(float(text("e")), 1.0, abs_tol=1e-10) else None,
                epoch=epoch_value("orbit_epoch"),
                central_body=text("central_body"),
            )
            return Satellite(text("name"), orbit, epoch_value("epoch"), optional_float("mass_kg"))
        if isinstance(obj, Orbit):
            eccentricity = float(text("e"))
            duration = optional_float("propagation_duration_s")
            body = text("central_body")
            return Orbit(
                a=float(text("a")), e=eccentricity, i=float(text("i")),
                raan=float(text("raan")), argw=float(text("argw")), nu=float(text("nu")),
                p=optional_float("p") if math.isclose(eccentricity, 1.0, abs_tol=1e-10) else None,
                epoch=epoch_value("epoch"),
                central_body=body,
                propagation=(None if duration is None else Propagation(
                    r0=[1.0, 0.0, 0.0], v0=[0.0, 1.0, 0.0],
                    mu=BODY_MU_KM3_S2[body], duration_s=duration,
                    step_s=float(text("propagation_step_s")),
                    epoch=epoch_value("epoch"), central_body=body,
                )),
            )
        if isinstance(obj, LaunchSite):
            return LaunchSite(
                latitude=float(text("latitude")), longitude=float(text("longitude")),
                altitude_km=float(text("altitude_km")), epoch=epoch_value("epoch"), name=text("name"),
            )
        if isinstance(obj, Propagation):
            return Propagation(
                r0=vector("r0"), v0=vector("v0"), mu=float(text("mu")),
                duration_s=float(text("duration_s")), step_s=float(text("step_s")),
                epoch=epoch_value("epoch"), central_body=text("central_body"),
            )
        if isinstance(obj, Transfer):
            if obj.method == "Lambert":
                time_unit = text("time_unit")
                duration_start = float(text("transfer_time_start")) * TRANSFER_TIME_UNITS_S[time_unit]
                duration_end = float(text("transfer_time_end")) * TRANSFER_TIME_UNITS_S[time_unit]
                duration = duration_start
                number_entries = int(text("number_entries"))
                propagate_target_orbit = bool(entries["propagate_target_orbit"].get())
            else:
                time_unit = obj.time_unit
                duration = obj.transfer_time_s
                duration_start = obj.transfer_time_start
                duration_end = obj.transfer_time_end
                number_entries = obj.number_entries
                propagate_target_orbit = obj.propagate_target_orbit
            if obj.method == "Bi-elliptic":
                r_b_start = float(text("r_b_start"))
                r_b_end = float(text("r_b_end"))
                r_b_number_entries = int(text("r_b_number_entries"))
            else:
                r_b_start = obj.r_b_start
                r_b_end = obj.r_b_end
                r_b_number_entries = obj.r_b_number_entries
            return Transfer(
                r_start=vector("r_start"), r_end=vector("r_end"),
                transfer_time_s=duration,
                transfer_time_start=duration_start,
                transfer_time_end=duration_end,
                number_entries=number_entries,
                propagate_target_orbit=propagate_target_orbit,
                method=obj.method,
                r_b=r_b_start if obj.method == "Bi-elliptic" else obj.r_b,
                r_b_start=r_b_start, r_b_end=r_b_end,
                r_b_number_entries=r_b_number_entries,
                time_unit=time_unit, mu=float(text("mu")),
                direction=(int(text("direction")) if obj.method == "Lambert" else obj.direction),
                name=text("name"), epoch=epoch_value("epoch"),
                central_body=text("central_body"),
            )
        raise TypeError(f"No editor is available for {type(obj).__name__}")

    @staticmethod
    def _update_body_mu(event, entries):
        """Keep the displayed gravitational parameter in sync with body selection."""
        body = event.widget.get()
        mu_entry = entries.get("mu")
        if mu_entry is not None:
            mu_entry.configure(state="normal")
            mu_entry.delete(0, tk.END)
            mu_entry.insert(0, str(BODY_MU_KM3_S2[body]))
            mu_entry.configure(state="readonly")

    @staticmethod
    def _update_orbit_default_radius(event, entries, previous_body):
        """Change the default semimajor axis when the selected body changes."""
        new_body = event.widget.get()
        old_body = previous_body[0]
        axis_entry = entries.get("a")
        if axis_entry is not None:
            try:
                current_axis = float(axis_entry.get())
                old_default = BODY_DEFAULT_ORBIT_A_KM[old_body]
                if math.isclose(current_axis, old_default, rel_tol=0.0, abs_tol=1e-6):
                    axis_entry.delete(0, tk.END)
                    axis_entry.insert(0, str(BODY_DEFAULT_ORBIT_A_KM[new_body]))
            except (KeyError, ValueError):
                pass
        previous_body[0] = new_body

    @staticmethod
    def _update_transfer_time_unit(event, entries, previous_unit):
        """Preserve the represented duration when its display unit changes."""
        new_unit = event.widget.get()
        for key in ("transfer_time_start", "transfer_time_end"):
            time_entry = entries.get(key)
            if time_entry is None:
                continue
            try:
                amount = float(time_entry.get())
                seconds = amount * TRANSFER_TIME_UNITS_S[previous_unit[0]]
                converted = seconds / TRANSFER_TIME_UNITS_S[new_unit]
                time_entry.delete(0, tk.END)
                time_entry.insert(0, f"{converted:.12g}")
            except ValueError:
                pass
        previous_unit[0] = new_unit

    @staticmethod
    def _get_tests(module):
        return {
            name: function
            for name, function in sorted(vars(module).items())
            if name.startswith("test_") and callable(function)
        }

    def _write_output(self, message):
        self.output.configure(state=tk.NORMAL)
        self.output.insert(tk.END, message)
        self.output.see(tk.END)
        self.output.configure(state=tk.DISABLED)

    def clear_output(self):
        """Remove all text from the output pane."""
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.configure(state=tk.DISABLED)

    def run_transfer_gui(self, title, function):
        self.output_tabs.select(0)
        self._write_output(f"\n> {title}\n")
        self.root.update_idletasks()
        captured_output = io.StringIO()
        result = None
        try:
            with contextlib.redirect_stdout(captured_output), \
                    contextlib.redirect_stderr(captured_output):
                result = function(root=self.root)
        except Exception:
            traceback.print_exc(file=captured_output)
        output = captured_output.getvalue()
        if output:
            self._write_output(output)
            if not output.endswith("\n"):
                self._write_output("\n")
        if result is not None:
            names = ("dv0", "dv", "theta")
            result_groups = result.items() if isinstance(result, dict) else ((None, result),)
            for group_name, arrays in result_groups:
                heading = f"Result arrays ({group_name}):\n" if group_name else "Result arrays:\n"
                self._write_output(heading)
                for name, array in zip(names, arrays):
                    self._write_output(
                        f"  {name}: shape={array.shape}, min={array.min():.6g}, "
                        f"max={array.max():.6g}\n"
                    )

    def open_gif(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Open image",
            filetypes=(
                ("Image files", "*.jpg *.jpeg *.png *.gif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("GIF files", "*.gif"),
            ),
        )
        if not path:
            return

        self.preview_image(path)

    def preview_image(self, path):
        try:
            image = Image.open(path)
            if image.format not in ("GIF", "JPEG", "PNG"):
                image.close()
                raise ValueError("The selected file is not a supported image.")
        except (OSError, ValueError) as exc:
            messagebox.showerror(
                "Could not open image", str(exc), parent=self.root
            )
            return

        if self.gif_source is not None:
            self.gif_source.close()
        self.gif_source = image
        self.gif_path = path
        self.gif_frame = 0
        self.gif_animated = image.format == "GIF" and getattr(image, "n_frames", 1) > 1
        self.gif_canvas.delete("all")
        if self.gif_after_id is not None:
            self.root.after_cancel(self.gif_after_id)
            self.gif_after_id = None
        if self._show_gif_frame():
            self.output_tabs.select(self.gif_preview_frame)
            if self.gif_animated:
                self._animate_gif()

    def _show_gif_frame(self):
        try:
            self.gif_source.seek(self.gif_frame)
        except EOFError:
            if self.gif_frame != 0:
                self.gif_frame = 0
                return self._show_gif_frame()
            return False

        frame = self.gif_source.convert("RGBA")
        self.gif_duration = max(10, int(self.gif_source.info.get("duration", 100)))
        canvas_width = max(1, self.gif_canvas.winfo_width())
        canvas_height = max(1, self.gif_canvas.winfo_height())
        scale = min(
            1.0,
            canvas_width / frame.width,
            canvas_height / frame.height,
        )
        if scale < 1.0:
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            frame = frame.resize(
                (max(1, round(frame.width * scale)),
                 max(1, round(frame.height * scale))),
                resampling,
            )

        self.gif_photo = ImageTk.PhotoImage(frame, master=self.root)
        self.gif_canvas.delete("all")
        x = max(0, (canvas_width - self.gif_photo.width()) // 2)
        y = max(0, (canvas_height - self.gif_photo.height()) // 2)
        self.gif_canvas.create_image(x, y, image=self.gif_photo, anchor=tk.NW)
        self.gif_canvas.configure(
            scrollregion=(
                0, 0,
                max(canvas_width, self.gif_photo.width()),
                max(canvas_height, self.gif_photo.height()),
            )
        )
        return True

    def _resize_gif_frame(self, _event=None):
        if self.gif_source is not None:
            self._show_gif_frame()

    def _animate_gif(self):
        if not self.gif_path or not self.gif_animated:
            return
        self.gif_frame += 1
        self._show_gif_frame()
        if self.gif_path and self.gif_animated:
            self.gif_after_id = self.root.after(
                self.gif_duration, self._animate_gif
            )

    def _run_one(self, name, function):
        captured_output = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured_output), \
                    contextlib.redirect_stderr(captured_output):
                if function is test_orbit_det.test_gibbs:
                    result = function(root=self.root)
                elif "root" in inspect.signature(function).parameters:
                    result = function(root=self.root)
                else:
                    result = function()
        finally:
            output = captured_output.getvalue()
            if output:
                self._write_output(output)
                if not output.endswith("\n"):
                    self._write_output("\n")
        interactive_tests = (test_orbit_det.test_gibbs,
                             test_orbit_det.test_herrick_gibbs,
                             test_orbit_det.test_lambert_minimum_energy,
                             test_orbit_det.test_lambert_gauss,
                             test_orbit_det.test_lambert_universal,
                             test_orbit_det.test_lambert_battin)
        if function in interactive_tests and result is None:
            self._write_output(f"CANCELLED {name}\n")
            return False
        self._write_output(f"PASS {name}\n")
        if result is not None:
            self._write_output(f"  Result: {result}\n")
        return True

    def run_named_test(self, suite, test_name):
        self.output_tabs.select(0)
        self.suite_selection.set(suite)
        self.test_selection.set(test_name)
        self.run_test()

    def run_test(self):
        suite = self.suite_selection.get()
        selected = self.test_selection.get()
        tests = self.test_groups[suite]
        self._write_output(f"\n> Running {suite}: {selected}\n")
        self.root.update_idletasks()

        if selected == "All tests":
            failures = []
            cancelled = []
            for name, function in tests.items():
                try:
                    if self._run_one(name, function) is False:
                        cancelled.append(name)
                except Exception as exc:
                    failures.append(name)
                    self._write_output(f"FAIL {name}: {exc}\n")
                    self._write_output(traceback.format_exc())
            passed = len(tests) - len(failures) - len(cancelled)
            self._write_output(f"{passed}/{len(tests)} tests passed.\n")
            if cancelled:
                self._write_output(f"Cancelled: {', '.join(cancelled)}\n")
        else:
            try:
                self._run_one(selected, tests[selected])
            except Exception as exc:
                self._write_output(f"FAIL {selected}: {exc}\n")
                self._write_output(traceback.format_exc())


def main():
    root = tk.Tk()
    TestGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
