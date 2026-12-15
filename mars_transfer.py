import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.ttk import Button, Checkbutton, Combobox, Entry, Frame, Label
from multiprocessing import Pool, cpu_count

import util as ut
import util_orbit_det as utd
from ssa_api import get_orbital_parameters
from util_orbit_det import object

EARTH_RADIUS_KM = 6378.137
MU_EARTH_SI = 3.986004418e14  # m**3 / s**2
DISTANCE_UNIT_M = EARTH_RADIUS_KM * 1000.0
TIME_UNIT_S = np.sqrt(DISTANCE_UNIT_M**3 / MU_EARTH_SI)
VELOCITY_UNIT_M_S = DISTANCE_UNIT_M / TIME_UNIT_S

MU_SUN_KM = 1.32712440042e11 # km3/s2
SIDEREAL_DAY_S = 86164 # s
H_200 = 200 # km

blue = '#1f77b4'
orange = '#ff7f0e'
green = '#2ca02c'
red = '#ad494a'
violet = '#9467bd'


def _parse_epoch(value):
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def _epoch_sequence(epoch):
    """Expand an epoch list or ``(start, end, count)`` range to datetimes."""
    if isinstance(epoch, tuple) and len(epoch) == 3:
        start, end, count = _parse_epoch(epoch[0]), _parse_epoch(epoch[1]), int(epoch[2])
        if count < 1:
            raise ValueError("The number of epochs must be at least 1.")
        if end < start:
            raise ValueError("The epoch end must not be earlier than the start.")
        if count == 1:
            return [start]
        total_seconds = (end - start).total_seconds()
        return [start + timedelta(seconds=total_seconds * i / (count - 1)) for i in range(count)]
    if isinstance(epoch, (list, np.ndarray)):
        epochs = [_parse_epoch(value) for value in epoch]
        if not epochs:
            raise ValueError("At least one epoch is required.")
        return epochs
    return [_parse_epoch(epoch)]


def _normalize_direction(tm):
    if isinstance(tm, str) and tm.strip().lower() == "both":
        return "both"
    if tm == (1, -1) or tm == [1, -1]:
        return "both"
    value = int(tm)
    if value not in (-1, 1):
        raise ValueError("tm must be +1 (short), -1 (long), or 'both'.")
    return value
    
        
PLANETS = ("Venus", "Mars", "Jupiter", "Saturn")


class mars_transfer():
    
    def __init__(self, epoch, delta_t, root=None, extended_output=False, parallel=False, destination="Mars"):
        if destination not in PLANETS:
            raise ValueError(f"destination must be one of: {', '.join(PLANETS)}")
        self.destination = destination
        self.parallel = parallel
        self.extended_output = extended_output
        self.epoch = _epoch_sequence(epoch)
        epoch_start = self.epoch[0].strftime("%Y-%m-%d")
        epoch_end = self.epoch[-1].strftime("%Y-%m-%d")
        transfer_days = np.asarray(delta_t, dtype=float) / SIDEREAL_DAY_S
        transfer_start = f"{np.min(transfer_days):g}"
        transfer_end = f"{np.max(transfer_days):g}"
        self.csv_stem = (
            f"{destination.lower()}_transfer_{epoch_start}-{epoch_end}_"
            f"{transfer_start}-{transfer_end}"
        )
        self.csv_path = filedialog.asksaveasfilename(
                        parent=root,
                        title=f"Save Earth-to-{destination} transfer results",
                        initialfile=f"{self.csv_stem}.csv",
                        defaultextension=".csv",
                        filetypes=(("CSV file", "*.csv"), ("All files", "*.*")),
                    )      
        self.sat = []
        self.target = []
        for epoch_value in self.epoch:
            elements = get_orbital_parameters(
                epoch=epoch_value.strftime("%Y-%m-%d %H:%M:%S"),
                body_names=("Earth", destination),
            )
            earth = elements["Earth"]
            target = elements[destination]
            a_earth, e_earth, i_earth, raan_earth, omega_earth, nu_earth = (
                earth[key] for key in ("semi_major_axis_km", "eccentricity", "inclination_deg", "raan_deg", "argument_of_periapsis_deg", "true_anomaly_deg")
            )
            a_target, e_target, i_target, raan_target, omega_target, nu_target = (
                target[key] for key in ("semi_major_axis_km", "eccentricity", "inclination_deg", "raan_deg", "argument_of_periapsis_deg", "true_anomaly_deg")
            )
            self.sat.append(object(a=a_earth, e=e_earth, i=i_earth, raan=raan_earth, argw=omega_earth, nu=nu_earth))
            self.target.append(object(a=a_target, e=e_target, i=i_target, raan=raan_target, argw=omega_target, nu=nu_target))

        self.set_delta_t(delta_t)
        if self.extended_output:
            self.df = pd.DataFrame(columns=['epoch', 'transfer time (year)', 'a_sat (km)', 'e_sat', 'i_sat (deg)', 'raan_sat (deg)', 'argw_sat (deg)', 'nu_sat (deg)',
                                    f'a_{destination.lower()} (km)', f'e_{destination.lower()}', f'i_{destination.lower()} (deg)', f'raan_{destination.lower()} (deg)', f'argw_{destination.lower()} (deg)', f'nu_{destination.lower()} (deg)', 'dv0 (km/s)', 'dv (km/s)', 'theta (deg)'])
        else:
            self.df = pd.DataFrame(columns=['epoch', 'transfer time (year)', 'dv0 (km/s)', 'dv (km/s)', 'theta (deg)'])
        X, Y = np.meshgrid(delta_t / (365 * 24 * 3600), [epoch_value.strftime("%Y-%m-%d %H:%M:%S") for epoch_value in self.epoch])
        self.df['transfer time (year)'] = X.ravel()
        self.df['epoch'] = Y.ravel()
        return

    def set_delta_t(self, delta_t):
        self.delta_t = delta_t
        return
    
    def process_epoch(self, epoch_index, satellite, mars, tm, battin):
        a_mars, e_mars, i_mars, raan_mars, argw_mars, nu_mars = mars.get_param()
        a_sat, e_sat, i_sat, raan_sat, argw_sat, nu_sat = satellite.get_param()
        r_sat, v_sat = ut.coe_to_rv(p=a_sat*(1-e_sat**2), e=e_sat, inc=np.deg2rad(i_sat), raan=np.deg2rad(raan_sat), argp=np.deg2rad(argw_sat), nu=np.deg2rad(nu_sat), mu=MU_SUN_KM)
        r_mars0, v_mars0 = ut.coe_to_rv(p=a_mars*(1-e_mars**2), e=e_mars, inc=np.deg2rad(i_mars), raan=np.deg2rad(raan_mars), argp=np.deg2rad(argw_mars), nu=np.deg2rad(nu_mars), mu=MU_SUN_KM)

        n = self.delta_t.size
        dv0_ep = np.zeros((n, 3))
        dv_ep = np.zeros((n, 3))
        theta_ep = np.zeros(n)
        df_ep = []

        for time_index, delta_t in enumerate(self.delta_t):
            dv0_ep[time_index], dv_ep[time_index], r_mars, v_mars = utd.target(
                r_int=r_sat, r_tgt=r_mars0, v_int=v_sat, v_tgt=v_mars0, delta_t=delta_t, tm=tm, mu=MU_SUN_KM, battin=battin)
            theta_ep[time_index] = np.rad2deg(np.acos(np.vecdot(r_mars, r_sat) / (np.linalg.norm(r_mars) * np.linalg.norm(r_sat))))

            if self.extended_output:
                a_tgt, _, e_tgt, i_tgt, raan_tgt, argw_tgt, nu_tgt = ut.rv_to_coe(r=r_mars, v=v_mars, mu=MU_SUN_KM)
                df_ep.append([a_tgt, e_tgt, np.rad2deg(i_tgt), np.rad2deg(raan_tgt), np.rad2deg(argw_tgt), np.rad2deg(nu_tgt),
                    a_sat, e_sat, i_sat, raan_sat, argw_sat, nu_sat])

        return epoch_index, dv0_ep, dv_ep, theta_ep, df_ep

    def optimize(self, tm, battin=False):
        dv0 = np.zeros((len(self.epoch), self.delta_t.size, 3), dtype=np.float64)
        dv = np.zeros_like(dv0)
        theta = np.zeros((len(self.epoch), self.delta_t.size), dtype=np.float64)

        args = [(i, satellite, target, tm, battin) for i, (satellite, target) in enumerate(zip(self.sat, self.target))]
        if self.parallel and len(args) > 1:
            num_cpu = min(cpu_count(), len(args))
            with Pool(num_cpu) as pool:
                results = pool.starmap(self.process_epoch, args)
        else:
            num_cpu = 1
            results = [self.process_epoch(*arg) for arg in args]

        for i, dv0_ep, dv_ep, theta_ep, df_ep in results:
            dv0[i] = dv0_ep
            dv[i] = dv_ep
            theta[i] = theta_ep

            if self.extended_output:
                for j, values in enumerate(df_ep):
                    self.df.loc[i * self.delta_t.size + j, [f'a_{self.destination.lower()} (km)', f'e_{self.destination.lower()}', f'i_{self.destination.lower()} (deg)', f'raan_{self.destination.lower()} (deg)', f'argw_{self.destination.lower()} (deg)', f'nu_{self.destination.lower()} (deg)',
                        'a_sat (km)', 'e_sat', 'i_sat (deg)', 'raan_sat (deg)', 'argw_sat (deg)', 'nu_sat (deg)']] = values
    
        self.df['dv0 (km/s)'] = np.linalg.norm(dv0, axis=-1).ravel()
        self.df['dv (km/s)'] = np.linalg.norm(dv, axis=-1).ravel()
        self.df['theta (deg)'] = theta.ravel()
        if not self.csv_path:
            return dv0, dv, theta
        if tm == +1:
            direction = "short"
        elif tm == -1:
            direction = "long"
        else:
            raise ValueError("tm must be +1 (short) or -1 (long).")
        selected_path = Path(self.csv_path)
        filename = selected_path.with_name(f"{selected_path.stem}_{direction}.csv")
        self.df.to_csv(filename, index=False)
        return dv0, dv, theta


def mars_transfer_gui(
    tm=1,
    epoch=None,
    vrange=(1, 500, 500),
    battin: bool = False,
    root=None,
    destination="Mars",
):
    """Configure and run an Earth-to-planet transfer time sweep in a GUI.

    ``vrange`` is ``(minimum, maximum, number_of_points)`` transfer durations
    in sidereal days.
    Results are returned as ``(dv0, dv, theta)`` for a single direction, or as
    a ``{"short": ..., "long": ...}`` mapping when both directions are run.
    The GUI prompts for a JPEG save location after optimization and displays
    the resulting contour plot.
    """

    def run_transfer(epoch_value, range_value, direction, use_battin, extended_output, use_parallel, target_body):
        if isinstance(epoch_value, str) and "," in epoch_value:
            parsed_epoch = [item.strip() for item in epoch_value.split(",") if item.strip()]
        else:
            parsed_epoch = epoch_value
        dt_min, dt_max = float(range_value[0]), float(range_value[1])
        dt_count = int(range_value[2])
        if dt_min <= 0 or dt_max < dt_min:
            raise ValueError("vrange must have a positive minimum and maximum no smaller than the minimum.")
        if dt_count < 1:
            raise ValueError("The number of vrange points must be at least 1.")
        dt_days = np.linspace(dt_min, dt_max, dt_count)
        transfer = mars_transfer(
            epoch=parsed_epoch,
            delta_t=dt_days * SIDEREAL_DAY_S,
            root=window,
            extended_output=extended_output,
            parallel=use_parallel,
            destination=target_body,
        )
        directions = (1, -1) if direction == "both" else (direction,)
        print("Transfer direction:", "Both (+1 and -1)" if direction == "both" else ("Short (+1)" if direction == 1 else "Long (-1)"))
        print("Use Battin method:", use_battin)
        print("Transfer durations (sidereal days):", dt_days)
        for epoch_item, satellite, target in zip(transfer.epoch, transfer.sat, transfer.target):
            print(f"Orbital parameters at {epoch_item.isoformat(sep=' ')}:")
            print("  Earth (a, e, i, raan, argw, nu):", satellite.get_param())
            print(f"  {target_body} (a, e, i, raan, argw, nu):", target.get_param())
        results = {
            "short" if direction_value == 1 else "long":
                transfer.optimize(tm=direction_value, battin=use_battin)
            for direction_value in directions
        }
        result = results["short" if direction == 1 else "long"] if direction != "both" else results
        return result, dt_days, transfer.epoch

    if epoch is None:
        epoch = datetime.now().strftime("%Y-%m-%d %H:%M")
    if isinstance(epoch, tuple) and len(epoch) == 3:
        epoch_start = _parse_epoch(epoch[0]).isoformat(sep=" ")
        epoch_end = _parse_epoch(epoch[1]).isoformat(sep=" ")
        epoch_count = int(epoch[2])
    elif isinstance(epoch, (list, np.ndarray)):
        epoch_values = _epoch_sequence(epoch)
        epoch_start = epoch_values[0].isoformat(sep=" ")
        epoch_end = epoch_values[-1].isoformat(sep=" ")
        epoch_count = len(epoch_values)
    else:
        epoch_start = epoch_end = _parse_epoch(epoch).isoformat(sep=" ")
        epoch_count = 1

    own_root = root is None
    window_root = tk.Tk() if own_root else root
    window = tk.Toplevel(window_root) if not own_root else window_root
    window.title("Planetary transfer")
    window.resizable(False, False)

    body = Frame(window, padding=12)
    body.grid(row=0, column=0, sticky="nsew")
    entries = {}
    epoch_fields = (
        ("Epoch start (ISO datetime)", epoch_start),
        ("Epoch end (ISO datetime)", epoch_end),
        ("Epoch number of points", epoch_count),
    )
    for row, (label, value) in enumerate(epoch_fields):
        Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        entry = Entry(body, width=24)
        entry.insert(0, str(value))
        entry.grid(row=row, column=1, sticky="ew", pady=2)
        entries[label] = entry

    Label(body, text="vrange (sidereal days)").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=2)
    dt_frame = Frame(body)
    dt_frame.grid(row=3, column=1, sticky="ew", pady=2)
    dt_entries = []
    for column, (hint, value) in enumerate(zip(("min", "max", "number"), vrange)):
        cell = Frame(dt_frame)
        cell.grid(row=0, column=column, padx=(0, 4))
        Label(cell, text=hint).grid(row=0, column=0, sticky="w")
        entry = Entry(cell, width=9)
        entry.insert(0, str(value))
        entry.grid(row=1, column=0)
        dt_entries.append(entry)

    Label(body, text="Transfer direction").grid(row=4, column=0, sticky="w", padx=(0, 10), pady=2)
    tm_var = tk.StringVar(value={1: "Short (+1)", -1: "Long (-1)", "both": "Both"}[_normalize_direction(tm)])
    Combobox(
        body,
        textvariable=tm_var,
        values=("Short (+1)", "Long (-1)", "Both"),
        state="readonly",
        width=21,
    ).grid(row=4, column=1, sticky="ew", pady=2)

    Label(body, text="Destination planet").grid(row=5, column=0, sticky="w", padx=(0, 10), pady=2)
    destination_var = tk.StringVar(value=destination)
    Combobox(body, textvariable=destination_var, values=PLANETS, state="readonly", width=21).grid(
        row=5, column=1, sticky="ew", pady=2
    )

    battin_var = tk.BooleanVar(value=bool(battin))
    Checkbutton(body, text="Use Battin method", variable=battin_var).grid(
        row=6, column=0, columnspan=2, sticky="w", pady=2
    )

    extended_output_var = tk.BooleanVar(value=False)
    Checkbutton(body, text="Extended output", variable=extended_output_var).grid(
        row=7, column=0, columnspan=2, sticky="w", pady=2
    )

    parallel_var = tk.BooleanVar(value=False)
    Checkbutton(body, text="Parallel computing", variable=parallel_var).grid(
        row=8, column=0, columnspan=2, sticky="w", pady=2
    )

    result = {"value": None}

    def submit():
        try:
            parsed_epoch = (
                entries["Epoch start (ISO datetime)"].get().strip(),
                entries["Epoch end (ISO datetime)"].get().strip(),
                int(entries["Epoch number of points"].get().strip()),
            )
            dt_min, dt_max = (float(entry.get().strip()) for entry in dt_entries[:2])
            dt_count = int(dt_entries[2].get().strip())
            direction = {
                "Short (+1)": 1,
                "Long (-1)": -1,
                "Both": "both",
            }[tm_var.get()]
            result["value"], dt_days, epochs = run_transfer(
                parsed_epoch,
                (dt_min, dt_max, dt_count),
                direction,
                battin_var.get(),
                extended_output_var.get(),
                parallel_var.get(),
                destination_var.get(),
            )
            result_groups = (
                result["value"] if isinstance(result["value"], dict)
                else {"short" if direction == 1 else "long": result["value"]}
            )
            dv_totals = {}
            for direction_name, arrays in result_groups.items():
                dv0_values, dv_values, _theta_values = arrays
                dv_totals[direction_name] = (
                    np.abs(np.linalg.norm(dv0_values, axis=-1))
                    + np.abs(np.linalg.norm(dv_values, axis=-1))
                )
            if direction == "both":
                dv_total_values = np.minimum(dv_totals["short"], dv_totals["long"])
            else:
                dv_total_values = dv_totals["short" if direction == 1 else "long"]

            window.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid transfer settings", str(exc), parent=window)

    Button(body, text="Optimize", command=submit).grid(row=9, column=0, columnspan=2, pady=(10, 0))
    window.protocol("WM_DELETE_WINDOW", window.destroy)
    if own_root:
        window.mainloop()
    else:
        window.transient(root)
        window.grab_set()
        root.wait_window(window)
    return result["value"]


if __name__ == "__main__":
    mars_transfer_gui()
