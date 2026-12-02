import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from datetime import datetime, timedelta

import util as ut
import util_orbit_det as utd
from ssa_api import orbital_data
from util_orbit_det import object

EARTH_RADIUS_KM = 6378.137
MU_EARTH_SI = 3.986004418e14  # m**3 / s**2
DISTANCE_UNIT_M = EARTH_RADIUS_KM * 1000.0
TIME_UNIT_S = np.sqrt(DISTANCE_UNIT_M**3 / MU_EARTH_SI)
VELOCITY_UNIT_M_S = DISTANCE_UNIT_M / TIME_UNIT_S

MU_EARTH_KM = 398600.436 # km3/s2
SIDEREAL_DAY_S = 86164 # s
H_200 = 200 # km

blue = '#1f77b4'
orange = '#ff7f0e'
green = '#2ca02c'
red = '#ad494a'
violet = '#9467bd'


class lunar_transfer():

    def __init__(self, epoch, delta_t):
        self.epoch = epoch
        _, _, _, _, _, _, _, _, _, _, _, _, a_moon, e_moon, i_moon, raan_moon, omega_moon, nu_moon = orbital_data(epoch=epoch, icrf=True)
        self.moon = object(a=a_moon, e=e_moon, i=i_moon, raan=raan_moon, argw=omega_moon, nu=nu_moon)
        self.sat = object()

        self.a_opt = None
        self.e_opt = None
        self.i_opt = None
        self.raan_opt = None
        self.argw_opt = None
        self.nu_opt = None

        self.delta_t = None
        self.range = None

        self.set_delta_t(delta_t)
        return

    def set_delta_t(self, delta_t):
        self.delta_t = delta_t
        return
    
    def set_sat_param(self, a=EARTH_RADIUS_KM+H_200, e=0.0, i=0.0, raan=0.0, argw=0.0, nu=0.0):
        self.sat.set_param(a=a, e=e, i=i, raan=raan, argw=argw, nu=nu)
        return

    def set_sat_optimization_param(self, vrange, a=True, e=False, i=False, raan=False, argw=False, nu=False):
        try:
            params = [a, e, i, raan, argw, nu]

            if not all(isinstance(x, bool) for x in params):
                raise TypeError("All parameters must be Boolean")

            if sum(params) > 1:
                print("More than one parameter is True")

        except (NameError, TypeError) as error:
            print(f"Error: {error}")

        self.a_opt = a
        self.e_opt = e
        self.i_opt = i
        self.raan_opt = raan
        self.argw_opt = argw
        self.nu_opt = nu
        self.range = vrange
        # print('range = ', self.range)
        return

    def optimize(self, tm, battin=False):
        a_moon, e_moon, i_moon, raan_moon, argw_moon, nu_moon = self.moon.get_param()
        a_sat, e_sat, i_sat, raan_sat, argw_sat, nu_sat = self.sat.get_param()
        i_sat = np.deg2rad(i_sat)
        raan_sat = np.deg2rad(raan_sat)
        argw_sat = np.deg2rad(argw_sat)
        nu_sat = np.deg2rad(nu_sat)

        # initial position and velocity of moon
        r_moon0, v_moon0 = ut.coe_to_rv(p=a_moon, e=e_moon, inc=np.deg2rad(i_moon), raan=np.deg2rad(raan_moon), argp=np.deg2rad(argw_moon), nu=np.deg2rad(nu_moon), mu=MU_EARTH_KM)

        # velocity change arrays
        dv0 = np.zeros((self.delta_t.size, self.range.size, 3), dtype=np.float64)
        dv = np.zeros_like(dv0)
        theta = np.zeros((self.delta_t.size, self.range.size), dtype=np.float64)  

        for j, value in enumerate(self.range):
                        
            if self.a_opt:
                a_sat = value
            if self.e_opt:
                e_sat = value
            if self.i_opt:
                i_sat = np.deg2rad(value)
            if self.raan_opt:
                raan_sat = np.deg2rad(value)
            if self.argw_opt:
                argw_sat = np.deg2rad(value)
            if self.nu_opt:
                nu_sat = np.deg2rad(value)

            # position and velocity of sat
            r_sat, v_sat = ut.coe_to_rv(p=a_sat, e=e_sat, inc=i_sat, raan=raan_sat, argp=argw_sat, nu=nu_sat, mu=MU_EARTH_KM)

            for i, delta_t in enumerate(self.delta_t):
                # lambert solution
                dv0[i, j, :], dv[i, j, :], r_moon, v_moon = utd.target(r_int=r_sat, r_tgt=r_moon0, v_int=v_sat, v_tgt=v_moon0, delta_t=delta_t, tm=tm, mu=MU_EARTH_KM, battin=battin)

                # angle between sat and moon
                theta[i, j] = np.rad2deg(np.vecdot(r_moon, r_sat) / (np.linalg.norm(r_moon)*np.linalg.norm(r_sat)))
        
        return dv0, dv, theta


def lunar_transfer_gui(
    a_sat=42164.1398,
    e_sat=0.0,
    i_sat=90.0,
    raan_sat=0.0,
    argw_sat=0.0,
    nu_sat=90.0,
    tm=1,
    epoch=None,
    dt=(1, 56, 56),
    vrange=(0, 340, 18),
    root=None,
):
    """Collect transfer settings in a small GUI, run the optimization, and return its arrays.

    ``dt`` and ``vrange`` are ``(minimum, maximum, number_of_points)`` tuples.
    ``dt`` values are sidereal days; angular satellite elements and ``vrange`` are in
    degrees except for semi-major axis (km) and eccentricity (unitless).
    If ``root`` is supplied, the window is attached to that Tk root and the root
    is left alive. Otherwise this function creates and destroys its own root.
    """
    import tkinter as tk
    from tkinter import messagebox, filedialog
    from tkinter.ttk import Entry, Label, Button, Checkbutton, Combobox, Frame

    if epoch is None:
        epoch = datetime.now().strftime("%Y-%m-%d %H:%M")
    if isinstance(epoch, datetime):
        epoch_text = epoch.isoformat(sep=" ")
    else:
        epoch_text = str(epoch)

    own_root = root is None
    window_root = tk.Tk() if own_root else root
    window = tk.Toplevel(window_root) if not own_root else window_root
    window.title("Lunar transfer optimization")
    window.resizable(False, False)

    body = Frame(window, padding=12)
    body.grid(row=0, column=0, sticky="nsew")
    fields = [
        ("a_sat (km)", a_sat), ("e_sat", e_sat), ("i_sat (deg)", i_sat),
        ("raan_sat (deg)", raan_sat), ("argw_sat (deg)", argw_sat),
        ("nu_sat (deg)", nu_sat), ("Epoch (ISO datetime)", epoch_text),
    ]
    entries = {}
    for row, (label, value) in enumerate(fields):
        Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        entry = Entry(body, width=24)
        entry.insert(0, str(value))
        entry.grid(row=row, column=1, sticky="ew", pady=2)
        entries[label] = entry

    range_start = len(fields)
    for row, (label, names, values) in enumerate((
        ("dt (sidereal days)", ("dt minimum (sidereal days)", "dt maximum (sidereal days)", "dt number of points"), dt),
        ("vrange", ("vrange minimum", "vrange maximum", "vrange number of points"), vrange),
    ), start=range_start):
        Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        row_frame = Frame(body)
        row_frame.grid(row=row, column=1, sticky="ew", pady=2)
        for column, (name, value, hint) in enumerate(zip(names, values, ("min", "max", "number"))):
            cell = Frame(row_frame)
            cell.grid(row=0, column=column, padx=(0, 4))
            Label(cell, text=hint).grid(row=0, column=0, sticky="w")
            entry = Entry(cell, width=9)
            entry.insert(0, str(value))
            entry.grid(row=1, column=0)
            entries[name] = entry

    tm_row = range_start + 2
    tm_label = Label(body, text="Transfer direction")
    tm_label.grid(row=tm_row, column=0, sticky="w", padx=(0, 10), pady=2)
    tm_var = tk.StringVar(value="Short (+1)" if int(tm) == 1 else "Long (-1)")
    tm_box = Combobox(body, textvariable=tm_var, values=("Short (+1)", "Long (-1)"), state="readonly", width=21)
    tm_box.grid(row=tm_row, column=1, sticky="ew", pady=2)

    Label(body, text="Optimize parameter (select one)").grid(row=tm_row + 1, column=0, columnspan=2, sticky="w", pady=(8, 2))
    opt_vars = {}
    def select_optimization_parameter(selected_name):
        if opt_vars[selected_name].get():
            for other_name, other_var in opt_vars.items():
                if other_name != selected_name:
                    other_var.set(False)

    for offset, name in enumerate(("a_sat", "e_sat", "i_sat", "raan_sat", "argw_sat", "nu_sat")):
        var = tk.BooleanVar(value=(name == "raan_sat"))
        opt_vars[name] = var
        Checkbutton(
            body,
            text=name,
            variable=var,
            command=lambda selected=name: select_optimization_parameter(selected),
        ).grid(row=tm_row + 2 + offset // 3, column=offset % 3, sticky="w")

    result = {"value": None}

    def submit():
        try:
            vals = {label: entry.get().strip() for label, entry in entries.items()}
            selected = [name for name, var in opt_vars.items() if var.get()]
            if len(selected) != 1:
                raise ValueError("Select exactly one parameter to optimize.")
            parsed_epoch = datetime.fromisoformat(vals["Epoch (ISO datetime)"])
            dt_min = float(vals["dt minimum (sidereal days)"])
            dt_max = float(vals["dt maximum (sidereal days)"])
            dt_n = int(vals["dt number of points"])
            vr_min = float(vals["vrange minimum"])
            vr_max = float(vals["vrange maximum"])
            vr_n = int(vals["vrange number of points"])
            if dt_n < 1 or vr_n < 1:
                raise ValueError("The number of points must be at least 1.")

            sat = [float(vals[k]) for k in (
                "a_sat (km)", "e_sat", "i_sat (deg)", "raan_sat (deg)",
                "argw_sat (deg)", "nu_sat (deg)",
            )]
            bounds = {
                "e_sat": (sat[1], 0.0, 1.0, False),
                "i_sat": (sat[2], 0.0, 180.0, True),
                "raan_sat": (sat[3], 0.0, 360.0, True),
                "argw_sat": (sat[4], 0.0, 360.0, True),
                "nu_sat": (sat[5], 0.0, 360.0, True),
            }
            for name, (value, lower, upper, upper_inclusive) in bounds.items():
                valid_upper = value <= upper if upper_inclusive else value < upper
                if value < lower or not valid_upper:
                    bracket = "]" if upper_inclusive else ")"
                    raise ValueError(f"{name} must be in [{lower}, {upper}{bracket}.")
            selected_name = selected[0]
            if selected_name in bounds:
                _, lower, upper, upper_inclusive = bounds[selected_name]
                valid_upper = vr_max <= upper if upper_inclusive else vr_max < upper
                if vr_min < lower or not valid_upper:
                    bracket = "]" if upper_inclusive else ")"
                    raise ValueError(
                        f"The optimization range for {selected_name} must be within "
                        f"[{lower}, {upper}{bracket}."
                    )
            dt_values = np.linspace(dt_min, dt_max, dt_n) * SIDEREAL_DAY_S
            vr_values = np.linspace(vr_min, vr_max, vr_n)
            transfer = lunar_transfer(epoch=parsed_epoch, delta_t=dt_values)
            transfer.set_sat_param(*sat)
            flags = {
                parameter: f"{parameter}_sat" == selected[0]
                for parameter in ("a", "e", "i", "raan", "argw", "nu")
            }
            transfer.set_sat_optimization_param(vr_values, **flags)
            print("Optimization parameter:", selected[0])
            print("Optimization range:", vr_values)
            print("Satellite orbital parameters (a, e, i, raan, argw, nu):")
            print(transfer.sat.get_param())
            print("Moon orbital parameters (a, e, i, raan, argw, nu):")
            print(transfer.moon.get_param())
            result["value"] = transfer.optimize(tm=1 if tm_var.get().startswith("Short") else -1)
            window.withdraw()
            save_path = filedialog.asksaveasfilename(
                parent=window,
                title="Save optimization plot",
                defaultextension=".jpg",
                filetypes=(("JPEG image", "*.jpg"), ("All files", "*.*")),
            )
            if save_path:
                dv0, dv, theta = result["value"]
                mpl.rcParams['figure.figsize'] = 12, 6
                mpl.rcParams['image.cmap'] = 'Blues_r'
                dv_total = np.abs(np.linalg.norm(dv0, axis=-1)) + np.abs(np.linalg.norm(dv, axis=-1))
                dv_min = dv_total.min(axis=-1)
                raan_opt = vr_values[dv_total.argmin(axis=-1)]
                dt_days = dt_values / SIDEREAL_DAY_S

                fig = plt.figure()
                plt.subplot(1, 2, 1)
                plt.plot(dt_days, dv_min, color=blue, label='opt. sat. RAAN short')
                plt.plot(dt_days, dv_total, color=blue, lw=0.1)
                plt.ylim([0, 10])
                plt.xlabel('sidereal day')
                plt.ylabel('total Δv [km/s]')
                plt.legend()
                plt.grid()

                plt.subplot(1, 2, 2)
                dv_total_log = np.log10(dv_total)
                cf = plt.contourf(
                    dt_days,
                    vr_values,
                    dv_total_log.T,
                    levels=np.linspace(dv_total_log.min(), dv_total_log.max(), 51),
                    zorder=-9,
                )
                cf.axes.set_rasterization_zorder(-1)
                cbar = plt.colorbar(cf)
                cbar.ax.set_ylabel('log(total Δv [km/s]) short')
                plt.xlabel('sidereal days')
                plt.ylabel('sat. RAAN [deg]')
                fig.savefig(save_path, format="jpg", dpi=200)
                plt.close(fig)
                gui = getattr(root, "_ssa_test_gui", None) if root is not None else None
                if gui is not None:
                    gui.preview_image(save_path)
                else:
                    plt.show()
            window.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid transfer settings", str(exc), parent=window)

    Button(body, text="Optimize", command=submit).grid(row=tm_row + 4, column=0, columnspan=3, pady=(10, 0))
    window.protocol("WM_DELETE_WINDOW", window.destroy)
    if own_root:
        window.mainloop()
    else:
        window.transient(root)
        window.grab_set()
        root.wait_window(window)
    return result["value"]

if __name__ == "__main__":
    lunar_transfer_gui()
