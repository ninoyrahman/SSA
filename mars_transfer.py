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

MU_SUN_KM = 1.32712440042e11 # km3/s2
SIDEREAL_DAY_S = 86164 # s
H_200 = 200 # km

blue = '#1f77b4'
orange = '#ff7f0e'
green = '#2ca02c'
red = '#ad494a'
violet = '#9467bd'
    
        
class mars_transfer():
    
    def __init__(self, epoch, delta_t):
        self.epoch = epoch
        a_earth, e_earth, i_earth, raan_earth, omega_earth, nu_earth, a_mars, e_mars, i_mars, raan_mars, omega_mars, nu_mars, _, _, _, _, _, _ = orbital_data(epoch=epoch)
        self.sat = object(a=a_earth, e=e_earth, i=i_earth, raan=raan_earth, argw=omega_earth, nu=nu_earth)
        self.mars = object(a=a_mars, e=e_mars, i=i_mars, raan=raan_mars, argw=omega_mars, nu=nu_mars)

        self.set_delta_t(delta_t)
        return

    def set_delta_t(self, delta_t):
        self.delta_t = delta_t
        return

    def optimize(self, tm, battin=False):
        a_mars, e_mars, i_mars, raan_mars, argw_mars, nu_mars = self.mars.get_param()
        a_sat, e_sat, i_sat, raan_sat, argw_sat, nu_sat = self.sat.get_param()

        # position and velocity of sat. and mars (initial)
        r_sat, v_sat = ut.coe_to_rv(p=a_sat, e=e_sat, inc=np.deg2rad(i_sat), raan=np.deg2rad(raan_sat), argp=np.deg2rad(argw_sat), nu=np.deg2rad(nu_sat), mu=MU_SUN_KM)
        r_mars0, v_mars0 = ut.coe_to_rv(p=a_mars, e=e_mars, inc=np.deg2rad(i_mars), raan=np.deg2rad(raan_mars), argp=np.deg2rad(argw_mars), nu=np.deg2rad(nu_mars), mu=MU_SUN_KM)

        # velocity change arrays
        dv0 = np.zeros((self.delta_t.size, 3), dtype=np.float64)
        dv = np.zeros_like(dv0)
        theta = np.zeros((self.delta_t.size), dtype=np.float64)  

        for i, delta_t in enumerate(self.delta_t):
            # lambert solution
            dv0[i, :], dv[i, :], r_mars, v_mars = utd.target(r_int=r_sat, r_tgt=r_mars0, v_int=v_sat, v_tgt=v_mars0, delta_t=delta_t, tm=tm, mu=MU_SUN_KM, battin=battin)

            # angle between sat and mars
            theta[i] = np.rad2deg(np.vecdot(r_mars, r_sat) / (np.linalg.norm(r_mars)*np.linalg.norm(r_sat)))
        
        return dv0, dv, theta


def mars_transfer_gui(tm=1, epoch=None, vrange=(1, 3420, 3420), root=None):
    """Configure and run an Earth-to-Mars transfer time sweep in a GUI.

    ``vrange`` is ``(minimum, maximum, number_of_points)`` transfer durations
    in sidereal days.
    Results are returned as ``(dv0, dv, theta)`` from :meth:`mars_transfer.optimize`.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from tkinter.ttk import Button, Combobox, Entry, Frame, Label

    if epoch is None:
        epoch = datetime.now().strftime("%Y-%m-%d %H:%M")
    epoch_text = epoch.isoformat(sep=" ") if isinstance(epoch, datetime) else str(epoch)

    own_root = root is None
    window_root = tk.Tk() if own_root else root
    window = tk.Toplevel(window_root) if not own_root else window_root
    window.title("Mars transfer")
    window.resizable(False, False)

    body = Frame(window, padding=12)
    body.grid(row=0, column=0, sticky="nsew")
    entries = {}
    for row, (label, value) in enumerate((("Epoch (ISO datetime)", epoch_text),)):
        Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        entry = Entry(body, width=24)
        entry.insert(0, str(value))
        entry.grid(row=row, column=1, sticky="ew", pady=2)
        entries[label] = entry

    Label(body, text="vrange (sidereal days)").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=2)
    dt_frame = Frame(body)
    dt_frame.grid(row=1, column=1, sticky="ew", pady=2)
    dt_entries = []
    for column, (hint, value) in enumerate(zip(("min", "max", "number"), vrange)):
        cell = Frame(dt_frame)
        cell.grid(row=0, column=column, padx=(0, 4))
        Label(cell, text=hint).grid(row=0, column=0, sticky="w")
        entry = Entry(cell, width=9)
        entry.insert(0, str(value))
        entry.grid(row=1, column=0)
        dt_entries.append(entry)

    Label(body, text="Transfer direction").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=2)
    tm_var = tk.StringVar(value="Short (+1)" if int(tm) == 1 else "Long (-1)")
    Combobox(
        body,
        textvariable=tm_var,
        values=("Short (+1)", "Long (-1)"),
        state="readonly",
        width=21,
    ).grid(row=2, column=1, sticky="ew", pady=2)

    result = {"value": None}

    def submit():
        try:
            parsed_epoch = datetime.fromisoformat(entries["Epoch (ISO datetime)"].get().strip())
            dt_min, dt_max = (float(entry.get().strip()) for entry in dt_entries[:2])
            dt_count = int(dt_entries[2].get().strip())
            if dt_min <= 0 or dt_max < dt_min:
                raise ValueError("dt must have a positive minimum and maximum no smaller than the minimum.")
            if dt_count < 1:
                raise ValueError("The number of dt points must be at least 1.")

            dt_days = np.linspace(dt_min, dt_max, dt_count)
            dt_seconds = dt_days * SIDEREAL_DAY_S
            transfer = mars_transfer(epoch=parsed_epoch, delta_t=dt_seconds)
            print("Transfer direction:", tm_var.get())
            print("Transfer durations (sidereal days):", dt_days)
            print("Earth orbital parameters (a, e, i, raan, argw, nu):")
            print(transfer.sat.get_param())
            print("Mars orbital parameters (a, e, i, raan, argw, nu):")
            print(transfer.mars.get_param())
            result["value"] = transfer.optimize(
                tm=1 if tm_var.get().startswith("Short") else -1
            )

            window.withdraw()
            save_path = filedialog.asksaveasfilename(
                parent=window,
                title="Save Mars transfer plot",
                defaultextension=".jpg",
                filetypes=(("JPEG image", "*.jpg"), ("All files", "*.*")),
            )
            if save_path:
                dv0, dv, _theta = result["value"]
                dv0_norm = np.linalg.norm(dv0, axis=-1)
                dv_norm = np.linalg.norm(dv, axis=-1)
                dv_total = dv0_norm + dv_norm
                fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
                axis.plot(dt_days, dv_total, color=blue, label="total Δv")
                axis.plot(dt_days, dv0_norm, color=orange, label="departure Δv")
                axis.plot(dt_days, dv_norm, color=green, label="arrival Δv")
                axis.set_xlabel("Transfer time [sidereal days]")
                axis.set_ylabel("Δv [km/s]")
                axis.set_ylim(0, 150)
                axis.grid(True)
                axis.legend()
                fig.savefig(save_path, format="jpg", dpi=200)
                gui = getattr(root, "_ssa_test_gui", None) if root is not None else None
                if gui is not None:
                    plt.close(fig)
                    gui.preview_image(save_path)
                else:
                    plt.show()
                    plt.close(fig)
            window.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid transfer settings", str(exc), parent=window)

    Button(body, text="Optimize", command=submit).grid(row=3, column=0, columnspan=2, pady=(10, 0))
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
