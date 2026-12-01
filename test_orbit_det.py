import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from util import coe_to_rv, rv_to_coe
from util_orbit_det import (
    gibbs,
    herrick_gibbs,
    lambert_battin,
    lambert_gauss,
    lambert_minimum_energy,
    lambert_universal,
)


def plot_orbit_transfer(r0, v0, r, v, mu, root=None):
    """Plot the conic arc from ``(r0, v0)`` toward ``r`` and endpoint vectors.

    Position vectors are shown from the origin. Velocity vectors are anchored
    at their corresponding positions and scaled to fit the position plot.
    Prompts for a GIF output path and saves a fixed-camera animation there.
    When called from the SSA GUI, displays the GIF in its Preview tab. The returned
    ``(fig, ax)`` can be further customized by the caller. All input vectors
    and ``mu`` must use consistent units.
    """
    r0, v0, r, v = (np.asarray(vector, dtype=float) for vector in (r0, v0, r, v))
    if any(vector.shape != (3,) for vector in (r0, v0, r, v)):
        raise ValueError("r0, v0, r, and v must each be 3-vectors")
    if not all(np.isfinite(vector).all() for vector in (r0, v0, r, v)):
        raise ValueError("r0, v0, r, and v must contain only finite values")
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be finite and positive")

    a, p, e, inc, raan, argp, nu0 = rv_to_coe(r0, v0, mu)
    _a_end, _p_end, _e_end, _inc_end, _raan_end, _argp_end, nu_end = rv_to_coe(
        r, v, mu
    )
    delta_nu = (nu_end - nu0) % (2 * math.pi)
    if np.linalg.norm(r - r0) < 1e-10:
        delta_nu = 0.0
    anomalies = np.linspace(nu0, nu0 + delta_nu, 300)
    orbit = np.asarray([
        coe_to_rv(p, e, inc, raan, argp, nu, mu)[0] for nu in anomalies
    ])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    orbit_line, = ax.plot([], [], [], color="tab:blue", linewidth=2,
                          label="Orbit arc")
    ax.scatter(*r0, color="tab:green", s=45, label="r0")
    ax.scatter(*r, color="tab:red", s=45, label="r")
    ax.quiver(0, 0, 0, *r0, color="tab:green", arrow_length_ratio=0.06)
    ax.quiver(0, 0, 0, *r, color="tab:red", arrow_length_ratio=0.06)

    velocity_scale = 0.2 * max(np.linalg.norm(r0), np.linalg.norm(r)) / max(
        np.linalg.norm(v0), np.linalg.norm(v)
    )
    ax.quiver(*r0, *(v0 * velocity_scale), color="tab:orange",
              arrow_length_ratio=0.12, label="v0 (scaled)")
    ax.quiver(*r, *(v * velocity_scale), color="tab:purple",
              arrow_length_ratio=0.12, label="v (scaled)")

    extent = 1.1 * max(float(np.max(np.abs(orbit))),
                       float(np.max(np.abs(r0))), float(np.max(np.abs(r))))
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_zlim(-extent, extent)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Orbit transfer arc and endpoint vectors")
    ax.legend()
    ax.view_init(elev=25, azim=-60)

    def reveal_orbit(frame):
        end = max(2, int((frame + 1) * len(orbit) / 36))
        visible_orbit = orbit[:end]
        orbit_line.set_data(visible_orbit[:, 0], visible_orbit[:, 1])
        orbit_line.set_3d_properties(visible_orbit[:, 2])
        return (orbit_line,)

    animation = FuncAnimation(
        fig,
        reveal_orbit,
        frames=36,
        interval=100,
        blit=False,
    )
    owns_dialog_root = root is None
    dialog_root = tk.Tk() if owns_dialog_root else root
    if owns_dialog_root:
        dialog_root.withdraw()
    try:
        gif_path = filedialog.asksaveasfilename(
            parent=dialog_root,
            title="Save orbit transfer GIF",
            defaultextension=".gif",
            filetypes=(("GIF animation", "*.gif"),),
        )
    finally:
        if owns_dialog_root:
            dialog_root.destroy()
    if gif_path:
        if not gif_path.lower().endswith(".gif"):
            gif_path += ".gif"
        animation.save(gif_path, writer=PillowWriter(fps=10))
        gui = getattr(root, "_ssa_test_gui", None) if root is not None else None
        if gui is not None:
            gui.preview_gif(gif_path)
        else:
            plt.show()
    return fig, ax


def _input_dialog(root, title, fields):
    dialog = tk.Toplevel(root)
    dialog.title(title)
    dialog.transient(root)
    entries, result = [], []
    for row, (key, label, default, kind) in enumerate(fields):
        ttk.Label(dialog, text=label).grid(row=row, column=0, padx=8, pady=4)
        entry = ttk.Entry(dialog, width=36)
        entry.insert(0, default)
        entry.grid(row=row, column=1, padx=8, pady=4)
        entries.append(entry)

    def submit():
        try:
            for (key, label, _default, kind), entry in zip(fields, entries):
                if kind == "vector":
                    value = np.array([float(x) for x in
                                      entry.get().replace(",", " ").split()])
                    if value.shape != (3,):
                        raise ValueError(f"{label} needs three components.")
                elif kind == "float":
                    value = float(entry.get())
                else:
                    raise ValueError(f"Unsupported input type: {kind}")
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"{label} must contain finite values.")
                result.append((key, value))
        except ValueError as exc:
            result.clear()
            messagebox.showerror("Invalid input", str(exc), parent=dialog)
            return
        dialog.destroy()

    buttons = ttk.Frame(dialog)
    buttons.grid(row=len(fields), column=0, columnspan=2, pady=8)
    ttk.Button(buttons, text="Calculate", command=submit).pack(
        side=tk.LEFT, padx=5
    )
    ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(
        side=tk.LEFT, padx=5
    )
    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    dialog.grab_set()
    entries[0].focus_set()
    root.wait_window(dialog)
    return dict(result) if result else None


def test_gibbs(r1=None, r2=None, r3=None, mu=None, root=None):
    """Run Gibbs using supplied vectors or the Example 7-3 defaults."""
    provided_inputs = [r1, r2, r3, mu]
    if all(value is None for value in provided_inputs):
        if root is not None:
            inputs = _input_dialog(root, "Gibbs Orbit Determination Inputs", [
                ("r1", "r1 (x, y, z)", "0, 0, 6378.137", "vector"),
                ("r2", "r2 (x, y, z)", "0, -4464.696, -5102.509", "vector"),
                ("r3", "r3 (x, y, z)", "0, 5740.323, 3189.068", "vector"),
                ("mu", "mu", "398600.4418", "float"),
            ])
            if inputs is None:
                return None
            r1, r2, r3, mu = (inputs[name] for name in ("r1", "r2", "r3", "mu"))
        else:
            r1 = np.array([0.0, 0.0, 6378.137])
            r2 = np.array([0.0, -4464.696, -5102.509])
            r3 = np.array([0.0, 5740.323, 3189.068])
            mu = 398600.4418  # km^3/s^2
    elif any(value is None for value in provided_inputs):
        raise ValueError("r1, r2, r3, and mu must all be supplied")

    velocity = gibbs(r1, r2, r3, mu)
    return velocity


def test_herrick_gibbs(r1=None, r2=None, r3=None, t1=None, t2=None,
                       t3=None, mu=None, root=None):
    """Run Herrick-Gibbs using positions, observation times, and mu."""
    provided = [r1, r2, r3, t1, t2, t3, mu]
    if all(value is None for value in provided):
        if root is not None:
            inputs = _input_dialog(root, "Herrick-Gibbs Inputs", [
                ("r1", "r1 (x, y, z)", "3419.85564, 6019.82602, 2784.60022", "vector"),
                ("r2", "r2 (x, y, z)", "2935.91195, 6326.18324, 2660.59584", "vector"),
                ("r3", "r3 (x, y, z)", "2434.95202, 6597.38674, 2521.52311", "vector"),
                ("t1", "t1 (seconds)", "0", "float"),
                ("t2", "t2 (seconds)", "76.48", "float"),
                ("t3", "t3 (seconds)", "153.04", "float"),
                ("mu", "mu", "398600.4418", "float"),
            ])
            if inputs is None:
                return None
            r1, r2, r3, t1, t2, t3, mu = (inputs[name] for name in
                                           ("r1", "r2", "r3", "t1", "t2", "t3", "mu"))
        else:
            r1 = np.array([3419.85564, 6019.82602, 2784.60022])
            r2 = np.array([2935.91195, 6326.18324, 2660.59584])
            r3 = np.array([2434.95202, 6597.38674, 2521.52311])
            t1, t2, t3 = 0.0, 76.48, 153.04
            mu = 398600.4418
    elif any(value is None for value in provided):
        raise ValueError("r1, r2, r3, t1, t2, t3, and mu must all be supplied")

    if not t1 < t2 < t3:
        raise ValueError("Observation times must be strictly increasing")
    jd1, jd2, jd3 = t1 / 86400, t2 / 86400, t3 / 86400
    velocity = herrick_gibbs(r1, r2, r3, jd1, jd2, jd3, mu)

    return velocity


def _example_7_5_lambert_case():
    return ((15945.34, 0.0, 0.0),
            (12214.83899, 10249.46731, 0.0),
            76.0 * 60.0,
            398600.4418)


def _lambert_inputs(r0, r, delta_t, tm, mu, root):
    values = [r0, r, delta_t, tm, mu]
    if all(value is None for value in values):
        if root is not None:
            inputs = _input_dialog(root, "Lambert Problem Inputs", [
                ("r0", "r0 (x, y, z)", "15945.34, 0, 0", "vector"),
                ("r", "r (x, y, z)", "12214.83899, 10249.46731, 0", "vector"),
                ("delta_t", "delta_t (seconds)", "4560", "float"),
                ("tm", "tm (+1 short, -1 long)", "1", "float"),
                ("mu", "mu", "398600.4418", "float"),
            ])
            if inputs is None:
                return None
            r0, r, delta_t, tm, mu = (inputs[name] for name in
                                     ("r0", "r", "delta_t", "tm", "mu"))
        else:
            r0, r, delta_t, mu = _example_7_5_lambert_case()
            r0, r = np.asarray(r0), np.asarray(r)
            tm = 1
    elif any(value is None for value in values):
        raise ValueError("r0, r, delta_t, tm, and mu must all be supplied")

    if (not np.all(np.isfinite(r0)) or not np.all(np.isfinite(r))
            or not math.isfinite(delta_t) or delta_t <= 0
            or tm not in (-1, 1) or not math.isfinite(mu) or mu <= 0):
        raise ValueError("Lambert inputs must be finite; delta_t and mu positive, tm +/-1")
    return [r0, r, delta_t, tm, mu]


def test_lambert_minimum_energy(r0=None, r=None, delta_t=None, tm=None,
                                mu=None, root=None):
    inputs = _lambert_inputs(r0, r, delta_t, tm, mu, root)
    if inputs is None:
        return None
    r0, r, _delta_t, tm, mu = inputs
    _, _, _, _, v0, velocity = lambert_minimum_energy(
        r0, r, mu, long_way=(tm == -1)
    )
    plot_orbit_transfer(r0, v0, r, velocity, mu, root)

    return v0, velocity


def test_lambert_gauss(r0=None, r=None, delta_t=None, tm=None, mu=None,
                       root=None):
    inputs = _lambert_inputs(r0, r, delta_t, tm, mu, root)
    if inputs is None:
        return None
    r0, r, delta_t, tm, mu = inputs
    v0, velocity = lambert_gauss(r0, r, delta_t, tm, mu)
    plot_orbit_transfer(r0, v0, r, velocity, mu, root)

    return v0, velocity


def test_lambert_universal(r0=None, r=None, delta_t=None, tm=None, mu=None,
                           root=None):
    inputs = _lambert_inputs(r0, r, delta_t, tm, mu, root)
    if inputs is None:
        return None
    r0, r, delta_t, tm, mu = inputs
    v0, velocity, convergence = lambert_universal(r0, r, delta_t, tm, mu)
    plot_orbit_transfer(r0, v0, r, velocity, mu, root)

    return v0, velocity


def test_lambert_battin(r0=None, r=None, delta_t=None, tm=None, mu=None,
                        root=None):
    inputs = _lambert_inputs(r0, r, delta_t, tm, mu, root)
    if inputs is None:
        return None
    r0, r, delta_t, tm, mu = inputs
    v0, velocity = lambert_battin(r0, r, delta_t, tm, mu)
    plot_orbit_transfer(r0, v0, r, velocity, mu, root)

    return v0, velocity
