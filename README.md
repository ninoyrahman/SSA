# Space Situational Awareness (SSA)

Python utilities for orbital mechanics, spacecraft maneuvers, two-body propagation, and visualizing example trajectories. Numerical examples and regression checks are based on Vallado's *Fundamentals of Astrodynamics and Applications*.

## Features

- Convert between Earth canonical units and SI units.
- Solve elliptic, parabolic, and hyperbolic Kepler equations; convert anomalies; convert between Cartesian state vectors and classical orbital elements; propagate two-body states; and calculate time of flight.
- Calculate Hohmann, bi-elliptic, and one-tangent transfers; plane changes including minimum-cost combined plane changes; circular-orbit phasing, including noncoplanar phasing; low-thrust transfers; and relative motion in Hill coordinates.
- Determine velocity from three position observations with Gibbs and Herrick–Gibbs methods, and solve Lambert transfer problems with Gauss, universal-variable, and Battin methods.
- Retrieve orbital elements for selected epochs from the JPL Horizons API.
- Optimize lunar and Mars transfers, including short- and long-way solutions; evaluate Mars transfers over one or more epochs and export results to CSV.
- Sample two-body trajectories with optional orbital orientation (inclination, RAAN, and argument of periapsis).
- Plot and animate 3D trajectories, including an equatorial reference curve, spacecraft speed, and optional GIF export.
- Explore interactive propagation examples for inclined orbits, combined inclination and RAAN changes, Hohmann and bi-elliptic transfers, and minimum-cost plane changes.
- Run the Util, Maneuvers, Orbit Determination, and Propagate example suites from a Tkinter test runner, or preview an existing image or GIF in the runner.
- Launch lunar and Mars transfer optimization workflows from the runner's Optimize menu.

<img width="751" height="589" alt="mars_transfer_2026-08-03_2029-07-23" src="https://github.com/user-attachments/assets/2a37bccb-a8f1-4a3f-af95-c637f442341a" />
<img width="751" height="589" alt="mars_transfer_2009-07-03_2012-06-22_900" src="https://github.com/user-attachments/assets/c7b16c8f-7077-4777-833b-bd7cb510894b" />

## Project modules

- `util.py` — unit conversions, Kepler solvers, anomaly conversions, state-vector/orbital-element conversions, propagation, and time-of-flight calculations.
- `util_maneuvers.py` — orbital transfer, plane change, phasing, low-thrust, arc-length, and Hill relative-motion calculations.
- `util_transformation.py` — transformations among orbital reference frames.
- `util_propagate.py` — sampled two-body orbital propagation with optional orbital orientation.
- `util_orbit_det.py` — Gibbs, Herrick–Gibbs, Lambert, and target-orbit calculations.
- `ssa_api.py` — retrieval and parsing of orbital data from JPL Horizons.
- `lunar_transfer.py`, `mars_transfer.py` — transfer optimization workflows and CSV output.
- `plotter.py` — 3D trajectory animation and GIF saving.
- `test_util.py`, `test_maneuvers.py`, `test_orbit_det.py`, `test_propagate.py` — numerical examples and regression checks for utilities, maneuvers, orbit determination, propagation, and animation.
- `ssa_gui.py` — Tkinter test runner with suite/test selection, transfer optimization menus, output display, and image preview.

## Requirements

Python 3, NumPy, SciPy, Matplotlib, Pillow, and Tkinter are used by the project. Install the Python packages with:

```bash
python -m pip install numpy scipy matplotlib pillow pytest
```

Tkinter is included with many Python distributions; some Linux distributions package it separately.

## Units and conventions

Angles are in radians unless stated otherwise. Keep distance and time units consistent with the gravitational parameter `mu`; for example, use kilometers, seconds, and km³/s² together. Canonical unit conversions use Earth scales by default and can be configured with a radius and gravitational parameter.

## Run the checks

To open the interactive test runner:

```bash
python ssa_gui.py
```

Select **Util**, **Maneuvers**, **Orbit Determination**, or **Propagate** and then choose an individual test or **All tests**. The **Action** menu provides shortcuts for each suite and test, and selecting an action switches the runner to the **Output** tab. The Propagate suite includes transfer, plane-change, and noncoplanar phasing trajectory examples; when running examples that save an animation, a file dialog lets you choose a GIF destination. Use **File → Open image…** or **Ctrl+O** to load an image or GIF into the **Preview** tab. Use the **Optimize** menu to open the lunar or Mars transfer workflow.

The lunar and Mars transfer workflows retrieve planetary orbital data from JPL Horizons, so they require an internet connection when run.
