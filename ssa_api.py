import requests
import csv
import io


HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"

BODIES = {
    "Earth": {
        "id": "399",
        "center": "500@10",
        "center_name": "Sun"
    },
    "Venus": {
        "id": "299",
        "center": "500@10",
        "center_name": "Sun"
    },
    "Mars": {
        "id": "499",
        "center": "500@10",
        "center_name": "Sun"
    },
    "Jupiter": {
        "id": "599",
        "center": "500@10",
        "center_name": "Sun"
    },
    "Saturn": {
        "id": "699",
        "center": "500@10",
        "center_name": "Sun"
    },
    "Moon": {
        "id": "301",
        "center": "500@399",
        "center_name": "Earth"
    }
}


def get_orbital_parameters(epoch, icrf=False, body_names=None):
    """
    Retrieve osculating orbital elements for supported planets and the Moon
    from NASA/JPL Horizons.

    Parameters
    ----------
    epoch : str
        Epoch in calendar format, e.g. '2026-12-01 00:00'.

    Returns
    -------
    dict
        Orbital elements for the selected supported bodies.

    Reference plane: Ecliptic
    Reference system: ICRF
    Distance units: km
    Time units: days
    """

    elements = {}

    selected_bodies = BODIES if body_names is None else {
        name: BODIES[name] for name in body_names
    }
    for name, body in selected_bodies.items():

        if icrf:
            params = {
                "format": "json",
                "COMMAND": f"'{body['id']}'",
                "OBJ_DATA": "NO",
                "MAKE_EPHEM": "YES",
                "EPHEM_TYPE": "ELEMENTS",
                "CENTER": f"'{body['center']}'",
                "REF_PLANE": "'FRAME'",
                "REF_SYSTEM": "'ICRF'",
                "OUT_UNITS": "'KM-S'",
                "TIME_TYPE": "'TDB'",
                "TLIST": f"'{epoch}'",
                "CSV_FORMAT": "YES",
                "ELM_LABELS": "YES"
            }
        else:
            params = {
                "format": "json",
                "COMMAND": f"'{body['id']}'",
                "OBJ_DATA": "NO",
                "MAKE_EPHEM": "YES",
                "EPHEM_TYPE": "ELEMENTS",
                "CENTER": f"'{body['center']}'",
                "REF_PLANE": "'ECLIPTIC'",
                "REF_SYSTEM": "'ICRF'",
                "OUT_UNITS": "'KM-S'",
                "TIME_TYPE": "'TDB'",
                "TLIST": f"'{epoch}'",
                "CSV_FORMAT": "YES",
                "ELM_LABELS": "YES"
            }

        response = requests.get(
            HORIZONS_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        if "error" in data:
            raise RuntimeError(
                f"Horizons error for {name}: {data['error']}"
            )

        result = data["result"]

        if "$$SOE" not in result or "$$EOE" not in result:
            raise RuntimeError(
                f"No orbital elements returned for {name}"
            )

        table = result.split("$$SOE")[1].split("$$EOE")[0]

        rows = list(csv.reader(io.StringIO(table.strip())))

        if not rows:
            raise RuntimeError(f"Empty result for {name}")

        row = rows[0]

        if len(row) < 14:
            raise RuntimeError(
                f"Unexpected Horizons output for {name}: {row}"
            )

        def to_float(value):
            value = value.strip()
            if not value or value.lower() in ("n.a.", "n/a"):
                return None
            return float(value)

        elements[name] = {
            "epoch_jd_tdb": to_float(row[0]),
            "central_body": body["center_name"],
            "eccentricity": to_float(row[2]),
            "periapsis_km": to_float(row[3]),
            "inclination_deg": to_float(row[4]),
            "raan_deg": to_float(row[5]),
            "argument_of_periapsis_deg": to_float(row[6]),
            "time_of_periapsis_jd": to_float(row[7]),
            "mean_motion_deg_day": to_float(row[8]),
            "mean_anomaly_deg": to_float(row[9]),
            "true_anomaly_deg": to_float(row[10]),
            "semi_major_axis_km": to_float(row[11]),
            "apoapsis_km": to_float(row[12]),
            "period_days": to_float(row[13])
        }

    return elements

def orbital_data(epoch="2026-12-01 00:00", icrf=False):
    print('epoch = ', epoch)
    print('icrf = ', icrf)
    orbital_data = get_orbital_parameters(epoch, icrf=icrf)

    earth = orbital_data['Earth']
    mars = orbital_data['Mars']
    moon = orbital_data['Moon']

    a_earth, e_earth, i_earth, raan_earth, omega_earth, nu_earth = earth['semi_major_axis_km'], earth['eccentricity'], earth['inclination_deg'], earth['raan_deg'], earth['argument_of_periapsis_deg'], earth['true_anomaly_deg']
    a_mars, e_mars, i_mars, raan_mars, omega_mars, nu_mars = mars['semi_major_axis_km'], mars['eccentricity'], mars['inclination_deg'], mars['raan_deg'], mars['argument_of_periapsis_deg'], mars['true_anomaly_deg']
    a_moon, e_moon, i_moon, raan_moon, omega_moon, nu_moon = moon['semi_major_axis_km'], moon['eccentricity'], moon['inclination_deg'], moon['raan_deg'], moon['argument_of_periapsis_deg'], moon['true_anomaly_deg']

    return a_earth, e_earth, i_earth, raan_earth, omega_earth, nu_earth, a_mars, e_mars, i_mars, raan_mars, omega_mars, nu_mars, a_moon, e_moon, i_moon, raan_moon, omega_moon, nu_moon

if __name__ == "__main__":

    orbital_data = get_orbital_parameters(
        "2026-12-01 00:00"
    )

    for body, parameters in orbital_data.items():

        print(f"\n{body}")
        print("-" * 40)

        for key, value in parameters.items():
            print(f"{key:35s}: {value}")
