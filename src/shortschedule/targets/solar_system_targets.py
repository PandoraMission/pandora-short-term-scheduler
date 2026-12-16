"""Planets, dwarf planets and major moons, looked up by name.

Positions come from JPL Horizons' observer ephemerides over its API (no
extra dependency). Horizons positions are geocentric and astrometric (ICRF,
light time included, no aberration), the frame star catalogs use; with a
``pandoravisibility.Visibility`` they are moved to Pandora, whose ~7,000 km
offset from the Earth's center shifts a body by up to ~1 arcsec at Saturn
and ~20 arcsec at Mars near opposition.

Adapted from pandora-visibility's ``docs/solar_system_helpers.py``.
"""

# Standard library
from collections.abc import Callable
from typing import Any

# Third-party
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import GCRS, SkyCoord
from astropy.time import Time

#: JPL Horizons API endpoint.
HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"

#: Planets by Horizons id of the body itself (x99), not the barycenter.
PLANETS = {
    "Mercury": 199,
    "Venus": 299,
    "Mars": 499,
    "Jupiter": 599,
    "Saturn": 699,
    "Uranus": 799,
    "Neptune": 899,
}

#: Dwarf planets, by Horizons SPK id.
DWARF_PLANETS = {"Ceres": 2000001, "Pluto": 999}

#: Horizons COMMAND strings for bodies not looked up by their id: Ceres by
#: its asteroid number.
_HORIZONS_COMMANDS = {2000001: "1;"}

#: Major moons per planet, by Horizons id.
MAJOR_MOONS = {
    499: {"Phobos": 401, "Deimos": 402},
    599: {"Io": 501, "Europa": 502, "Ganymede": 503, "Callisto": 504},
    699: {
        "Mimas": 601,
        "Enceladus": 602,
        "Tethys": 603,
        "Dione": 604,
        "Rhea": 605,
        "Titan": 606,
        "Hyperion": 607,
        "Iapetus": 608,
    },
    799: {
        "Ariel": 701,
        "Umbriel": 702,
        "Titania": 703,
        "Oberon": 704,
        "Miranda": 705,
    },
    899: {"Triton": 801},
    999: {"Charon": 901},
}

#: Kilometers per astronomical unit (IAU 2012).
AU_KM = 149597870.7

#: Horizons table step for :func:`body_track`, in minutes.
TRACK_STEP_MIN = 10.0


def _all_bodies() -> dict[str, int]:
    names = {**PLANETS, **DWARF_PLANETS}
    for moons in MAJOR_MOONS.values():
        names.update(moons)
    return names


def find_body(name: Any) -> tuple[int, str] | None:
    """Horizons id and display name of a solar system body, if it is one.

    Parameters
    ----------
    name : str or int
        A name from ``PLANETS``, ``DWARF_PLANETS`` or ``MAJOR_MOONS`` (any
        case, spaces and underscores ignored), or a Horizons id such as 606.

    Returns
    -------
    (int, str) or None
        ``(body_id, label)``, or None when ``name`` is none of them.
    """
    bodies = _all_bodies()
    if isinstance(name, (int, np.integer)):
        for label, body_id in bodies.items():
            if body_id == int(name):
                return body_id, label
        return None
    key = str(name).strip().lower().replace("_", "").replace(" ", "")
    for label, body_id in bodies.items():
        if label.lower() == key:
            return body_id, label
    return None


def resolve_body(name: Any) -> tuple[int, str]:
    """Like :func:`find_body`, raising ``ValueError`` for an unknown name."""
    found = find_body(name)
    if found is None:
        raise ValueError(
            f"{name!r} is not a known planet, dwarf planet or major moon; "
            "choose from " + ", ".join(_all_bodies())
        )
    return found


def horizons_ephemeris(
    body_id: int, start: Time, stop: Time, step_minutes: float
) -> dict[str, np.ndarray]:
    """Geocentric astrometric ephemeris of one body from JPL Horizons.

    Parameters
    ----------
    body_id : int
        Horizons id.
    start, stop : astropy.time.Time
        Limits (UTC).
    step_minutes : float
        Step between rows, whole minutes.

    Returns
    -------
    dict of np.ndarray
        ``jd`` (UT), ``ra`` and ``dec`` (astrometric ICRF, deg) and
        ``delta`` (distance from the Earth's center, au).

    Raises
    ------
    RuntimeError
        When Horizons returns no ephemeris.
    """
    params = {
        "format": "json",
        "COMMAND": f"'{_HORIZONS_COMMANDS.get(body_id, body_id)}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "OBSERVER",
        "CENTER": "'500@399'",
        "START_TIME": f"'{start.utc.iso[:16]}'",
        "STOP_TIME": f"'{stop.utc.iso[:16]}'",
        "STEP_SIZE": f"'{max(1, round(step_minutes))} m'",
        "QUANTITIES": "'1,20'",
        "ANG_FORMAT": "DEG",
        "CSV_FORMAT": "YES",
        "CAL_FORMAT": "JD",
        # RA/Dec to 1e-9 deg rather than 1e-5 (~200 km at Saturn).
        "EXTRA_PREC": "YES",
    }
    response = requests.get(HORIZONS_API_URL, params=params, timeout=120)
    response.raise_for_status()
    text = response.json()["result"]
    if "$$SOE" not in text:
        raise RuntimeError(
            f"Horizons returned no ephemeris for {body_id}:\n{text}"
        )
    header_text, table = text.split("$$SOE")
    table = table.split("$$EOE")[0]
    header = [
        name.strip()
        for name in header_text.strip().splitlines()[-2].split(",")
    ]
    columns = {name: index for index, name in enumerate(header) if name}
    rows = [
        [value.strip() for value in line.split(",")]
        for line in table.strip().splitlines()
    ]
    result = {"jd": np.array([float(row[0]) for row in rows])}
    for name, key in (
        ("R.A.___(ICRF)", "ra"),
        ("DEC____(ICRF)", "dec"),
        ("delta", "delta"),
    ):
        result[key] = np.array([float(row[columns[name]]) for row in rows])
    return result


def _spacecraft_position(visibility: Any, times: Time) -> np.ndarray:
    """Pandora's geocentric position (km, ICRS axes), shape (3, n)."""
    return (
        visibility.get_state(times)
        .transform_to(GCRS(obstime=times))
        .cartesian.xyz.to_value(u.km)
    )


def body_track(
    body_id: int,
    start: Time,
    stop: Time,
    visibility: Any = None,
    step_minutes: float = TRACK_STEP_MIN,
) -> Callable[[Time], SkyCoord]:
    """A body's position as a function of time over ``start`` .. ``stop``.

    One Horizons table is fetched (with a step of margin on each side) and
    interpolated: the direction through its unit vectors, which handles
    the 0/360 deg RA wrap, and the distance linearly.

    Parameters
    ----------
    body_id : int
        Horizons id.
    start, stop : astropy.time.Time
        Span the track must cover.
    visibility : pandoravisibility.Visibility, optional
        Supplies the spacecraft orbit; positions are then as seen from
        Pandora. Geocentric without it.
    step_minutes : float, optional
        Horizons table step.

    Returns
    -------
    callable
        ``track(times)`` -> ``SkyCoord`` (ICRS) of the same shape as
        ``times``.
    """
    margin = 2 * step_minutes * u.min
    table = horizons_ephemeris(
        body_id, start - margin, stop + margin, step_minutes
    )
    ra, dec = np.radians(table["ra"]), np.radians(table["dec"])
    xyz = np.array(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )

    def track(times: Time) -> SkyCoord:
        times = Time(times)
        jd = np.atleast_1d(times.utc.jd)
        if jd.min() < table["jd"][0] or jd.max() > table["jd"][-1]:
            raise ValueError(
                f"Horizons id {body_id}: {times.min().isot} to "
                f"{times.max().isot} is outside the track."
            )
        direction = np.array([np.interp(jd, table["jd"], c) for c in xyz])
        direction /= np.linalg.norm(direction, axis=0)
        position = direction * np.interp(jd, table["jd"], table["delta"])
        position *= AU_KM
        if visibility is not None:
            position = position - _spacecraft_position(
                visibility, Time(jd, format="jd", scale="utc")
            ).reshape(3, -1)
        x, y, z = position
        coord = SkyCoord(
            np.degrees(np.arctan2(y, x)) % 360.0,
            np.degrees(np.arctan2(z, np.hypot(x, y))),
            unit="deg",
            frame="icrs",
        )
        return coord.reshape(times.shape) if times.shape else coord[0]

    return track
