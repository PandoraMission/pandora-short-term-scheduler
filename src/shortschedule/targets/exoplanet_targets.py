"""Stars and exoplanets by name: positions, motions and transit windows.

Star positions come from SIMBAD through the Sesame resolver (astropy's, or
its extended XML when the proper motion is wanted too), planet ephemerides from
the NASA Exoplanet Archive's composite-parameter table (``pscomppars``).
Transit times are worked out with :mod:`shortschedule.transit`, the code the
scheduler's transit constraint uses, so an ephemeris here has the same keys
as one read from PandoraTargetList.

Adapted from pandora-visibility's ``docs/helpers.py``.
"""

# Standard library
import io
import re
import warnings
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote

# Third-party
import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import Distance, SkyCoord
from astropy.coordinates.name_resolve import sesame_database
from astropy.time import Time

# First-party/Local
from ..transit import transit_core, transit_epoch

#: NASA Exoplanet Archive TAP endpoint.
ARCHIVE_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

#: Sesame name resolver, SIMBAD only, extended XML output.
SESAME_URL = "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxp/S"

#: Planet parameters read from the archive's ``pscomppars`` table.
ARCHIVE_COLUMNS = (
    "pl_name",
    "hostname",
    "ra",
    "dec",
    "tran_flag",
    "pl_tranmid",
    "pl_tranmiderr1",
    "pl_tranmiderr2",
    "pl_orbper",
    "pl_orbpererr1",
    "pl_orbpererr2",
    "pl_trandur",
    "pl_imppar",
    "pl_ratdor",
)

#: Keys of a transit ephemeris (the PandoraTargetList names in brackets).
EPHEMERIS_KEYS = {
    "period_days": "Period (days)",
    "period_uncertainty_days": "Period Uncertainty (days)",
    "transit_duration_hrs": "Transit Duration (hrs)",
    "transit_epoch_bjd": "Transit Epoch (BJD_TDB)",
    "transit_epoch_uncertainty_days": "Transit Epoch Uncertainty (days)",
}

# A trailing lowercase letter after a space or a digit is a planet
# ("TRAPPIST-1 b", "HD209458b"); a trailing capital is a stellar component
# and stays with the host ("WASP-160 B" is a star, "WASP-160 B b" a planet).
_PLANET_NAME_RE = re.compile(r"^(?P<host>.*(?:\d|\s))\s?(?P<letter>[b-z])$")


def split_planet_name(name: str) -> tuple[str, str | None]:
    """Split a target name into a host star and a planet letter.

    Underscores count as spaces (calendar names use them).

    Examples
    --------
    >>> split_planet_name("TRAPPIST-1 b")
    ('TRAPPIST-1', 'b')
    >>> split_planet_name("HD_209458b")
    ('HD 209458', 'b')
    >>> split_planet_name("WASP-160 B")
    ('WASP-160 B', None)
    """
    text = str(name).replace("_", " ").strip()
    match = _PLANET_NAME_RE.match(text)
    if match is None:
        return text, None
    return match.group("host").strip(), match.group("letter")


def resolve_star(name: str) -> SkyCoord:
    """ICRS position of a star (a planet name resolves its host) by name.

    Sesame is asked to use SIMBAD only. Raises
    ``astropy.coordinates.name_resolve.NameResolveError`` for an unknown
    name.
    """
    host, _ = split_planet_name(name)
    with sesame_database.set("simbad"):
        return SkyCoord.from_name(host)


def _tap_query(url: str, query: str) -> pd.DataFrame:
    response = requests.get(
        url,
        params={
            "request": "doQuery",
            "lang": "ADQL",
            "format": "csv",
            "query": query,
        },
        timeout=120,
    )
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def star_with_motion(name: str) -> SkyCoord:
    """A star's SIMBAD position with its proper motion, at epoch J2000.

    Asks Sesame (SIMBAD only) for the extended record, which carries the
    proper motion, parallax and radial velocity. Propagate the result with
    ``coord.apply_space_motion(new_obstime=...)``; the parallax and radial
    velocity are included when SIMBAD has them.

    Raises
    ------
    ValueError
        When SIMBAD does not know the name, or has no proper motion for it.
    """
    host, _ = split_planet_name(name)
    response = requests.get(f"{SESAME_URL}?{quote(host)}", timeout=120)
    response.raise_for_status()
    resolver = ET.fromstring(response.content).find("Target/Resolver")
    if resolver is None or resolver.find("jradeg") is None:
        raise ValueError(f"SIMBAD does not know {host!r}.")

    def value(path: str) -> float | None:
        element = resolver.find(path)
        return None if element is None else float(element.text)

    pm_ra, pm_dec = value("pm/pmRA"), value("pm/pmDE")
    if pm_ra is None or pm_dec is None:
        raise ValueError(f"SIMBAD has no proper motion for {host!r}.")
    kwargs: dict[str, Any] = {}
    parallax = value("plx/v")
    if parallax is not None and parallax > 0:
        kwargs["distance"] = Distance(parallax=parallax * u.mas)
    velocity = value("Vel/v")
    if velocity is not None:
        kwargs["radial_velocity"] = velocity * u.km / u.s
    return SkyCoord(
        ra=value("jradeg") * u.deg,
        dec=value("jdedeg") * u.deg,
        pm_ra_cosdec=pm_ra * u.mas / u.yr,
        pm_dec=pm_dec * u.mas / u.yr,
        obstime=Time("J2000"),
        frame="icrs",
        **kwargs,
    )


def query_exoplanet_archive(planet_name: str) -> dict[str, Any] | None:
    """One planet's row of the NASA Exoplanet Archive, or None.

    Matching ignores spaces, underscores and case, so ``"HD_209458b"``
    finds ``"HD 209458 b"``.
    """
    key = str(planet_name).upper().replace("_", "").replace(" ", "")
    quoted = key.replace("'", "''")
    table = _tap_query(
        ARCHIVE_TAP_URL,
        f"select {', '.join(ARCHIVE_COLUMNS)} from pscomppars "
        f"where upper(replace(pl_name,' ','')) = '{quoted}'",
    )
    if table.empty:
        return None
    row = table.iloc[0]
    return {
        column: (None if pd.isna(row[column]) else row[column])
        for column in ARCHIVE_COLUMNS
    }


def archive_transit_ephemeris(planet_name: str) -> dict[str, float]:
    """A planet's transit ephemeris from the NASA Exoplanet Archive.

    The uncertainties are the larger of the two archive error bars. A
    missing duration is estimated from ``a/R*`` and the impact parameter,
    ``T14 ~ P sqrt(1 - b^2) / (pi a/R*)``.

    Returns
    -------
    dict
        The :data:`EPHEMERIS_KEYS` plus ``planet_name``.

    Raises
    ------
    ValueError
        When the archive does not have the planet, says it does not
        transit, or lacks its period or mid-transit time.
    """
    record = query_exoplanet_archive(planet_name)
    if record is None:
        raise ValueError(
            f"{planet_name}: no such planet in the NASA Exoplanet Archive."
        )
    if not record["tran_flag"]:
        raise ValueError(f"{record['pl_name']}: not known to transit.")
    if record["pl_orbper"] is None or record["pl_tranmid"] is None:
        raise ValueError(
            f"{record['pl_name']}: the archive has no period or "
            "mid-transit time."
        )

    def sigma(prefix: str) -> float | None:
        errors = [
            abs(record[f"{prefix}err{n}"])
            for n in (1, 2)
            if record[f"{prefix}err{n}"] is not None
        ]
        return float(max(errors)) if errors else None

    duration = record["pl_trandur"]
    if duration is None:
        if not record["pl_ratdor"]:
            raise ValueError(
                f"{record['pl_name']}: the archive has no transit duration "
                "or a/R* to estimate it from."
            )
        impact = record["pl_imppar"] or 0.0
        duration = (
            24.0
            * record["pl_orbper"]
            * np.sqrt(max(1.0 - impact**2, 0.0))
            / (np.pi * record["pl_ratdor"])
        )
        warnings.warn(
            f"{record['pl_name']}: no archive transit duration; estimated "
            f"{duration:.2f} h from a/R*.",
            stacklevel=2,
        )
    return {
        "planet_name": record["pl_name"],
        "period_days": float(record["pl_orbper"]),
        "period_uncertainty_days": sigma("pl_orbper"),
        "transit_duration_hrs": float(duration),
        "transit_epoch_bjd": float(record["pl_tranmid"]),
        "transit_epoch_uncertainty_days": sigma("pl_tranmid"),
    }


def transit_windows(
    ephemeris: dict[str, float],
    coord: SkyCoord,
    start: Time,
    stop: Time,
    window_hours: float,
) -> list[dict[str, Any]]:
    """Every transit touching ``start`` .. ``stop``, and a window around it.

    Each window is centered on mid-transit (geocentric UTC, as the
    scheduler's transit constraint computes it) and is ``window_hours``
    long, or ``T14`` plus twice the mid-transit uncertainty propagated to
    that transit if that is longer, so the whole transit fits.

    Parameters
    ----------
    ephemeris : dict
        :data:`EPHEMERIS_KEYS` values; the uncertainties may be None (zero).
    coord : SkyCoord
        The star, for the barycentric correction.
    start, stop : astropy.time.Time
        The span to search.
    window_hours : float
        Nominal window length.

    Returns
    -------
    list of dict
        In time order: ``epoch``, ``mid``, ``first_contact``,
        ``last_contact``, ``sigma_min`` (mid-transit uncertainty), and
        ``start`` / ``stop`` of the window (not clipped to the span).
    """
    definition = {
        "period_days": ephemeris["period_days"],
        "epoch_bjd_tdb": ephemeris["transit_epoch_bjd"],
        "duration_hr": ephemeris["transit_duration_hrs"],
        "ra_deg": float(coord.ra.deg),
        "dec_deg": float(coord.dec.deg),
    }
    sigma_period = ephemeris.get("period_uncertainty_days") or 0.0
    sigma_epoch = ephemeris.get("transit_epoch_uncertainty_days") or 0.0
    half_nominal = 0.5 * window_hours * u.hour
    windows = []
    for epoch in range(
        transit_epoch(definition, start) - 1,
        transit_epoch(definition, stop) + 2,
    ):
        first_contact, last_contact = transit_core(definition, epoch, 1.0)
        mid = first_contact + (last_contact - first_contact) / 2
        sigma = float(np.hypot(sigma_epoch, epoch * sigma_period)) * u.day
        half = max(half_nominal, (last_contact - first_contact) / 2 + sigma)
        if mid + half <= start or mid - half >= stop:
            continue
        windows.append(
            {
                "epoch": epoch,
                "mid": mid,
                "first_contact": first_contact,
                "last_contact": last_contact,
                "sigma_min": float(sigma.to_value(u.min)),
                "start": mid - half,
                "stop": mid + half,
            }
        )
    return windows
