"""Target lookups: solar system bodies and exoplanet host stars.

:mod:`.solar_system_targets` follows planets and major moons with JPL
Horizons; :mod:`.exoplanet_targets` resolves stars with SIMBAD and transit
ephemerides with the NASA Exoplanet Archive, and works out transit windows.
Both need network access.
"""

# First-party/Local
from .exoplanet_targets import (
    EPHEMERIS_KEYS,
    archive_transit_ephemeris,
    query_exoplanet_archive,
    resolve_star,
    split_planet_name,
    star_with_motion,
    transit_windows,
)
from .solar_system_targets import (
    body_track,
    find_body,
    horizons_ephemeris,
    resolve_body,
)

__all__ = [
    "EPHEMERIS_KEYS",
    "archive_transit_ephemeris",
    "body_track",
    "find_body",
    "horizons_ephemeris",
    "query_exoplanet_archive",
    "resolve_body",
    "resolve_star",
    "split_planet_name",
    "star_with_motion",
    "transit_windows",
]
