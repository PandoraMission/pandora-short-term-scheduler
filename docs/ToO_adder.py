"""Add targets of opportunity (ToOs) to a finished short-term calendar.

Takes a calendar the short-term scheduler already wrote (see
``run_scheduler_example.py``) and adds observations of the ToOs below to its
free time, judged with the TLE, keepouts and gap tolerances recorded in its
header. ToOs are served in the order listed. Each ToO observation joins an
existing visit and flies the standard keepouts (its name is added to the
header's ``Occultation_Overrides``); it is ``VisitMain`` only in a visit that
had no main target. The radiator keepouts and roll reactions below replace
the header's (set one to None to keep the header's): a criterion set to
"drop" keeps a ToO off the minutes its roll fails, one set to "warn" is
logged for each ToO observation whose roll fails it.

Writes next to the input calendar: the new calendar with its revision
incremented (``...-R004.xml`` -> ``...-R005.xml``, otherwise ``_R001``), its
``.log`` / ``.errors.log`` and ``.diag``, and the usual plots.

Usage
-----
Update the blocks marked ``UPDATE ME``, then run:

    python ToO_adder.py

Each ToO is a dict; every key but ``target_name`` is optional:

target_name : str
    Calendar name; also how ``ra``/``dec`` and ROIs given by name are looked
    up: a planet, dwarf planet or major moon (JPL Horizons) first, else a
    star or planet host (SIMBAD).
ra, dec : float or None
    Degrees, both or neither. None looks ``target_name`` up.
priority : 0, 1 or 2
    With align_on_transits, the observations during a predicted transit
    (first to last contact, widened by its timing uncertainty) and the one
    just before and just after it fly one priority higher, at most 2.
replace_pri0 : bool
    Let this ToO take time from priority-0 observations (dropping them, or
    cutting them, dropped when under 8 min); each one is printed. False
    (default): free time only.
rois : list
    VISDA predefined ROIs, at most 9 including the target, which is always
    first: ``(ra, dec)`` in degrees or ``("name",)``. A first entry given
    must be the target exactly. All must sit within the VISDA field
    (``VISDA_FOV_ARCMIN``) of the target.
visible_properties, nirda_properties : dict
    Payload tags; default ``default_vis`` / ``default_nir``.
proper_motion_correction : bool
    Recompute the target and ROI positions looked up by name at each
    observation's midpoint (Horizons as seen from Pandora, or the star's
    proper motion); otherwise they are fixed at the calendar's midpoint.
min_obs_per_visit, max_obs_per_visit : int or None
    Observations per visit window. A window where fewer than the minimum
    fit gets none, with a warning; the other windows go ahead.
obs_min_min, obs_max_min : float or None
    Observation length limits, minutes.
visit_windows : list of (utc_start, utc_stop)
    Where to observe. When given, min_visits / max_visits are ignored.
min_visits, max_visits, visit_window_hr :
    Without visit_windows: max_visits windows of visit_window_hr hours,
    spread evenly over the calendar...
align_on_transits : bool
    ...or, when True, one window per transit, centered on mid-transit
    (widened to the whole transit and its timing uncertainty when longer),
    at most max_visits of them, evenly picked.
lookup_transit_ephemeris : bool
    Fill transit_ephemeris values left None from the NASA Exoplanet
    Archive (target_name must be the planet, e.g. "HD 209458 b").
transit_ephemeris : dict
    period_days, period_uncertainty_days, transit_duration_hrs,
    transit_epoch_bjd (BJD_TDB), transit_epoch_uncertainty_days.
"""

# Standard library
from pathlib import Path

# First-party/Local
from ToO_helpers import add_targets_of_opportunity

# ---------------------------------------------------------------------------
# Inputs - UPDATE ME between runs
# ---------------------------------------------------------------------------
# A short-term calendar written by the short-term scheduler.
calendar_path = Path("Path", "To", "Shortterm", "calendar-R001.xml")

# Radiator keepout: smallest angle between the radiator (body +X) and the Sun,
# deg; 0 turns it off. ToOs fly the standard keepouts, so radiator_sun_min
# judges them; the occultation angle is recorded in the header and applies to
# the calendar's other non-main targets in its checks and plots.
radiator_sun_min = 60
occultation_radiator_sun_min = 90

# What failing each roll criterion does, in order of importance (as in
# run_scheduler_example.py): "drop" makes the failing minutes unusable;
# "warn" allows them and logs a warning for each ToO observation whose roll
# fails; "ignore" is "warn" without the warning. None keeps the header's.
power_reaction = "drop"  # Roll constraint: the header's Min_Power_Frac
star_tracker_reaction = "drop"  # Roll constraint: star-tracker keepouts
trace_reaction = "warn"  # Roll constraint: NIRDA trace keep-out
radiator_reaction = "warn"  # Roll constraint: radiator_sun_min
radiator_occultation_reaction = "warn"  # occultation_radiator_sun_min

# VISDA field diameter: every ROI must be within half of it of the target.
VISDA_FOV_ARCMIN = 20.0

# Downlink volume of one pass (MB), for the .diag report.
pass_data_volume_mb = 281.3

# Creates plots like run_scheduler_example.py does.
make_plots = True

# Default VISDA (AcquireVisCamScienceData) settings. TargetID, TargetRA,
# TargetDEC, the predefined ROIs and NumTotalFramesRequested are filled per
# observation.
default_vis = {
    "IncludeFieldSolnsInResp": 1,
    "ROI_StartX": 384,
    "ROI_StartY": 384,
    "ROI_SizeX": 1280,
    "ROI_SizeY": 1280,
    "MaxMagnitudeInQuadCatalog": 16.5,
    "SaveImagesToDisk": 1,
    "RiceX": 5,
    "RiceY": 25,
    "SendThumbnails": 0,
    "StarRoiDetMethod": 1,
    "FramesPerCoadd": 50,
    "ExposureTime_us": 200000,
    "StarRoiDimension": 75,
}

# Default NIRDA (AcquireInfCamImages) settings. TargetID and SC_Integrations
# are filled per observation.
default_nir = {
    "AverageGroups": 1,
    "ROI_StartX": 1737,
    "ROI_StartY": 959,
    "ROI_SizeX": 80,
    "ROI_SizeY": 256,
    "RiceX": 5,
    "RiceY": 28,
    "SaveImagesToDisk": 1,
    "SendThumbnails": 1,
    "ThumbnailBinSize": 1,
    "ThumbnailCompressionType": 1,
    "SC_Resets1": 253,
    "SC_Resets2": 1,
    "SC_DropFrames1": 1,
    "SC_DropFrames2": 16,
    "SC_DropFrames3": 0,
    "SC_ReadFrames": 4,
    "SC_Groups": 2,
}

# The ToOs, highest priority first.
additional_ToOs = [
    # Titan, with Saturn as a second VISDA ROI, both followed through the
    # week; three 6 h visits spread over the calendar.
    {
        "target_name": "Titan",
        "priority": 1,
        "rois": [("Titan",), ("Saturn",)],
        # Override one VISDA setting: a copy of the defaults with larger
        # star ROIs (128 px instead of 75). visible_properties replaces default_vis
        "visible_properties": {**default_vis, "StarRoiDimension": 128},
        "proper_motion_correction": True,
        "obs_max_min": 90,
        "align_on_transits": False,
        "max_visits": 3,
        "visit_window_hr": 6,
    },
    # Example transiting exoplanet, HD 209458 b.
    # One visit per transit, ephemeris is pulled from the NASA Exoplanet Archive.
    {
        "target_name": "HD 209458 b",
        "priority": 2,
        "align_on_transits": True,
        "lookup_transit_ephemeris": True,
        "max_visits": 2,
        "visit_window_hr": 6,
    },
    # Everything can also be hand written, for example TOI-181b
    {
        "target_name": "TOI-181b",
        "ra": 352.172951,
        "dec": -34.491418,
        "priority": 2,
        "replace_pri0": False,
        "rois": [
            (352.172951, -34.491418),  # the main target is always first
            (352.214762, -34.367759),
            (352.116772, -34.593103),
            (352.042118, -34.548211),
        ],
        "visible_properties": default_vis,
        "nirda_properties": default_nir,
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": None,
        "obs_min_min": 8,
        "obs_max_min": 90,
        "visit_windows": None,
        "min_visits": 1,
        "max_visits": 3,
        "visit_window_hr": 6,
        "align_on_transits": True,
        "lookup_transit_ephemeris": False,
        "transit_ephemeris": {
            "period_days": 4.532,
            "period_uncertainty_days": 2e-06,
            "transit_duration_hrs": 1.99,
            "transit_epoch_bjd": 2458358.12,
            "transit_epoch_uncertainty_days": 0.000265,
        },
    },
]

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
add_targets_of_opportunity(
    calendar_path=calendar_path,  # short-term calendar to add to
    toos=additional_ToOs,  # the ToO dicts, highest priority first
    default_vis=default_vis,  # VISDA payload for ToOs without their own
    default_nir=default_nir,  # NIRDA payload for ToOs without their own
    fov_arcmin=VISDA_FOV_ARCMIN,  # ROIs must lie within half of this
    pass_data_volume_mb=pass_data_volume_mb,  # None: .diag passes "N/A"
    make_plots=make_plots,  # write the run_scheduler_example.py plots
    verbose=False,  # True: echo the run log's INFO lines to the console
    radiator_sun_min=radiator_sun_min,
    occultation_radiator_sun_min=occultation_radiator_sun_min,
    power_reaction=power_reaction,
    star_tracker_reaction=star_tracker_reaction,
    trace_reaction=trace_reaction,
    radiator_reaction=radiator_reaction,
    radiator_occultation_reaction=radiator_occultation_reaction,
)
