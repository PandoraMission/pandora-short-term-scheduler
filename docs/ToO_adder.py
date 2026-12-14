"""Add targets of opportunity (ToOs) to a finished short-term calendar.

Takes a calendar the short-term scheduler already wrote (see
``run_scheduler_example.py``) and adds observations of the ToOs below to its
free time, judged with the TLE, keepouts and gap tolerances recorded in its
header. ToOs are served in the order listed. Each ToO observation joins an
existing visit and flies the standard keepouts (its name is added to the
header's ``Occultation_Overrides``); it is ``VisitMain`` only in a visit that
had no main target. The radiator keepouts and roll reactions below replace the
header's (set one to None to keep the header's): a criterion set to "drop"
keeps a ToO off the minutes its roll fails, one set to "warn" is logged for
each ToO observation whose roll fails it. A ToO can set its own (see below).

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
radiator_sun_min : float or None
    This ToO's radiator keepout, deg (0 for off). None: the
    ``radiator_sun_min`` below.
power_reaction, star_tracker_reaction, trace_reaction, radiator_reaction :
    This ToO's "drop", "warn" or "ignore" for that roll criterion. None: the
    value below. A ToO's own settings judge it in this run, its plots and
    ``.diag``; the header records only the calendar-wide ones.
"""

# Standard library
from pathlib import Path

# First-party/Local
from ToO_helpers import add_targets_of_opportunity

# ---------------------------------------------------------------------------
# Inputs - UPDATE ME between runs
# ---------------------------------------------------------------------------
# A short-term calendar written by the short-term scheduler.
calendar_path = Path(
    "G:\\",
    "Other computers",
    "Joe Desktop",
    "Work Documents",
    "Organizations",
    "NASA - Pandora",
    "Short Term Scheduler",
    "WY51-2026_12_14",
    "shortterm",
    "v2",
    "PAN-SCICAL-SCI-20261209-VF-20261214-EX-20261221-R001.xml",
)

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
# Each ToO below can set its own; None there uses these.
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
    {
        "target_name": "WASP-12b",
        "ra": 97.63663944625632,
        "dec": 29.672244748867993,
        "priority": 1,
        "replace_pri0": True,
        "rois": [
            (97.63663944625632, 29.672244748867993),
            (97.69924980440979, 29.591604826032974),
            (97.66589963250492, 29.627933727379887),
            (97.76826282403648, 29.619755303706313),
            (97.56733228442167, 29.562516546350498),
            (97.70110488705778, 29.659932611442496),
            (97.59422322602127, 29.74502860637638),
            (97.58337549710839, 29.550845922351495),
            (97.63285004108589, 29.707520872754248),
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
        "visit_window_hr": 12,
        "align_on_transits": True,
        "lookup_transit_ephemeris": False,
        "transit_ephemeris": {
            "period_days": 1.0914186656877711,
            "period_uncertainty_days": 1.7e-08,
            "transit_duration_hrs": 3.001,
            "transit_epoch_bjd": 2459550.243149465,
            "transit_epoch_uncertainty_days": 4.4e-05,
        },
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": None,  # None: trace_reaction above
        "radiator_reaction": None,  # None: radiator_reaction above
    },
    {
        "target_name": "TOI-500b",
        "ra": 106.559709019139,
        "dec": -47.58825835222553,
        "priority": 1,
        "replace_pri0": True,
        "rois": [
            (106.559709, -47.588258),
            (106.571913, -47.699208),
            (106.613130, -47.698085),
            (106.554633, -47.616623),
            (106.491516, -47.524414),
            (106.514262, -47.462576),
            (106.404714, -47.601471),
            (106.547714, -47.515034),
            (106.436090, -47.553057),
        ],
        "visible_properties": default_vis,
        "nirda_properties": default_nir,
        "proper_motion_correction": False,
        "min_obs_per_visit": 5,
        "max_obs_per_visit": None,
        "obs_min_min": 8,
        "obs_max_min": 90,
        "visit_windows": None,
        "min_visits": 1,
        "max_visits": 5,
        "visit_window_hr": 12,
        "align_on_transits": True,
        "lookup_transit_ephemeris": False,
        "transit_ephemeris": {
            "period_days": 0.5481579,
            "period_uncertainty_days": 6e-7,
            "transit_duration_hrs": 1.0,
            "transit_epoch_bjd": 2458468.3917,
            "transit_epoch_uncertainty_days": 0.0006,
        },
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": None,  # None: trace_reaction above
        "radiator_reaction": None,  # None: radiator_reaction above
    },
    {
        "target_name": "BD_20_1790",
        "ra": 110.93110838081984,
        "dec": 20.41459924165961,
        "priority": 0,
        "replace_pri0": True,
        "rois": [
            (110.931108, 20.414599),
            (110.885901, 20.519382),
            (110.845896, 20.346351),
            (110.912518, 20.419458),
            (111.025062, 20.396644),
            (110.876854, 20.316317),
            (110.983470, 20.427195),
            (110.920310, 20.538192),
            (110.974096, 20.309612),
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
        "max_visits": 5,
        "visit_window_hr": 5,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": None,  # None: trace_reaction above
        "radiator_reaction": None,  # None: radiator_reaction above
    },
    {
        "target_name": "Titan",
        "priority": 1,
        "replace_pri0": False,
        "rois": [("Titan",), ("Saturn",)],
        # Override one VISDA setting: a copy of the defaults with larger
        # star ROIs (128 px instead of 75). visible_properties replaces default_vis
        "visible_properties": {
            **default_vis,
            "StarRoiDimension": 128,
            "FramesPerCoadd": 5,
        },
        "nirda_properties": default_nir,
        "proper_motion_correction": True,
        "obs_max_min": 90,
        "align_on_transits": False,
        "max_visits": 4,
        "visit_window_hr": 0.75,
        "visit_windows": [
            ("2026-12-14T14:00", "2026-12-15T10:00")
            # ("2026-12-13T12:00", "2026-12-13T23:59"),
        ],
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": None,  # None: trace_reaction above
        "radiator_reaction": None,  # None: radiator_reaction above
    },
    {
        "target_name": "NGC_1433_SN",
        "ra": 55.4812957143,
        "dec": -47.2276078571,
        "priority": 1,
        "replace_pri0": False,
        "align_on_transits": False,
        "max_visits": 6,
        "visit_window_hr": 2,
        "rois": [
            (55.4812957143, -47.2276078571),
            (55.4812957143, -47.2059411904),
            (55.502962381, -47.2276078571),
            (55.502962381, -47.2059411904),
        ],
        "visible_properties": {
            **default_vis,
            "StarRoiDimension": 100,
            "FramesPerCoadd": 5,
        },
        "nirda_properties": default_nir,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": None,  # None: trace_reaction above
        "radiator_reaction": None,  # None: radiator_reaction above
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
    # The radiator keepouts and roll reactions; None keeps the header's.
    radiator_sun_min=radiator_sun_min,
    occultation_radiator_sun_min=occultation_radiator_sun_min,
    power_reaction=power_reaction,
    star_tracker_reaction=star_tracker_reaction,
    trace_reaction=trace_reaction,
    radiator_reaction=radiator_reaction,
    radiator_occultation_reaction=radiator_occultation_reaction,
)
