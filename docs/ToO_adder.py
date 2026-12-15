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
    "WY52_2026-12-21",
    "shortterm",
    "v1_dropOcs",
    "PAN-SCICAL-SCI-20261214-VF-20261221-EX-20261228-R001.xml",
)


# Radiator keepout: smallest angle between the radiator (body +X) and the Sun,
# deg; 0 turns it off. ToOs fly the standard keepouts, so radiator_sun_min
# judges them; the occultation angle is recorded in the header and applies to
# the calendar's other non-main targets in its checks and plots.
radiator_sun_min = 60
occultation_radiator_sun_min = 90

# What failing each roll criterion does, in order of importance (as in
# run_scheduler_example.py): "drop" makes the failing minutes unusable;
# "warn" allows them, the roll being chosen to avoid them where it can, and
# logs a warning for each ToO observation whose roll fails; "ignore" leaves
# the criterion out. None keeps the header's.
# Each ToO below can set its own; None there uses these.
power_reaction = "drop"  # Roll constraint: the header's Min_Power_Frac
star_tracker_reaction = "drop"  # Roll constraint: star-tracker keepouts
trace_reaction = "warn"  # Roll constraint: NIRDA trace keep-out
radiator_reaction = "warn"  # Roll constraint: radiator_sun_min
radiator_occultation_reaction = "drop"  # occultation_radiator_sun_min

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
        "obs_min_min": 11,
        "obs_max_min": 90,
        "visit_windows": None,
        "min_visits": 1,
        "max_visits": 5,
        "visit_window_hr": 16,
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
        "obs_min_min": 11,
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
        "obs_min_min": 11,
        "obs_max_min": 90,
        "visit_windows": None,
        "min_visits": 1,
        "max_visits": 6,
        "visit_window_hr": 6,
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
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6
        },
        "proper_motion_correction": True,
        "obs_max_min": 90,
        "align_on_transits": False,
        "max_visits": 4,
        "visit_window_hr": 0.75,
        "visit_windows": [
            ("2026-12-22T15:00", "2026-12-23T04:00")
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
    # CALSPEC flux standards, J 5.6 to 13.7, brightest first, from
    # PandoraTargetList target_definition_files (monitoring-standard).
    # Positions are the J2016 ones moved by proper motion to 2026-12-24
    # 12:00; ROIs 2-9 are the file's ROI_coord. NIRDA takes the file's
    # readout scheme on top of default_nir. No CALSPEC star in the list
    # falls between J 9.3 and 12.7. _CAL keeps the names apart from the
    # same stars flown as occultation targets.
    {
        "target_name": "HD_14943_CAL",
        # CALSPEC, J 5.59; NIRDA all_frames_24
        "ra": 35.728079,
        "dec": -51.091631,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (35.728079, -51.091631),
            (35.557184, -51.018434),
            (35.86601, -51.071158),
            (35.919973, -51.120962),
            (35.732412, -51.010855),
            (35.737049, -51.039136),
            (35.67127, -50.996938),
            (35.778741, -50.997756),
            (35.827008, -51.044966),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_DropFrames2": 0,
            "SC_ReadFrames": 24,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        # Sun angle under 91 deg after 2026-12-23
        "visit_windows": [("2026-12-21T00:00", "2026-12-23T07:00")],
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "HD_37962_CAL",
        # CALSPEC, J 6.68; NIRDA samp_4_3
        "ra": 85.216002,
        "dec": -31.353844,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (85.216002, -31.353844),
            (85.204284, -31.402107),
            (85.248861, -31.430944),
            (85.094669, -31.383147),
            (85.109814, -31.398184),
            (85.128928, -31.28956),
            (85.291525, -31.371719),
            (85.281038, -31.455233),
            (85.150233, -31.298157),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "HD_38949_CAL",
        # CALSPEC, J 6.75; NIRDA samp_4_3
        "ra": 87.083328,
        "dec": -24.464114,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (87.083328, -24.464114),
            (86.985019, -24.384859),
            (87.137851, -24.407922),
            (87.053262, -24.474506),
            (87.068486, -24.417572),
            (87.139292, -24.574896),
            (87.180493, -24.542294),
            (87.216397, -24.50575),
            (87.120674, -24.383955),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "HD_84937_CAL",
        # CALSPEC, J 7.36; NIRDA samp_4_6
        "ra": 147.236642,
        "dec": 13.738457,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (147.236642, 13.738457),
            (147.345815, 13.726448),
            (147.176171, 13.774047),
            (147.150899, 13.815238),
            (147.138475, 13.76723),
            (147.259768, 13.817489),
            (147.278608, 13.699029),
            (147.301695, 13.696133),
            (147.220279, 13.853389),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "HD_93521_CAL",
        # CALSPEC, J 7.50; NIRDA samp_4_6
        "ra": 162.097968,
        "dec": 37.570317,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (162.097968, 37.570317),
            (162.017487, 37.569312),
            (162.066692, 37.658515),
            (162.23805, 37.503445),
            (162.228083, 37.524402),
            (162.088236, 37.528596),
            (162.021626, 37.545906),
            (161.94491, 37.577121),
            (162.033657, 37.591868),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "BD_21_0607_CAL",
        # CALSPEC, J 8.16; NIRDA samp_4_6
        "ra": 63.65143,
        "dec": 22.348921,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (63.65143, 22.348921),
            (63.62749, 22.451645),
            (63.705861, 22.302981),
            (63.720731, 22.46308),
            (63.545263, 22.408237),
            (63.516508, 22.352705),
            (63.781666, 22.360308),
            (63.609866, 22.385266),
            (63.708916, 22.444965),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "BD_54_1216_CAL",
        # CALSPEC, J 8.62; NIRDA samp_4_6
        "ra": 124.843613,
        "dec": 54.081298,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (124.843613, 54.081298),
            (125.007994, 54.148802),
            (124.907228, 54.143704),
            (124.868864, 53.994758),
            (124.980609, 54.059642),
            (124.742287, 54.138495),
            (125.008401, 53.998489),
            (124.745881, 54.165946),
            (124.738268, 54.068261),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "HD_55677_CAL",
        # CALSPEC, J 9.24; NIRDA samp_4_6
        "ra": 108.630354,
        "dec": 13.860168,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (108.630354, 13.860168),
            (108.553765, 13.844083),
            (108.574577, 13.914976),
            (108.729481, 13.800514),
            (108.545804, 13.799869),
            (108.636535, 13.948818),
            (108.675844, 13.751868),
            (108.636717, 13.885452),
            (108.724664, 13.825088),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "WD0148_467_CAL",
        # CALSPEC, J 12.77; NIRDA samp_4_6
        "ra": 28.012393,
        "dec": 47.002762,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (28.012393, 47.002762),
            (27.904679, 47.086681),
            (27.981254, 47.026946),
            (28.015708, 46.936232),
            (28.010013, 47.028184),
            (27.854886, 46.970087),
            (28.071662, 46.905477),
            (27.952134, 46.902535),
            (27.909241, 47.04267),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "WD0227_050_CAL",
        # CALSPEC, J 13.28; NIRDA samp_4_6
        "ra": 37.569861,
        "dec": 5.263899,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (37.569861, 5.263899),
            (37.498123, 5.374257),
            (37.649494, 5.290558),
            (37.623556, 5.232836),
            (37.53263, 5.190738),
            (37.678449, 5.321462),
            (37.532751, 5.144297),
            (37.594327, 5.197206),
            (37.472317, 5.248582),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
    },
    {
        "target_name": "GD_71_CAL",
        # CALSPEC, J 13.73; NIRDA samp_4_6
        "ra": 88.115681,
        "dec": 15.885712,
        "priority": 0,
        "replace_pri0": False,
        "rois": [
            (88.115681, 15.885712),
            (88.049045, 15.916328),
            (88.079504, 15.942066),
            (88.102221, 15.939626),
            (88.166457, 15.984296),
            (88.024856, 15.86644),
            (88.151587, 15.826091),
            (88.089751, 15.849167),
            (88.003077, 15.864161),
        ],
        "visible_properties": default_vis,
        "nirda_properties": {
            **default_nir,
            "SC_Groups": 6,
        },
        "proper_motion_correction": False,
        "min_obs_per_visit": 1,
        "max_obs_per_visit": 4,
        "obs_min_min": 11,
        "obs_max_min": 30,
        "min_visits": 1,
        "max_visits": 2,
        "visit_window_hr": 24,
        "align_on_transits": False,
        "lookup_transit_ephemeris": False,
        "radiator_sun_min": None,  # None: radiator_sun_min above
        "power_reaction": None,  # None: power_reaction above
        "star_tracker_reaction": None,  # None: star_tracker_reaction above
        "trace_reaction": "drop",  # None: trace_reaction above
        "radiator_reaction": "drop",  # None: radiator_reaction above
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
