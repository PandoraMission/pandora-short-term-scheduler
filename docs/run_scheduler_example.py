"""Example: run the short-term scheduler against a long-term science calendar.

This script takes a long-term science calendar (exported as XML), processes it
into a short-term schedule for a given observing window, runs the built-in
validation checks, writes the resulting calendar back out as XML, and produces
a few diagnostic plots.

Usage
-----
Update the three blocks marked ``UPDATE ME`` below (calendar path, observing
window, and spacecraft TLE), then run::

    python run_scheduler_example.py

The TLE, window, and calendar path are the only inputs that normally change
between runs; the scheduler configuration is mission-driven and is documented
inline where it is constructed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from astropy.time import Time

from shortschedule import ScheduleProcessor, XMLWriter, parse_science_calendar
from shortschedule.visualizer import ScheduleVisualizer

# ---------------------------------------------------------------------------
# Inputs — UPDATE ME between runs
# ---------------------------------------------------------------------------
xml_file_path = Path(
    "G:\\",
    "Other computers",
    "Joe Desktop",
    "Work Documents",
    "Organizations",
    "NASA - Pandora",
    "Short Term Scheduler",
    "WY52_2026-12-21",
    "longterm",
    "Pandora_science_calendar.xml"
)

# Base name (without extension) used to label the output plots, e.g.
# "Pandora_science_calendar".
calendar_name = xml_file_path.stem

# Observing window: the short-term schedule is built starting at ``window_start``
# and spanning ``window_duration_days``.
window_start = Time("2026-12-21T00:00:00Z")
window_duration_days = 7.0

# Whether the visibility Gantt also paints the prescribed roll of each
# observation on the lower half of its bar, with a colorbar.
plot_rolls = True

# Spacecraft two-line element set (TLE) describing the orbit used for
# visibility, power, and gap calculations. Refresh this for each new run.
new_tle1 = (
    "1 67395U 26004AJ  26348.23053743  .00000414  00000-0  50684-4 0  9998"
)
new_tle2 = (
    "2 67395  97.8129 344.2174 0003831 251.8474 108.2325 14.88298717 50055"
)

# ---------------------------------------------------------------------------
# Load the long-term calendar
# ---------------------------------------------------------------------------
print("\n\nParsing long-term calendar...")
original_calendar = parse_science_calendar(str(xml_file_path), verbose=True)

# ---------------------------------------------------------------------------
# Configure the scheduler
# ---------------------------------------------------------------------------
# These constraints are mission-driven and rarely change run-to-run. Gap
# tolerances are in minutes; the ``*_min`` keel-angle constraints are in
# degrees. See ScheduleProcessor for the full parameter documentation.
print("\n\nBuilding scheduler...")
scheduler = ScheduleProcessor(
    new_tle1,
    new_tle2,
    earthlimb_gap_tolerance=6,  # max allowed Earth-limb gap (minutes)
    st_gap_tolerance=16,  # max allowed star-tracker gap (minutes)
    st_gap_tolerance_start_buffer=7.5,  # buffer time at the start of an observation before a ST gap is tolerated.
    earthlimb_gap_tolerance_start_buffer=7.5,  # buffer time at the start of an observation before a Earth-limb gap is tolerated.
    earthlimb_day_min=44,  # min Earth-limb angle, daytime (deg)
    earthlimb_night_min=13,  # min Earth-limb angle, nighttime (deg)
    occultation_earthlimb_min=69,  # if not `None`: min Earth-limb angle for every target except each visit's main target (its priority 1/2 target, else its non-Gaia target with the most minutes), so they can be used to dissipate heat. No day/night or dynamic illumination angle is used. All other keepouts are left the same.
    occultation_overrides=[],  # list of target names that fly the standard keepouts even when not their visit's main target. Growth order is unchanged (still by priority).
    sun_min=91,  # min payload Sun keel angle (deg)
    moon_min=15,  # min payload Moon keel angle (deg)
    st_sun_min=50,  # min star-tracker Sun angle (deg)
    st_moon_min=15,  # min star-tracker Moon angle (deg)
    st_earthlimb_min=30,  # min star-tracker Earth-limb angle (deg)
    use_dynamic_earthlimb=True,  # Use dynamic DPC Earth Limb keepout flag.
    radiator_sun_min=60,  # min angle between the radiator (body +X) and the Sun for each visit's main target (deg); 0 turns it off
    occultation_radiator_sun_min=90,  # the same for every other target (those on the occultation keepouts)
    use_trace_sweep=True,  # judge every roll on the NIRDA trace keep-out (neighbor stars' traces too close to the target's). Needs the gaiaoffline database.
    nirda_roi_x=80,  # NIRDA ROI columns (across the dispersion) the trace check counts light in
    nirda_roi_y=256,  # NIRDA ROI rows (along the dispersion) the trace check counts light in
    # What failing each roll criterion does: "drop" is a hard limit: the failing minutes are not visible (a target no roll sees for these alone leaves its visit; an observation they cut is truncated to the minutes left, or dropped under 8 min; each a warning); "warn" lets them count but lowers the roll's quality, and logs a warning when the roll flown still fails; "ignore" skips the check. Power and star trackers are pass/fail; the trace and radiator are also scored on how far they clear their keepouts (trace 1.2, radiator 1).
    power_reaction="drop",  # Roll constraint: min_power_frac
    star_tracker_reaction="drop",  # Roll constraint: star-tracker keepouts
    trace_reaction="warn",  # Roll constraint: NIRDA trace keep-out
    radiator_reaction="warn",  # Roll constraint: radiator_sun_min
    radiator_occultation_reaction="warn",  # Roll constraint: occultation_radiator_sun_min
    roll_warn_tolerance=0.05,  # fraction of its visible time the best trace/radiator quality is worth: the most time a roll gives up for them
    target_list_dir=Path(
        "C:\\", "Gits", "PandoraTargetList_og"
    ),  # PandoraTargetList checkout whose transit ephemerides hold priority-2 observations to their transits; None turns this off
    transit_middle_frac=0.75,  # the middle fraction of each transit's duration (T14) that forms its core
    transit_duration_constraint_min=15,  # visible minutes of the core a transit's priority-2 observations must keep; shrinks that break this are refused (0 turns it off)
    add_high_pri_observations=True,  # after everything else, fill idle time with extra observations of the week's priority 1/2 targets, each added to the existing visit it falls in (a gap between visits joins the visit most of its additions are closer to), so the calendar stays in time order
    high_priority_adds_earthlimb_min=None,  # flat Earth-limb keepout (deg) for those additions; None uses the standard keepouts
    high_priority_adds_min_duration=10,  # shortest addition (minutes)
    high_priority_adds_max_duration=90,  # longest addition (minutes); longer idle stretches are split
    high_priority_adds_min_observations=3,  # a target with fewer additions gets none, and its time goes to the other targets
    high_priority_adds_transit_buffer_min=40,  # an addition overlapping T1 - this .. T4 + this is priority 1, otherwise 0
    high_priority_adds_exclude=[],  # target names never given additions; None adds every priority 1/2 target
    roll_step=1.0,  # roll search step size (deg)
    min_power_frac=0.68,  # min acceptable orbit-average power fraction
    grow_by_priority=True,  # grow by priority (main target first at equal priority, earlier visit first at equal rank); each may take time from lower-ranked neighbors, or equal-ranked ones in a later visit
    drop_priority0=True,  # let a higher-ranked observation grow past (and drop) a priority 0, or merge across priority-0 filler
    refine_edges_to_second=True,  # last pass: recheck the minute either side of every start/stop at 1 s and move it to the second the target is visible
    convert_single_roi_to_predefined=True,  # single auto-detect ROI -> predefined ROI at target RA/Dec
    fix_bad_data=True,  # replace invalid name symbols (e.g. "+") and report NaN-like values
    # ----------------------------------------------------------------------
    # Per-priority payload overrides, by literal XML tag (CalendarCleaner
    # config.json format): {priority: {section: {xml_tag: value}}}. These are
    # forced onto every observation of the given priority (creating any
    # missing tag) before integration counts are recomputed, so ROI / coadd /
    # reset changes flow through. Priority keys may be ints or "Priority_N".
    override_payload_parameters={
        "Priority_0": {
            "Observational_Parameters": {
                "Boresight": {
                    "PRI_CMD_DIR": 9,
                },
            },
            "AcquireInfCamImages": {
                "ROI_StartX": 1737,
                "ROI_StartY": 959,
                "ROI_SizeX": 80,
                "ROI_SizeY": 256,
                "SC_Resets2": 1,
                "SC_DropFrames1": 1,
                "SC_Groups": 2,
            },
            "AcquireVisCamScienceData": {"StarRoiDimension": 75},
        },
        "Priority_1": {
            "Observational_Parameters": {
                "Boresight": {
                    "PRI_CMD_DIR": 9,
                },
            },
            "AcquireInfCamImages": {
                "ROI_StartX": 1737,
                "ROI_StartY": 959,
                "ROI_SizeX": 80,
                "ROI_SizeY": 256,
                "RiceX": 5,
                "RiceY": 28,
                "SC_Resets2": 1,
                "SC_DropFrames1": 1,
                "SC_Groups": 2,
            },
            "AcquireVisCamScienceData": {"StarRoiDimension": 75},
        },
        "Priority_2": {
            "Observational_Parameters": {
                "Boresight": {
                    "PRI_CMD_DIR": 9,
                },
            },
            "AcquireInfCamImages": {
                "ROI_StartX": 1737,
                "ROI_StartY": 959,
                "ROI_SizeX": 80,
                "ROI_SizeY": 256,
                "SC_Resets2": 1,
                "SC_DropFrames1": 1,
                "SC_Groups": 2,
            },
            "AcquireVisCamScienceData": {"StarRoiDimension": 75},
        },
    },
    # Field-name overrides (NirdaData/VisdaData fields; None -> class default)
    # are also available and recompute integrations; the XML-tag form above
    # is preferred when mirroring the cleaner config:
    # override_nirda_parameters={0: {"drop_frames_1": 2}},
    # override_visda_parameters={0: {"frames_per_coadd": 5}},
)

# ---------------------------------------------------------------------------
# Process the calendar into a short-term schedule
# ---------------------------------------------------------------------------
print("\n\nProcessing long-term into short-term calendar...")
processed_calendar = scheduler.process_calendar(
    original_calendar,
    window_start=window_start,
    window_duration_days=window_duration_days,
    merge_similar_observations=True,
)

# Human-readable summaries.
print("\n\nPrinting diagnostics...")
scheduler.print_timing_summary(processed_calendar)
scheduler.print_gap_summary()
scheduler.print_validation_summary(processed_calendar)
processed_calendar.get_summary_stats()

# Per-day ".diag" report (week summary + per-day data volumes, priority
# counts, unique targets, observing/gap minutes and percentages, and a file
# manifest). Written next to the input calendar as "<calendar>.diag";
# pass pass_data_volume_mb to report required passes.
print("\n\nGenerating .diag report...")
scheduler.generate_diagnostics(
    processed_calendar,
    pass_data_volume_mb=281.3,
)


# ---------------------------------------------------------------------------
# Write the scheduled calendar back out as XML
# ---------------------------------------------------------------------------
print("\n\nWriting calendar...")
XMLWriter().write_calendar(processed_calendar, mission_phase="SCI")


# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------
# Saved beside the long-term calendar, alongside the delivered XML, the run
# logs and the .diag report, so a run leaves everything in one directory.
print("\n\nCreating visualizations...")
visualizer = ScheduleVisualizer(scheduler)
output_dir = xml_file_path.parent

# Gantt timeline colored by observation priority; saved using the calendar name.
priority_fig = visualizer.plot_gantt_timeline_by_priority(
    processed_calendar,
    figsize=(12, 16),
    show_sequence_labels=False,
    title="Schedule by Priority",
)
priority_fig.savefig(output_dir / f"{calendar_name}_priority.png", dpi=300)

# Gantt timeline overlaid with visibility windows; saved using the calendar name.
vis_fig = visualizer.plot_gantt_with_visibility(
    processed_calendar,
    figsize=(14, 18),
    show_sequence_labels=False,
    title="Schedule — Visibility Check",
    plot_rolls=plot_rolls,
)
vis_fig.savefig(output_dir / f"{calendar_name}_visibility.png", dpi=300)

# Simple timeline view including visit boundaries.
fig, ax = visualizer.plot_timeline(processed_calendar, show_visits=True)

# ---------------------------------------------------------------------------
# Pointing plots
# ---------------------------------------------------------------------------
# These three reconstruct where the spacecraft points for every minute of the
# week, using the dark-idle attitude between observations, and share one
# timeline: the first call pays for it (~10 s on a week) and the rest are free.
# Colors are per target throughout, with black reserved for idle.
print("\n\nCreating pointing plots...")

# Boresight right ascension and declination across the week.
pointing_fig = visualizer.plot_pointing_timeline(
    processed_calendar,
    title="Spacecraft Pointing",
)
pointing_fig.savefig(output_dir / f"{calendar_name}_pointing.png", dpi=300)

# 3x3 grid: Sun/Earth/Moon angle for the boresight and each star tracker.
keepout_fig = visualizer.plot_keepout_angles(
    processed_calendar,
    title="Keep-out Angles",
)
keepout_fig.savefig(
    output_dir / f"{calendar_name}_keepout_angles.png", dpi=300
)

# Where each axis sits in Earth-angle vs limb-illumination phase space.
illumination_fig = visualizer.plot_earth_illumination(
    processed_calendar,
    title="Earth Angle vs Limb Illumination",
)
illumination_fig.savefig(
    output_dir / f"{calendar_name}_earth_illumination.png", dpi=300
)

# ---------------------------------------------------------------------------
# Simulated detector fields
# ---------------------------------------------------------------------------
# One NIRDA subarray (neighbor traces, contamination) and one VISDA frame per
# target, each at the target's duration-weighted mean roll for the week.
# Reads the gaiaoffline database.
print("\n\nCreating simulated NIRDA/VISDA fields...")
fields_fig = visualizer.plot_target_fields(processed_calendar)
fields_fig.savefig(output_dir / f"{calendar_name}_target_fields.png", dpi=150)

# Display all open figures.
plt.show()
