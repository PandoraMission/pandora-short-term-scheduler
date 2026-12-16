"""Helpers for ``ToO_adder.py``: turn ToO dicts into scheduler requests.

``ToO_adder.py`` holds only the inputs. This module checks each ToO dict,
finds its coordinates (solar system body via JPL Horizons, else a star via
SIMBAD, see ``shortschedule.targets``), checks its VISDA ROIs, works out its
visit windows (given, one per transit, or spread evenly over the week),
builds its payload, and hands the lot to
``ScheduleProcessor.add_observations``. It then writes the new calendar,
its ``.diag`` report and the usual plots next to the input calendar.
"""

# Standard library
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Third-party
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

# First-party/Local
from shortschedule import ScheduleProcessor, XMLWriter, parse_science_calendar
from shortschedule.additions import (
    NIR_SECTION,
    VIS_SECTION,
    ObservationRequest,
)
from shortschedule.models import clean_target_name
from shortschedule.targets import (
    EPHEMERIS_KEYS,
    archive_transit_ephemeris,
    body_track,
    find_body,
    resolve_star,
    star_with_motion,
    transit_windows,
)
from shortschedule.visualizer import ScheduleVisualizer

#: Every key a ToO dict may have, with its default.
TOO_DEFAULTS = {
    "target_name": None,
    "ra": None,
    "dec": None,
    "priority": 0,
    "replace_pri0": False,
    "rois": None,
    "visible_properties": None,
    "nirda_properties": None,
    "proper_motion_correction": False,
    "min_obs_per_visit": 1,
    "max_obs_per_visit": None,
    "obs_min_min": 8,
    "obs_max_min": None,
    "visit_windows": None,
    "min_visits": 1,
    "max_visits": 5,
    "visit_window_hr": 6,
    "align_on_transits": True,
    "lookup_transit_ephemeris": False,
    "transit_ephemeris": None,
    "radiator_sun_min": None,
    "power_reaction": None,
    "star_tracker_reaction": None,
    "trace_reaction": None,
    "radiator_reaction": None,
}

#: ToO keys for its own roll reactions, and the criterion each sets.
TOO_REACTION_KEYS = {
    "power_reaction": "power",
    "star_tracker_reaction": "star_tracker",
    "trace_reaction": "trace",
    "radiator_reaction": "radiator",
}

#: Values a reaction key may take (None keeps the calendar-wide one).
REACTIONS = ("drop", "warn", "ignore")

#: Most VISDA ROIs per observation, the target included.
MAX_ROIS = 9

#: Spacing of the ROI separation check for moving targets.
MOTION_CHECK_STEP = 1 * u.hour

#: A first ROI given as numbers must match the target this closely (deg),
#: the precision the calendar records coordinates to.
FIRST_ROI_TOLERANCE_DEG = 1e-6


# ==========================================================================
# Coordinates
# ==========================================================================
class _Source:
    """One pointing: a fixed coordinate, or a function of time."""

    def __init__(self, label: str, fixed=None, track=None) -> None:
        self.label = label
        self.fixed = fixed
        self.track = track

    def at(self, time: Time) -> SkyCoord:
        if self.fixed is not None:
            return self.fixed
        return self.track(time)


def _resolve_source(
    name: str,
    moving: bool,
    span: tuple[Time, Time],
    reference: Time,
    visibility: Any,
    log,
) -> _Source:
    """Find ``name``: a solar system body first, else a star.

    With ``moving`` the position follows the body (Horizons, as seen from
    Pandora) or the star's proper motion; without it, it is fixed at its
    position at ``reference`` (the calendar's midpoint).
    """
    body = find_body(name)
    if body is not None:
        body_id, label = body
        track = body_track(
            body_id, span[0] - 1 * u.day, span[1] + 1 * u.day, visibility
        )
        log.info(
            f"ToO: {name} is solar system body {label} (Horizons {body_id}),"
            f" {'followed per observation' if moving else 'fixed at '}"
            + ("" if moving else reference.isot[:16])
            + "."
        )
        if moving:
            return _Source(label, track=track)
        return _Source(label, fixed=track(reference))

    if moving:
        coord = star_with_motion(name)
        log.info(
            f"ToO: {name} resolved by SIMBAD with proper motion "
            f"{coord.pm_ra_cosdec:.3f}, {coord.pm_dec:.3f}; followed per "
            "observation."
        )

        def track(time: Time) -> SkyCoord:
            moved = coord.apply_space_motion(new_obstime=time)
            return SkyCoord(moved.ra, moved.dec, frame="icrs")

        return _Source(name, track=track)
    coord = resolve_star(name)
    log.info(
        f"ToO: {name} resolved by SIMBAD at RA {coord.ra.deg:.6f}, "
        f"Dec {coord.dec.deg:.6f}."
    )
    return _Source(name, fixed=SkyCoord(coord.ra, coord.dec, frame="icrs"))


def _fixed_source(label: str, ra: Any, dec: Any) -> _Source:
    return _Source(
        label, fixed=SkyCoord(float(ra), float(dec), unit="deg", frame="icrs")
    )


def _target_source(too, span, reference, visibility, log) -> _Source:
    name, ra, dec = too["target_name"], too["ra"], too["dec"]
    if (ra is None) != (dec is None):
        raise ValueError(f"{name}: give both ra and dec, or neither.")
    if ra is not None:
        if too["proper_motion_correction"]:
            log.warning(
                f"WARNING: ToO: {name}: ra/dec given, so its position is "
                "fixed; proper_motion_correction applies only to looked-up "
                "names."
            )
        return _fixed_source(name, ra, dec)
    return _resolve_source(
        name,
        too["proper_motion_correction"],
        span,
        reference,
        visibility,
        log,
    )


def _roi_sources(too, target, span, reference, visibility, fov, log):
    """The target followed by the other ROIs, checked."""
    rois = list(too["rois"] or [])
    name = too["target_name"]
    sources = [target]
    for index, roi in enumerate(rois):
        if isinstance(roi, str):
            roi = (roi,)
        if not isinstance(roi, (tuple, list)) or len(roi) not in (1, 2):
            raise ValueError(
                f"{name}: ROI {index + 1} {roi!r} is neither (ra, dec) nor "
                "(name,)."
            )
        if index == 0:
            # The first ROI is the target: it must say so exactly.
            at = target.at(reference)
            if len(roi) == 1:
                same = clean_target_name(roi[0]) == clean_target_name(name)
                if not same:
                    other = _resolve_source(
                        roi[0], False, span, reference, visibility, log
                    ).at(reference)
                    same = at.separation(other).deg <= FIRST_ROI_TOLERANCE_DEG
            else:
                same = (
                    abs(float(roi[0]) - at.ra.deg) <= FIRST_ROI_TOLERANCE_DEG
                    and abs(float(roi[1]) - at.dec.deg)
                    <= FIRST_ROI_TOLERANCE_DEG
                )
            if not same:
                raise ValueError(
                    f"{name}: the first ROI {roi!r} must be the target "
                    f"(RA {at.ra.deg:.6f}, Dec {at.dec.deg:.6f})."
                )
            continue
        if len(roi) == 1:
            sources.append(
                _resolve_source(
                    roi[0],
                    too["proper_motion_correction"],
                    span,
                    reference,
                    visibility,
                    log,
                )
            )
        else:
            sources.append(_fixed_source(f"ROI {index + 1}", *roi))
    if len(sources) > MAX_ROIS:
        raise ValueError(
            f"{name}: {len(sources)} ROIs including the target; at most "
            f"{MAX_ROIS}."
        )

    # Every ROI within the VISDA field of the target, whenever observed.
    radius = 0.5 * fov
    moving = any(source.fixed is None for source in sources)
    times = (
        span[0]
        + np.arange(
            0,
            (span[1] - span[0]).to_value(u.hour) + 1e-9,
            MOTION_CHECK_STEP.to_value(u.hour),
        )
        * u.hour
        if moving
        else Time([reference])
    )
    for source in sources[1:]:
        separation = max(
            target.at(t).separation(source.at(t)).arcmin for t in times
        )
        if separation > radius:
            raise ValueError(
                f"{name}: ROI {source.label} is up to {separation:.2f} "
                f"arcmin from the target, outside the {fov:g} arcmin VISDA "
                "field."
            )
        log.info(
            f"ToO: {name}: ROI {source.label} within {separation:.2f} arcmin "
            "of the target."
        )
    return sources


# ==========================================================================
# Visit windows
# ==========================================================================
def _clip(windows, start, stop):
    """Windows cut to the calendar; ones wholly outside are dropped."""
    clipped = []
    for low, high in windows:
        low, high = max(Time(low), start), min(Time(high), stop)
        if high > low:
            clipped.append((low, high))
    return clipped


def _transit_ephemeris(too, log) -> dict:
    given = dict(too["transit_ephemeris"] or {})
    unknown = set(given) - set(EPHEMERIS_KEYS)
    if unknown:
        raise ValueError(
            f"{too['target_name']}: unknown transit_ephemeris keys "
            f"{sorted(unknown)}; expected {sorted(EPHEMERIS_KEYS)}."
        )
    missing = [key for key in EPHEMERIS_KEYS if given.get(key) is None]
    if not missing:
        return given
    if not too["lookup_transit_ephemeris"]:
        raise ValueError(
            f"{too['target_name']}: align_on_transits needs every "
            f"transit_ephemeris value (missing {missing}); give them, set "
            "lookup_transit_ephemeris=True, or set align_on_transits=False "
            "(e.g. for a solar system target)."
        )
    archive = archive_transit_ephemeris(too["target_name"])
    for key in missing:
        given[key] = archive[key]
    log.info(
        f"ToO: {too['target_name']}: transit ephemeris from the NASA "
        f"Exoplanet Archive ({archive['planet_name']}) for {missing}: "
        + ", ".join(f"{key}={given[key]}" for key in EPHEMERIS_KEYS)
    )
    return given


def _visit_windows(too, target, start, stop, reference, log):
    """The ToO's visit windows, and the transits it flies one priority up.

    Returns ``(windows, transits)``: the windows clipped to the calendar,
    and with ``align_on_transits`` each chosen transit as (first contact,
    last contact) widened by its mid-transit uncertainty (empty
    otherwise).
    """
    name = too["target_name"]
    spans = []
    if too["visit_windows"]:
        windows = _clip(too["visit_windows"], start, stop)
        log.info(
            f"ToO: {name}: {len(windows)} visit window(s) given (inside the "
            "calendar)."
        )
        return windows, spans

    min_visits = too["min_visits"] or 0
    max_visits = too["max_visits"]
    hours = float(too["visit_window_hr"])
    if too["align_on_transits"]:
        ephemeris = _transit_ephemeris(too, log)
        transits = transit_windows(
            ephemeris, target.at(reference), start, stop, hours
        )
        if max_visits is not None and len(transits) > max_visits:
            keep = np.unique(
                np.rint(np.linspace(0, len(transits) - 1, max_visits))
            ).astype(int)
            transits = [transits[k] for k in keep]
        for transit in transits:
            sigma = transit["sigma_min"] * u.min
            spans.append(
                (
                    transit["first_contact"] - sigma,
                    transit["last_contact"] + sigma,
                )
            )
            log.info(
                f"ToO: {name}: transit epoch {transit['epoch']}, mid "
                f"{transit['mid'].isot[:19]} (+/- "
                f"{transit['sigma_min']:.1f} min), window "
                f"{transit['start'].isot[:16]} to "
                f"{transit['stop'].isot[:16]}; priority "
                f"{min(int(too['priority']) + 1, 2)} from "
                f"{spans[-1][0].isot[:16]} to {spans[-1][1].isot[11:16]} "
                "and for the observation on either side."
            )
        windows = _clip(
            [(t["start"], t["stop"]) for t in transits], start, stop
        )
        kind = "transit"
    else:
        count = max_visits if max_visits is not None else max(min_visits, 1)
        step = (stop - start) / count
        centers = [start + (k + 0.5) * step for k in range(count)]
        half = 0.5 * hours * u.hour
        windows = _clip([(c - half, c + half) for c in centers], start, stop)
        kind = "evenly spread"
    if len(windows) < min_visits:
        raise ValueError(
            f"{name}: {len(windows)} {kind} visit window(s) in the calendar, "
            f"under min_visits={min_visits}."
        )
    return windows, spans


# ==========================================================================
# Payload
# ==========================================================================
def _section(tag: str, values: dict, inserts: dict, tail: list) -> ET.Element:
    """An XML section from ``values``, with ``inserts`` after named tags."""
    section = ET.Element(tag)
    for key, value in values.items():
        ET.SubElement(section, key).text = str(value)
        for extra, text in inserts.get(key, ()):
            ET.SubElement(section, extra).text = text
    placed = {child.tag for child in section}
    for after in inserts.values():
        for extra, text in after:
            if extra not in placed:
                ET.SubElement(section, extra).text = text
    for extra, text in tail:
        if section.find(extra) is None:
            ET.SubElement(section, extra).text = text
    return section


def build_payload(target: str, nirda: dict, visible: dict) -> dict:
    """NIRDA and VISDA sections for ``target``, laid out as delivered.

    ``TargetID`` is added to both; ``SC_Integrations``,
    ``NumTotalFramesRequested`` and the predefined-ROI tags start empty and
    are filled per observation.
    """
    nir = _section(
        NIR_SECTION,
        nirda,
        {"ThumbnailCompressionType": [("TargetID", target)]},
        [("SC_Integrations", "0")],
    )
    vis = _section(
        VIS_SECTION,
        visible,
        {
            "SendThumbnails": [
                ("TargetID", target),
                ("TargetRA", ""),
                ("TargetDEC", ""),
            ],
            "StarRoiDetMethod": [
                ("numPredefinedStarRois", "0"),
                ("PredefinedStarRoiRa", ""),
                ("PredefinedStarRoiDec", ""),
            ],
            "ExposureTime_us": [("MaxNumStarRois", "0")],
        },
        [("NumTotalFramesRequested", "0")],
    )
    return {NIR_SECTION: nir, VIS_SECTION: vis}


# ==========================================================================
# ToO dict -> request
# ==========================================================================
def build_request(
    entry: dict,
    default_vis: dict,
    default_nir: dict,
    calendar_span: tuple[Time, Time],
    visibility: Any,
    fov_arcmin: float,
    log,
) -> ObservationRequest:
    """Check one ToO dict and turn it into an ``ObservationRequest``."""
    unknown = set(entry) - set(TOO_DEFAULTS)
    if unknown:
        raise ValueError(
            f"ToO {entry.get('target_name')!r}: unknown keys "
            f"{sorted(unknown)}; expected {sorted(TOO_DEFAULTS)}."
        )
    too = {**TOO_DEFAULTS, **entry}
    if not too["target_name"]:
        raise ValueError(f"ToO {entry!r}: target_name is required.")
    if too["priority"] not in (0, 1, 2):
        raise ValueError(
            f"{too['target_name']}: priority must be 0, 1 or 2, got "
            f"{too['priority']!r}."
        )
    if not isinstance(too["replace_pri0"], (bool, np.bool_)):
        raise ValueError(
            f"{too['target_name']}: replace_pri0 must be True or False, got "
            f"{too['replace_pri0']!r}."
        )
    for key in TOO_REACTION_KEYS:
        if too[key] is not None and too[key] not in REACTIONS:
            raise ValueError(
                f"{too['target_name']}: {key} must be one of {REACTIONS} "
                f"or None, got {too[key]!r}."
            )
    radiator_sun_min = too["radiator_sun_min"]
    if radiator_sun_min is not None and not (
        isinstance(radiator_sun_min, (int, float, np.number))
        and not isinstance(radiator_sun_min, (bool, np.bool_))
        and 0 <= radiator_sun_min <= 180
    ):
        raise ValueError(
            f"{too['target_name']}: radiator_sun_min must be 0 to 180 deg "
            f"or None, got {radiator_sun_min!r}."
        )
    start, stop = calendar_span
    reference = start + (stop - start) / 2
    target = _target_source(too, calendar_span, reference, visibility, log)
    sources = _roi_sources(
        too, target, calendar_span, reference, visibility, fov_arcmin, log
    )
    windows, transits = _visit_windows(
        too, target, start, stop, reference, log
    )
    name = clean_target_name(too["target_name"])

    def coordinates(time: Time) -> SkyCoord:
        points = [source.at(time) for source in sources]
        return SkyCoord(
            [p.ra.deg for p in points],
            [p.dec.deg for p in points],
            unit="deg",
            frame="icrs",
        )

    here = coordinates(reference)
    log.info(
        f"ToO: {name}: priority {too['priority']}, RA "
        f"{here[0].ra.deg:.6f}, Dec {here[0].dec.deg:.6f} (at "
        f"{reference.isot[:16]}), {len(sources)} ROI(s), "
        f"{len(windows)} visit window(s), "
        + ("may" if too["replace_pri0"] else "may not")
        + " replace priority 0s."
    )
    return ObservationRequest(
        target=name,
        priority=int(too["priority"]),
        payload_params=build_payload(
            name,
            too["nirda_properties"] or default_nir,
            too["visible_properties"] or default_vis,
        ),
        windows=windows,
        coordinates=coordinates,
        min_observations_per_window=too["min_obs_per_visit"],
        max_observations_per_window=too["max_obs_per_visit"],
        min_duration_min=float(too["obs_min_min"] or 0),
        max_duration_min=(
            None if too["obs_max_min"] is None else float(too["obs_max_min"])
        ),
        replace_priority0=bool(too["replace_pri0"]),
        priority_spans=transits,
        radiator_sun_min=(
            None if radiator_sun_min is None else float(radiator_sun_min)
        ),
        roll_reactions={
            criterion: too[key]
            for key, criterion in TOO_REACTION_KEYS.items()
            if too[key] is not None
        }
        or None,
    )


# ==========================================================================
# Outputs
# ==========================================================================
def next_revision_path(path: Path) -> Path:
    """``...-R004.xml`` -> ``...-R005.xml``; otherwise ``<stem>_R001.xml``."""
    path = Path(path)
    match = re.search(r"R(\d+)$", path.stem)
    if match:
        number = int(match.group(1)) + 1
        stem = (
            path.stem[: match.start(1)] + f"{number:0{len(match.group(1))}d}"
        )
    else:
        stem = f"{path.stem}_R001"
    return path.with_name(stem + path.suffix)


def write_plots(processor, calendar, output_dir: Path, name: str) -> None:
    """The run_scheduler_example.py plots, saved as ``<name>_*.png``."""
    visualizer = ScheduleVisualizer(processor)
    figures = {
        "priority": visualizer.plot_gantt_timeline_by_priority(
            calendar,
            figsize=(12, 16),
            show_sequence_labels=False,
            title="Schedule by Priority",
        ),
        "visibility": visualizer.plot_gantt_with_visibility(
            calendar,
            figsize=(14, 18),
            show_sequence_labels=False,
            title="Schedule - Visibility Check",
        ),
        "pointing": visualizer.plot_pointing_timeline(
            calendar, title="Spacecraft Pointing"
        ),
        "keepout_angles": visualizer.plot_keepout_angles(
            calendar, title="Keep-out Angles"
        ),
        "earth_illumination": visualizer.plot_earth_illumination(
            calendar, title="Earth Angle vs Limb Illumination"
        ),
    }
    for suffix, figure in figures.items():
        figure.savefig(output_dir / f"{name}_{suffix}.png", dpi=300)
    fields = visualizer.plot_target_fields(calendar)
    fields.savefig(output_dir / f"{name}_target_fields.png", dpi=150)
    plt.close("all")


def add_targets_of_opportunity(
    calendar_path: Path,
    toos: list[dict],
    default_vis: dict,
    default_nir: dict,
    fov_arcmin: float = 20.0,
    pass_data_volume_mb: float | None = None,
    make_plots: bool = True,
    verbose: bool = False,
    radiator_sun_min: float | None = None,
    occultation_radiator_sun_min: float | None = None,
    power_reaction: str | None = None,
    star_tracker_reaction: str | None = None,
    trace_reaction: str | None = None,
    radiator_reaction: str | None = None,
    radiator_occultation_reaction: str | None = None,
) -> Path:
    """Add ``toos`` to a short-term calendar and write the next revision.

    Writes, next to ``calendar_path``: the new calendar (revision + 1), its
    ``.log`` / ``.errors.log``, ``.diag`` and (with ``make_plots``) the
    plots. Returns the new calendar's path. Whether each ToO may take
    priority-0 time is its own ``replace_pri0``.

    The radiator keepouts and roll reactions are the ``ScheduleProcessor``
    keywords of the same names. Each left None keeps the calendar header's
    value (a header written before v1.8.0 has the radiator off); one given
    replaces it, for the new observations and in the new header. ToOs fly
    the standard keepouts, so ``radiator_sun_min`` and
    ``radiator_reaction`` are the ones that judge them. A ToO's own
    ``radiator_sun_min`` and ``*_reaction`` keys, when not None, replace
    these for that target only (in the run and its plots and ``.diag``,
    not in the header).
    """
    calendar_path = Path(calendar_path)
    output = next_revision_path(calendar_path)
    calendar = parse_science_calendar(str(calendar_path))
    given = {
        "radiator_sun_min": radiator_sun_min,
        "occultation_radiator_sun_min": occultation_radiator_sun_min,
        "power_reaction": power_reaction,
        "star_tracker_reaction": star_tracker_reaction,
        "trace_reaction": trace_reaction,
        "radiator_reaction": radiator_reaction,
        "radiator_occultation_reaction": radiator_occultation_reaction,
    }
    overrides = {
        key: value for key, value in given.items() if value is not None
    }
    processor = ScheduleProcessor.from_calendar(calendar, **overrides)
    log = processor.start_run_log(calendar, log_path=output, verbose=verbose)
    log.info(f"ToO adder: {calendar_path.name} -> {output.name}")
    log.info(
        "ToO adder: radiator keepout "
        f"{processor.radiator_sun_min} deg ({processor.radiator_reaction}), "
        f"occultation {processor.occultation_radiator_sun_min} deg "
        f"({processor.radiator_occultation_reaction}); power "
        f"{processor.power_reaction}, star trackers "
        f"{processor.star_tracker_reaction}, trace {processor.trace_reaction}"
        + (
            f" (replacing the header's: {', '.join(sorted(overrides))})"
            if overrides
            else " (from the header)"
        )
    )
    span = (processor.window_start, processor.window_end)

    requests = [
        build_request(
            entry,
            default_vis,
            default_nir,
            span,
            processor.visibility,
            fov_arcmin,
            log,
        )
        for entry in toos
    ]
    result = processor.add_observations(calendar, requests)

    XMLWriter().write_calendar(result, output_path=str(output))
    processor.generate_diagnostics(
        result, output_path=output, pass_data_volume_mb=pass_data_volume_mb
    )
    if make_plots:
        write_plots(processor, result, output.parent, output.stem)

    print(f"\nWrote {output}")
    for entry in processor.added_observations:
        print(
            f"  {entry['target']}: {entry['window'][0].isot[:16]} to "
            f"{entry['window'][1].isot[:16]} UTC: "
            f"{entry['observations']} observation(s), "
            f"{entry['minutes']:.0f} min"
            + (
                f", visit(s) {', '.join(entry['visits'])}"
                if entry["visits"]
                else ""
            )
        )
    print(f"Calendar status: {result.metadata['calendar_status']}")
    return output
