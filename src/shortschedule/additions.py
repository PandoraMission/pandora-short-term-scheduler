"""Observations added to a finished short-term calendar.

``ScheduleProcessor.add_observations`` places new observations (targets of
opportunity, for example) in the idle time of a calendar the scheduler has
already delivered. Each target asks for them with an
:class:`ObservationRequest`: where to point, which windows to observe in,
how many observations per window and how long each may be, and the payload
to fly. :func:`set_pointing` writes a pointing, and the VISDA predefined
star ROIs that go with it, onto an observation.
"""

# Standard library
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field

# Third-party
from astropy.coordinates import SkyCoord
from astropy.time import Time

# First-party/Local
from .models import ObservationSequence

VIS_SECTION = "AcquireVisCamScienceData"
NIR_SECTION = "AcquireInfCamImages"


@dataclass
class ObservationRequest:
    """Observations of one target to add to a calendar.

    Attributes
    ----------
    target : str
        Target name as it goes in the calendar (``Target``/``TargetID``).
    priority : int
        Calendar priority of every observation, 0, 1 or 2.
    payload_params : dict
        Payload template, section name to XML element (the form
        ``ObservationSequence.payload_params`` takes). ``SC_Integrations``,
        ``NumTotalFramesRequested`` and the ROI tags are filled per
        observation.
    windows : list of (Time, Time)
        Visit windows to observe in, in time order. Each becomes zero or
        more observations; the part outside the calendar is ignored.
    coordinates : callable
        ``coordinates(time)`` returns a ``SkyCoord`` of shape ``(n,)``: the
        target first, then the other VISDA ROIs (``n`` at most 9). It is
        asked at each observation's midpoint, and at each window's
        midpoint for the visibility search, so a moving target can be
        followed; a fixed one returns the same value every time.
    min_observations_per_window : int or None
        A window where fewer fit gets none, with a warning. None for no
        minimum.
    max_observations_per_window : int or None
        Most observations kept in one window, the longest first. None for
        no limit.
    min_duration_min : float
        Shortest observation, in minutes (never under the scheduler's
        ``min_sequence_duration``).
    max_duration_min : float or None
        Longest observation, in minutes; a longer stretch is split into
        equal parts. None for no limit.
    replace_priority0 : bool or None
        Whether this target may take minutes from priority-0
        observations. None follows the ``replace_priority0`` given to
        ``add_observations``.
    priority_spans : list of (Time, Time)
        Spans, such as predicted transits, flown one priority higher (at
        most 2): in each window, the observations overlapping a span, the
        last one before it and the first one after it.
    radiator_sun_min : float or None
        Radiator Sun keepout (deg, 0 for off) this target is judged by in
        place of the processor's ``radiator_sun_min``. None keeps the
        processor's.
    roll_reactions : dict or None
        Reactions (``"drop"``, ``"warn"`` or ``"ignore"``) this target is
        judged by in place of the processor's, keyed by roll criterion:
        ``"power"``, ``"star_tracker"``, ``"trace"``, ``"radiator"``. A
        criterion left out, or None, keeps the processor's.
    """

    target: str
    priority: int
    payload_params: dict[str, ET.Element]
    windows: list[tuple[Time, Time]]
    coordinates: Callable[[Time], SkyCoord]
    min_observations_per_window: int | None = 1
    max_observations_per_window: int | None = None
    min_duration_min: float = 8.0
    max_duration_min: float | None = None
    replace_priority0: bool | None = None
    priority_spans: list[tuple[Time, Time]] = field(default_factory=list)
    radiator_sun_min: float | None = None
    roll_reactions: dict[str, str | None] | None = None


def _set_child(parent: ET.Element, tag: str, text: str) -> ET.Element:
    """Set ``parent/tag`` to ``text``, creating it at the end if missing."""
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    child.text = text
    return child


def set_pointing(seq: ObservationSequence, coords: SkyCoord) -> None:
    """Point ``seq`` at ``coords[0]`` with ``coords`` as its VISDA ROIs.

    Sets the observation's RA/Dec, and in its VISDA section ``TargetRA`` /
    ``TargetDEC``, ``numPredefinedStarRois`` and the ``RA1..`` / ``Dec1..``
    children of ``PredefinedStarRoiRa`` / ``PredefinedStarRoiDec`` (replacing
    any already there). Tags the template lacks are created at the end of
    the section; the writer sets ``MaxNumStarRois`` to match.

    Parameters
    ----------
    seq : ObservationSequence
        Changed in place.
    coords : SkyCoord
        Shape ``(n,)``, the target first.
    """
    coords = coords.reshape(-1)
    seq.ra = float(coords[0].ra.deg)
    seq.dec = float(coords[0].dec.deg)
    vis = seq.payload_params.get(VIS_SECTION)
    if vis is None:
        return
    _set_child(vis, "TargetRA", f"{seq.ra:.6f}")
    _set_child(vis, "TargetDEC", f"{seq.dec:.6f}")
    _set_child(vis, "numPredefinedStarRois", str(len(coords)))
    for tag, prefix, values in (
        ("PredefinedStarRoiRa", "RA", coords.ra.deg),
        ("PredefinedStarRoiDec", "Dec", coords.dec.deg),
    ):
        parent = vis.find(tag)
        if parent is None:
            parent = ET.SubElement(vis, tag)
        for stale in list(parent):
            parent.remove(stale)
        for index, value in enumerate(values, start=1):
            ET.SubElement(parent, f"{prefix}{index}").text = f"{value:.6f}"
