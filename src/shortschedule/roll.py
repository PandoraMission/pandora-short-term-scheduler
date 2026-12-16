"""Which roll each target flies: one roll per target per visit.

Every observation of a target within a visit flies the same roll; other
targets in that visit, and the same target in other visits, are solved on
their own. The roll is judged by ``pandoravisibility``: its roll table
(``Visibility.get_roll_table``) scores every candidate roll at every
minute, and ``pandoravisibility.roll.select_roll`` holds the one seeing the
most, each minute counted up to ``roll_warn_tolerance`` more for how far
the trace and the radiator clear their keepouts. This module decides which
minutes are scored and how much each counts, which keepout model applies,
and which dark minutes the scheduler would keep anyway (tolerated gaps), so
the roll is chosen on the visibility the observation will actually have.

A visibility model without ``get_roll_table`` (a duck-typed stand-in that
only answers ``get_visibility``) is searched with
``get_visibility(optimize_roll=True)`` instead, without the gap tolerances.
"""

# Standard library
from collections.abc import Collection
from typing import Any

# Third-party
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from pandoravisibility.roll import select_roll

# First-party/Local
from .models import clean_target_name

# Per-timestep result fields that hold one value for the roll held, echoed
# at every timestep by get_visibility(optimize_roll=True).
_PER_ROLL_FIELDS = ("roll_deg", "roll_score")

# How log lines name each roll criterion.
CRITERION_NAMES = {
    "power": "solar power floor",
    "star_tracker": "star tracker keepouts",
    "trace": "NIRDA trace keepout",
    "radiator": "radiator Sun keepout",
}


def get_best_roll_per_visit(
    visit: Any,
    visibility: Any,
    roll_step: float = 1.0,
    min_power_frac: float | None = None,
    occultation_visibility: Any = None,
    occultation_overrides: Collection[str] = (),
    growth_margin_minutes: float = 0.0,
    st_gap_tolerance: int = 0,
    earthlimb_gap_tolerance: int = 0,
) -> dict[str, dict]:
    """Choose one roll per target in ``visit`` and write it onto its sequences.

    The minutes scored are every scheduled minute of the target in this
    visit plus ``growth_margin_minutes`` on each side of each observation.
    Scheduled minutes weigh ``2 * n_margin + 1`` and margin minutes 1, so
    one scheduled minute outweighs every margin minute even at their best
    trace and radiator quality: growth minutes never cost the scheduled
    ones. A dark stretch inside an observation's
    scored minutes that the gap tolerances would keep counts as visible
    (:func:`fill_tolerated_gaps`).

    Parameters
    ----------
    visit : Visit
        Its sequences get ``roll`` set in place, in degrees.
    visibility : pandoravisibility.Visibility
        Model the search runs on.
    roll_step : float, optional
        Sweep resolution in degrees.
    min_power_frac : float, optional
        Floor on a roll's mean solar power over the scored minutes.
    occultation_visibility : pandoravisibility.Visibility, optional
        Stricter model used for a target that is not the visit's main
        target (``is_main`` False on its observations). The main target
        keeps ``visibility``.
    occultation_overrides : collection of str, optional
        Target names that keep ``visibility`` though not main. Matched
        with :func:`~shortschedule.models.clean_target_name` applied to
        both sides.
    growth_margin_minutes : float, optional
        Minutes on each side of every observation the roll should also try
        to keep visible, so growth has somewhere to go.
    st_gap_tolerance, earthlimb_gap_tolerance : int, optional
        The scheduler's gap tolerances in minutes; 0 tolerates nothing.

    Returns
    -------
    dict
        Target name to the visibility result at the roll held, per scored
        minute, with ``roll_deg``, ``roll_score`` and the trace fields
        reduced to one value, and ``scheduled`` (which scored minutes were
        scheduled), ``n_scheduled_visible`` and ``blocked_by`` added
        (see :func:`search_roll`). ``visible`` is the raw verdict, without
        tolerated gaps. Zero scheduled minutes visible means no roll can
        observe the target and the fallback attitude was written.
    """
    by_target: dict[str, list] = {}
    for seq in visit.sequences:
        by_target.setdefault(seq.target, []).append(seq)

    margin = int(np.rint(growth_margin_minutes))
    # Names are compared cleaned, as the scheduler does.
    override_names = {
        clean_target_name(name) for name in occultation_overrides
    }
    results: dict[str, dict] = {}
    for target, sequences in by_target.items():
        sequences = sorted(sequences, key=lambda s: s.start_time)
        origin = sequences[0].start_time
        offsets, scheduled, blocks = [], [], []
        for index, seq in enumerate(sequences):
            n_minutes = max(1, int(np.rint(seq.duration.sec / 60.0)))
            local = np.arange(-margin, n_minutes + margin)
            offsets.append((seq.start_time - origin).to_value(u.min) + local)
            scheduled.append((local >= 0) & (local < n_minutes))
            blocks.append(np.full(local.size, index))
        offsets = np.concatenate(offsets)
        scheduled = np.concatenate(scheduled)
        times = origin + offsets * u.min
        # Every scheduled minute outweighs all the margin minutes together,
        # even with the margin at its best quality (worth at most twice).
        weights = np.where(scheduled, 2 * int((~scheduled).sum()) + 1, 1)

        model = visibility
        if (
            occultation_visibility is not None
            and clean_target_name(target) not in override_names
            and not any(getattr(seq, "is_main", False) for seq in sequences)
        ):
            model = occultation_visibility
        coord = SkyCoord(
            sequences[0].ra, sequences[0].dec, unit="deg", frame="icrs"
        )
        result = search_roll(
            model,
            coord,
            times,
            weights=weights,
            blocks=np.concatenate(blocks),
            roll_step=roll_step,
            min_power_frac=min_power_frac,
            st_gap_tolerance=st_gap_tolerance,
            earthlimb_gap_tolerance=earthlimb_gap_tolerance,
        )
        result["scheduled"] = scheduled
        result["n_scheduled_visible"] = int(
            np.asarray(result["visible"])[scheduled].sum()
        )
        for seq in sequences:
            seq.roll = result["roll_deg"]
        results[target] = result
    return results


def search_roll(
    model: Any,
    coord: SkyCoord,
    times: Any,
    *,
    weights: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    roll_step: float = 1.0,
    min_power_frac: float | None = None,
    st_gap_tolerance: int = 0,
    earthlimb_gap_tolerance: int = 0,
) -> dict:
    """The roll ``model`` holds for ``coord`` over ``times``, and its result.

    Parameters
    ----------
    model : pandoravisibility.Visibility
        Keepout model; see the module docstring for stand-ins.
    coord : SkyCoord
        Target.
    times : Time
        Minutes the roll is held over, in order.
    weights : np.ndarray, optional
        Integer weight of each minute in a duration, default 1.
    blocks : np.ndarray, optional
        Label of the observation each minute belongs to; a gap is only
        tolerated inside one block. Default: one block.
    roll_step, min_power_frac
        As for ``Visibility.get_visibility``.
    st_gap_tolerance, earthlimb_gap_tolerance : int, optional
        Longest tolerated gap in minutes; 0 tolerates nothing.

    Returns
    -------
    dict
        ``Visibility.get_visibility`` fields at the roll held, per minute,
        with ``roll_deg``, ``roll_score`` and the ``trace_*`` fields
        reduced to one value, plus:

        blocked_by : list of str
            When no roll sees anything: the roll criteria set to "drop"
            that, given up together (least important first), would let
            some roll see the target. Empty when something is visible, or
            when nothing would be visible without them either (the
            boresight is blocked).
        failures : dict
            From the roll table only: criterion name to an (n_minutes,)
            bool, True where the roll held fails it, whatever its
            reaction.
        reactions : dict
            From the roll table only: criterion name to its reaction.
        metrics : dict
            From the roll table only: criterion name to an (n_minutes,)
            float, its metric at the roll held (mean solar power, trackers
            passing, trace margin in px, radiator-Sun angle in deg).
    """
    n_minutes = len(times)
    if weights is None:
        weights = np.ones(n_minutes, dtype=int)
    if blocks is None:
        blocks = np.zeros(n_minutes, dtype=int)
    options = {
        "roll_step": roll_step * u.deg,
        "min_power_frac": min_power_frac,
        "weights": weights,
    }
    if hasattr(model, "get_roll_table"):

        def usable(table, visible):
            return fill_tolerated_gaps(
                table,
                visible,
                blocks,
                st_gap_tolerance,
                earthlimb_gap_tolerance,
            )

        table = model.get_roll_table(coord, times, **options)
        row = select_roll(
            table,
            usable(table, table.visible()),
            rate=getattr(model, "roll_warn_tolerance", 0.0),
        )
        if row is not None:
            return {**_table_result(table, row), "blocked_by": []}
        # Nothing visible at any roll: pandoravisibility's fallback
        # attitude. Which "drop" criteria stand in the way is found on
        # every roll, measured on every criterion.
        result = _reduce(
            model.get_visibility(coord, times, optimize_roll=True, **options)
        )
        full = model.get_roll_table(coord, times, prune=False, **options)
        blocked_by: list[str] = []
        for criterion in reversed(full.criteria):
            if criterion.reaction != "drop":
                continue
            blocked_by.append(criterion.name)
            if usable(full, full.visible(relax=set(blocked_by))).any():
                break
        else:
            blocked_by = []
        result["blocked_by"] = blocked_by
        return result

    result = _reduce(
        model.get_visibility(coord, times, optimize_roll=True, **options)
    )
    # A roll failing the NIRDA trace check is reported with nothing
    # visible. Asking again at that fixed roll, which skips the trace
    # check, tells a trace rejection from a target no roll can see.
    result["blocked_by"] = []
    if not result.get("trace_ok", True):
        fixed = model.get_visibility(
            coord, times, roll=result["roll_deg"] * u.deg
        )
        if np.any(fixed["visible"]):
            result["blocked_by"] = ["trace"]
    return result


def fill_tolerated_gaps(
    table: Any,
    visible: np.ndarray,
    blocks: np.ndarray,
    st_gap_tolerance: int,
    earthlimb_gap_tolerance: int,
) -> np.ndarray:
    """``visible`` with the dark stretches the scheduler tolerates set visible.

    A tolerated gap is a run of dark minutes inside one block, with a
    visible minute of that block on both sides, where every dark minute
    fails only the Earth-limb keepout or the star trackers (any other
    boresight keepout, or another ``"drop"`` criterion such as the radiator,
    makes it intolerable), and that is no longer than
    ``earthlimb_gap_tolerance`` when it only touches the limb,
    ``st_gap_tolerance`` when it only touches the trackers, or the smaller
    of the two when it touches both.

    Parameters
    ----------
    table : pandoravisibility.roll.RollTable
        Supplies the failure reasons.
    visible : np.ndarray
        (n_rolls, n_minutes) bool verdict to fill.
    blocks : np.ndarray
        (n_minutes,) label of each minute's observation.
    st_gap_tolerance, earthlimb_gap_tolerance : int
        Longest tolerated gap in minutes; 0 tolerates nothing.

    Returns
    -------
    np.ndarray
        (n_rolls, n_minutes) bool, ``visible`` or a tolerated gap.
    """
    visible = np.asarray(visible, dtype=bool)
    if st_gap_tolerance <= 0 and earthlimb_gap_tolerance <= 0:
        return visible
    n_rolls = visible.shape[0]
    blocks = np.asarray(blocks)
    limb, tracker, other_ok = _dark_reasons(table)

    # Runs of equal verdict within one block of one roll, over the
    # flattened (roll, minute) array
    segment = (
        np.arange(n_rolls)[:, np.newaxis] * (int(blocks.max()) + 1) + blocks
    ).ravel()
    flat = visible.ravel()
    change = np.r_[
        True, (flat[1:] != flat[:-1]) | (segment[1:] != segment[:-1])
    ]
    start = np.flatnonzero(change)
    stop = np.r_[start[1:], flat.size]
    length = stop - start
    # Runs alternate within a segment, so a neighbor in the same segment
    # is visible.
    before = (start > 0) & (
        segment[np.maximum(start - 1, 0)] == segment[start]
    )
    after = (stop < flat.size) & (
        segment[np.minimum(stop, flat.size - 1)] == segment[start]
    )
    any_limb = np.add.reduceat(limb.ravel().astype(int), start) > 0
    any_tracker = np.add.reduceat(tracker.ravel().astype(int), start) > 0
    all_other = np.minimum.reduceat(other_ok.ravel().astype(int), start) > 0
    limit = _gap_limit(
        any_limb, any_tracker, st_gap_tolerance, earthlimb_gap_tolerance
    )
    fill = ~flat[start] & before & after & all_other & (length <= limit)
    return (flat | np.repeat(fill, length)).reshape(visible.shape)


def gap_tolerable(
    table: Any,
    row: int,
    st_gap_tolerance: int,
    earthlimb_gap_tolerance: int,
) -> bool:
    """Whether the dark minutes of a table are one tolerated gap.

    The rule of :func:`fill_tolerated_gaps`, for a table over the gap's
    minutes alone: every minute fails only the Earth limb or the star
    trackers, and the gap is no longer than the tolerance that applies.
    Where the gap sits (inside an observation, or at its end) is the
    caller's to judge.

    Parameters
    ----------
    table : pandoravisibility.roll.RollTable
        Over the gap's minutes.
    row : int
        The roll flown.
    st_gap_tolerance, earthlimb_gap_tolerance : int
        Longest tolerated gap in minutes.

    Returns
    -------
    bool
    """
    limb, tracker, other_ok = _dark_reasons(table)
    if not other_ok[row].all():
        return False
    limit = _gap_limit(
        limb[row].any(),
        tracker[row].any(),
        st_gap_tolerance,
        earthlimb_gap_tolerance,
    )
    return bool(table.sample_weights.size <= limit)


def _dark_reasons(table: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Why each (roll, minute) of a table is dark.

    Returns
    -------
    limb, tracker, other_ok : np.ndarray
        (n_rolls, n_minutes) bool: fails the Earth limb; fails the star
        trackers while they are set to "drop"; passes everything else
        (every other boresight keepout and "drop" criterion).
    """
    shape = (table.roll_degs.size, table.sample_weights.size)
    limb = np.broadcast_to(~table.boresight["earthlimb"], shape)
    tracker = np.zeros(shape, dtype=bool)
    if any(
        c.name == "star_tracker" and c.reaction == "drop"
        for c in table.criteria
    ):
        tracker = np.broadcast_to(~table.passed["star_tracker"], shape)
    other_ok = np.broadcast_to(
        table.visible(relax={"boresight", "star_tracker"}), shape
    )
    for name, ok in table.boresight.items():
        if name != "earthlimb":
            other_ok = other_ok & ok
    return limb, tracker, other_ok


def _gap_limit(any_limb, any_tracker, st_tolerance, limb_tolerance):
    """Longest tolerated gap: the smaller tolerance when a gap touches both
    the limb and the trackers, the one it touches, else -1 (none)."""
    return np.where(
        np.logical_and(any_limb, any_tracker),
        min(st_tolerance, limb_tolerance),
        np.where(
            any_limb,
            limb_tolerance,
            np.where(any_tracker, st_tolerance, -1),
        ),
    )


def _table_result(table: Any, row: int) -> dict:
    """``get_visibility`` fields for roll ``row`` of a roll table."""
    visible = table.visible()[row]
    counted = np.where(visible, table.sample_weights, 0).astype(float)
    roll_score = (
        float((table.quality([row])[0] * counted).sum() / counted.sum())
        if counted.sum() > 0
        else np.nan
    )
    n_minutes = visible.size
    result = {
        "roll_deg": float((table.roll_degs[row] + 180) % 360 - 180),
        "roll_score": roll_score,
        "n_visible": int(visible.sum()),
        "visible": visible,
        "boresight_visible": table.boresight_ok,
        "n_st_pass": np.where(
            visible, table.tracker_ok[0][row] + table.tracker_ok[1][row], 0
        ),
        "solar_power_frac": np.where(visible, table.solar[row], np.nan),
        "radiator_sun_angle": (
            table.metric["radiator"][row]
            if "radiator" in table.metric
            else np.full(n_minutes, np.nan)
        ),
        "trace_ok": True,
        "reactions": {c.name: c.reaction for c in table.criteria},
        "metrics": {
            c.name: np.broadcast_to(
                np.asarray(table.metric[c.name][row], dtype=float),
                (n_minutes,),
            ).copy()
            for c in table.criteria
        },
        "failures": {
            c.name: np.broadcast_to(
                ~table.passed[c.name][row], (n_minutes,)
            ).copy()
            for c in table.criteria
        },
    }
    if "trace" in table.score:
        scores = table.score["trace"]
        best = int(np.nanargmax(scores))
        result.update(
            trace_ok=bool(table.passed["trace"][row]),
            trace_score=float(scores[row]),
            trace_best_score=float(scores[best]),
            trace_best_roll_deg=float(
                (table.roll_degs[best] + 180) % 360 - 180
            ),
        )
    return result


def _reduce(result: dict) -> dict:
    """A ``get_visibility(optimize_roll=True)`` result with its one-roll
    fields (``roll_deg``, ``roll_score``, ``trace_*``) reduced to a value."""
    for key in list(result):
        if key in _PER_ROLL_FIELDS or key.startswith("trace_"):
            result[key] = np.atleast_1d(result[key])[0].item()
    return result


def check_roll(
    model: Any,
    coord: SkyCoord,
    times: Any,
    roll: float | None,
    min_power_frac: float | None = None,
) -> dict:
    """``coord`` judged minute by minute at the one ``roll`` it flies.

    For minutes the roll sweep did not score, such as additions in idle
    time flying a roll chosen elsewhere: every boresight keepout, and each
    roll criterion per its reaction ("drop" makes a failing minute not
    visible; "warn" and "ignore" only report it). The solar power floor is
    judged per minute, where the sweep judges a roll's mean over the
    minutes it scores: at a fixed roll the power barely changes over an
    observation, so every minute clearing the floor keeps the mean above it
    too.

    Parameters
    ----------
    model : pandoravisibility.Visibility
        Keepout model.
    coord : SkyCoord
        Target.
    times : Time
        Minutes to judge.
    roll : float or None
        The roll flown, in degrees; None is the Sun-constrained attitude.
    min_power_frac : float, optional
        Solar power floor; None applies none.

    Returns
    -------
    dict
        ``visible`` (n_minutes,) bool, and from a roll table
        ``failures``, ``metrics`` and ``reactions`` as for
        :func:`search_roll` (the power metric per minute), plus the
        ``trace_*`` fields. A model without ``get_roll_table``, or no roll,
        gives ``visible`` from ``get_visibility`` and nothing to report.
    """
    if roll is None or not hasattr(model, "get_roll_table"):
        visible = model.get_visibility(
            coord, times, roll=None if roll is None else roll * u.deg
        )["visible"]
        return {
            "visible": np.asarray(visible, dtype=bool),
            "failures": {},
            "metrics": {},
            "reactions": {},
        }
    # Not pruned: every criterion is measured, so a "warn" one after a
    # failing "drop" one is still reported.
    table = model.get_roll_table(coord, times, rolls=roll * u.deg, prune=False)
    result = _table_result(table, 0)
    reaction = result["reactions"].get("power")
    if min_power_frac is not None and reaction is not None:
        power = np.asarray(table.solar[0], dtype=float)
        result["metrics"]["power"] = power.copy()
        result["failures"]["power"] = power < min_power_frac
        if reaction == "drop":
            result["visible"] = (
                result["visible"] & ~result["failures"]["power"]
            )
    return result


def describe_warnings(result: dict, counted: np.ndarray) -> list[str]:
    """What a held roll fails among the criteria set to "warn".

    Parameters
    ----------
    result : dict
        From :func:`search_roll` or :func:`check_roll`.
    counted : np.ndarray
        (n_minutes,) bool, the minutes that matter (flown and visible).

    Returns
    -------
    list of str
        One ``"<criterion> (<detail>)"`` per failing criterion, in the
        order of importance, e.g. ``"radiator Sun keepout (3 of 40
        visible scheduled minutes, closest 52.0 deg)"``.
    """
    reactions = result.get("reactions", {})
    counted = np.asarray(counted, dtype=bool)
    lines = []
    for name, fails in result.get("failures", {}).items():
        bad = np.asarray(fails, dtype=bool) & counted
        if reactions.get(name) != "warn" or not bad.any():
            continue
        worst = float(np.nanmin(result["metrics"][name][bad]))
        if name == "power":
            detail = f"solar power {worst:.2f}"
        elif name == "trace":
            detail = (
                f"margin {worst:.1f} px, trace score "
                f"{result.get('trace_score', np.nan):.2f}"
            )
        elif name == "radiator":
            detail = (
                f"{int(bad.sum())} of {int(counted.sum())} visible "
                f"scheduled minutes, closest {worst:.1f} deg"
            )
        else:
            detail = (
                f"{int(bad.sum())} of {int(counted.sum())} visible "
                "scheduled minutes"
            )
        lines.append(f"{CRITERION_NAMES.get(name, name)} ({detail})")
    return lines


def request_roll(
    model: Any,
    coord: SkyCoord,
    times: Any,
    *,
    roll_step: float = 1.0,
    min_power_frac: float | None = None,
) -> float | None:
    """The roll the search picks for ``coord`` over ``times``, for an addition.

    None when ``times`` is empty or no roll sees the target. What the roll
    fails among the "warn" criteria is reported per placed observation
    (:func:`check_roll`), not here.
    """
    if len(times) == 0:
        return None
    result = _reduce(
        model.get_visibility(
            coord,
            times,
            optimize_roll=True,
            roll_step=roll_step * u.deg,
            min_power_frac=min_power_frac,
        )
    )
    roll = float(result["roll_deg"])
    if not np.isfinite(roll):
        return None
    return roll


def held_roll(visit: Any, target: str, default: Any = None) -> Any:
    """The roll ``target`` flies in ``visit`` (one roll per target per
    visit), or ``default`` when ``visit`` is None or lacks the target.

    Names are compared cleaned.
    """
    name = clean_target_name(target)
    for seq in visit.sequences if visit is not None else ():
        if clean_target_name(seq.target) == name:
            return seq.roll
    return default
