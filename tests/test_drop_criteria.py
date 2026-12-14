"""Tests for truncating or dropping observations that a roll criterion set
to "drop" cuts at the roll they fly (``_truncate_to_drop_criteria``)."""

# Third-party
import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

# First-party/Local
from shortschedule.models import ObservationSequence, ScienceCalendar, Visit
from shortschedule.scheduler import ScheduleProcessor
from tests.doubles import ScriptedRollTable
from tests.test_occultation_keepout import TLE1, TLE2

T0 = Time("2026-01-01T00:00:00", scale="utc")
ROLL = 10.0


def _seq(sid, start, stop, priority=1):
    return ObservationSequence(
        id=sid,
        target="T",
        priority=priority,
        start_time=T0 + start * u.min,
        stop_time=T0 + stop * u.min,
        ra=50.0,
        dec=-20.0,
        payload_params={},
        roll=ROLL,
        is_main=True,
    )


def _processor(model, min_power_frac=0.7):
    proc = ScheduleProcessor(TLE1, TLE2, refine_edges_to_second=False)
    proc.printed = []
    proc._print = lambda message, *a, **kw: proc.printed.append(message)
    proc.visibility = model
    proc.occultation_visibility = None
    proc.min_power_frac = min_power_frac
    proc._initialize_gap_report()
    return proc


def _radiator(failing, reaction="drop"):
    """The radiator fails on the minutes ``failing(m)`` says."""
    return ScriptedRollTable(
        T0,
        radiator={ROLL: lambda m: np.where(failing(m), 30.0, 120.0)},
        reactions={"radiator": reaction},
    )


def _spans(calendar):
    return [
        (
            int(np.rint((s.start_time - T0).to_value(u.min))),
            int(np.rint((s.stop_time - T0).to_value(u.min))),
        )
        for visit in calendar.visits
        for s in visit.sequences
    ]


def _run(proc, *seqs):
    calendar = ScienceCalendar(metadata={}, visits=[Visit("0001", list(seqs))])
    result = proc._truncate_to_drop_criteria(calendar)
    summary = proc.gap_report["processing_summary"]
    warnings = [m for m in proc.printed if "DROP CRITERIA" in m]
    return result, summary, warnings


def test_truncated_to_the_minutes_the_criterion_allows():
    """The radiator fails the last 20 min: the observation keeps 40, with a
    warning."""
    proc = _processor(_radiator(lambda m: m >= 40))
    result, summary, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(0, 40)]
    assert summary["criteria_truncated"] == 1
    assert summary["criteria_dropped"] == 0
    assert len(warnings) == 1 and warnings[0].startswith("WARNING: ")
    assert (
        "roll 10.0 deg fails the radiator Sun keepout on 20 of 60 min; "
        "truncated to 40 of its 60 usable min (20 min off the tail)."
        in warnings[0]
    )


def test_a_failure_inside_keeps_the_longest_block():
    proc = _processor(_radiator(lambda m: (m >= 20) & (m < 25)))
    result, _, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(25, 60)]
    assert "(25 min off the head)" in warnings[0]


@pytest.mark.parametrize("priority", [0, 2])
def test_dropped_when_under_the_minimum_whatever_its_priority(priority):
    """Only 5 usable minutes are left: dropped, and its emptied visit with
    it."""
    proc = _processor(_radiator(lambda m: m >= 5))
    result, summary, warnings = _run(proc, _seq("001", 0, 60, priority))
    assert result.visits == []
    assert summary["criteria_dropped"] == 1
    assert summary["criteria_truncated"] == 0
    assert "5 usable min left, under 8 min. Dropped." in warnings[0]


def test_the_power_floor_is_judged_per_minute():
    """Under the floor on "drop": nothing usable, so dropped."""
    model = ScriptedRollTable(
        T0, solar={ROLL: 0.5}, reactions={"power": "drop"}
    )
    proc = _processor(model, min_power_frac=0.68)
    result, _, warnings = _run(proc, _seq("001", 0, 60))
    assert result.visits == []
    assert "fails the solar power floor on 60 of 60 min" in warnings[0]


def test_warn_and_boresight_darkness_are_left_alone():
    """A "warn" failure changes nothing, and darkness from the boresight
    alone is left to the trims."""
    proc = _processor(_radiator(lambda m: m >= 40, reaction="warn"))
    result, summary, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(0, 60)] and warnings == []

    dark = ScriptedRollTable(
        T0, visible=lambda m: m < 40, reactions={"radiator": "drop"}
    )
    proc = _processor(dark)
    result, summary, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(0, 60)] and warnings == []
    assert summary["criteria_truncated"] == 0


def test_a_failure_in_the_boresight_dark_changes_nothing():
    """The radiator fails only where the boresight is dark anyway: the block
    the trims keep is the same, so nothing is truncated here."""
    model = ScriptedRollTable(
        T0,
        visible=lambda m: m < 40,
        radiator={ROLL: lambda m: np.where(m >= 45, 30.0, 120.0)},
        reactions={"radiator": "drop"},
    )
    proc = _processor(model)
    result, _, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(0, 60)] and warnings == []


def _trackers(failing, st_gap_tolerance):
    """The star trackers fail (on "drop") where ``failing(m)`` says."""

    class Trackers(ScriptedRollTable):
        def get_roll_table(self, coord, times, **kwargs):
            table = super().get_roll_table(coord, times, **kwargs)
            minutes = np.rint((times - T0).to_value(u.min)).astype(int)
            ok = ~np.asarray(failing(minutes), dtype=bool)[np.newaxis]
            table.criteria.append(
                type(table.criteria[0])(
                    "star_tracker", False, 0.0, "drop", None
                )
            )
            table.metric["star_tracker"] = ok.astype(float)
            table.passed["star_tracker"] = ok
            table.score["star_tracker"] = np.zeros(ok.shape)
            table.evaluated["star_tracker"] = np.ones(1, dtype=bool)
            table.tracker_ok = [ok, ok]
            return table

    proc = _processor(Trackers(T0))
    proc.st_gap_tolerance = st_gap_tolerance
    return proc


def test_a_tolerated_tracker_dropout_is_not_cut_even_at_an_end():
    """5 min of tracker failure at the head is within a 16 min tolerance:
    left alone, as the trims leave it (the start buffers judge the
    opening). Over the tolerance it is cut."""
    proc = _trackers(lambda m: m < 5, st_gap_tolerance=16)
    result, summary, warnings = _run(proc, _seq("001", 0, 13))
    assert _spans(result) == [(0, 13)] and warnings == []

    proc = _trackers(lambda m: m < 20, st_gap_tolerance=16)
    result, summary, warnings = _run(proc, _seq("001", 0, 60))
    assert _spans(result) == [(20, 60)]
    assert "star tracker keepouts on 20 of 60 min" in warnings[0]
