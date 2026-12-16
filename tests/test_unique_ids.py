"""Repeated IDs in the long-term calendar.

The passes find an observation by its visit ID and its own ID, so two
observations sharing both overwrote each other: WY50's long-term visit 0007
had WASP-12b and TOI-500b both as 019, and the delivered calendar lost
WASP-12b and carried TOI-500b twice. ``_make_ids_unique`` renames repeats
before any pass runs.
"""

# Third-party
from astropy import units as u
from astropy.time import Time

# First-party/Local
from shortschedule.models import ObservationSequence, ScienceCalendar, Visit
from shortschedule.scheduler import ScheduleProcessor

T0 = Time("2026-12-09T03:01:00", scale="utc")


def _seq(sid, target, start_min, stop_min):
    return ObservationSequence(
        id=sid,
        target=target,
        priority=1,
        start_time=T0 + start_min * u.min,
        stop_time=T0 + stop_min * u.min,
        ra=10.0,
        dec=20.0,
        payload_params={},
    )


def _processor():
    proc = ScheduleProcessor.__new__(ScheduleProcessor)
    proc.printed = []
    proc._print = lambda message, *a, **kw: proc.printed.append(message)
    return proc


def _calendar():
    return ScienceCalendar(
        metadata={},
        visits=[
            Visit(
                "0007",
                [
                    _seq("018", "A", -10, 0),
                    _seq("019", "WASP-12b", 0, 31),
                    _seq("019", "TOI-500b", 31, 60),
                    _seq("019", "B", 60, 70),
                    _seq("019b", "C", 70, 80),
                ],
            ),
            Visit("0008", [_seq("001", "D", 90, 100)]),
            Visit("0008", [_seq("001", "E", 110, 120)]),
        ],
    )


def test_repeats_are_renamed_with_a_warning():
    proc = _processor()
    calendar = _calendar()
    assert proc._make_ids_unique(calendar) == 3
    ids = [
        (visit.id, [seq.id for seq in visit.sequences])
        for visit in calendar.visits
    ]
    # 019b is already taken, so the repeats become 019c and 019d.
    assert ids == [
        ("0007", ["018", "019", "019c", "019d", "019b"]),
        ("0008", ["001"]),
        ("0008b", ["001"]),
    ]
    warnings = [m for m in proc.printed if m.startswith("WARNING")]
    assert len(warnings) == 3
    assert "WASP-12b" in warnings[0] and "TOI-500b" in warnings[0]
    assert "renamed 019c" in warnings[0]


def test_replacing_one_no_longer_overwrites_the_other():
    """The failure seen in WY50: replacing TOI-500b by ID hit WASP-12b."""
    calendar = _calendar()
    _processor()._make_ids_unique(calendar)
    toi = calendar.visits[0].sequences[2]
    trimmed = _seq(toi.id, "TOI-500b", 32, 60)
    assert calendar.replace_sequence("0007", toi.id, trimmed)
    targets = [seq.target for seq in calendar.visits[0].sequences]
    assert targets == ["A", "WASP-12b", "TOI-500b", "B", "C"]


def test_unique_ids_are_left_alone():
    proc = _processor()
    calendar = ScienceCalendar(
        metadata={}, visits=[Visit("0001", [_seq("001", "A", 0, 10)])]
    )
    assert proc._make_ids_unique(calendar) == 0
    assert proc.printed == []
