"""Tests for adding observations to a finished calendar.

``ScheduleProcessor.from_calendar`` rebuilds a processor from a short-term
calendar's header, and ``add_observations`` places requested observations
(targets of opportunity) in its idle time: per window, at one roll, split at
intolerable gaps and into parts no longer than the maximum, each joining an
existing visit. ``replace_priority0`` lets them take priority-0 time.
"""

# Standard library
import warnings
import xml.etree.ElementTree as ET

# Third-party
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

# First-party/Local
from shortschedule.additions import ObservationRequest, set_pointing
from shortschedule.models import ObservationSequence, ScienceCalendar, Visit
from shortschedule.parser import parse_science_calendar
from shortschedule.scheduler import ScheduleProcessor
from shortschedule.targets import (
    find_body,
    split_planet_name,
    transit_windows,
)
from shortschedule.writer import XMLWriter
from tests.doubles import ScriptedRollTable, answers_visibility
from tests.test_occultation_keepout import TLE1, TLE2

T0 = Time("2026-01-01T00:00:00", scale="utc")
WINDOW_MIN = 300


class _ScriptedVis:
    """Visible where ``visible(minute, roll)`` says, minute from T0."""

    def __init__(self, visible):
        self.visible = visible
        self.searched = []

    @answers_visibility
    def get_visibility(self, coord, times, roll):
        minutes = np.rint((times - T0).to_value(u.min)).astype(int)
        roll = None if roll is None else float(roll.to_value(u.deg))
        return self.visible(minutes, roll)


def _seq(sid, target, priority, start_min, stop_min, roll=10.0, main=False):
    return ObservationSequence(
        id=sid,
        target=target,
        priority=priority,
        start_time=T0 + start_min * u.min,
        stop_time=T0 + stop_min * u.min,
        ra=50.0,
        dec=-20.0,
        payload_params={},
        roll=roll,
        is_main=main,
    )


def _processor(visible=lambda m, roll: np.ones(len(m), dtype=bool)):
    proc = ScheduleProcessor(TLE1, TLE2, refine_edges_to_second=False)
    proc.printed = []
    proc._print = lambda message, *a, **kw: proc.printed.append(message)
    proc.window_start = T0
    proc.window_end = T0 + WINDOW_MIN * u.min
    proc.visibility = _ScriptedVis(visible)
    # The validators need a real visibility model; they are covered
    # elsewhere.
    proc._validate_and_stamp = lambda calendar, settings, **kw: calendar
    return proc


def _payload():
    vis = ET.Element("AcquireVisCamScienceData")
    ET.SubElement(vis, "TargetID").text = "TOO"
    return {"AcquireVisCamScienceData": vis}


def _request(windows, **kwargs):
    coords = SkyCoord([120.0, 120.01], [5.0, 5.01], unit="deg")
    settings = {
        "target": "TOO",
        "priority": 1,
        "payload_params": _payload(),
        "windows": [(T0 + a * u.min, T0 + b * u.min) for a, b in windows],
        "coordinates": lambda time: coords,
    }
    settings.update(kwargs)
    return ObservationRequest(**settings)


def _calendar():
    """0001: A 0-60 (main), B 60-80. 0002: C 200-240 (priority 0)."""
    return ScienceCalendar(
        metadata={},
        visits=[
            Visit(
                "0001",
                [
                    _seq("001", "A", 1, 0, 60, main=True),
                    _seq("002", "B", 0, 60, 80),
                ],
            ),
            Visit("0002", [_seq("001", "C", 0, 200, 240, main=True)]),
        ],
    )


def _added(calendar):
    return [
        (
            visit.id,
            int(np.rint((s.start_time - T0).to_value(u.min))),
            int(np.rint((s.stop_time - T0).to_value(u.min))),
        )
        for visit in calendar.visits
        for s in visit.sequences
        if s.target == "TOO"
    ]


def test_idle_time_only_and_the_closer_visit(tmp_path):
    """The 120 min gap 80-200 is cut into two equal 60 min parts, each
    joining the closer visit; the time after 240 joins 0002. Nothing
    scheduled moves."""
    proc = _processor()
    calendar = _calendar()
    result = proc.add_observations(
        calendar,
        [_request([(0, 300)], max_duration_min=60)],
        log_path=tmp_path / "run",
    )
    assert _added(result) == [
        ("0001", 80, 140),
        ("0002", 140, 200),
        ("0002", 240, 300),
    ]
    # The input calendar is untouched; the originals keep their times.
    assert sum(len(v.sequences) for v in calendar.visits) == 3
    kept = [
        (s.target, s.start_time, s.stop_time)
        for v in result.visits
        for s in v.sequences
        if s.target != "TOO"
    ]
    assert kept == [
        (s.target, s.start_time, s.stop_time)
        for v in calendar.visits
        for s in v.sequences
    ]
    assert [len(e["visits"]) for e in proc.added_observations] == [2]


def test_short_and_dark_minutes_are_not_used(tmp_path):
    """Dark 100-150 (no gap tolerance): 80-100 and 150-200 remain; with an
    18 min minimum, only the parts long enough are kept."""
    proc = _processor(lambda m, roll: (m < 100) | (m >= 150))
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 200)], min_duration_min=25)],
        log_path=tmp_path / "run",
    )
    assert _added(result) == [("0002", 150, 200)]


def test_max_keeps_the_longest_and_min_skips_the_window(tmp_path):
    proc = _processor(lambda m, roll: (m < 100) | (m >= 150))
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 300)], max_observations_per_window=1)],
        log_path=tmp_path / "run",
    )
    assert _added(result) == [("0002", 240, 300)]

    # Under the minimum: a warning, nothing in that window, the next window
    # still served.
    proc = _processor(lambda m, roll: (m < 100) | (m >= 150))
    result = proc.add_observations(
        _calendar(),
        [
            _request([(80, 200)], min_observations_per_window=4),
            _request([(240, 300)], target="NEXT"),
        ],
        log_path=tmp_path / "run",
    )
    assert _added(result) == []
    assert [
        (e["target"], e["observations"]) for e in proc.added_observations
    ] == [("TOO", 0), ("NEXT", 1)]
    assert any(
        m.startswith("WARNING")
        and "min_observations_per_window=4; none added" in m
        for m in proc.printed
    )


def test_replace_priority0(tmp_path):
    """With replace_priority0 the window 50-230 may use B (60-80) and C
    (200-240), not A (priority 1). B is eaten whole (dropped); C keeps
    its last 10 min (8 or more), so it is truncated. Both are reported."""
    proc = _processor()
    result = proc.add_observations(
        _calendar(),
        [_request([(50, 230)])],
        replace_priority0=True,
        log_path=tmp_path / "run",
    )
    assert _added(result) == [("0001", 60, 230)]
    others = {
        s.target: (
            int(np.rint((s.start_time - T0).to_value(u.min))),
            int(np.rint((s.stop_time - T0).to_value(u.min))),
        )
        for v in result.visits
        for s in v.sequences
        if s.target != "TOO"
    }
    assert others == {"A": (0, 60), "C": (230, 240)}
    replaced = [m for m in proc.printed if "REPLACE PRIORITY 0" in m]
    assert len(replaced) == 2
    assert "B (visit 0001" in replaced[0] and "dropped" in replaced[0]
    assert "C (visit 0002" in replaced[1] and "truncated" in replaced[1]


def test_replace_priority0_drops_remainders_under_8_min(tmp_path):
    proc = _processor()
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 235)])],
        replace_priority0=True,
        log_path=tmp_path / "run",
    )
    assert "C" not in {s.target for v in result.visits for s in v.sequences}
    assert any("C (visit 0002" in m and "dropped" in m for m in proc.printed)


def test_replace_priority0_per_request(tmp_path):
    """A request's own replace_priority0 wins over the call's, either way."""
    proc = _processor()
    result = proc.add_observations(
        _calendar(),
        [_request([(50, 230)], replace_priority0=True)],
        log_path=tmp_path / "run",
    )
    assert _added(result) == [("0001", 60, 230)]

    proc = _processor()
    result = proc.add_observations(
        _calendar(),
        [_request([(50, 230)], replace_priority0=False)],
        replace_priority0=True,
        log_path=tmp_path / "run",
    )
    assert _added(result) == [("0001", 80, 200)]
    assert not any("REPLACE PRIORITY 0" in m for m in proc.printed)


def _priorities(calendar):
    return [
        (
            int(np.rint((s.start_time - T0).to_value(u.min))),
            s.priority,
        )
        for visit in calendar.visits
        for s in visit.sequences
        if s.target == "TOO"
    ]


def test_priority_spans_raise_the_transit_and_its_neighbours(tmp_path):
    """Free time 80-200 and 240-300 in 20 min parts. The span 125-135 sits
    in 120-140: that one, 100-120 and 140-160 fly at priority 2. The span
    205-215 is inside C, so no observation overlaps it; its neighbours
    180-200 and 240-260 are raised. A span outside every window does
    nothing."""
    proc = _processor()
    spans = [
        (T0 + a * u.min, T0 + b * u.min)
        for a, b in [(125, 135), (205, 215), (400, 410)]
    ]
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 300)], max_duration_min=20, priority_spans=spans)],
        log_path=tmp_path / "run",
    )
    raised = {100, 120, 140, 180, 240}
    assert _priorities(result) == [
        (start, 2 if start in raised else 1)
        for start in [80, 100, 120, 140, 160, 180, 240, 260, 280]
    ]
    assert sum("raised from 1 for" in m for m in proc.printed) == 5

    # Already priority 2: stays 2, and nothing is reported as raised.
    proc = _processor()
    result = proc.add_observations(
        _calendar(),
        [
            _request(
                [(80, 200)],
                priority=2,
                max_duration_min=20,
                priority_spans=spans[:1],
            )
        ],
        log_path=tmp_path / "run",
    )
    assert {p for _, p in _priorities(result)} == {2}
    assert not any("raised from" in m for m in proc.printed)


def test_raised_by_spans_per_window():
    """Each window only answers for spans overlapping it."""
    edges = [
        (T0 + a * u.min, T0 + b * u.min)
        for a, b in [(0, 10), (20, 30), (40, 50), (60, 70)]
    ]
    window = (T0, T0 + 70 * u.min)
    raised = ScheduleProcessor._raised_by_spans(
        [(T0 + 32 * u.min, T0 + 38 * u.min)], window, edges
    )
    assert sorted(raised) == [1, 2]
    raised = ScheduleProcessor._raised_by_spans(
        [(T0 + 80 * u.min, T0 + 90 * u.min)], window, edges
    )
    assert raised == {}


def test_roll_of_a_visit_that_already_flies_the_target(tmp_path):
    """0001 already flies TOO at roll 77: minutes that would join 0001
    (closer to it) fly 77, the rest the searched roll (0), so the gap is
    split where the roll changes, at its middle."""
    calendar = _calendar()
    calendar.visits[0].sequences.append(_seq("003", "TOO", 1, 80, 90, 77.0))
    proc = _processor()
    result = proc.add_observations(
        calendar, [_request([(90, 200)])], log_path=tmp_path / "run"
    )
    rolls = [
        (int(np.rint((s.start_time - T0).to_value(u.min))), s.roll)
        for v in result.visits
        for s in v.sequences
        if s.target == "TOO"
    ]
    assert rolls == [(80, 77.0), (90, 77.0), (145, 0.0)]


def test_visit_main_only_where_there_was_none(tmp_path):
    calendar = _calendar()
    calendar.visits[1].sequences[0].is_main = False
    proc = _processor()
    result = proc.add_observations(
        calendar, [_request([(80, 300)])], log_path=tmp_path / "run"
    )
    mains = {
        (v.id, s.is_main)
        for v in result.visits
        for s in v.sequences
        if s.target == "TOO"
    }
    assert mains == {("0001", False), ("0002", True)}


def test_rois_and_overrides(tmp_path):
    proc = _processor()
    proc.occultation_overrides = ["X"]
    calendar = _calendar()
    calendar.metadata = {"scheduler_settings": {"Sun_Min_Deg": "91"}}
    settings = {}
    proc._validate_and_stamp = lambda cal, s, **kw: settings.update(s) or cal
    result = proc.add_observations(
        calendar, [_request([(80, 120)])], log_path=tmp_path / "run"
    )
    seq = next(
        s for v in result.visits for s in v.sequences if s.target == "TOO"
    )
    assert (seq.ra, seq.dec) == (120.0, 5.0)
    vis = seq.payload_params["AcquireVisCamScienceData"]
    assert vis.find("numPredefinedStarRois").text == "2"
    assert [e.text for e in vis.find("PredefinedStarRoiRa")] == [
        "120.000000",
        "120.010000",
    ]
    # The roll criteria are covered by
    # test_header_records_the_roll_criteria_applied.
    assert settings["Sun_Min_Deg"] == "91"
    assert settings["Occultation_Overrides"] == "X,TOO"
    assert proc._overrides_occultation("TOO")


def test_no_roll_places_nothing(tmp_path):
    """Without a roll the star-tracker keepouts cannot be checked, so the
    minutes are not used, with a warning."""
    proc = _processor()
    proc._request_roll = lambda *args, **kwargs: None
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 200)], min_observations_per_window=None)],
        log_path=tmp_path / "run",
    )
    assert _added(result) == []
    assert any("no roll sees the target" in m for m in proc.printed)


def test_stop_edge_must_be_visible(tmp_path):
    """Visible through the start of minute 149 but not at 150: the
    observation ends at 149, not at 150 inside the keepout."""
    proc = _processor(lambda m, roll: m < 150)
    result = proc.add_observations(
        _calendar(), [_request([(80, 200)])], log_path=tmp_path / "run"
    )
    assert _added(result) == [("0001", 80, 149)]


def test_errors_from_an_earlier_run_do_not_count(tmp_path):
    """Continuing an earlier run's log resets its error count; a log
    started with start_run_log for this call keeps the caller's errors."""
    proc = _processor()
    del proc._print  # the real logger this time
    proc._setup_run_logging(_calendar(), False, tmp_path / "first")
    proc._print("ERROR: from an earlier run")
    assert proc.run_error_count == 1
    counts = []

    def stamp(calendar, settings, **kwargs):
        counts.append(proc.run_error_count)
        return calendar

    proc._validate_and_stamp = stamp
    proc.add_observations(_calendar(), [_request([(80, 200)])])
    assert counts == [0]

    log = proc.start_run_log(_calendar(), log_path=tmp_path / "second")
    log.error("ERROR: while preparing the requests")
    proc.add_observations(_calendar(), [_request([(80, 200)])])
    assert counts == [0, 1]
    for handler in list(proc.logger.handlers):
        handler.close()


def test_overrides_do_not_carry_over_and_are_restored_on_error(tmp_path):
    proc = _processor()
    proc.occultation_overrides = ["X"]
    calendar = _calendar()
    calendar.metadata = {"scheduler_settings": {"Occultation_Overrides": "Y"}}
    proc.add_observations(
        calendar, [_request([(80, 200)])], log_path=tmp_path / "run"
    )
    assert proc.occultation_overrides == ["X", "Y", "TOO"]
    assert proc._overrides_occultation("TOO")

    # The next call drops the earlier call's target, keeps the processor's.
    proc.add_observations(
        _calendar(),
        [_request([(80, 200)], target="OTHER")],
        log_path=tmp_path / "run",
    )
    assert proc.occultation_overrides == ["X", "OTHER"]
    assert not proc._overrides_occultation("TOO")

    def fail(*args, **kwargs):
        raise RuntimeError("roll search failed")

    proc._request_roll = fail
    with pytest.raises(RuntimeError):
        proc.add_observations(
            _calendar(),
            [_request([(80, 200)], target="THIRD")],
            log_path=tmp_path / "run",
        )
    assert proc.occultation_overrides == ["X", "OTHER"]
    assert not proc._overrides_occultation("THIRD")


def test_split_slot_shares_out_equally():
    proc = _processor()
    visible = np.ones(200, dtype=bool)
    assert proc._split_slot(0, 100, visible, [], 8, 90) == [(0, 50), (50, 100)]
    assert proc._split_slot(0, 95, visible, [], 8, None) == [(0, 95)]
    assert proc._split_slot(0, 7, visible, [], 8, None) == []
    # The start waits for a minute clearing the buffer (4 min clean).
    ok = np.ones(200, dtype=bool)
    ok[2] = False
    assert proc._split_slot(0, 40, visible, [("x", 4, ok)], 8, None) == [
        (3, 40)
    ]


def test_header_round_trip_and_from_calendar(tmp_path):
    proc = ScheduleProcessor(
        TLE1,
        TLE2,
        sun_min=91,
        earthlimb_day_min=44,
        earthlimb_night_min=13,
        occultation_earthlimb_min=69,
        occultation_overrides=["Titan", "TOI-5349"],
        earthlimb_gap_tolerance=6,
        earthlimb_gap_tolerance_start_buffer=7.5,
        st_gap_tolerance=16,
        roll_step=2.0,
        min_power_frac=0.68,
        max_movement_minutes=45,
        drop_priority0=True,
        mars_min=30,
        jupiter_min=5,
        st1_earthlimb_min=20,
        st2_earthlimb_min=14,
        roll_warn_tolerance=0.1,
    )
    settings = proc._settings_for_header()
    assert settings["Roll_Warn_Tolerance"] == "0.1"
    assert settings["Mars_Min_Deg"] == "30"
    assert settings["Jupiter_Min_Deg"] == "5"
    assert settings["ST1_Earthlimb_Min_Deg"] == "20"
    assert settings["ST2_Earthlimb_Min_Deg"] == "14"
    calendar = ScienceCalendar(
        metadata={
            "valid_from": "2026-01-01T00:00:00.000",
            "expires": "2026-01-08T00:00:00.000",
            "tle_line1": TLE1,
            "tle_line2": TLE2,
            "calendar_status": "VALID",
            "scheduler_settings": settings,
        },
        visits=[Visit("0001", [_seq("001", "A", 1, 0, 60)])],
    )
    path = tmp_path / "cal.xml"
    XMLWriter().write_calendar(calendar, str(path))

    parsed = parse_science_calendar(str(path))
    assert parsed.metadata["tle_line1"] == TLE1
    assert parsed.metadata["scheduler_settings"] == settings

    rebuilt = ScheduleProcessor.from_calendar(parsed)
    assert rebuilt._settings_for_header() == settings
    assert rebuilt.visibility.st2_earthlimb_min.to_value(u.deg) == 14
    assert rebuilt.visibility.mars_min.to_value(u.deg) == 30
    assert rebuilt.visibility.roll_warn_tolerance == 0.1
    assert rebuilt.occultation_overrides == ["Titan", "TOI-5349"]
    assert rebuilt.earthlimb_gap_tolerance_start_buffer == 7.5
    assert rebuilt.st_gap_tolerance == 16
    assert rebuilt.window_start == Time("2026-01-01T00:00:00")
    assert rebuilt.window_end == Time("2026-01-08T00:00:00")
    # Overrides win over the header.
    assert (
        ScheduleProcessor.from_calendar(parsed, roll_step=5.0).roll_step == 5
    )


def test_from_calendar_warns_on_an_older_header():
    """A header without Mars_Min_Deg predates the newer keepouts."""
    calendar = ScienceCalendar(
        metadata={
            "valid_from": "2026-01-01T00:00:00.000",
            "expires": "2026-01-08T00:00:00.000",
            "tle_line1": TLE1,
            "tle_line2": TLE2,
            "scheduler_settings": {"Sun_Min_Deg": "91"},
        },
        visits=[],
    )
    with pytest.warns(UserWarning, match="predates v1.7.1"):
        ScheduleProcessor.from_calendar(calendar)
    # Given explicitly, nothing to warn about.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ScheduleProcessor.from_calendar(calendar, st2_earthlimb_min=14)


def test_from_calendar_needs_a_short_term_calendar():
    with pytest.raises(ValueError, match="TLE"):
        ScheduleProcessor.from_calendar(ScienceCalendar({}, []))


def test_set_pointing_creates_missing_tags():
    seq = _seq("001", "A", 1, 0, 10)
    seq.payload_params = _payload()
    set_pointing(seq, SkyCoord([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], unit="deg"))
    vis = seq.payload_params["AcquireVisCamScienceData"]
    assert vis.find("TargetRA").text == "1.000000"
    assert [e.tag for e in vis.find("PredefinedStarRoiDec")] == [
        "Dec1",
        "Dec2",
        "Dec3",
    ]


def test_target_names():
    assert split_planet_name("HD_209458b") == ("HD 209458", "b")
    assert split_planet_name("WASP-160 B b") == ("WASP-160 B", "b")
    assert split_planet_name("WASP-160 B") == ("WASP-160 B", None)
    assert split_planet_name("Titan") == ("Titan", None)
    assert find_body("titan") == (606, "Titan")
    assert find_body(699) == (699, "Saturn")
    assert find_body("HD 209458") is None


def test_transit_windows_are_centered_and_cover_the_transit():
    """A 3 h transit every 2 days; nominal windows of 6 h, and of 2 h,
    which widen to the transit plus twice its timing uncertainty."""
    star = SkyCoord(330.0, 18.0, unit="deg")
    ephemeris = {
        "period_days": 2.0,
        "period_uncertainty_days": 0.0,
        "transit_duration_hrs": 3.0,
        "transit_epoch_bjd": Time("2026-01-01T12:00:00").tdb.jd,
        "transit_epoch_uncertainty_days": 10 / 1440,
    }
    start, stop = Time("2026-01-02T00:00:00"), Time("2026-01-08T00:00:00")
    windows = transit_windows(ephemeris, star, start, stop, 6.0)
    assert [w["epoch"] for w in windows] == [1, 2, 3]
    for w in windows:
        assert abs(((w["stop"] - w["start"]) - 6 * u.hour).to_value(u.s)) < 1
        middle = w["start"] + (w["stop"] - w["start"]) / 2
        assert abs((middle - w["mid"]).to_value(u.s)) < 1
    narrow = transit_windows(ephemeris, star, start, stop, 2.0)[0]
    length = (narrow["stop"] - narrow["start"]).to_value(u.min)
    assert length == pytest.approx(180 + 2 * 10, abs=0.1)


class _TableVis(ScriptedRollTable):
    """A roll table, plus a roll search that sees everything at roll 0."""

    @answers_visibility
    def get_visibility(self, coord, times, roll):
        return np.ones(len(times), dtype=bool)


@pytest.mark.parametrize("reaction", ["drop", "warn"])
def test_the_roll_criteria_hold_at_the_roll_a_too_flies(tmp_path, reaction):
    """Roll 0 is under the power floor and its radiator fails 90-95. With
    power on "drop" nothing is placed; with "warn" both parts are, and the
    one holding the radiator failure says so too."""
    proc = _processor()
    proc.min_power_frac = 0.68
    proc.visibility = _TableVis(
        T0,
        solar={0.0: 0.5},
        radiator={0.0: lambda m: np.where((m >= 90) & (m <= 95), 50.0, 120.0)},
        reactions={"power": reaction},
    )
    result = proc.add_observations(
        _calendar(),
        [_request([(80, 200)], max_duration_min=60)],
        log_path=tmp_path / "run",
    )
    power = [m for m in proc.printed if "solar power floor" in m]
    radiator = [m for m in proc.printed if "radiator Sun keepout" in m]
    if reaction == "drop":
        assert _added(result) == [] and power == [] and radiator == []
        return
    assert _added(result) == [("0001", 80, 140), ("0002", 140, 200)]
    assert len(power) == 2 and len(radiator) == 1
    assert all(
        m.startswith("WARNING: ") and "| ADD: roll 0.0 deg" in m
        for m in power + radiator
    )
    assert (
        "(6 of 60 visible scheduled minutes, closest 50.0 deg)" in radiator[0]
    )


def test_header_records_the_roll_criteria_applied(tmp_path):
    """The header keeps the calendar's settings but records the radiator
    keepouts and reactions this processor applied, dropping a pre-v1.8.0
    header's trace switches they replace."""
    proc = _processor()
    proc.visibility.radiator_sun_min = 45 * u.deg
    proc.trace_reaction = "drop"
    stamped = {}

    def stamp(calendar, settings, **kwargs):
        stamped.update(settings)
        return calendar

    proc._validate_and_stamp = stamp
    calendar = _calendar()
    calendar.metadata = {
        "scheduler_settings": {
            "Sun_Min_Deg": "91",
            "Trace_Contamination_Tol": "0.001",
            "Drop_Observations_Based_On_Trace": "False",
        }
    }
    proc.add_observations(
        calendar, [_request([(80, 200)])], log_path=tmp_path / "run"
    )
    assert stamped["Sun_Min_Deg"] == "91"
    assert "Trace_Contamination_Tol" not in stamped
    assert "Drop_Observations_Based_On_Trace" not in stamped
    assert stamped["Radiator_Sun_Min_Deg"] == "45"
    assert stamped["Occultation_Radiator_Sun_Min_Deg"] == "90"
    assert stamped["Trace_Reaction"] == "drop"
    assert stamped["Power_Reaction"] == "drop"
    assert stamped["Radiator_Occultation_Reaction"] == "warn"


def test_a_request_with_its_own_keepouts_gets_its_own_model():
    """A request's radiator keepout and reactions replace the nominal
    model's in a copy of it; a request without them, or with the nominal
    values, gets none. Unknown criteria and conflicting requests for one
    target are refused."""
    proc = ScheduleProcessor(TLE1, TLE2, refine_edges_to_second=False)
    proc._print = lambda *a, **kw: None
    nominal = proc.visibility
    models = proc._request_models(
        [
            _request([(80, 200)], radiator_sun_min=30, target="OWN"),
            _request(
                [(80, 200)], roll_reactions={"trace": "drop"}, target="TR"
            ),
            _request([(80, 200)], target="PLAIN"),
            _request(
                [(80, 200)],
                radiator_sun_min=60,
                roll_reactions={"radiator": "warn", "power": None},
                target="SAME",
            ),
        ]
    )
    assert sorted(models) == ["OWN", "TR"]
    own, trace = models["OWN"], models["TR"]
    assert own.radiator_sun_min.to_value(u.deg) == pytest.approx(30)
    assert own.roll_reactions == nominal.roll_reactions
    assert trace.radiator_sun_min == nominal.radiator_sun_min
    assert trace.roll_reactions == {**nominal.roll_reactions, "trace": "drop"}
    assert own.sun_min == nominal.sun_min
    assert own.earthlimb_min == nominal.earthlimb_min

    with pytest.raises(ValueError, match="unknown roll_reactions"):
        proc._request_models(
            [_request([(80, 200)], roll_reactions={"radiator_occ": "drop"})]
        )
    with pytest.raises(ValueError, match="different"):
        proc._request_models(
            [
                _request([(80, 200)], radiator_sun_min=30),
                _request([(200, 300)], radiator_sun_min=40),
            ]
        )


def test_a_too_is_judged_by_its_own_model(tmp_path):
    """The nominal model clears everything; the request's own model has its
    roll under the power floor. With "drop" there nothing is placed, and
    the own model stays set for the result's checks, then is restored when
    a later call raises."""
    proc = _processor()
    proc.min_power_frac = 0.68
    proc.visibility = _TableVis(T0)
    own = _TableVis(T0, solar={0.0: 0.5}, reactions={"power": "drop"})
    proc._request_models = lambda requests: {"TOO": own}
    request = _request([(80, 200)], max_duration_min=60)
    result = proc.add_observations(
        _calendar(), [request], log_path=tmp_path / "run"
    )
    assert _added(result) == []
    assert own.asked and proc.visibility.asked == []
    probe = _seq("001", "TOO", 1, 80, 100)
    assert proc._visibility_for(probe) is own
    main = _seq("001", "A", 1, 0, 60, main=True)
    assert proc._visibility_for(main) is proc.visibility

    proc._request_models = lambda requests: {}
    proc._place_requests = lambda *a, **kw: 1 / 0
    with pytest.raises(ZeroDivisionError):
        proc.add_observations(_calendar(), [request], log_path=tmp_path / "x")
    assert proc._visibility_for(probe) is own
