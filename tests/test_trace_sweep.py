"""The roll criteria reactions: trace keep-out, radiator and the rest.

The checks themselves are pandoravisibility's. What is tested here is the
plumbing: the kwargs reach both visibility models, a trace rejection is
told apart from a target no roll can see, a target only "drop" criteria
block leaves its visit, and a "warn" criterion the held roll fails is
logged.
"""

# Standard library
from pathlib import Path

# Third-party
import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

# First-party/Local
import shortschedule
from shortschedule.models import ObservationSequence, Visit
from shortschedule.parser import parse_science_calendar
from shortschedule.roll import get_best_roll_per_visit
from shortschedule.scheduler import ScheduleProcessor

TLE1 = "1 67395U 80229J   26223.79570602  .00000000  00000-0  37770-3 0    02"
TLE2 = "2 67395  97.8072 221.5977 0003967 320.1766 134.7478 14.88176196    03"
T0 = Time("2026-07-16T00:00:00", scale="utc")


class _TraceVisibility:
    """Visible everywhere; the roll search rejects ``blocked`` RAs on trace.

    A rejected target comes back from the search with nothing visible and
    ``trace_ok`` False, as upstream reports it. ``seen_at_fixed_roll``
    is what a fixed-roll query of it then answers.
    """

    def __init__(self, *args, blocked=(), seen_at_fixed_roll=True, **kwargs):
        self.blocked = set(blocked)
        self.seen_at_fixed_roll = seen_at_fixed_roll

    def get_visibility(
        self,
        coord,
        times,
        roll=None,
        *,
        optimize_roll=False,
        roll_step=None,
        min_power_frac=None,
        weights=None,
    ):
        n_times = len(np.atleast_1d(times.jd))
        rejected = round(float(coord.ra.deg), 6) in self.blocked
        if optimize_roll:
            visible = np.full(n_times, not rejected)
        else:
            visible = np.full(n_times, self.seen_at_fixed_roll or not rejected)
        return {
            "roll_deg": np.full(n_times, 30.0),
            "visible": visible,
            "boresight_visible": visible,
            "n_visible": int(visible.sum()),
            "n_st_pass": visible.astype(int),
            "solar_power_frac": np.where(visible, 1.0, np.nan),
            "trace_contamination": np.full(
                n_times, 5e-3 if rejected else 1e-4
            ),
            "trace_ok": np.full(n_times, not rejected),
            "trace_min_contamination": np.full(n_times, 2e-3),
            "trace_min_roll_deg": np.full(n_times, -150.0),
        }


def _visit(ra=10.0):
    start = T0
    return Visit(
        "v1",
        [
            ObservationSequence(
                id="s1",
                target="A",
                priority=1,
                start_time=start,
                stop_time=start + 10 * u.min,
                ra=ra,
                dec=20.0,
                payload_params={},
            )
        ],
    )


class TestRollResult:
    def test_trace_fields_are_reduced_to_the_held_roll(self):
        result = get_best_roll_per_visit(_visit(), _TraceVisibility())["A"]
        assert result["roll_deg"] == 30.0
        assert result["trace_contamination"] == 1e-4
        assert result["trace_ok"] is True
        assert result["trace_min_roll_deg"] == -150.0
        assert result["blocked_by"] == []

    def test_a_trace_rejection_is_blocked(self):
        vis = _TraceVisibility(blocked={10.0})
        result = get_best_roll_per_visit(_visit(), vis)["A"]
        assert result["n_scheduled_visible"] == 0
        assert result["blocked_by"] == ["trace"]

    def test_a_target_no_roll_sees_is_not_blocked(self):
        """Dark at the held roll even without the trace check."""
        vis = _TraceVisibility(blocked={10.0}, seen_at_fixed_roll=False)
        result = get_best_roll_per_visit(_visit(), vis)["A"]
        assert result["blocked_by"] == []


class TestKwargs:
    def test_defaults(self):
        scheduler = ScheduleProcessor(TLE1, TLE2)
        vis, strict = scheduler.visibility, scheduler.occultation_visibility
        assert vis.use_trace_sweep is True
        assert (vis.nirda_roi_x, vis.nirda_roi_y) == (80, 256)
        assert vis.roll_reactions == {
            "power": "drop",
            "star_tracker": "drop",
            "trace": "warn",
            "radiator": "warn",
        }
        assert vis.radiator_sun_min.to_value(u.deg) == 60
        assert strict.radiator_sun_min.to_value(u.deg) == 90

    def test_reach_both_models(self):
        scheduler = ScheduleProcessor(
            TLE1,
            TLE2,
            occultation_earthlimb_min=69,
            use_trace_sweep=False,
            nirda_roi_x=60,
            nirda_roi_y=200,
            power_reaction="warn",
            star_tracker_reaction="ignore",
            trace_reaction="drop",
            radiator_reaction="drop",
            radiator_occultation_reaction="ignore",
            radiator_sun_min=45,
            occultation_radiator_sun_min=100,
        )
        models = (scheduler.visibility, scheduler.occultation_visibility)
        for vis, radiator, reaction in zip(
            models, (45, 100), ("drop", "ignore")
        ):
            assert vis.use_trace_sweep is False
            assert (vis.nirda_roi_x, vis.nirda_roi_y) == (60, 200)
            assert vis.radiator_sun_min.to_value(u.deg) == radiator
            assert vis.roll_reactions == {
                "power": "warn",
                "star_tracker": "ignore",
                "trace": "drop",
                "radiator": reaction,
            }

    def test_the_old_trace_kwargs_are_gone(self):
        for old in (
            {"trace_contamination_tol": 1e-3},
            {"drop_observations_based_on_trace": True},
        ):
            with pytest.raises(TypeError):
                ScheduleProcessor(TLE1, TLE2, **old)


def _table_result(radiator=None, trace=None, reactions=None):
    """A ``get_best_roll_per_visit`` entry from the roll table: 10
    scheduled minutes, all visible, failing what is given."""
    failures = {
        "radiator": np.zeros(10, dtype=bool),
        "trace": np.zeros(10, dtype=bool),
    }
    metrics = {"radiator": np.full(10, 120.0), "trace": np.full(10, 3.0)}
    if radiator is not None:
        failures["radiator"][radiator] = True
        metrics["radiator"][radiator] = 52.5
    if trace:
        failures["trace"][:] = True
        metrics["trace"][:] = -4.0
    return {
        "roll_deg": 12.0,
        "n_scheduled_visible": 10,
        "scheduled": np.ones(10, dtype=bool),
        "visible": np.ones(10, dtype=bool),
        "trace_score": 0.4,
        "blocked_by": [],
        "failures": failures,
        "metrics": metrics,
        "reactions": reactions or {"radiator": "warn", "trace": "warn"},
    }


class TestReportRoll:
    """What the roll sweep logs of a held roll that fails a criterion."""

    def test_a_warned_failure_is_logged_with_its_worst_value(self, capsys):
        scheduler = ScheduleProcessor(TLE1, TLE2)
        result = _table_result(radiator=[2, 3, 4], trace=True)
        assert scheduler._report_roll("v1", "A", result) is False
        out = capsys.readouterr().out
        assert "WARNING: Visit v1 / A: roll 12.0 deg fails the radiator" in out
        assert "3 of 10 visible scheduled minutes, closest 52.5 deg" in out
        assert "NIRDA trace keepout (margin -4.0 px, trace score 0.40)" in out

    def test_ignore_and_passing_criteria_say_nothing(self, capsys):
        scheduler = ScheduleProcessor(TLE1, TLE2)
        ignored = _table_result(
            radiator=[2],
            trace=True,
            reactions={"radiator": "ignore", "trace": "ignore"},
        )
        assert scheduler._report_roll("v1", "A", ignored) is False
        assert scheduler._report_roll("v1", "A", _table_result()) is False
        assert capsys.readouterr().out == ""

    def test_only_drop_criteria_drop(self, capsys):
        scheduler = ScheduleProcessor(TLE1, TLE2)
        result = {**_table_result(), "n_scheduled_visible": 0}
        result["blocked_by"] = ["star_tracker"]
        result["reactions"] = {"star_tracker": "drop"}
        assert scheduler._report_roll("v1", "A", result) is True
        out = capsys.readouterr().out
        assert "fails the star tracker keepouts. Dropped." in out


@pytest.mark.parametrize("reaction", ["drop", "warn", "ignore"])
def test_a_trace_rejected_target_is_dropped_or_reported(
    monkeypatch, tmp_path, reaction
):
    """Dropped with a warning on "drop", kept with one on "warn", kept
    silently on "ignore"."""
    sample = (
        Path(shortschedule.__file__).parent
        / "data"
        / "Pandora_science_calendar_20251018_tsb-futz.xml"
    )
    calendar = parse_science_calendar(sample)
    window_start = calendar.visits[0].sequences[0].start_time
    window_end = window_start + 1 * u.day
    rejected = calendar.visits[0].sequences[0]
    key = round(float(rejected.ra), 6)
    in_window = [
        seq
        for visit in calendar.visits
        for seq in visit.sequences
        if window_start <= seq.start_time < window_end
    ]
    n_rejected = sum(round(float(s.ra), 6) == key for s in in_window)
    assert 0 < n_rejected < len(in_window)

    monkeypatch.setattr(
        "shortschedule.scheduler.Visibility",
        lambda *a, **k: _TraceVisibility(blocked={key}),
    )
    scheduler = ScheduleProcessor("LINE1", "LINE2", trace_reaction=reaction)
    processed = scheduler.process_calendar(
        calendar,
        window_start=window_start.isot,
        window_duration_days=1,
        log_path=tmp_path / "run",
        verbose=False,
    )

    remaining = [s for v in processed.visits for s in v.sequences]
    n_kept = sum(round(float(s.ra), 6) == key for s in remaining)
    summary = scheduler.get_gap_report()["processing_summary"]
    errors_log = "".join(
        path.read_text() for path in tmp_path.glob("*errors*")
    )
    trace_lines = [
        line for line in errors_log.splitlines() if "NIRDA trace" in line
    ]
    if reaction == "drop":
        assert n_kept == 0
        assert all(visit.sequences for visit in processed.visits)
        assert summary["criteria_dropped"] == n_rejected
        assert trace_lines
        assert all(
            "WARNING" in line and "Dropped" in line for line in trace_lines
        )
    else:
        assert n_kept > 0
        assert summary["criteria_dropped"] == 0
        if reaction == "warn":
            assert trace_lines
            assert all(
                "WARNING" in line and "Kept" in line for line in trace_lines
            )
        else:
            assert not trace_lines
