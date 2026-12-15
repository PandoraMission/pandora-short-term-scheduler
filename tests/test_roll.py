"""Tests for the roll module: get_best_roll_per_visit and its helpers.

The search is pandoravisibility's; what is tested here is the visit rule
built around it: one call per target per visit, which minutes are scored
and how much each counts, which keepout model applies, which gaps count as
visible, and that the roll lands on every sequence of the target.
"""

# Third-party
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from pandoravisibility import Visibility
from pandoravisibility.roll import RollCriterion, RollTable, select_roll

# First-party/Local
from shortschedule.models import ObservationSequence, Visit
from shortschedule.roll import (
    check_roll,
    describe_warnings,
    fill_tolerated_gaps,
    get_best_roll_per_visit,
    held_roll,
)
from tests.doubles import ScriptedRollTable, answers_visibility

T0 = Time("2026-07-16T00:00:00", scale="utc")


def _make_seq(
    sid, target, start_min, duration_min, ra=10.0, dec=20.0, priority=1
):
    start = T0 + start_min * u.min
    return ObservationSequence(
        id=sid,
        target=target,
        priority=priority,
        start_time=start,
        stop_time=start + duration_min * u.min,
        ra=ra,
        dec=dec,
        payload_params={},
    )


def _minutes(times):
    return np.rint((times - T0).to_value(u.min)).astype(int)


class _RecordingVisibility:
    """A get_visibility that records the roll searches asked of it.

    Answers ``roll_deg`` (a number, or a function of the call count) and
    marks visible whatever ``visible`` says of the times, everything by
    default.
    """

    def __init__(self, roll_deg=30.0, visible=None):
        self.calls = []
        self.roll_deg = roll_deg
        self.visible = visible

    def get_visibility(
        self,
        coord,
        times,
        roll=None,
        *,
        optimize_roll=False,
        roll_step=None,
        min_power_frac=None,
        weights=None
    ):
        assert optimize_roll and roll is None, "the visit rule searches"
        self.calls.append(
            dict(
                coord=coord,
                times=times,
                roll_step=roll_step,
                min_power_frac=min_power_frac,
                weights=weights,
            )
        )
        visible = (
            np.ones(len(times), dtype=bool)
            if self.visible is None
            else self.visible(times)
        )
        roll = (
            self.roll_deg(len(self.calls))
            if callable(self.roll_deg)
            else self.roll_deg
        )
        return {
            # Echoed per timestep, as pandoravisibility v2.0.0 does.
            "roll_deg": np.full(len(times), float(roll)),
            "n_visible": int(visible.sum()),
            "visible": visible,
            "boresight_visible": visible,
            "n_st_pass": visible.astype(int),
            "solar_power_frac": np.where(visible, 1.0, np.nan),
        }


def test_same_target_in_a_visit_shares_one_roll():
    vis = _RecordingVisibility(roll_deg=30.0)
    visit = Visit(
        "v1", [_make_seq("s1", "A", 0, 10), _make_seq("s2", "A", 100, 10)]
    )
    result = get_best_roll_per_visit(visit, vis)
    assert len(vis.calls) == 1
    assert set(result) == {"A"}
    assert [seq.roll for seq in visit.sequences] == [30.0, 30.0]


def test_targets_in_a_visit_are_solved_independently():
    vis = _RecordingVisibility(roll_deg=lambda n: 10.0 * n)
    visit = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, ra=10.0),
            _make_seq("s2", "B", 20, 10, ra=50.0),
            _make_seq("s3", "A", 40, 10, ra=10.0),
        ],
    )
    get_best_roll_per_visit(visit, vis)
    assert len(vis.calls) == 2
    assert [call["coord"].ra.deg for call in vis.calls] == [10.0, 50.0]
    rolls = {seq.target: seq.roll for seq in visit.sequences}
    assert rolls == {"A": 10.0, "B": 20.0}


def test_same_target_in_another_visit_gets_its_own_roll():
    vis = _RecordingVisibility(roll_deg=lambda n: 10.0 * n)
    first = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    second = Visit("v2", [_make_seq("s2", "A", 500, 10)])
    get_best_roll_per_visit(first, vis)
    get_best_roll_per_visit(second, vis)
    assert first.sequences[0].roll != second.sequences[0].roll


def test_scored_minutes_are_scheduled_plus_margin():
    vis = _RecordingVisibility()
    visit = Visit(
        "v1", [_make_seq("s1", "A", 0, 10), _make_seq("s2", "A", 60, 10)]
    )
    result = get_best_roll_per_visit(visit, vis, growth_margin_minutes=5)
    call = vis.calls[0]
    expected = np.concatenate([np.arange(-5, 15), np.arange(55, 75)])
    np.testing.assert_array_equal(_minutes(call["times"]), expected)
    scheduled = result["A"]["scheduled"]
    np.testing.assert_array_equal(
        _minutes(call["times"])[scheduled],
        np.concatenate([np.arange(0, 10), np.arange(60, 70)]),
    )
    # 20 margin minutes, each worth at most twice its weight, so a
    # scheduled minute outweighs all of them.
    np.testing.assert_array_equal(call["weights"], np.where(scheduled, 41, 1))


def test_without_margin_every_minute_weighs_one():
    vis = _RecordingVisibility()
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    get_best_roll_per_visit(visit, vis)
    call = vis.calls[0]
    np.testing.assert_array_equal(_minutes(call["times"]), np.arange(10))
    np.testing.assert_array_equal(call["weights"], np.ones(10, dtype=int))


def test_roll_step_and_floor_are_forwarded():
    vis = _RecordingVisibility()
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    get_best_roll_per_visit(visit, vis, roll_step=2.0, min_power_frac=0.68)
    call = vis.calls[0]
    assert call["roll_step"] == 2.0 * u.deg
    assert call["min_power_frac"] == 0.68


def test_n_scheduled_visible_counts_scheduled_minutes_only():
    def only_margin(times):
        minutes = _minutes(times)
        return (minutes < 0) | (minutes >= 10)

    vis = _RecordingVisibility(visible=only_margin)
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    result = get_best_roll_per_visit(visit, vis, growth_margin_minutes=5)
    assert result["A"]["n_visible"] == 10
    assert result["A"]["n_scheduled_visible"] == 0
    assert visit.sequences[0].roll == 30.0


def test_occultation_model_only_for_a_target_that_is_not_main():
    """Priority plays no part: a priority-1 target that is not main
    takes the occultation model, a priority-0 main target does not."""
    nominal, strict = _RecordingVisibility(), _RecordingVisibility()
    not_main = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, priority=1),
            _make_seq("s2", "A", 60, 10, priority=1),
        ],
    )
    get_best_roll_per_visit(not_main, nominal, occultation_visibility=strict)
    assert (len(nominal.calls), len(strict.calls)) == (0, 1)

    nominal, strict = _RecordingVisibility(), _RecordingVisibility()
    main = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, priority=0),
            _make_seq("s2", "A", 60, 10, priority=0),
        ],
    )
    for seq in main.sequences:
        seq.is_main = True
    get_best_roll_per_visit(main, nominal, occultation_visibility=strict)
    assert (len(nominal.calls), len(strict.calls)) == (1, 0)


# =====================================================================
# The roll table path (pandoravisibility >= 2.2.0)
# =====================================================================
TLE1 = "1 67395U 80229J   26196.69732639  .00000000  00000-0  37770-3 0    00"
TLE2 = "2 67395  97.8056 194.9117 0006480  50.2285  39.6294 14.88117629    09"


def _gap_table(limb=(), tracker=(), sun=(), radiator=(), n=30, warn=()):
    """A one-roll table over ``n`` minutes failing the given minutes."""
    shape = (1, n)

    def failing(minutes):
        ok = np.ones(n, dtype=bool)
        ok[list(minutes)] = False
        return ok

    criteria = [
        RollCriterion(
            name, False, 0.0, "warn" if name in warn else "drop", None
        )
        for name in ("star_tracker", "radiator")
    ]
    passed = {
        "star_tracker": failing(tracker)[np.newaxis],
        "radiator": failing(radiator)[np.newaxis],
    }
    return RollTable(
        roll_degs=np.array([0.0]),
        sample_weights=np.ones(n, dtype=int),
        boresight={
            "moon": np.ones(n, dtype=bool),
            "sun": failing(sun),
            "earthlimb": failing(limb),
        },
        criteria=criteria,
        metric={name: np.zeros(shape) for name in passed},
        passed=passed,
        score={name: np.ones(shape) for name in passed},
        evaluated={name: np.ones(1, dtype=bool) for name in passed},
        tracker_ok=[passed["star_tracker"], passed["star_tracker"]],
        solar=np.ones(shape),
    )


def _filled(table, blocks=None, st=16, limb=6):
    blocks = np.zeros(table.sample_weights.size) if blocks is None else blocks
    return fill_tolerated_gaps(table, table.visible(), blocks, st, limb)[0]


def test_limb_and_tracker_gaps_up_to_their_tolerance_are_filled():
    assert _filled(_gap_table(limb=range(5, 11))).all()
    assert not _filled(_gap_table(limb=range(5, 12)))[5:12].any()
    assert _filled(_gap_table(tracker=range(5, 21))).all()
    assert not _filled(_gap_table(tracker=range(5, 22)))[5:22].any()


def test_a_gap_touching_both_takes_the_smaller_tolerance():
    assert _filled(_gap_table(limb=[5, 6], tracker=[7, 8, 9, 10])).all()
    mixed = _gap_table(limb=[5, 6], tracker=[7, 8, 9, 10, 11])
    assert not _filled(mixed)[5:12].any()


def test_other_failures_and_edges_are_never_tolerated():
    # The Sun, or a radiator set to "drop", inside the gap
    assert not _filled(_gap_table(limb=[5, 6], sun=[6]))[5:7].any()
    assert not _filled(_gap_table(tracker=[5, 6], radiator=[6]))[5:7].any()
    # A radiator that only warns leaves the minute visible
    assert _filled(_gap_table(radiator=[6], warn={"radiator"})).all()
    # A gap at either end of a block is not inside an observation
    blocks = np.repeat([0, 1], 15)
    table = _gap_table(limb=[0, 1, 13, 14, 15, 16])
    filled = _filled(table, blocks)
    assert not filled[[0, 1, 13, 14, 15, 16]].any()
    # Zero tolerances fill nothing
    assert not _filled(_gap_table(limb=[5]), st=0, limb=0)[5]


def test_the_table_path_holds_the_roll_select_roll_picks():
    """A real model: the roll held is select_roll's on the filled table,
    and the visibility reported is the raw one at that roll."""
    model = Visibility(TLE1, TLE2, use_trace_sweep=False)
    visit = Visit(
        "v1",
        [_make_seq("s1", "A", 0, 300, ra=300.0, dec=10.0)],
    )
    result = get_best_roll_per_visit(
        visit,
        model,
        roll_step=5.0,
        st_gap_tolerance=16,
        earthlimb_gap_tolerance=6,
    )["A"]
    times = T0 + np.arange(300) * u.min
    table = model.get_roll_table(
        SkyCoord(300.0, 10.0, unit="deg"),
        times,
        roll_step=5 * u.deg,
        weights=np.ones(300, dtype=int),
    )
    usable = fill_tolerated_gaps(table, table.visible(), np.zeros(300), 16, 6)
    row = select_roll(table, usable, rate=model.roll_warn_tolerance)
    assert row is not None
    assert result["roll_deg"] == (table.roll_degs[row] + 180) % 360 - 180
    assert visit.sequences[0].roll == result["roll_deg"]
    np.testing.assert_array_equal(result["visible"], table.visible()[row])
    assert result["n_scheduled_visible"] == result["visible"].sum()
    assert result["blocked_by"] == []
    assert set(result["failures"]) == set(result["reactions"])
    assert np.isfinite(result["roll_score"])


def test_held_roll_matches_cleaned_names():
    visit = Visit("v1", [_make_seq("s1", "HD 1", 0, 10)])
    visit.sequences[0].roll = 12.0
    assert held_roll(visit, "HD_1") == 12.0
    assert held_roll(visit, "HD 2", default=-1.0) == -1.0
    assert held_roll(None, "HD 1") is None


# ---------------------------------------------------------------------------
# check_roll / describe_warnings: a target judged at the roll it flies
# ---------------------------------------------------------------------------
COORD = SkyCoord(10.0, 20.0, unit="deg")


def _times(n=20):
    return T0 + np.arange(n) * u.min


@pytest.mark.parametrize("reaction", ["drop", "warn"])
def test_check_roll_judges_the_power_floor_per_minute(reaction):
    """The floor a fixed-roll get_visibility skips: "drop" makes every
    minute under it dark, "warn" only reports it, with the per-minute
    power as the metric."""
    model = ScriptedRollTable(
        T0, solar={30.0: 0.5}, reactions={"power": reaction}
    )
    result = check_roll(model, COORD, _times(), 30.0, min_power_frac=0.68)
    assert result["failures"]["power"].all()
    np.testing.assert_allclose(result["metrics"]["power"], 0.5)
    assert bool(result["visible"].any()) == (reaction == "warn")
    # Above the floor, or with no floor, nothing fails.
    clear = check_roll(model, COORD, _times(), 30.0, min_power_frac=0.4)
    assert clear["visible"].all() and not clear["failures"]["power"].any()
    assert check_roll(model, COORD, _times(), 30.0)["visible"].all()
    assert model.asked == [30.0, 30.0, 30.0]


def test_check_roll_applies_each_criterion_per_its_reaction():
    def radiator(minutes):
        return np.where((minutes >= 5) & (minutes < 8), 50.0, 120.0)

    warned = ScriptedRollTable(T0, radiator={30.0: radiator})
    result = check_roll(warned, COORD, _times(), 30.0)
    assert result["visible"].all()
    np.testing.assert_array_equal(
        np.flatnonzero(result["failures"]["radiator"]), [5, 6, 7]
    )
    assert describe_warnings(result, result["visible"]) == [
        "radiator Sun keepout (3 of 20 visible scheduled minutes, closest "
        "50.0 deg)"
    ]
    dropped = ScriptedRollTable(
        T0, radiator={30.0: radiator}, reactions={"radiator": "drop"}
    )
    result = check_roll(dropped, COORD, _times(), 30.0)
    np.testing.assert_array_equal(
        np.flatnonzero(~result["visible"]), [5, 6, 7]
    )
    # Neither a "drop" failure nor an "ignore" one is a warning.
    assert describe_warnings(result, np.ones(20, dtype=bool)) == []
    ignored = ScriptedRollTable(
        T0, radiator={30.0: radiator}, reactions={"radiator": "ignore"}
    )
    result = check_roll(ignored, COORD, _times(), 30.0)
    assert describe_warnings(result, result["visible"]) == []
    # Only the minutes counted are reported.
    counted = np.zeros(20, dtype=bool)
    counted[6] = True
    result = check_roll(warned, COORD, _times(), 30.0)
    assert describe_warnings(result, counted) == [
        "radiator Sun keepout (1 of 1 visible scheduled minutes, closest "
        "50.0 deg)"
    ]


def test_check_roll_without_a_roll_table_or_a_roll():
    class _Plain:
        @answers_visibility
        def get_visibility(self, coord, times, roll):
            self.roll = roll
            return np.arange(len(times)) < 5

    plain = _Plain()
    result = check_roll(plain, COORD, _times(), 30.0, min_power_frac=0.9)
    assert result["visible"].sum() == 5
    assert plain.roll == 30.0 * u.deg
    assert (
        result["failures"] == {}
        and describe_warnings(result, result["visible"]) == []
    )
    check_roll(plain, COORD, _times(), None)
    assert plain.roll is None


@pytest.mark.parametrize("radiator_reaction", ["drop", "warn"])
def test_check_roll_matches_a_fixed_roll_query_on_a_real_model(
    radiator_reaction,
):
    """With no power floor, the minutes check_roll keeps are the minutes a
    fixed-roll get_visibility calls visible, the radiator per its reaction."""
    model = Visibility(
        TLE1,
        TLE2,
        use_trace_sweep=False,
        radiator_sun_min=90 * u.deg,
        roll_reactions={"radiator": radiator_reaction},
    )
    coord = SkyCoord(300.0, 10.0, unit="deg")
    times = T0 + np.arange(300) * u.min
    for roll in (0.0, 90.0, 200.0):
        result = check_roll(model, coord, times, roll)
        fixed = model.get_visibility(coord, times, roll=roll * u.deg)
        np.testing.assert_array_equal(result["visible"], fixed["visible"])
        np.testing.assert_allclose(
            result["metrics"]["radiator"], fixed["radiator_sun_angle"]
        )
