"""Shared pieces for the visibility stand-ins the tests build."""

# Standard library
import functools

# Third-party
import numpy as np
from astropy import units as u


def visibility_result(visible, roll=None, optimize_roll=False):
    """The dict ``Visibility.get_visibility`` returns, built from a verdict.

    Mirrors pandoravisibility v2.0.0: every per-timestep field takes the
    shape of ``visible``. The boresight is taken to pass wherever the
    target is visible, a searched roll is always 0 deg, a given roll is
    echoed and the Sun-constrained attitude reports NaN.
    """
    visible = np.asarray(visible, dtype=bool)
    if optimize_roll:
        roll_deg = np.zeros(visible.shape)
    elif roll is None:
        roll_deg = np.full(visible.shape, np.nan)
    else:
        roll_deg = np.full(visible.shape, float(u.Quantity(roll, u.deg).value))
    return {
        "visible": visible,
        "boresight_visible": visible,
        "roll_deg": roll_deg,
        "n_visible": int(visible.sum()),
        "n_st_pass": visible.astype(int),
        "solar_power_frac": np.where(visible, 1.0, np.nan),
    }


def answers_visibility(method):
    """Adapt a double's boolean ``get_visibility`` to the v2.0.0 contract.

    The double keeps scripting the verdict as a boolean array (or a bare
    bool for a scalar time). The wrapper hands it back inside the result
    dict and accepts the roll-search options, so one double serves both a
    fixed-roll query and the roll sweep, which gets roll 0 with ``visible``
    unchanged.
    """

    @functools.wraps(method)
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
        return visibility_result(
            method(self, coord, times, roll), roll, optimize_roll
        )

    return get_visibility


class ScriptedRollTable:
    """A model answering ``get_roll_table`` for one given roll at a time.

    Scripted per roll (degrees) and per minute from ``t0``: ``solar[roll]``
    is the solar power (default 1), ``radiator[roll](minutes)`` the
    radiator-Sun angle in degrees (default 120) against ``radiator_min``,
    and ``visible(minutes)`` the boresight verdict (default all clear).
    The table has a power and a radiator criterion with the reactions
    given; the power floor is left to the caller (``check_roll``).
    """

    def __init__(
        self,
        t0,
        solar=None,
        radiator=None,
        visible=None,
        radiator_min=60.0,
        reactions=None,
    ):
        self.t0 = t0
        self.solar = solar or {}
        self.radiator = radiator or {}
        self.boresight = visible
        self.radiator_min = radiator_min
        self.roll_reactions = {
            "power": "drop",
            "radiator": "warn",
            **(reactions or {}),
        }
        self.asked = []

    def get_roll_table(self, coord, times, *, rolls, prune=True, **kwargs):
        # Third-party
        from pandoravisibility.roll import RollCriterion, RollTable

        roll = float(u.Quantity(rolls, u.deg).value)
        self.asked.append(roll)
        minutes = np.rint((times - self.t0).to_value(u.min)).astype(int)
        n = minutes.size
        clear = (
            np.ones(n, dtype=bool)
            if self.boresight is None
            else np.asarray(self.boresight(minutes), dtype=bool)
        )
        angle = (
            self.radiator[roll](minutes)
            if roll in self.radiator
            else np.full(n, 120.0)
        )
        angle = np.asarray(angle, dtype=float)[np.newaxis]
        solar = np.full((1, n), float(self.solar.get(roll, 1.0)))
        criteria = [
            RollCriterion(
                "power", True, 0.0, self.roll_reactions["power"], None
            ),
            RollCriterion(
                "radiator", False, 0.0, self.roll_reactions["radiator"], None
            ),
        ]
        return RollTable(
            roll_degs=np.array([roll]),
            sample_weights=np.ones(n, dtype=int),
            boresight={"sun": clear, "earthlimb": np.ones(n, dtype=bool)},
            criteria=criteria,
            metric={"power": solar.mean(axis=1), "radiator": angle},
            passed={
                "power": np.ones(1, dtype=bool),
                "radiator": angle >= self.radiator_min,
            },
            score={"power": np.ones(1), "radiator": np.ones((1, n))},
            evaluated={
                "power": np.ones(1, dtype=bool),
                "radiator": np.ones(1, dtype=bool),
            },
            tracker_ok=[np.ones((1, n), dtype=bool)] * 2,
            solar=solar,
        )
