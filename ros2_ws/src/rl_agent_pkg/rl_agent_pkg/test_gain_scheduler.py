import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rl_agent_pkg.gain_scheduler import GainScheduler, KP_BOUNDS, KI_BOUNDS, KD_BOUNDS


def test_initial_gains():
    gs = GainScheduler(2.0, 0.5, 0.1)
    arr = gs.as_array()
    assert arr[0] == pytest.approx(2.0)
    assert arr[1] == pytest.approx(0.5)
    assert arr[2] == pytest.approx(0.1)


def test_delta_clipping():
    gs = GainScheduler(1.0, 0.1, 0.05)
    large_delta = np.array([999.0, 999.0, 999.0])
    gains = gs.apply_delta(large_delta)
    assert gains[0] <= KP_BOUNDS[1]
    assert gains[1] <= KI_BOUNDS[1]
    assert gains[2] <= KD_BOUNDS[1]


def test_lower_bound_enforced():
    gs = GainScheduler(0.5, 0.1, 0.05)
    large_neg = np.array([-999.0, -999.0, -999.0])
    gains = gs.apply_delta(large_neg)
    assert gains[0] >= KP_BOUNDS[0]
    assert gains[1] >= KI_BOUNDS[0]
    assert gains[2] >= KD_BOUNDS[0]


def test_reset():
    gs = GainScheduler(10.0, 5.0, 2.0)
    gs.reset(1.0, 0.1, 0.05)
    assert gs.kp == pytest.approx(1.0)
    assert gs.ki == pytest.approx(0.1)
    assert gs.kd == pytest.approx(0.05)


def test_routh_hurwitz_stable_nominal():
    gs = GainScheduler(2.5, 0.8, 0.3)
    assert gs.routh_hurwitz_stable(K=1.0, tau=1.0) is True


def test_routh_hurwitz_unstable_high_ki():
    gs = GainScheduler(1.0, 50.0, 0.0)
    assert gs.routh_hurwitz_stable(K=1.0, tau=1.0) is False


def test_set_absolute():
    gs = GainScheduler()
    gs.set_absolute(5.0, 2.0, 1.0)
    assert gs.kp == pytest.approx(5.0)
    assert gs.ki == pytest.approx(2.0)
    assert gs.kd == pytest.approx(1.0)
