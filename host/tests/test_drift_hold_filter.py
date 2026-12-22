import numpy as np

from wiikart.ml.policy import BUTTON_OUTPUTS, STEER_BINS, ControlFilter, PolicyConfig


def test_live_filter_holds_drift_for_the_minimum_time():
    f = ControlFilter(PolicyConfig(item_period_s=0, recovery_enabled=False, wheelie_enabled=False,
                                   drift_min_hold_s=1.0))
    steer = np.full(STEER_BINS, 1 / STEER_BINS)
    on = np.array([0.9 if n in ("accelerate", "drift") else 0.0 for n in BUTTON_OUTPUTS])
    off = np.array([0.9 if n == "accelerate" else 0.0 for n in BUTTON_OUTPUTS])
    assert "drift" in f.update(steer, on, 0.0)[1]
    assert "drift" in f.update(steer, off, 0.5)[1]          # too early to let go
    assert "drift" not in f.update(steer, off, 1.1)[1]
    assert "drift" not in f.update(steer, off, 1.2)[1]


def _filter(**kw):
    return ControlFilter(PolicyConfig(item_period_s=0, recovery_enabled=False, wheelie_enabled=False,
                                      recovery_arm_s=2.0, **kw))


def test_model_reverse_only_when_the_picture_is_still():
    steer = np.full(STEER_BINS, 1 / STEER_BINS)
    gas = np.array([0.9 if n == "accelerate" else 0.0 for n in BUTTON_OUTPUTS])
    brake = np.array([0.9 if n in ("accelerate", "brake") else 0.0 for n in BUTTON_OUTPUTS])
    f = _filter(model_reverse=True, model_reverse_max_s=3.0)
    assert f.update(steer, gas, 0.0, motion=5.0)[1] == {"accelerate"}
    assert f.update(steer, brake, 1.0, motion=0.5)[1] == {"accelerate"}       # not armed yet (race start)
    assert f.update(steer, brake, 3.0, motion=5.0)[1] == {"accelerate"}       # moving: no reverse
    assert f.update(steer, brake, 4.0, motion=0.5)[1] == {"brake"}            # stopped: reverse
    assert f.update(steer, brake, 5.0, motion=6.0)[1] == {"brake"}            # backing up: keep going
    assert f.update(steer, brake, 7.1, motion=6.0)[1] == {"accelerate"}       # longest reverse is over
    assert f.update(steer, gas, 8.0, motion=0.5)[1] == {"accelerate"}         # the model stopped asking
    off = _filter()                                                            # off by default
    off.update(steer, gas, 0.0, motion=5.0)
    assert off.update(steer, brake, 4.0, motion=0.5)[1] == {"accelerate"}
