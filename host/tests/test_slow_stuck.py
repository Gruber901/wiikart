import numpy as np

from wiikart.ml.policy import BUTTON_OUTPUTS, STEER_BINS, ControlFilter, PolicyConfig, SlowAverage, looks_still

STEER = np.full(STEER_BINS, 1 / STEER_BINS)
GAS = np.array([0.9 if n == "accelerate" else 0.0 for n in BUTTON_OUTPUTS])


def test_slow_average_needs_a_full_window():
    a = SlowAverage(1.0)
    assert a.update(1.0, 0.0) is None
    assert a.update(1.0, 0.5) is None
    assert a.update(0.0, 1.0) == 2 / 3
    assert a.update(0.0, 1.9) == 0.0          # older readings dropped


def test_slow_detector_replaces_picture_motion():
    c = PolicyConfig(stuck_slow_threshold=0.9)
    assert looks_still(c, motion=15.0, slow=0.95)       # pinned while drifting: busy picture, but slow
    assert not looks_still(c, motion=0.5, slow=0.2)
    assert looks_still(c, motion=0.5, slow=None)        # no detector: motion as before
    assert looks_still(c, motion=None, slow=None) is None


def test_stuck_recovery_fires_on_slow_despite_busy_picture():
    f = ControlFilter(PolicyConfig(item_period_s=0, wheelie_enabled=False, recovery_arm_s=2.0,
                                   stuck_after_s=1.5, stuck_slow_window_s=1.0))
    t, fired = 0.0, None
    while t < 12.0:
        slow = 0.1 if t < 4.0 else 0.97          # driving, then pinned on a fence
        _, acts = f.update(STEER, GAS, t, motion=15.0, slow_prob=slow)
        if "brake" in acts and fired is None:
            fired = t
        t += 1 / 30
    assert fired is not None and 5.0 < fired < 7.0
