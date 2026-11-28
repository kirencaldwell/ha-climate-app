import os, sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "custom_components", "room_climate"))
import sensorwatch  # noqa: E402

NOW = datetime(2026, 11, 28, 12, 0)


def series(err, n=36, spacing_min=10, jitter=0.2):
    return [(NOW - timedelta(minutes=spacing_min * i), err + (jitter if i % 2 else -jitter)) for i in range(n)]


def test_a_sensor_far_from_the_model_is_flagged_with_its_direction():
    out = sensorwatch.assess({"living": series(-2.5), "kitchen": series(0.3)}, NOW)
    assert set(out) == {"living"}
    assert out["living"]["dir"] == "warmer" and out["living"]["bias"] < -2
    assert sensorwatch.assess({"x": series(+2.0)}, NOW)["x"]["dir"] == "colder"


def test_small_bias_few_samples_or_mixed_sign_are_not_flagged():
    assert not sensorwatch.assess({"a": series(-1.0)}, NOW)                      # under the threshold
    assert not sensorwatch.assess({"a": series(-3.0, n=10)}, NOW)                # too little evidence
    mixed = [(NOW - timedelta(minutes=10 * i), -3.5 if i % 3 else 2.5) for i in range(36)]  # mean -1.5 but swings both ways
    assert not sensorwatch.assess({"a": mixed}, NOW)


def test_only_the_recent_window_counts():
    old = [(NOW - timedelta(hours=10) - timedelta(minutes=10 * i), -3.0) for i in range(40)]
    assert not sensorwatch.assess({"a": old}, NOW)
