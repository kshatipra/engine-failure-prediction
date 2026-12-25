import pandas as pd

from features import MAX_REMAINING, SENSORS, add_remaining_cycles, make_features, useful_sensors


def engines(lengths, value=lambda engine, cycle: cycle):
    """Makes small fake engines, one per entry in lengths."""
    rows = [{"engine": engine, "cycle": cycle, **{name: 1.0 for name in SENSORS},
             "sensor_2": float(value(engine, cycle))}
            for engine, length in enumerate(lengths, start=1) for cycle in range(1, length + 1)]
    return pd.DataFrame(rows)


def test_remaining_cycles_count_down_to_zero_for_each_engine():
    assert add_remaining_cycles(engines([3, 2])).tolist() == [2, 1, 0, 1, 0]


def test_remaining_cycles_are_limited():
    assert add_remaining_cycles(engines([300])).max() == MAX_REMAINING


def test_constant_sensors_are_dropped():
    assert useful_sensors(engines([5])) == ["sensor_2"]


def test_average_uses_only_the_last_cycles():
    features = make_features(engines([4]), ["sensor_2"], window=2)
    assert features["sensor_2_average"].tolist() == [1.0, 1.5, 2.5, 3.5]


def test_features_never_look_into_the_future():
    long = make_features(engines([50]), ["sensor_2"], window=5)
    short = make_features(engines([30]), ["sensor_2"], window=5)
    pd.testing.assert_frame_equal(long.iloc[:30], short)


def test_one_engine_does_not_influence_the_next():
    features = make_features(engines([5, 5], value=lambda engine, cycle: engine * 100), ["sensor_2"])
    assert features["sensor_2_average"].iloc[5] == 200.0
    assert (features["sensor_2_change"] == 0).all()
