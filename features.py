"""Loads the engine data and prepares it for the model."""

import pandas as pd

SENSORS = [f"sensor_{number}" for number in range(1, 22)]
COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + SENSORS

# A new engine shows no wear, so nobody could say if it has 200 or 300 flights left.
# Everything above this limit is therefore treated as "still healthy".
MAX_REMAINING = 125


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def add_remaining_cycles(data: pd.DataFrame) -> pd.Series:
    """In the training data every engine runs until it fails, so its last cycle is the failure."""
    last_cycle = data.groupby("engine")["cycle"].transform("max")
    return (last_cycle - data["cycle"]).clip(upper=MAX_REMAINING)


def useful_sensors(data: pd.DataFrame) -> list[str]:
    """Sensors that never change cannot help the model."""
    return [name for name in SENSORS if data[name].std() > 1e-6]


def make_features(data: pd.DataFrame, sensors: list[str], window: int = 20) -> pd.DataFrame:
    """For every sensor: the average of the last flights, and how it changed over that time.

    Only the past is used, because in real life the future is unknown too.
    """
    groups = data.groupby("engine")[sensors]
    average = groups.transform(lambda values: values.rolling(window, min_periods=1).mean())
    change = average - groups.transform(
        lambda values: values.rolling(window, min_periods=1).mean().shift(window).bfill().fillna(values.iloc[0]))
    return average.add_suffix("_average").join(change.add_suffix("_change"))
