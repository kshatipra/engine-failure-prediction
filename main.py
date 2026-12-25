"""Predicts how many flights an engine has left before it fails."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from features import MAX_REMAINING, add_remaining_cycles, load, make_features, useful_sensors


def main():
    if not Path("data/train_FD001.txt").exists():
        raise SystemExit("Please run this first: python3 download_data.py")

    train = load("data/train_FD001.txt")
    sensors = useful_sensors(train)
    train_x, train_y = make_features(train, sensors), add_remaining_cycles(train)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=0, n_jobs=-1)
    model.fit(train_x, train_y)

    # The test engines stop some time before they fail. NASA gives the true answer in a file.
    test = load("data/test_FD001.txt")
    is_last_cycle = ~test.duplicated("engine", keep="last")
    predicted = model.predict(make_features(test, sensors)[is_last_cycle])
    truth = np.loadtxt("data/RUL_FD001.txt").clip(max=MAX_REMAINING)

    always_average = np.full(len(truth), train_y.mean())
    print(f"Trained on {train.engine.nunique()} engines, tested on {len(truth)} other engines")
    for name, guess in (("Always guessing the average", always_average), ("Random forest", predicted)):
        print(f"{name}: off by {mean_absolute_error(truth, guess):.1f} flights on average "
              f"(RMSE {root_mean_squared_error(truth, guess):.1f})")

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    left.scatter(truth, predicted, color="#1f77b4", alpha=0.7)
    left.plot([0, MAX_REMAINING], [0, MAX_REMAINING], color="black", linestyle="--", label="perfect")
    left.set_xlabel("flights really left")
    left.set_ylabel("flights predicted")
    left.set_title("Every dot is one test engine")
    left.legend()

    best = np.argsort(model.feature_importances_)[-8:]
    right.barh(train_x.columns[best], model.feature_importances_[best], color="#1f77b4")
    right.set_title("What the model looks at most")
    figure.tight_layout()
    figure.savefig("docs/result.png", dpi=110)
    print("Saved docs/result.png")


if __name__ == "__main__":
    main()
