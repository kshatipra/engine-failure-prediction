# Engine failure prediction

How many flights does a jet engine have left before it fails? This project answers that from sensor data, using NASA's C-MAPSS dataset (simulated turbofan engines).

![Predicted and real number of flights left](docs/result.png)

| | Average error | RMSE |
|---|---|---|
| Always guessing the average | 34.8 flights | 41.9 |
| Random forest | 9.6 flights | 13.4 |

Trained on 100 engines and tested on 100 others. The prediction is best close to the failure, which is also when it matters most.

## Run it

```
pip install -r requirements.txt
python3 download_data.py
python3 main.py
```

## How it works

1. In the training data every engine runs until it fails, so the number of flights left can be counted backwards.
2. Everything above 125 is treated as 125. A new engine shows no wear yet, so the sensors can't tell 150 from 250.
3. Sensors that never change are removed.
4. For the other sensors, `features.py` calculates the average of the last 20 flights and how much it has changed. Single values are too noisy.
5. A random forest learns the connection.

The features only look at the past. If they used later flights, the results would look great and mean nothing. There is a test for that (`pytest`).

## Good to know

This is only the first and easiest part of the dataset (FD001), with one flight condition and one type of failure. The test values are limited to 125 as well, so compare the RMSE only with results that do the same.

Data: A. Saxena and K. Goebel, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames, 2008. The download script uses a public copy on GitHub.
