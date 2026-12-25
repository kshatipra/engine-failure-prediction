"""Downloads part FD001 of NASA's C-MAPSS turbofan engine data into data/."""

import urllib.request
from pathlib import Path

# A public copy of the NASA files on GitHub.
SOURCE = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"

Path("data").mkdir(exist_ok=True)
for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
    urllib.request.urlretrieve(SOURCE + name, Path("data") / name)
    print(f"Saved data/{name}")
