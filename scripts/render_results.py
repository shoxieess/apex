"""Render the last three real map buffers from a completed inference run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run_directory", type=Path)
args = parser.parse_args()
with np.load(args.run_directory / "latest_maps.npz") as maps:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for axis, name in zip(axes, ["attraction", "exploration", "obstacle"]):
        values = maps[name]
        if name == "attraction":
            values = values[..., 0]
        projection = values.max(axis=2)
        artist = axis.imshow(projection.T, origin="lower", cmap="viridis")
        axis.set_title(name.capitalize() + " (max over height)")
        axis.set_xlabel("X grid (5 m / cell)")
        axis.set_ylabel("Y grid (5 m / cell)")
        figure.colorbar(artist, ax=axis, shrink=0.7)
    target = args.run_directory / "maps.png"
    figure.savefig(target, dpi=160)
    print(target)
