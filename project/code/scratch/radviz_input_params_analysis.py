import sys
import os
import warnings
import math
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import minmax_scale

import utils.utils as utils
from plots.static.radviz import radviz



def get_radviz_projection(df, limits = "percentage"):
    # get feature information used for the projection
    features = list(df.columns)
    num_fts = len(features)

    # if all features are percentage values...
    if isinstance(limits, str) and limits == "percentage":
        limits = {}
        for f in features:
            limits[f] = (0, 100)

    # add dummy rows (with min and max values) if custom feature ranges are given to ensure correct normalization
    if limits:
        min_row = df.min()
        max_row = df.max()

        df.loc[len(df)] = min_row
        df.loc[len(df)] = max_row

        for c in limits:
            df.loc[len(df)-2, c] = limits[c][0]
            df.loc[len(df)-1, c] = limits[c][1]

    # normalize values in the given dataframe for correct projection
    X = pd.DataFrame(minmax_scale(df[features]), columns=features)

    # remove dummy rows if custom feature ranges were given
    if limits:
        df = df.iloc[:-2]
        X = X.iloc[:-2]
    
    # calculate feature positions
    angles = [math.tau * (i / num_fts) for i in range(num_fts)]
    ft_pos = pd.DataFrame({
        ft: [math.cos(t), math.sin(t)] for ft, t in zip(features, angles)
    }, index=["x", "y"]).T

    # project all datapoints into radviz space
    ft_sum = X.sum(axis=1).values
    safe_sum = np.where(np.abs(ft_sum) < 1e-8, 1.0, ft_sum)
    X_np = X.values
    projected_raw = X_np @ ft_pos
    projected_norm = projected_raw / safe_sum[:, np.newaxis]
    projected_norm[np.abs(ft_sum) < 1e-8] = [0.0, 0.0]
    projected = pd.DataFrame(projected_norm, columns=["x", "y"])
    
    return projected



df = utils.load_data_to_dataframe()

projection = get_radviz_projection(df[["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]])

r = np.sqrt(projection["x"]**2 + projection["y"]**2)
theta = np.arctan2(projection["y"], projection["x"])
theta_deg = np.degrees(theta)

polar_projection = pd.DataFrame({
    "r": r,
    "theta": theta_deg
})

df["id"] = range(len(df)) # add row id
df["color"] = [0]*len(df) # add color id
df["x"] = projection["x"]
df["y"] = projection["y"]
df["r"] = polar_projection["r"]
df["theta"] = polar_projection["theta"]

count = len(df) 

subset = df.iloc[0:count]

coloring = "6082[%]"
colors = [0]
c = 0
steps = 0 
for i in range(1, count):
    if subset.at[i, coloring] > subset.at[i - 1, coloring]:
        steps += 1
    if steps == 8:
        steps = 0
        c += 1
    colors.append(c)

subset["color"] = colors

radviz(
    subset[["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]", "color"]],
    limits="percentage",
    colored_feature = "color",
    dot_opacity = 1,
    dot_size = 5,
    title = "Input Parameters"
)

# List of columns to plot
columns = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]", "r", "theta"]

# Create figure and subplots
fig, axes = plt.subplots(nrows=len(columns), ncols=1, figsize=(10, 12), sharex=True)

# Normalize id values for color mapping
norm = plt.Normalize(subset["color"].min(), subset["color"].max())
cmap = plt.cm.viridis

for ax, col in zip(axes, columns):
    sc = ax.scatter(subset["id"], subset[col], c=subset["color"], cmap=cmap, norm=norm, s=10, alpha=1)
    ax.set_ylabel(col)
    ax.grid(True)

axes[-1].set_xlabel("id")

# Add a shared colorbar
#fig.colorbar(sc, ax=axes, orientation='vertical', label='id')

plt.tight_layout()
plt.show()
