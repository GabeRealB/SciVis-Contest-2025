import math
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from sklearn.preprocessing import minmax_scale
from utils.cfg import *

from utils.utils import *
from utils.algorithms import radviz_optimal_ft_order



def radviz(
    df: pd.DataFrame,
    colored_feature: str = None,                         # feature used for color encoded dots (if none, all dots are blue)
    optimize_order: bool = False,                        # whether to use TSP to optimize the feature ordering
    dot_size: int = 1,
    dot_opacity: float = 1.0,
    limits: dict[str, tuple[float, float]] | str = None, # range for each feature used for normalization (or "percentage" if all features in [0,100])
    title: str = None,
    filename: str = None                                 # filename for saved figure (if None, figure is just shown)
) -> None:
    # get feature information used for the projection
    features = list(df.columns)
    if colored_feature:
        features.remove(colored_feature)
    if optimize_order:
        features = radviz_optimal_ft_order(df[features])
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
    
    fig, ax = plt.subplots(figsize=(10,6))

    # draw anchor points for the features
    plt.scatter(ft_pos["x"], ft_pos["y"], c="gray")
    for i, lbl in enumerate(features):
        spacing = 0.03
        x = ft_pos["x"][i] + spacing
        y = ft_pos["y"][i] + spacing
        x_align = "left"
        y_align = "bottom"
        
        if abs(x) < 1e-8:
            x_align="center"
            x -= spacing
        elif x < 0:
            x_align="right"
            x -= 2*spacing

        if abs(y) < 1e-8:
            y_align="center"
            y -= spacing
        elif y < 0:
            y_align="top"
            y -= 2*spacing
        
        plt.text(x, y, lbl, fontsize=9, ha=x_align, va=y_align)

    # draw datapoints
    colors = (0.0, 0.0, 1.0, dot_opacity)
    colormap = cm.get_cmap("viridis")
    color_values = None
    norm = None

    if colored_feature:
        color_values = df[colored_feature]
        norm = mcolors.Normalize(vmin=color_values.min(), vmax=color_values.max())
        colors = colormap(norm(color_values))
        colors[:, -1] = dot_opacity
    
    sc = plt.scatter(projected["x"], projected["y"], c=colors, s=dot_size)

    if colored_feature:
        sm = cm.ScalarMappable(cmap=colormap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label=colored_feature)

    plt.axis("off")
    plt.axis("equal")

    if title:
        plt.title(title)
    
    if filename:
        plt.savefig(out(filename) + ".png")
    else:
        plt.show()

    plt.close()

