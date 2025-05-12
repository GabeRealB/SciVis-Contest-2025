import math
from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import minmax_scale

from utils.algorithms import radviz_optimal_ft_order



def radviz(
    df: pd.DataFrame,
    features: List[str],
    colored_feature: str = None,
    optimize_order: bool = False,
    corr_dist: bool = False,
    dot_size: int = 2,
    dot_opacity: float = 1.0,
    limits: dict[str, tuple[float, float]] | str = None,
    title: str = None
) -> None:
    # get feature information used for the projection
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
    
    if corr_dist:
        # calculate angles according to correlation distances
        correlation_matrix = df[features].corr()
        distance_matrix = 1.0 - correlation_matrix.values
        
        # extract superdiagonal and append distance from last to first element (to complete circle)
        distances = distance_matrix[np.arange(len(distance_matrix) - 1), np.arange(1, len(distance_matrix))]
        distances = np.insert(distances, len(distances), distance_matrix[0, len(distances)])
        distances /= distances.sum() # normalize distances
        distances = np.cumsum(distances) # calculate cummulative distances
        
        angles = np.zeros_like(distances)
        angles[1:] = distances[:-1] * math.tau # calculate angles (with correct shifting)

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

    fig = go.Figure()
    
    # draw unit circle
    fig.add_shape(type="circle",
        xref="x", yref="y",
        x0=-1, y0=-1, x1=1, y1=1,
        line = {
            "width": 1
        },
        line_color="Black",
        opacity=0.2,
        layer="below"
    )

    # draw anchor points for the features
    fig.add_trace(
        go.Scatter(
            x = ft_pos["x"], 
            y = ft_pos["y"], 
            text = features,
            textfont = {
                "size": 14,
                "color": "black"
            },
            textposition = "top center", 
            mode = "markers+text", 
            marker = {
                "color": "gray",
                "size": 10
            },
            hoverinfo = "skip",
            showlegend = False
        )
    )
    
    # draw datapoints
    fig.add_trace(
        go.Scatter(
            x = projected["x"], 
            y = projected["y"], 
            mode = "markers", 
            marker = {
                "color": df[colored_feature] if colored_feature else "blue",
                "colorscale": "Viridis",
                "colorbar": {
                    "title": colored_feature
                },
                "size": dot_size,
                "opacity": dot_opacity
            },
            hoverinfo = "skip",
            showlegend = False
        )
    )

    fig.update_layout(
        title = {
            "text": title,
            "x": 0.5,
            "xanchor": "center"
        },
        yaxis=dict(scaleanchor="x", scaleratio=1, visible=False),
        xaxis=dict(constrain="domain", visible=False)
    )

    return fig
