from typing import List

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px



class ParallelCoordinatesPlotly:
    
    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        color: str | List[float] = None,
        color_scale: List[str] = px.colors.sequential.Viridis,
        show_colormap: bool = True
    ):
        self.df            : pd.DataFrame      = df
        self.features      : List[str]         = features
        self.color         : str | List[float] = color
        self.color_scale   : List[str]         = color_scale
        self.show_colormap : bool              = show_colormap
        
        self.fig           : go.Figure         = None

        self.update_all()


    def update_all(self) -> None:
        self.fig = px.parallel_coordinates(
            self.df,
            color=self.color,
            dimensions=self.features,
            color_continuous_scale=self.color_scale
        )

        self.fig.update_coloraxes(showscale=self.show_colormap)
