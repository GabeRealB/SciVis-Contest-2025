from typing import List

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

import utils.cfg as cfg
import utils.utils as utils



class ParallelCoordinatesPlotly:
    
    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        colored_feature: str
    ):
        self.df              : pd.DataFrame = df
        self.features        : List[str]    = features
        self.colored_feature : str          = colored_feature
        
        self.fig             : go.Figure    = None

        self.update_all()


    def update_all(self) -> None:
        self.fig = px.parallel_coordinates(
            self.df,
            color=self.colored_feature,
            dimensions=self.features,
            color_continuous_scale=px.colors.diverging.Tealrose
        )



def parallel_coordinates_input_mixture_vs_param(param: str) -> ParallelCoordinatesPlotly:
    pc = ParallelCoordinatesPlotly(
        cfg.dataframe,
        utils.get_categories(cfg.dataframe)["Inputs"],
        colored_feature = param
    )

    return pc
