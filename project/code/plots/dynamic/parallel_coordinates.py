from typing import List

import plotly.express as px

import utils.cfg as cfg
import utils.utils as utils



def parallel_coordinates(features: List[str], colored_feature: str) -> None:
    df = cfg.dataframe
    fig = px.parallel_coordinates(
        df, 
        color=colored_feature, 
        dimensions=features,
        color_continuous_scale=px.colors.diverging.Tealrose,
    )
    fig.show()


def parallel_coordinates_input_mixture_vs_param(param: str) -> None:
    parallel_coordinates(
        utils.get_categories(cfg.dataframe)["Inputs"],
        param
    )
