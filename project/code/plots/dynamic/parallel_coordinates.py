from typing import List

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px



class ParallelCoordinatesPlotly:
    """
    This class encapsulates a parallel coordinates diagram implemented in plotly.

    Attributes
    ----------
    df : pandas.DataFrame
        The dataframe which contains the data-points to draw into the parallel coordinates diagram.
    features : typing.List[str]
        The list of features to use for the axes of the parallel coordinates. All given features have to be columns of df and may occur maximally once.
    color : str | typing.List[float]
        If not None, either a column name of df (then the values in this columns are used to color encode the corresponding poly lines for each row) or a list of values with len(list) = #rows in df (then the values in this list are used to color encode the corresponding poly lines for each row). If None, all poly lines will be drawn in blue. 
    color_scale : typing.List[str]
        A list of CSS-color strings which define a continuous color scale which is used to do the color encoding as described in the attribute 'color'. The plotly.express.colors submodules provide useful color scales. Also see the description for plotly.express.parallel_coordinates.color_continuous_scale.
    show_colormap : bool
        Whether to show the colormap in the diagram legend if a color_scale is (effectively) used.
    fig : plotly.graph_objects.Figure
        Holds the resulting figure as a plotly graph object. After changing certain attributes, a suitable update method needs to be invoked to refresh fig. No need to update immediately after constructor call.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        color: str | List[float] = None,
        color_scale: List[str] = px.colors.sequential.Viridis,
        show_colormap: bool = True
    ):
        """
        The parameters of the ParallelCoordinatesPlotly constructor are just used for the corresponding object attributes.
        It also invokes update_all(), so it is not necessary to invoke an update method as long as no attribute changes after the constructor call.
        If some attributes change, invoke a suitable update method to refresh the fig attribute.
        """

        self.df            : pd.DataFrame      = df
        self.features      : List[str]         = features
        self.color         : str | List[float] = color
        self.color_scale   : List[str]         = color_scale
        self.show_colormap : bool              = show_colormap
        
        self.fig           : go.Figure         = None

        self.update_all()


    def update_all(self) -> None:
        """
        Refreshes the fig attribute based on the values of all other attributes.
        """

        self.fig = px.parallel_coordinates(
            self.df,
            color=self.color,
            dimensions=self.features,
            color_continuous_scale=self.color_scale
        )

        self.fig.update_coloraxes(showscale=self.show_colormap)
