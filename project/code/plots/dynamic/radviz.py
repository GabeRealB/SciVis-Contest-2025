import json
import math
import copy
from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
import dash
from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL
from sklearn.preprocessing import minmax_scale

import utils.utils as utils
from utils.cfg import original_dataframe
from utils.algorithms import radviz_optimal_ft_order
from plots.dynamic.framework import Panel



class RadVizPlotly:
    """
    This class encapsulates a RadViz diagram implemented in plotly.

    Attributes
    ----------
    df : pandas.DataFrame
        The dataframe which contains the data-points to render into the RadViz.
    features : typing.List[str]
        The list of features to use for the anchor points in the RadViz (counter-clockwise). All given features have to be columns of df and may occur maximally once.
    colored_feature : str
        If not None, uses the given feature to color encode the projected RadViz data-points according to that feature using the Viridis color-scale. The given feature has to be a column of df and may not occur in the features (anchor points) list.
    feature_arrows : dict[str, tuple[float, float, float | str]]
        If not None, a dictionary with feature->(length, thickness, color) mapping which describes an arrow for each feature anchor point that will be drawn into the RadViz. length should be in [-1, 1] (directional), thickness should be in [0, 1], color should be either color strings or float values that will be mapped via a colormap.
    feature_arrows_color : str
        A name string for what the colors of the feature arrows mean if using color encoding. Primarily used for the caption of the colorbar.
    optimize_order : bool
        If True, uses Travelling-Salesman heuristics based on Pearson-Correlation to optimize the order of the features (anchor points) of the RadViz.
    corr_dist : bool
        If True, places anchor points around the RadViz such that the distance between them is proportional to the Pearson-Correlation of the corresponding features, rather than placing the anchor points with equal spacing around the circle. Two feature anchor points will be placed closer together if they have a more positive correlation, and further apart if they have a more negative correlation. 
    dot_size : int
        The size of the rendered RadViz points.
    dot_opacity : float
        The opacity of the rendered RadViz points. Useful to determine density of data-points at certain RadViz regions.
    selected_indices : typing.List[int]
        If not None, a list of indices (relative to df.index) of the datapoints that will be selected in the RadViz plot.
    marker_pos : dict[str, float]
        If not None, a dictionary with feature->value mapping that describes a marker point which will be drawn into the RadViz.
    marker_dir : dict[str, float]
        If not None, a dictionary with feature->value-direction mapping that describes a direction relative to the given marker_pos (must be not None) which will be drawn as an arrow into the RadViz.
    marked_points : typing.List[int]
        If not None, a list of indices of datapoints from the given dataframe, that will be highlighted in the RadViz.
    marked_points_color : typing.List[float]
        If not None, a list of values that will be mapped via the 'Jet' colorscale to color encode each of the marked_points (must be not None). If None and marked_points not None the marked_points will all be highlighted in red.
    limits : dict[str, tuple[float, float]] | str
        If not None, a dictionary with feature->(min, max) mapping which defines a value range for certain features of the features (anchor points) list (used for normalization). Alternatively "percentage" can be given as a string, which uses (0,100) as a range for all features in the features list. This is especially necessary (to get intuitive projections) if the anchor point features describe a distribution via percentages but the data-points in df do not cover the complete 0-100 range in each column.
    title : str
        An optional title for the resulting figure.
    fig : plotly.graph_objects.Figure
        Holds the resulting figure as a plotly graph object. After changing certain attributes, a suitable update method needs to be invoked to refresh fig. No need to update immediately after constructor call.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        colored_feature: str = None,
        feature_arrows: dict[str, tuple[float, float, float | str]] = None,
        feature_arrows_color: str = "",
        optimize_order: bool = False,
        corr_dist: bool = False,
        dot_size: int = 2,
        dot_opacity: float = 1.0,
        selected_indices: List[int] = None,
        marker_pos: dict[str, float] = None, 
        marker_dir: dict[str, float] = None,
        marked_points: List[int] = None,
        marked_points_color: List[float] = None,
        limits: dict[str, tuple[float, float]] | str = None,
        title: str = None
    ):
        """
        The parameters of the RadVizPlotly constructor are just used for the corresponding object attributes.
        It also invokes update_all(), so it is not necessary to invoke an update method as long as no attribute changes after the constructor call.
        If some attributes change, invoke a suitable update method to refresh the fig attribute.
        """

        self.df                     : pd.DataFrame                                 = df
        self.features               : List[str]                                    = features
        self.colored_feature        : str                                          = colored_feature
        self.feature_arrows         : dict[str, tuple[float, float, float | str]]  = feature_arrows
        self.feature_arrows_color   : str                                          = feature_arrows_color
        self.optimize_order         : bool                                         = optimize_order
        self.corr_dist              : bool                                         = corr_dist
        self.dot_size               : int                                          = dot_size
        self.dot_opacity            : float                                        = dot_opacity
        self.selected_indices       : List[int]                                    = selected_indices
        self.marker_pos             : dict[str, float]                             = marker_pos
        self.marker_dir             : dict[str, float]                             = marker_dir
        self.marked_points          : List[int]                                    = marked_points
        self.marked_points_color    : List[float]                                  = marked_points_color
        self.limits                 : dict[str, tuple[float, float]] | str         = limits
        self.title                  : str                                          = title
        
        self.fig                    : go.Figure                                    = None
        
        self.update_all()


    def update_all(self) -> None:
        """
        Refreshes the fig attribute based on the values of all other attributes.
        """

        df              = self.df
        features        = self.features.copy()
        optimize_order  = self.optimize_order
        colored_feature = self.colored_feature
        corr_dist       = self.corr_dist
        dot_size        = self.dot_size
        dot_opacity     = self.dot_opacity
        limits          = self.limits if not self.limits or isinstance(self.limits, str) else self.limits.copy()
        title           = self.title

        # get feature information used for the projection
        if optimize_order:
            features = radviz_optimal_ft_order(df[features])
        num_fts = len(features)
    
        # if all features are percentage values...
        if isinstance(limits, str) and limits == "percentage":
            limits = {}
            for f in features:
                limits[f] = (0, 100)

        # add marker row if needed
        marker_pos2 = None
        if self.marker_pos:
            df = pd.concat([df, pd.DataFrame([self.marker_pos])], ignore_index=True)
        
            # add marker direction row if needed
            if self.marker_dir:
                marker_pos2 = {
                    ft: self.marker_pos[ft] + self.marker_dir[ft]
                    for ft in self.features 
                }
                df = pd.concat([df, pd.DataFrame([marker_pos2])], ignore_index=True)
        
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
        projected_datapoints = projected_norm
        if self.marker_pos:
            projected_datapoints = projected_norm[:-1]
            if marker_pos2:
                projected_datapoints = projected_norm[:-2]

        projected = pd.DataFrame(
            projected_datapoints,
            columns=["x", "y"]
        )
        
        # get projected marker and remove temporary marker row if needed
        projected_marker = None
        projected_marker2 = None
        if self.marker_pos and marker_pos2:
            projected_marker  = (projected_norm.iloc[-2, 0], projected_norm.iloc[-2, 1])
            projected_marker2 = (projected_norm.iloc[-1, 0], projected_norm.iloc[-1, 1])
            df = df.iloc[:-2]
        elif self.marker_pos:
            projected_marker = (projected_norm.iloc[-1, 0], projected_norm.iloc[-1, 1])
            df = df.iloc[:-1]
    
        # translate global selected indices to local indices
        selected_indices = None
        if self.selected_indices is not None:
            glob_to_loc_idx = {df.index.tolist()[i]: i for i in range(len(df))}
            selected_indices = [glob_to_loc_idx[i] for i in self.selected_indices]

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

        # draw feature arrows if needed
        if self.feature_arrows:
            
            # draw inner feature arrow ring
            ring_size = 0.25
            ring_radius = 1 + ring_size
            fig.add_shape(type="circle",
                xref="x", yref="y",
                x0=-ring_radius, y0=-ring_radius, x1=ring_radius, y1=ring_radius,
                line = {
                    "width": 1
                },
                line_color="Black",
                opacity=1.0,
                layer="below"
            )

            # draw outer feature arrow ring
            ring_radius_outer = 1 + ring_size*2
            fig.add_shape(type="circle",
                xref="x", yref="y",
                x0=-ring_radius_outer, y0=-ring_radius_outer, x1=ring_radius_outer, y1=ring_radius_outer,
                line = {
                    "width": 1
                },
                line_color="Black",
                opacity=0.2,
                layer="below"
            ) 
            
            need_colorbar = False
            colorbar_min = float("inf")
            colorbar_max = float("-inf")

            arrow_colors = [self.feature_arrows[features[i]][2] for i in range(len(features))]

            for i in range(len(features)):
                if isinstance(arrow_colors[i], float):
                    need_colorbar = True
                    if arrow_colors[i] < colorbar_min:
                        colorbar_min = arrow_colors[i]
                    if arrow_colors[i] > colorbar_max:
                        colorbar_max = arrow_colors[i]

            for i in range(len(features)):
                arrow_props = self.feature_arrows[features[i]]
                
                length_threshold = 0.1

                arrow_length = arrow_props[0]
                arrow_width  = arrow_props[1] * 30 
                arrow_color  = arrow_props[2]

                if isinstance(arrow_color, float):
                    arrow_color = sample_colorscale("Bluered", [(arrow_color - colorbar_min) / (colorbar_max - colorbar_min)])[0]

                if abs(arrow_length) < length_threshold:
                    if arrow_length < 0:
                        arrow_length = -length_threshold
                    else:
                        arrow_length = length_threshold

                x0 = ft_pos["x"].iloc[i] + math.cos(angles[i]) * ring_size
                y0 = ft_pos["y"].iloc[i] + math.sin(angles[i]) * ring_size 
                x1 = x0 + math.cos(angles[i]) * arrow_length * ring_size 
                y1 = y0 + math.sin(angles[i]) * arrow_length * ring_size 

                fig.add_annotation(
                    x=x1, y=y1,
                    ax=x0, ay=y0,
                    xref="x", yref="y",
                    axref="x", ayref="y",
                    showarrow=True,
                    text = "",
                    arrowhead=0,      # Style of arrowhead
                    arrowsize=1,      # Relative size of arrowhead
                    arrowwidth=arrow_width if arrow_width > 1.0 else 1.0, # Thickness of arrow line
                    arrowcolor=arrow_color,
                )
    
            if need_colorbar:
                # fake trace to get a color bar
                fig.add_trace(go.Scatter(
                    x=[None],
                    y=[None],
                    mode='markers',
                    marker=dict(
                        color=np.linspace(colorbar_min, colorbar_max, 100),
                        colorscale='Bluered',
                        cmin=colorbar_min,
                        cmax=colorbar_max,
                        size=0.1,
                        colorbar=dict(
                            x=1.3,
                            title=dict(
                                text = self.feature_arrows_color,
                                side = "right"
                            ),
                        ),
                        showscale=True,
                    ),
                    showlegend=False,
                    hoverinfo='none'
                )) 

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
                text = ["df@" + str(idx) for idx in df.index.tolist()], 
                mode = "markers", 
                marker = {
                    "color": df[colored_feature] if colored_feature else "blue",
                    "colorscale": "Viridis",
                    "colorbar": {
                        "title": dict(
                            text=colored_feature,
                            side="right" if colored_feature else None
                        )
                    },
                    "size": dot_size,
                    "opacity": dot_opacity
                },
                hoverinfo = "skip",
                showlegend = False,
                selectedpoints = selected_indices if selected_indices is not None else list(range(len(df))),
                name="datapoints"
            ),
        )

        # draw markers for marked points if needed
        if self.marked_points is not None:
            fig.add_trace(
                go.Scatter(
                    x = projected["x"].iloc[self.marked_points], 
                    y = projected["y"].iloc[self.marked_points], 
                    mode = "markers", 
                    marker = {
                        "color": self.marked_points_color if self.marked_points_color else "red",
                        "colorscale": "Jet",
                        "size": dot_size + 5
                    },
                    hoverinfo = "skip",
                    showlegend = False
                )
            )

        # draw marker if needed
        if self.marker_pos:
            fig.add_trace(
                go.Scatter(
                    x = [projected_marker[0]], 
                    y = [projected_marker[1]], 
                    mode = "markers", 
                    marker = {
                        "color": "red",
                        "size": 10,
                    },
                    hoverinfo = "skip",
                    showlegend = False
                )
            )

            # draw marker direction if needed
            if marker_pos2:
                #fig.add_trace(
                #    go.Scatter(
                #        x = [projected_marker2[0]], 
                #        y = [projected_marker2[1]], 
                #        mode = "markers", 
                #        marker = {
                #            "color": "green",
                #            "size": 10,
                #        },
                #        hoverinfo = "skip",
                #        showlegend = False
                #    )
                #)

                fig.add_annotation(
                    x=projected_marker2[0], y=projected_marker2[1],
                    ax=projected_marker[0], ay=projected_marker[1],
                    xref="x", yref="y",
                    axref="x", ayref="y",
                    showarrow=True,
                    arrowhead=3,      # Style of arrowhead
                    arrowsize=1.5,      # Relative size of arrowhead
                    arrowwidth=2, # Thickness of arrow line
                    arrowcolor="red"
                )
    
        fig.update_layout(
            title = {
                "text": title,
                "x": 0.5,
                "xanchor": "center"
            },
            yaxis=dict(scaleanchor="x", scaleratio=1, visible=False),
            xaxis=dict(constrain="domain", visible=False),
            plot_bgcolor="#ffffff"
        )
    
        self.fig = fig


class RadVizViewer:
    """
    This class is just for testing purposes as of now.
    It is a proposal draft for how preconfigured dash views/elements could be encapsulated in a class.
    """

    def __init__(
        self, 
        app: dash.Dash,
        dataframes: dict[str, pd.DataFrame],
        feature_categories: dict[str, list[str]],
        name: str
    ):
        self.name = name
        self._register_callbacks(app)
       
        if len(dataframes) == 0:
            raise ValueError("dataframes dictionary for RadViz may not be empty")
        self.dataframes = dataframes

        self.ft_categories = feature_categories
        
        self.first_df = next(iter(self.dataframes.values()))


    def layout(self) -> html.Div:
        return html.Div([
            html.Label("Dataset:"),
            dcc.Dropdown(
                id=f"{self.name}-radviz-in-dataframe",
                options=[
                    {"label": ds, "value": ds} for ds in self.dataframes.keys()
                ],
                value=next(iter(self.dataframes)),
                clearable = False,
                disabled = len(self.dataframes) == 1
            ),
            html.Label("Feature Category:"),
            dcc.Dropdown(
                id=f"{self.name}-radviz-in-feature-category",
                options=[
                    {"label": cat, "value": cat}
                    for cat in self.ft_categories.keys()
                ],
                value=next(iter(self.ft_categories)),
                clearable=False,
                disabled = len(self.ft_categories) < 2
            ),
            html.Label("Colored Feature:"),
            dcc.Dropdown(
                id=f"{self.name}-radviz-in-colored-feature",
                options=[
                    {"label": ft, "value": ft}
                    for ft in list(self.first_df.columns)
                ],
                value=None,
                clearable=True
            ),
            html.Label("Dot Size:"),
            dcc.Slider(
                id=f"{self.name}-radviz-in-dotsize",
                min = 1,
                max = 10,
                step = 1,
                value = 2,
            ),
            html.Label("Dot Opacity:"),
            dcc.Slider(
                id=f"{self.name}-radviz-in-dot-opacity",
                min = 0.01,
                max = 1.0,
                step = 0.01,
                value = 1.0,
                marks = {i / 100.0: (str(i) + "%" if i % 5 == 0 else "") for i in range(1, 101, 1)}
            ),
            dcc.Checklist(
                id=f"{self.name}-radviz-in-bools",
                options=[
                    {"label": "Optimize Feature Order with TSP heuristics", "value": "optimize"},
                    {"label": "Use correlation-based distances", "value": "corr_dist"}
                ],
                value=[]
            ),
            dcc.Graph(
                id=f"{self.name}-radviz-out-graph",
                style={"width": "100%", "height": "80vh"}
            )
        ])


    def _register_callbacks(self, app: dash.Dash) -> None:
        @app.callback(
            Output(f"{self.name}-radviz-out-graph", "figure"),
            Input(f"{self.name}-radviz-in-dataframe", "value"),
            Input(f"{self.name}-radviz-in-feature-category", "value"),
            Input(f"{self.name}-radviz-in-colored-feature", "value"),
            Input(f"{self.name}-radviz-in-dotsize", "value"),
            Input(f"{self.name}-radviz-in-dot-opacity", "value"),
            Input(f"{self.name}-radviz-in-bools", "value")
        )
        def update_radviz(dataset, feature_category, colored_feature, dot_size, dot_opacity, bools):
            fts = self.ft_categories[feature_category]
            all_fts = copy.deepcopy(fts)
            ft_arrows = None
        
            if colored_feature:
                all_fts.append(colored_feature)
                corr_matrix = self.dataframes[dataset][all_fts].corr()
                ft_arrows = {
                    ft: (corr_matrix.loc[ft, colored_feature], 1.0, "green") 
                    for ft in all_fts
                }
        
            limits = None
        
            if feature_category in [
                "Inputs", 
                "Chemistry", 
                "Chemistry (without Al)",
                "Chemistry (without Al, order manually optimized)",
                "Microstructure (Volume Fractions)"
            ]:
                limits = "percentage"

            radviz = RadVizPlotly(
                self.dataframes[dataset][all_fts],
                fts,
                feature_arrows = ft_arrows,
                colored_feature = colored_feature,
                optimize_order = "optimize" in bools,
                corr_dist = "corr_dist" in bools, 
                dot_size = dot_size,
                dot_opacity = dot_opacity,
                limits = limits
            )
        
            return radviz.fig 


class RadVizPanel(Panel):
    panel_type="radviz"

    def __init__(self, id=None, group="default"):
        super().__init__(title="RadViz", id=id, group=group, width = 1)
    
    
    def get_layout(self, state=None) -> html.Div:
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-radviz', 'index': self.id, 'group': self.group}),

            dcc.Checklist(
                id={"type": "radviz-show-config", "index": self.id, "group": self.group},
                options=[
                    {"label": "Show Configuration", "value": "show-config"}
                ],
                value=state.get("show-config", [])
            ),

            html.Div(
                id={"type": "radviz-config", "index": self.id, "group": self.group},
                style={"display": "none"},
                children = [
                    html.Div([
                        dcc.Input(
                            id={"type": "radviz-title", "index": self.id, "group": self.group},
                            type="text",
                            placeholder="Enter a Title and Press Enter...",
                            value=state.get("title", None),
                            style={"width": "100%"}
                        ),
                    ]),
                    html.Label("Anchor Points:"),
                    dcc.Dropdown(
                        id={"type": "radviz-anchor-points", "index": self.id, "group": self.group},
                        options=["Input Space", "Selected Features"],
                        value=state.get("anchor-points", "Input Space"),
                        clearable=False
                    ),
                    html.Label("Colored Feature:"),
                    dcc.Dropdown(
                        id={"type": "radviz-colored-feature", "index": self.id, "group": self.group},
                        options=state.get("colored-feature-options", []),
                        value=state.get("colored-feature", None),
                        clearable=True
                    ),
                    html.Label("Dot Size:"),
                    dcc.Slider(
                        id={"type": "radviz-dotsize", "index": self.id, "group": self.group},
                        min = 1,
                        max = 10,
                        step = 1,
                        value = state.get("dotsize", 2),
                    ),
                    html.Label("Dot Opacity:"),
                    dcc.Slider(
                        id={"type": "radviz-dotopacity", "index": self.id, "group": self.group},
                        min = 0.01,
                        max = 1.0,
                        step = 0.01,
                        value = state.get("dotopacity", 1.0),
                        marks = {i / 100.0: (str(i) + "%" if i % 5 == 0 else "") for i in range(1, 101, 1)}
                    ),
                    dcc.Checklist(
                        id={"type": "radviz-bools", "index": self.id, "group": self.group},
                        options=[
                            {"label": "Show Correlation/Sensitivity/Volatility of Colored Feature Based on Inputs", "value": "show-sens-vol-corr", "disabled": True},
                            {"label": "Show Selected Input/Target Mixture", "value": "show-mixture"},
                            {"label": "Show Sampled Datapoints on Selected Input Segment", "value": "show-sampled-datapoints"},
                            {"label": "Optimize Anchor Point Order", "value": "optimize-order"},
                            {"label": "Correlation-Based Anchor Point Distances", "value": "corr-dist"}
                        ],
                        value=state.get("bools", ["show-mixture", "show-sampled-datapoints"])
                    ),
                ]
            ), 

            dcc.Graph(
                id={"type": "radviz-graph", "index": self.id, "group": self.group},
                style={"width": "100%", "height": "80vh"}
            )
        ])
        return base_layout


inpt_fts = utils.get_categories(original_dataframe)["Inputs"]
inpt_sens_vol_corr = None
with open("../data/inpt_sens-vol-corr_dict.json") as json_file:
    inpt_sens_vol_corr = json.load(json_file)


def register_callbacks_radviz(app):
    @app.callback(
        Output({"type": "radviz-graph", "index": ALL, "group": MATCH}, "figure"),
        Output({"type": "selected-datapoint-indices", "group": MATCH}, "data",allow_duplicate=True),
        State({"type": "radviz-graph", "index": ALL, "group": MATCH}, "id"),
        State({"type": "radviz-graph", "index": ALL, "group": MATCH}, "figure"),
        Input({"type": "current-columns", "group": MATCH}, "data"),
        Input({"type": "selected-datapoint-indices", "group": MATCH}, "data"),
        Input({"type": "radviz-graph", "index": ALL, "group": MATCH}, "selectedData"),
        Input({"type": "current-indices", "group": MATCH}, "data"),
        Input({"type": "selected-input-mixture", "group": MATCH}, "data"),
        Input({"type": "selected-target-mixture", "group": MATCH}, "data"),
        Input({"type": "sampled-datapoint-ids", "group": MATCH}, "data"),
        Input({"type": "sampled-datapoint-indices", "group": MATCH}, "data"),
        Input({"type": "radviz-anchor-points", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "radviz-colored-feature", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "radviz-bools", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "radviz-dotsize", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "radviz-dotopacity", "index": ALL, "group": MATCH}, "value"),
        State({"type": "radviz-title", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "radviz-title", "index": ALL, "group": MATCH}, "n_submit"),
        Input({"type": "radviz-title", "index": ALL, "group": MATCH}, "n_blur"),
    )
    def update_radviz(
        all_ids,
        all_figs,
        selected_features,
        current_selection,
        new_selection,
        df_indices, 
        inpt_mixture, 
        target_mixture, 
        sample_ids, 
        sample_indices,
        all_anchor_points,
        all_colored_feature,
        all_bools, 
        all_dotsize, 
        all_dotopacity,
        all_title,
        all_title_submit,
        all_title_unfocus
    ):
        def update_single_radviz(idx, sel):
            current_fig = all_figs[idx]
            anchor_points = all_anchor_points[idx]
            colored_feature = all_colored_feature[idx]
            bools = all_bools[idx]
            dotsize = all_dotsize[idx]
            dotopacity = all_dotopacity[idx]
            title = all_title[idx]
            title_submit = all_title_submit[idx]
            title_unfocus = all_title_unfocus[idx]

            if not df_indices:
                return go.Figure()

            if anchor_points == "Selected Features" and (selected_features is None or len(selected_features) == 0):
                return go.Figure()

            if ctx.triggered_id["type"] == "radviz_title" and title_submit < 1 and title_unfocus < 1:
                return current_fig 
            
            df = original_dataframe.iloc[df_indices]

            marker_dir = None

            ft_arrows = None

            if "show-sens-vol-corr" in bools:
                isvc_entry = inpt_sens_vol_corr[colored_feature]

                ft_arrows = {
                    ft: (isvc_entry[ft]["correlation"], isvc_entry[ft]["volatility"], isvc_entry[ft]["sensitivity"])
                    for ft in inpt_fts
                }

            if inpt_mixture is not None and target_mixture is not None:
                marker_dir = {
                    ft: target_mixture[ft] - inpt_mixture[ft]
                    for ft in inpt_fts
                }

            radviz = RadVizPlotly(
                df, 
                inpt_fts if anchor_points == "Input Space" else selected_features,
                colored_feature = colored_feature,
                feature_arrows = ft_arrows,
                feature_arrows_color = "Sensitivity of Inputs on " + colored_feature if ft_arrows is not None else None,
                selected_indices = sel,
                marker_pos = inpt_mixture if "show-mixture" in bools else None,
                marker_dir = marker_dir if "show-mixture" in bools else None, 
                marked_points = sample_indices if "show-sampled-datapoints" in bools else None,
                marked_points_color = sample_ids if "show-sampled-datapoints" in bools else None,
                optimize_order = "optimize-order" in bools,
                corr_dist = "corr-dist" in bools,
                dot_size = dotsize,
                dot_opacity = dotopacity,
                title = title,
                limits = "percentage"
            )

            return radviz.fig

        def update_all_radviz():
            for i in range(len(all_ids)):
                all_figs[i] = update_single_radviz(i, current_selection)

        print("\n\n\nupdate_radviz:")
        print(f"{ctx.triggered_id}")

        if ctx.triggered_id is None or "index" not in ctx.triggered_id:
            update_all_radviz()
            return all_figs, current_selection

        to_update = []
        out_selection = current_selection

        group = ctx.triggered_id["group"]
        index = ctx.triggered_id["index"]
        selected_data_prop = f'{{"group":"{group}","index":"{index}","type":"radviz-graph"}}.selectedData'
        if selected_data_prop in ctx.triggered_prop_ids and len(ctx.triggered_prop_ids) == 1:
            triggered = -1
            for i in range(len(all_ids)):
                if all_ids[i]["index"] == index:
                    triggered = i
                    break
            if triggered == -1:
                return all_figs, current_selection
            current_fig = all_figs[triggered]

            if current_fig is None:
                return all_figs, current_selection 

            datapoints = -1
            for i in range(len(current_fig["data"])):
                if "name" in current_fig["data"][i] and current_fig["data"][i]["name"] == "datapoints":
                    datapoints = i
            dp_trace = current_fig["data"][datapoints]
            sel_loc = dp_trace["selectedpoints"] if "selectedpoints" in dp_trace else None
            point_indices = dp_trace["text"]
            sel_glob = [int(point_indices[loc_idx][3:]) for loc_idx in sel_loc] if sel_loc is not None else None
            
            out_selection = sel_glob
            to_update = [i for i in range(len(all_ids)) if i != triggered]
        
        else:
            for i in range(len(all_ids)):
                if all_ids[i]["index"] == ctx.triggered_id["index"] or all_figs[i] is None:
                    to_update.append(i)

        for i in to_update:
            all_figs[i] = update_single_radviz(i, out_selection)

        return all_figs, out_selection


    @app.callback(
        Output({"type": "radviz-config", "index": MATCH, "group": MATCH}, "style"),
        Input({"type": "radviz-show-config", "index": MATCH, "group": MATCH}, "value")
    )
    def update_radviz_config_visibility(show_config):
        if len(show_config) > 0:
            return {"display": "block"}
        else:
            return {"display": "none"}


    @app.callback(
        Output({"type": "radviz-colored-feature", "index": MATCH, "group": MATCH}, "options"),
        Input({"type": "current-columns", "group": MATCH}, "data"),
    )
    def update_radviz_colored_feature_options(selected_features):
        return [
            {"label": ft, "value": ft}
            for ft in (selected_features or [])
        ]


    @app.callback(
        Output({"type": "radviz-bools", "index": MATCH, "group": MATCH}, "options"),
        State({"type": "radviz-bools", "index": MATCH, "group": MATCH}, "options"),
        Input({"type": "radviz-anchor-points", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-colored-feature", "index": MATCH, "group": MATCH}, "value"),
    )
    def update_radviz_available_bools(bools, anchor_points, colored_feature):
        show_sens_vol_corr_idx = -1
        show_mixture_idx = -1
        for i in range(len(bools)):
            if bools[i]["value"] == "show-sens-vol-corr":
                show_sens_vol_corr_idx = i
            elif bools[i]["value"] == "show-mixture":
                show_mixture_idx = i

        bools[show_sens_vol_corr_idx]["disabled"] = colored_feature is None or anchor_points != "Input Space" or colored_feature in inpt_fts
        bools[show_mixture_idx]["disabled"] = anchor_points != "Input Space"

        return bools


    @app.callback(
        Output({"type": "radviz-bools", "index": MATCH, "group": MATCH}, "value"),
        State({"type": "radviz-bools", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-anchor-points", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-colored-feature", "index": MATCH, "group": MATCH}, "value"),
    )
    def enforce_radviz_bools_legality(bools, anchor_points, colored_feature):

        if (colored_feature is None or anchor_points != "Input Space" or colored_feature in inpt_fts) and "show-sens-vol-corr" in bools:
            bools.remove("show-sens-vol-corr")

        if (anchor_points != "Input Space" and "show-mixture" in bools):
            bools.remove("show-mixture")

        return bools


    @app.callback(
        Output({"type": "panel-state-radviz", "index": MATCH, "group": MATCH}, "data"),
        State({"type": "panel-state-radviz", "index": MATCH, "group": MATCH}, "data"),
        Input({"type": "radviz-show-config", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-anchor-points", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-colored-feature", "index": MATCH, "group": MATCH}, "options"),
        Input({"type": "radviz-colored-feature", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-bools", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-dotsize", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-dotopacity", "index": MATCH, "group": MATCH}, "value"),
        State({"type": "radviz-title", "index": MATCH, "group": MATCH}, "value"),
        Input({"type": "radviz-title", "index": MATCH, "group": MATCH}, "n_submit"),
        Input({"type": "radviz-title", "index": MATCH, "group": MATCH}, "n_blur"),
    )
    def persist_radviz(
        prev_state, 
        show_config,
        anchor_points,
        colored_feature_opt,
        colored_feature,
        bools, 
        dotsize, 
        dotopacity,
        title,
        title_submit,
        title_unfocus
    ):
        if ctx.triggered_id["type"] == "radviz_title" and title_submit < 1 and title_unfocus < 1:
            return prev_state
        
        state = dict(prev_state or {})
        
        state["show-config"] = show_config 
        state["anchor-points"] = anchor_points 
        state["colored-feature-options"] = colored_feature_opt
        state["colored-feature"] = colored_feature
        state["bools"] = bools 
        state["dotsize"] = dotsize
        state["dotopacity"] = dotopacity
        state["title"] = title
        
        return state
