import sys
from typing import List

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.colors import sample_colorscale
from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel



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
    selected_indices : typing.List[int]
        If not None, a list of indices (relative to df.index) of the datapoints that will be selected in the PC-plot.
    fig : plotly.graph_objects.Figure
        Holds the resulting figure as a plotly graph object. After changing certain attributes, a suitable update method needs to be invoked to refresh fig. No need to update immediately after constructor call.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        color: str | List[float] = None,
        color_scale: List[str] = px.colors.sequential.Viridis,
        show_colormap: bool = True,
        selected_indices: List[int] = None,
    ):
        """
        The parameters of the ParallelCoordinatesPlotly constructor are just used for the corresponding object attributes.
        It also invokes update_all(), so it is not necessary to invoke an update method as long as no attribute changes after the constructor call.
        If some attributes change, invoke a suitable update method to refresh the fig attribute.
        """

        self.df               : pd.DataFrame      = df
        self.features         : List[str]         = features
        self.color            : str | List[float] = color
        self.color_scale      : List[str]         = color_scale
        self.show_colormap    : bool              = show_colormap
        self.selected_indices : List[int]         = selected_indices
        
        self.fig              : go.Figure         = None

        self.update_all()


    def update_all(self) -> None:
        """
        Refreshes the fig attribute based on the values of all other attributes.
        """
        
        def_col = "#1f77b4"
        unsel_col = "#808080"

        color = self.color
        colorscale = self.color_scale
        color_ft = None

        if isinstance(color, str):
            color_ft = color
            color = list(self.df[color])
        
        color_ids = np.arange(len(self.df))
        colors = np.full(shape=len(self.df), fill_value=def_col)
        
        colormin = None
        colormax = None
        if color is not None:
            values = np.array(color)
            colormin = values.min()
            colormax = values.max()
            
            scaler = MinMaxScaler()
            norm_vals = scaler.fit_transform(values.reshape(-1, 1)).flatten()

            if colormin == colormax:
                norm_vals = np.full(shape=len(self.df), fill_value=0.5)
             
            mapped_cols = sample_colorscale(colorscale, norm_vals)
            colors = np.array(mapped_cols)

        dimensions = [dict(label=ft, values=self.df[ft]) for ft in self.features]

        if self.selected_indices is not None:
            df_index = self.df.index.tolist()
            glob2loc_idx = {df_index[i]: i for i in range(len(self.df))}
            
            sel_indices = [glob2loc_idx[i] for i in self.selected_indices]
            unsel_indices = [i for i in range(len(self.df)) if i not in sel_indices]

            df_sel = self.df.iloc[sel_indices]
            colors_sel = colors[sel_indices]

            df_unsel = self.df.iloc[unsel_indices]
            colors_unsel = colors[unsel_indices]
            colors_unsel[:] = unsel_col

            df_combined = pd.concat([df_unsel, df_sel], ignore_index=True)
            colors_combined = np.append(colors_unsel, colors_sel)
            
            dimensions = [dict(label=ft, values=df_combined[ft]) for ft in self.features]
            colors = colors_combined

        self.fig = go.Figure(data=
            go.Parcoords(
                line = dict(
                    color = color_ids,
                    cmin = 0,
                    cmax = len(self.df)-1,
                    colorscale = colors,
                    showscale=False,
                ),
                unselected = dict(
                    line = dict(
                        color = unsel_col,
                        opacity = 1,
                    )
                ),
                dimensions=dimensions
            )
        )
        
        # make colorbar
        if color is not None:
            self.fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(
                    colorscale=colorscale,
                    cmin=colormin,
                    cmax=colormax,
                    colorbar=dict(
                        title=color_ft,
                        len=0.75,
                        x=1.05
                    ),
                    color=color,
                    showscale=True
                ),
                hoverinfo='none',
                showlegend=False
            ))

            self.fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(visible=False),
                yaxis=dict(visible=False)
            )


class ParallelCoordinatesPanel(Panel):
    panel_type="parallel_coordinates"

    def __init__(self, id=None, group="default"):
        super().__init__(title="Parallel Coordinates", id=id, group=group, width=1)

    
    def get_layout(self, state=None) -> html.Div:
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-parallel_coordinates', 'index': self.id, 'group': self.group}),
            
            html.Label("Colored Feature:"),
            dcc.Dropdown(
                id={"type": "parallel_coordinates-colored-feature", "index": self.id, "group": self.group},
                options=state.get("colored-feature-options", []),
                value=state.get("colored-feature", None),
                clearable=True
            ),    
            
            html.Div([
                dcc.Graph(
                    id={"type": "parallel_coordinates-graph", "index": self.id, "group": self.group},
                    style={"width": "100%", "height": "80vh"}
                ),

                html.Div(
                    id={"type": "parallel_coordinates-avoid-interaction", "index": self.id, "group": self.group},
                    style={
                        "position": "absolute",
                        "top": 0,
                        "left": 0,
                        "width": "100%",
                        "height": "100%",
                        "zIndex": 100,
                        "backgroundColor": "rgba(0,0,0,0.05)",
                        "pointerEvents": "all",  # blocks interaction
                        "display": "none"
                    }
                ),
            ], style = {"position": "relative", "width": "100%", "height": "100%"}),

            html.Button(
                "Reset Selection",
                id={"type": "parallel_coordinates-reset-selection", "index": self.id, "group": self.group}
            )
        ])
        return base_layout


@callback(
    Output({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "figure"),
    Output({"type": "selected-datapoint-indices", "group": MATCH}, "data", allow_duplicate=True),
    Output({"type": "parallel_coordinates-avoid-interaction", "index": ALL, "group": MATCH}, "style"),
    State({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "id"),
    State({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "figure"),
    State({"type": "parallel_coordinates-avoid-interaction", "index": ALL, "group": MATCH}, "style"),
    Input({"type": "selected-datapoint-indices", "group": MATCH}, "data"),
    Input({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "restyleData"),
    Input({"type": "current-indices", "group": MATCH}, "data"),
    Input({"type": "current-columns", "group": MATCH}, "data"),
    Input({"type": "parallel_coordinates-colored-feature", "index": ALL, "group": MATCH}, "value"),
    Input({"type": "parallel_coordinates-reset-selection", "index": ALL, "group": MATCH}, "n_clicks"),
    prevent_initial_call = True
)
def update_parallel_coordinates(
    all_ids,
    all_figs,
    all_avoid_interact,
    current_selection,
    all_new_selection,
    df_indices,
    features,
    all_colored_feature,
    all_reset_selection,
):
    def update_single_pc(idx, sel):
        colored_feature = all_colored_feature[idx]
        avoid_interact = all_avoid_interact[idx]

        if not df_indices:
            return go.Figure()
        
        df = original_dataframe.iloc[df_indices]

        pc = ParallelCoordinatesPlotly(
            df,
            features,
            color = colored_feature,
            selected_indices = sel
        )

        if sel is None:
            avoid_interact["display"] = "none"
        else:
            avoid_interact["display"] = "block"

        return pc.fig, avoid_interact

    def update_all_pc(sel=current_selection):
        for i in range(len(all_ids)):
            all_figs[i], all_avoid_interact[i] = update_single_pc(i, sel)

    print("\n\n\nupdate_parallel_coordinates:")
    
    if df_indices is None or features is None:
        return all_figs, current_selection, all_avoid_interact

    if ctx.triggered_id is None or "index" not in ctx.triggered_id:
        update_all_pc()
        return all_figs, current_selection, all_avoid_interact

    if ctx.triggered_id["type"] == "parallel_coordinates-reset-selection":
        update_all_pc(None)
        return all_figs, None, all_avoid_interact

    group = ctx.triggered_id["group"]
    index = ctx.triggered_id["index"]
    selected_data_prop = f'{{"group":"{group}","index":"{index}","type":"parallel_coordinates-graph"}}.restyleData'
    if selected_data_prop in ctx.triggered_prop_ids and len(ctx.triggered_prop_ids) == 1:
        #handle new selection
        print("a new selection was made")
        
        #find the figure in which the new selection was made
        triggered = -1
        for i in range(len(all_ids)):
            if all_ids[i]["index"] == index:
                triggered = i
                break
        if triggered == -1:
            return all_figs, current_selection, all_avoid_interact
        current_fig = all_figs[triggered]

        if current_fig is None:
            return all_figs, current_selection, all_avoid_interact 
        
        #find dictionary with dimension info in the figure data
        dict_with_dims = -1
        for i in range(len(current_fig["data"])):
            if "dimensions" in current_fig["data"][i]:
                dict_with_dims = i
                break

        dimensions = current_fig["data"][dict_with_dims]["dimensions"]
        
        #get a dictionary that maps each feature to its constraint ranges
        dim_labels = [dim_dict["label"] for dim_dict in dimensions]
        dim_constraints = [(dim_dict["constraintrange"] if "constraintrange" in dim_dict else None) for dim_dict in dimensions]
        dim_constraints = [(ctr if ctr is None or isinstance(ctr[0], list) else [ctr]) for ctr in dim_constraints] #should contain only lists of ranges or None
        dim_lbl2constraint = dict(zip(dim_labels, dim_constraints))
        print(f"figure selection data: {dim_lbl2constraint}")

        #get the rows in the current dataframe that match the above constraint ranges
        df = original_dataframe.iloc[df_indices]
        mask = pd.Series(True, index=df.index)
        for ft, ctr in dim_lbl2constraint.items():
            if ctr is not None:
                inner_mask = pd.Series(False, index=df.index)
                for rng in ctr:
                    inner_mask |= df[ft].between(rng[0], rng[1])
                mask &= inner_mask
        df = df[mask]
        sel_indices = df.index.tolist()
        #print(f"selected subdataframe: {df}")
        #print(f"selected indices: {sel_indices}")

        for i in range(len(all_ids)):
            if i != triggered:
                all_figs[i], all_avoid_interact[i] = update_single_pc(i, sel_indices)

        return all_figs, sel_indices, all_avoid_interact

    else:
        for i in range(len(all_ids)):
            if all_ids[i]["index"] == ctx.triggered_id["index"] or all_figs[i] is None:
                all_figs[i], all_avoid_interact[i] = update_single_pc(i, current_selection)

    return all_figs, current_selection, all_avoid_interact


@callback(
    Output({"type": "parallel_coordinates-colored-feature", "index": MATCH, "group": MATCH}, "options"),
    Input({"type": "current-columns", "group": MATCH}, "data"),
)
def update_parallel_coordinates_colored_feature_options(selected_features):
    return [
        {"label": ft, "value": ft}
        for ft in (selected_features or [])
    ]


@callback(
    Output({"type": "panel-state-parallel_coordinates", "index": MATCH, "group": MATCH}, "data"),
    State({"type": "panel-state-parallel_coordinates", "index": MATCH, "group": MATCH}, "data"),
    Input({"type": "parallel_coordinates-colored-feature", "index": MATCH, "group": MATCH}, "options"),
    Input({"type": "parallel_coordinates-colored-feature", "index": MATCH, "group": MATCH}, "value"),
)
def persist_parallel_coordinates(
    prev_state, 
    colored_feature_opt,
    colored_feature,
):
    state = dict(prev_state or {})
    
    state["colored-feature-options"] = colored_feature_opt
    state["colored-feature"] = colored_feature
    
    return state
