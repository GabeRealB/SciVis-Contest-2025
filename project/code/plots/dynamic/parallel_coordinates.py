import sys
from typing import List

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.colors import sample_colorscale
from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL

from utils.cfg import original_dataframe, GLOBAL_MIN, GLOBAL_MAX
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
        use_global_ranges: bool = False,  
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
        self.use_global_ranges = use_global_ranges  
        self.fig              : go.Figure         = None

        self.update_all()

 
    def update_all(self) -> None:
        """
        Refreshes the fig attribute based on the values of all other attributes.
        """
        df = self.df
        if self.selected_indices is not None:
            df = original_dataframe.iloc[self.selected_indices]

        self.fig = px.parallel_coordinates(
            df,
            color=self.color,
            dimensions=self.features,
            color_continuous_scale=self.color_scale
        )
        self.fig.update_coloraxes(showscale=self.show_colormap)

        # If requested, set each dimension's range to global dataset min/max.
        if self.use_global_ranges and self.fig.data:
            for trace in self.fig.data:
                if getattr(trace, "type", None) == "parcoords":
                    dims = trace.dimensions
                    try:
                        # Graph objects style (Parcoords.Dimension objects)
                        for dim in dims:
                            label = getattr(dim, "label", None)
                            if label in GLOBAL_MIN and label in GLOBAL_MAX:
                                dim.update(range=[GLOBAL_MIN[label], GLOBAL_MAX[label]])
                    except Exception:
                        print("EXCEOT")
                        # Fallback for dict-like access
                        new_dims = []
                        for d in dims:
                            label = d.get("label")
                            if label in GLOBAL_MIN and label in GLOBAL_MAX:
                                d["range"] = [GLOBAL_MIN[label], GLOBAL_MAX[label]]
                            new_dims.append(d)
                        trace.dimensions = new_dims
                    break

class ParallelCoordinatesPanel(Panel):
    panel_type="parallel_coordinates"

    def __init__(self, id=None, state=None):
        super().__init__(title="Parallel Coordinates", id=id, width=1, state=state)

    
    def get_layout(self, state=None) -> html.Div:
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-parallel_coordinates', 'index': self.id, 'group': self.group}),
            
            dcc.Store(id={'type': 'parallel_coordinates-feature-permutation', 'index': self.id, 'group': self.group}),
            
            html.Label("Colored Feature:"),
            dcc.Dropdown(
                id={"type": "parallel_coordinates-colored-feature", "index": self.id, "group": self.group},
                options=state.get("colored-feature-options", []),
                value=state.get("colored-feature", None),
                clearable=True
            ),    
            html.Label("Axis ranges:"),
            dcc.RadioItems(
            id={"type": "parallel_coordinates-global-range-mode", "index": self.id, "group": self.group},
            options=[
            {"label": "Subset (auto)", "value": "local"},
            {"label": "Global (min/max)", "value": "global"},
            ],
            value=state.get("axis-range-mode", "local"),
            inline=True,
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
    Output({"type": "parallel_coordinates-feature-permutation", "index": ALL, "group": MATCH}, "data"),
    State({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "id"),
    State({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "figure"),
    State({"type": "parallel_coordinates-avoid-interaction", "index": ALL, "group": MATCH}, "style"),
    State({"type": "parallel_coordinates-feature-permutation", "index": ALL, "group": MATCH}, "data"),
    Input({"type": "selected-datapoint-indices", "group": MATCH}, "data"),
    Input({"type": "parallel_coordinates-graph", "index": ALL, "group": MATCH}, "restyleData"),
    Input({"type": "current-indices", "group": MATCH}, "data"),
    Input({"type": "current-columns", "group": MATCH}, "data"),
    Input({"type": "parallel_coordinates-colored-feature", "index": ALL, "group": MATCH}, "value"),
    Input({"type": "parallel_coordinates-reset-selection", "index": ALL, "group": MATCH}, "n_clicks"),
    Input({"type": "parallel_coordinates-global-range-mode", "index": ALL, "group": MATCH}, "value"), # NEW
    prevent_initial_call = True
)
def update_parallel_coordinates(
    all_ids,
    all_figs,
    all_avoid_interact,
    all_ft_perm,
    current_selection,
    all_new_selection,
    df_indices,
    features,
    all_colored_feature,
    all_reset_selection,
    all_range_modes, # NEW
    ):
    print("update_parallel_coordinates PARACOORDS")

    def update_single_pc(idx, sel):
        colored_feature = all_colored_feature[idx]
        avoid_interact = all_avoid_interact[idx]
        ft_perm = all_ft_perm[idx]
        range_mode = (all_range_modes[idx] if all_range_modes and len(all_range_modes) > idx else "local") or "local" # NEW
        use_global_ranges = (range_mode == "global") # NEW

        if (ft_perm is None or set(ft_perm) != set(features)):
            ft_perm = features

        if not df_indices:
            return go.Figure(), avoid_interact, ft_perm

        df = original_dataframe.iloc[df_indices]

        pc = ParallelCoordinatesPlotly(
            df,
            ft_perm,
            color=colored_feature,
            selected_indices=sel,
            use_global_ranges=use_global_ranges, # NEW
            )

        if sel is None:
            avoid_interact["display"] = "none"
        else:
            avoid_interact["display"] = "block"

        return pc.fig, avoid_interact, ft_perm

    def update_all_pc(sel=current_selection):
        for i in range(len(all_ids)):
            all_figs[i], all_avoid_interact[i], all_ft_perm[i] = update_single_pc(i, sel)

    #print("\n\n\nupdate_parallel_coordinates:")
    
    if df_indices is None or features is None:
        return all_figs, current_selection, all_avoid_interact, all_ft_perm

    if ctx.triggered_id is None or "index" not in ctx.triggered_id:
        update_all_pc()
        return all_figs, current_selection, all_avoid_interact, all_ft_perm

    if ctx.triggered_id["type"] == "parallel_coordinates-reset-selection":
        update_all_pc(None)
        return all_figs, None, all_avoid_interact, all_ft_perm

    group = ctx.triggered_id["group"]
    index = ctx.triggered_id["index"]
    selected_data_prop = f'{{"group":"{group}","index":"{index}","type":"parallel_coordinates-graph"}}.restyleData'
    if selected_data_prop in ctx.triggered_prop_ids and len(ctx.triggered_prop_ids) == 1:
        #handle new selection or feature permutation
        
        #find the figure in which the new selection/feature permutation was made
        triggered = -1
        for i in range(len(all_ids)):
            if all_ids[i]["index"] == index:
                triggered = i
                break
        if triggered == -1:
            return all_figs, current_selection, all_avoid_interact, all_ft_perm
        current_fig = all_figs[triggered]
        new_sel_dat = all_new_selection[triggered]

        if current_fig is None:
            return all_figs, current_selection, all_avoid_interact, all_ft_perm

        dim_dat = None
        for i in range(len(new_sel_dat)):
            if "dimensions" in new_sel_dat[i]:
                dim_dat = new_sel_dat[i]
                break
        
        if dim_dat is not None:
            #handle feature permutation
            #print("a feature permutation occured")
            dims = dim_dat["dimensions"][0]
            ft_perm = [d["label"] for d in dims]
            all_ft_perm[triggered] = ft_perm

            return all_figs, current_selection, all_avoid_interact, all_ft_perm
        
        #handle new selection
        #print("a new selection was made")
        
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
        #print(f"figure selection data: {dim_lbl2constraint}")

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
                all_figs[i], all_avoid_interact[i], all_ft_perm[i] = update_single_pc(i, sel_indices)

        return all_figs, sel_indices, all_avoid_interact, all_ft_perm

    else:
        for i in range(len(all_ids)):
            if all_ids[i]["index"] == ctx.triggered_id["index"] or all_figs[i] is None:
                all_figs[i], all_avoid_interact[i], all_ft_perm[i] = update_single_pc(i, current_selection)

    return all_figs, current_selection, all_avoid_interact, all_ft_perm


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
    Input({"type": "parallel_coordinates-global-range-mode", "index": MATCH, "group": MATCH}, "value"),  
)
def persist_parallel_coordinates(
    prev_state,
    colored_feature_opt,
    colored_feature,
    axis_range_mode,  
    ):
    state = dict(prev_state or {})
    state["colored-feature-options"] = colored_feature_opt
    state["colored-feature"] = colored_feature
    state["axis-range-mode"] = axis_range_mode or "local"  
    return state
