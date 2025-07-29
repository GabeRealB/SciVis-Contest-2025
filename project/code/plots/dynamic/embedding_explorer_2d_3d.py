#embeddingpanel
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update,ALL
import plotly.express as px
from plots.dynamic.framework import SelectableOptionsPanel  
from utils.cfg import embeddings  
import numpy as np
import plotly.graph_objs as go
from utils.cfg import original_dataframe,all_cluster_data

def get_dimensions(embeddings):
    return sorted(list(embeddings.keys()))

def get_methods(embeddings, dimension):
    return sorted(list(embeddings[dimension].keys()))

def get_names(embeddings, dimension, method):
    return sorted(list(embeddings[dimension][method].keys()))
  
import dash
from dash import html, dcc, Input, Output, State, MATCH, ALL, callback_context


def marker_sizes_from_clusters(
    shown_indices_actual, current_level_array, all_cluster_data, dim, method,
    min_size=4, ref_size=8, max_size=15, ref_N=30
):
    shown_indices_actual = np.asarray(shown_indices_actual)
    n = len(shown_indices_actual)
    sizes = np.full(n, min_size, dtype=float)
    if current_level_array is None:
        return sizes

    cluster_data = all_cluster_data[method]
    full_popout = cluster_data['full_popout_dict']
    level_reps = cluster_data['level_reps']
    current_level_array = np.asarray(current_level_array)

    rep_sizes = {}
    for lvl, reps in level_reps.items():
        for idx in reps:
            rep_key = (lvl, idx)
            N = 1
            popinfo = full_popout.get(rep_key)
            if popinfo:
                N = popinfo.get('total_members', 1)
            if N == 1:
                size = min_size
            elif N <= ref_N:
                size = min_size + (ref_size - min_size) * (N-1)/(ref_N-1)
            else:
                size = ref_size + (max_size - ref_size) * (N - ref_N)/(ref_N)
                size = min(size, max_size)
            rep_sizes[rep_key] = size

    levels_for_pts = current_level_array[shown_indices_actual]
    reps_per_level = {lvl: set(reps) for lvl, reps in level_reps.items()}

    for i, (idx, lvl) in enumerate(zip(shown_indices_actual, levels_for_pts)):
        if lvl in reps_per_level and idx in reps_per_level[lvl]:
            sizes[i] = rep_sizes.get((lvl, idx), min_size)
        else:
            sizes[i] = min_size
    return sizes
class EmbeddingsPanel(SelectableOptionsPanel):
    panel_type = "embeddings"

    def __init__(self, id=None, group='default'):
        super().__init__(title="Embeddings Explorer", id=id, group=group, width=2)

    def get_content(self, state=None):
        state = state or {}
        dims = get_dimensions(embeddings)
        dim_value = state.get('dimension', dims[0] if dims else None)
        method_list = get_methods(embeddings, dim_value) if dim_value else []
        method_value = state.get('method', method_list[0] if method_list else None)
        name_list = get_names(embeddings, dim_value, method_value) if (dim_value and method_value) else []
        name_value = state.get('name', name_list[0] if name_list else None)
        
        all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
        attr_dropdown = dcc.Dropdown(
            id={'type': 'embedding-weightedattrs-dropdown', 'index': self.id, 'group': self.group},
            options=[{'label': a, 'value': a} for a in all_attrs],
            value=state.get("weighted_attrs", all_attrs[8:10] if len(all_attrs) >= 10 else []),
            multi=True,
            placeholder="Select attribute(s)...",
            style={"minWidth": "180px", "marginLeft": "16px"}
        )
        weight_input = dcc.Input(
            id={'type': 'embedding-weights-input', 'index': self.id, 'group': self.group},
            value=state.get("weighted_weights", ','.join(['1'] * 2)),
            type="text",
            placeholder="Weights (comma separated)",
            style={"minWidth": "115px", "marginLeft": "10px"}
        )
        shown_indices = state.get("current_indices", list(range(len(original_dataframe))))
        return html.Div([
            html.Div([
                html.Div([
                    html.Label("Dimension"),
                    dcc.Dropdown(
                        id={'type': 'embedding-dimension-dropdown', 'index': self.id, 'group': self.group},
                        options=[{'label': d, 'value': d} for d in dims],
                        value=dim_value,
                        placeholder="Select 2d or 3d",
                        clearable=False,
                    ),
                ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'}),
                html.Div([
                    html.Label("Method"),
                    dcc.Dropdown(
                        id={'type': 'embedding-method-dropdown', 'index': self.id, 'group': self.group},
                        options=[{'label': m, 'value': m} for m in method_list],
                        value=method_value,
                        placeholder="Select Method",
                        clearable=False,
                    ),
                ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'}),
                html.Div([
                    html.Label("Embedding Name"),
                    dcc.Dropdown(
                        id={'type': 'embedding-name-dropdown', 'index': self.id, 'group': self.group},
                        options=[{'label': n, 'value': n} for n in name_list],
                        value=name_value,
                        placeholder="Select Embedding",
                        clearable=False,
                    ),
                ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'}),
            ], style={'display': 'flex', 'width': '100%', 'gap': '0px', 'marginBottom': '24px'}),
            html.Div([
                html.Label("Multi-Attribute Coloring:", style={'marginRight': '8px', 'whiteSpace': 'nowrap', 'alignSelf': 'center'}),
                attr_dropdown, # gets its own flex:2 (or 1) so it's wider than the label
                html.Label("Weights:", style={'margin': '0 8px 0 24px', 'whiteSpace': 'nowrap', 'alignSelf': 'center'}),
                weight_input
            ], style={
                'display': 'flex',
                'alignItems': 'center',
                "marginBottom": "12px",
                "marginTop": "0px",
                "gap": "0px",
                "width": "100%"
            }),
            # This is  the plot that is used for selection! 
            dcc.Graph(
                id={'type': f'{self.base_prefix}-plot', 'index': self.id, 'group': self.group},
                 
                style={'height': '700px', 'width': '100%', 'maxWidth': '100%'}
            ),
            dcc.Store(id={'type': 'panel-state-embeddings', 'index': self.id, 'group': self.group}),
            self.shown_indices_store(shown_indices),
        ])

def register_embeddings_panel_plot_callback(app): 
      


 
    
    @callback(
            Output({'type': 'selectable-options-panel-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
            Output({'type': 'selectable-options-panel-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            [
                Input({'type': 'selectable-options-panel-selection', 'index': MATCH, 'group': MATCH}, 'data'),
                Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'current-indices', 'group': MATCH}, 'data'),
                Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
                State({'type': 'selectable-options-panel-state', 'index': MATCH, 'group': MATCH}, 'data'),
                State({'type': 'current-level-array', 'group': MATCH}, 'data'),   
                State({'type': 'selected-algorithm', 'group': MATCH}, 'data')
            ]
        )
    def update_embedding_plot(
            selection_state,
            dim, method, name, weighted_attrs, weighted_weights,
            shown_indices,highlight_indices,panel_state,
            current_level_array, clustermethod
        ):
            if not (dim and method and name):
                return go.Figure(), []
            df = embeddings[dim][method][name]
            assert 'orig_idx' in df.columns, \
                "Each embedding DataFrame must have 'orig_idx' = global/original row index!"

            if not shown_indices:
                shown_indices = list(df['orig_idx'].values)

            filtered_embed = df[df['orig_idx'].isin(shown_indices)].copy()
            filtered_embed = filtered_embed.reset_index(drop=True)
            shown_indices_actual = filtered_embed['orig_idx'].tolist()
            show_clustersize = False
            if panel_state is not None and panel_state.get('show_clustersize'):
                show_clustersize = True
            # ----------- Marker size calculation -----------
            if show_clustersize and current_level_array is not None:
                sizes = marker_sizes_from_clusters(
                    shown_indices_actual,
                    current_level_array,
                    all_cluster_data,
                    dim,
                    clustermethod,
                    min_size=4,
                    ref_size=8,
                    max_size=15,
                    ref_N=30
                ) 
            else:
                sizes = 8
		

            marker_kwargs = dict(
                size=sizes,
                sizemode='diameter',
                line=dict(width=0)
            )
            highlight_color = 'red'
            nonhigh_color = 'rgba(0,0,0,0)'

            # In callback:
            if highlight_indices:
                highlight_mask = np.isin(shown_indices_actual, highlight_indices)
                marker_kwargs["line"] = dict(
                    width=np.where(highlight_mask, 1.5, 0),
                    color=np.where(highlight_mask, highlight_color, nonhigh_color)
                )
            else:
                marker_kwargs["line"] = dict(width=0)
             # -------- Weighted color  -----------
            all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
            weighted_attrs = weighted_attrs or all_attrs[:2]
            weighted_weights = weighted_weights or ','.join(['1'] * len(weighted_attrs))

            attrs_valid = [a for a in weighted_attrs if a in original_dataframe.columns]
            arrs = [original_dataframe.loc[shown_indices_actual, a].astype(float).values for a in attrs_valid]
            try:
                weights = [float(x.strip()) for x in (weighted_weights or "").split(",")]
            except Exception:
                weights = []
            while len(weights) < len(attrs_valid):
                weights.append(1.0)
            weights = np.array(weights[:len(attrs_valid)])
            if weights.sum() == 0:
                weights = np.ones(len(attrs_valid))
            weights = weights / weights.sum()
            for i in range(len(arrs)):
                _min, _max = arrs[i].min(), arrs[i].max()
                arrs[i] = (arrs[i] - _min) / (_max - _min + 1e-8)
            color_vals = np.sum([w * arr for w, arr in zip(weights, arrs)], axis=0)
            marker_kwargs['color'] = color_vals
            marker_kwargs['colorscale'] = 'Viridis'
            marker_kwargs['colorbar'] = dict(title="Weighted Mean")

            highlight_color = 'red'
            nonhigh_color = 'rgba(0,0,0,0)'

            # -------- marker line/color - workaround for 3D --------
            if highlight_indices:
                highlight_mask = np.isin(shown_indices_actual, highlight_indices)
                if dim == "3d":
                    marker_kwargs["line"] = dict(
                        width=2 if highlight_mask.any() else 0,
                        color=highlight_color if highlight_mask.any() else nonhigh_color
                    )
                else:
                    marker_kwargs["line"] = dict(
                        width=np.where(highlight_mask, 1.5, 0),
                        color=np.where(highlight_mask, highlight_color, nonhigh_color)
                    )
            else:
                marker_kwargs["line"] = dict(width=0)

            # ----------- Figure building -----------
            if dim == "3d" and filtered_embed.shape[1] >= 3:
                cols = filtered_embed.columns[:3]
                highlight_mask = np.isin(shown_indices_actual, highlight_indices) if highlight_indices else np.zeros(len(shown_indices_actual), dtype=bool)

                data = []
                # Non-highlighted points
                if (~highlight_mask).any():
                    group = filtered_embed.loc[~highlight_mask]
                    data.append(go.Scatter3d(
                        x=group[cols[0]],
                        y=group[cols[1]],
                        z=group[cols[2]],
                        mode='markers',
                        marker=dict(
                            size=marker_kwargs.get('size', 8),
                            color=color_vals[~highlight_mask],
                            colorscale='Viridis',
                            colorbar=dict(title="Weighted Mean"),
                            line=dict(width=0)
                        ),
                        name="Other"
                    ))

                # Highlighted points
                if highlight_mask.any():
                    group = filtered_embed.loc[highlight_mask]
                    data.append(go.Scatter3d(
                        x=group[cols[0]],
                        y=group[cols[1]],
                        z=group[cols[2]],
                        mode='markers',
                        marker=dict(
                            size=marker_kwargs.get('size', 8),
                            color=color_vals[highlight_mask],
                            colorscale='Viridis',
                            # Don't repeat colorbar for highlight
                            line=dict(width=4, color='red')
                        ),
                        name="Highlighted"
                    ))

                fig = go.Figure(data)
                fig.update_layout(
                    scene=dict(
                        xaxis_title=cols[0], yaxis_title=cols[1], zaxis_title=cols[2]
                    ),
                    height=800, width=1100,
                    margin=dict(l=30, r=30, t=40, b=10),
                    showlegend=False
                )
            else:
                cols = filtered_embed.columns[:2]
                fig = go.Figure(go.Scattergl(
                    x=filtered_embed[cols[0]], y=filtered_embed[cols[1]],
                    mode='markers',
                    marker=marker_kwargs,
                    # TODO other highlighting here if needed
                    unselected=dict(marker=dict(opacity=0.6))
                ))
                fig.update_layout(
                    xaxis_title=cols[0], yaxis_title=cols[1],
                    height=700, width=900,
                    margin=dict(l=30, r=30, t=40, b=10),
                    showlegend=False
                )

            # (the second return value is for updating our shown-indices store)
            return fig, shown_indices_actual
    # Dimension dropdown: update options and value
    @app.callback(
        Output({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-plot', 'index': MATCH, 'group': MATCH}, 'id')  # dummy trigger
    )
    def update_dimension_dropdown(_):
        dims = get_dimensions(embeddings)
        return [{'label': d, 'value': d} for d in dims], dims[0]if dims else None

    # Method dropdown: dependent on dimension
    @app.callback(
        Output({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    )
    def update_method_dropdown(dim_value):
        if not dim_value:
            return [], None
        methods = get_methods(embeddings, dim_value)
        return [{'label': m, 'value': m} for m in methods], methods[0]if methods else None

    # Name dropdown: dep. on dim+method  
    @app.callback(
        Output({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value')
    )
    def update_name_dropdown(dim_value, method_value):
        if not dim_value or not method_value:
            return [], None
        names = get_names(embeddings, dim_value, method_value)
        return [{'label': n, 'value': n} for n in names], names[0]if names else None
    

    @app.callback(
        Output({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
        [
            Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
        ],
        State({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
    )
    def persist_embeddings_panel_state(dim, method, name, weighted_attrs, weighted_weights, prev_state):
        print("persist embeddings otions")
        state = dict(prev_state or {})
        state['dimension'] = dim
        state['method'] = method
        state['name'] = name 
        state['weighted_attrs'] = weighted_attrs
        state['weighted_weights'] = weighted_weights
        return state