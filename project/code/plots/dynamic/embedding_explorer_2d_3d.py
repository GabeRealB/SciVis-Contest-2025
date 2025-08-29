#embeddingpanel
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update,ALL
import plotly.express as px
from plots.dynamic.framework import SelectableOptionsPanel  
from utils.cfg import embeddings  
import numpy as np
import plotly.graph_objs as go
from utils.cfg import original_dataframe,all_cluster_data, minmax_dataframe,zscored_dataframe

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
    base_prefix="embedding_panel_SOP"
    def __init__(self, id=None, state=None):
        super().__init__(title="Embeddings Explorer", id=id, width=1, state=state)

    def get_content(self, state=None):
        state = state or {}
        dims = get_dimensions(embeddings)
        dim_value = state.get('dimension', dims[0] if dims else None)
        method_list = get_methods(embeddings, dim_value) if dim_value else []
        method_value = state.get('method', method_list[0] if method_list else None)
        name_list = get_names(embeddings, dim_value, method_value) if (dim_value and method_value) else []
        name_value = state.get('name', name_list[0] if name_list else None)
        initial_norm = state.get('norm_mode', 'minmax')
        initial_color = state.get('color_mode', 'weighted')
        all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
        attr_dropdown = dcc.Dropdown(
            id={'type': 'embedding-weightedattrs-dropdown', 'index': self.id, 'group': self.group},
            options=[{'label': a, 'value': a} for a in all_attrs],
            value=state.get("weighted_attrs", all_attrs[8:10] if len(all_attrs) >= 10 else []),
            multi=True,
            placeholder="Select attribute(s)...",
            style={"minWidth": "180px", "marginLeft": "16px"}
        )
        all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
        default_attrs = state.get("weighted_attrs", all_attrs[:2])
        default_weights = state.get("weighted_weights", ",".join(["1"] * len(default_attrs)))

        attr_dropdown = dcc.Dropdown(
        id={'type': 'embedding-weightedattrs-dropdown', 'index': self.id, 'group': self.group},
        options=[{'label': a, 'value': a} for a in all_attrs],
        value=default_attrs,
        multi=True,
        placeholder="Select attribute(s)...",
        style={"minWidth": "180px", "marginLeft": "16px"},
        persistence=True,
        persistence_type="session"
        )

        weight_input = dcc.Input(
        id={'type': 'embedding-weights-input', 'index': self.id, 'group': self.group},
        value=default_weights,
        type="text",
        placeholder="Weights (comma separated)",
        style={"minWidth": "115px", "marginLeft": "10px"},
        persistence=True,
        persistence_type="session"
        )

        norm_radio = dcc.RadioItems(
        id={'type': 'embedding-normmode', 'index': self.id, 'group': self.group},
        options=[{'label': 'Raw', 'value': 'raw'},
        {'label': 'Min-Max', 'value': 'minmax'},
        {'label': 'Z-Score', 'value': 'zscore'}],
        value=initial_norm,
        labelStyle={'display': 'inline-block', 'marginRight': '10px'},
        style={'marginLeft': '4px', 'marginBottom': '6px'},
        persistence=True,
        persistence_type="session"
        )

        color_radio = dcc.RadioItems(
        id={'type': 'embedding-colormode', 'index': self.id, 'group': self.group},
        options=[{'label': 'Weighted Blend', 'value': 'weighted'},
        {'label': 'Argmax', 'value': 'argmax'},
        {'label': 'Argmin', 'value': 'argmin'}],
        value=initial_color,
        labelStyle={'display': 'inline-block', 'marginRight': '10px'},
        style={'marginLeft': '8px', 'marginBottom': '6px'},
        persistence=True,
        persistence_type="session"
        )
        
        shown_indices = state.get("current_indices", [])
        return html.Div([
                    # Top row: normalization and coloring radios
                    html.Div([
                        html.Label("Normalization:", style={'marginRight': '8px', 'alignSelf': 'center'}),
                        norm_radio,
                        html.Label("Color Mode:", style={'marginLeft': '32px', 'marginRight': '8px', 'alignSelf': 'center'}),
                        color_radio
                    ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '16px'}),
                    
                    # Second row: multi attribute coloring
                    html.Div([
                        html.Label("Multi-Attribute Coloring:", style={'marginRight': '8px', 'whiteSpace': 'nowrap', 'alignSelf': 'center'}),
                        attr_dropdown,
                        html.Label("Weights:", style={'margin': '0 8px 0 24px', 'whiteSpace': 'nowrap', 'alignSelf': 'center'}),
                        weight_input
                    ], style={
                        'display': 'flex',
                        'alignItems': 'center',
                        'marginBottom': '16px',
                        'width': '100%'
                    }), 
                    # Third row: embedding selection dropdowns
                    html.Div([
                        html.Div([
                            html.Label("Dimension", style={'alignSelf': 'center'}),
                            dcc.Dropdown(
                                id={'type': 'embedding-dimension-dropdown', 'index': self.id, 'group': self.group},
                                options=[{'label': d, 'value': d} for d in dims],
                                value=dim_value,
                                placeholder="Select 2d or 3d",
                                clearable=False,
                            ),
                        ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'}),
                        html.Div([
                            html.Label("Method", style={'alignSelf': 'center'}),
                            dcc.Dropdown(
                                id={'type': 'embedding-method-dropdown', 'index': self.id, 'group': self.group},
                                options=[{'label': m, 'value': m} for m in method_list],
                                value=method_value,
                                placeholder="Select Method",
                                clearable=False,
                            ),
                        ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'}),
                        html.Div([
                            html.Label("Embedding Name", style={'alignSelf': 'center'}),
                            dcc.Dropdown(
                                id={'type': 'embedding-name-dropdown', 'index': self.id, 'group': self.group},
                                options=[{'label': n, 'value': n} for n in name_list],
                                value=name_value,
                                placeholder="Select Embedding",
                                clearable=False,
                            ),
                        ], style={'flex': 1, 'minWidth': '120px', 'marginRight': '10px'})
                    ], style={'display': 'flex', 'width': '100%', 'gap': '0px', 'marginBottom': '24px'}),
                    
                    # Main plot
                    dcc.Graph(
                        id={'type': f'{self.base_prefix}-plot', 'index': self.id, 'group': self.group},
                        style={'height': '700px', 'width': '100%', 'maxWidth': '100%'}
                    ),
                    dcc.Store(id={'type': 'panel-state-embeddings', 'index': self.id, 'group': self.group}, data=state),
                    self.shown_indices_store(shown_indices,self.base_prefix),
                ])

def register_embeddings_panel_plot_callback(app):  
    base_prefix="embedding_panel_SOP"
    #auto padding for weights!
    @callback(
    Output({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
    Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    State({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
    State({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
    prevent_initial_call=True,
    )
    def sync_weight_string_with_attrs(new_attrs, weights_str, panel_state):
        # Build previous attr->weight map from store (authoritative)
        prev_attrs = (panel_state or {}).get('weighted_attrs') or []
        prev_weights_str = (panel_state or {}).get('weighted_weights') or weights_str or ""
        prev_weights = [w.strip() for w in prev_weights_str.split(",") if w.strip() != ""]
        # pad/truncate previous weights to prev_attrs length
        if len(prev_weights) < len(prev_attrs):
            prev_weights += ['1'] * (len(prev_attrs) - len(prev_weights))
        prev_weights = prev_weights[:len(prev_attrs)]
        prev_map = {a: prev_weights[i] for i, a in enumerate(prev_attrs)}

        # Rebuild weights in new_attrs order; default '1' for new attrs
        new_attrs = new_attrs or []
        new_weights = [prev_map.get(a, '1') for a in new_attrs]
        return ",".join(new_weights)
    @callback(
            Output({'type': f'{base_prefix}-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
            Output({'type': f'{base_prefix}-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            [
                #Input({'type': f'{self.base_prefix}-selection', 'index': MATCH, 'group': MATCH}, 'data'),
                Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                 
                Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'current-indices', 'group': MATCH}, 'data'),
                Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
                State({'type': f'{base_prefix}-state', 'index': MATCH, 'group': MATCH}, 'data'),
                Input({'type': 'embedding-normmode', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': 'embedding-colormode', 'index': MATCH, 'group': MATCH}, 'value'),
                State({'type': 'current-level-array', 'group': MATCH}, 'data'),   
                State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
                Input({'type': f'{base_prefix}-checklist', 'index': MATCH, 'group': MATCH}, 'value')
            ]
        )
    def update_embedding_plot(
            #selection_state,
            dim, method, name, weighted_attrs, weighted_weights,
            shown_indices,highlight_indices,panel_state,
            norm_mode,color_mode,
            current_level_array, clustermethod, highlight_on
        ):
            highlight_on = True if len(highlight_on)>0 else False
            print("for rerender explorer",highlight_on,len(highlight_indices) if highlight_indices is not None else None, "highlighted indices")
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
            if highlight_indices and highlight_on:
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
            
            
             
            if norm_mode == 'minmax':
                df_for_color = minmax_dataframe
            elif norm_mode == 'zscore':
                df_for_color = zscored_dataframe
            else:
                df_for_color = original_dataframe

            arrs = [df_for_color.loc[shown_indices_actual, a].astype(float).values for a in attrs_valid]
            arrs_stack = np.stack(arrs)

            if color_mode == 'argmax':
                idxs = np.argmax(arrs_stack, axis=0)
                marker_kwargs['color'] = idxs
                marker_kwargs['colorscale'] = px.colors.qualitative.Set3
                marker_kwargs['colorbar'] = {
                    'tickvals': list(range(len(attrs_valid))),
                    'ticktext': attrs_valid,
                    'title': "Dominant Attribute"
                }
            elif color_mode == 'argmin':
                idxs = np.argmin(arrs_stack, axis=0)
                marker_kwargs['color'] = idxs
                marker_kwargs['colorscale'] = px.colors.qualitative.Set3
                marker_kwargs['colorbar'] = {
                    'tickvals': list(range(len(attrs_valid))),
                    'ticktext': attrs_valid,
                    'title': "Min Attribute"
                }
            else:
                try:
                    weights = [float(x.strip()) for x in (weighted_weights or "").split(",")]
                except Exception:
                    weights = []
                while len(weights) < len(attrs_valid):
                    weights.append(1.0)
                weights = np.array(weights[:len(attrs_valid)])

                if np.all(weights == 0):
                    weights = np.ones(len(attrs_valid))
                else:
                    weights /= np.sum(np.abs(weights))  # L1-norm 

                for i in range(len(arrs)):
                    _min, _max = arrs[i].min(), arrs[i].max()
                    arrs[i] = (arrs[i] - _min) / (_max - _min + 1e-8)

                arrs_stack = np.stack(arrs)
                color_vals = np.dot(weights, arrs_stack)
                marker_kwargs['color'] = color_vals
                marker_kwargs['colorscale'] = 'Viridis'
                marker_kwargs['colorbar'] = dict(title="Weighted Mean")
                vmax = np.abs(color_vals).max()
                marker_kwargs['cmin'] = -vmax
                marker_kwargs['cmax'] = vmax

                print("weights and attr order:", list(zip(attrs_valid, weights)))
                print("color_vals stats:", color_vals.min(), "--", color_vals.max())
            highlight_color = 'red'
            nonhigh_color = 'rgba(0,0,0,0)'

            # -------- marker line/color - workaround for 3D --------
            if highlight_indices  and highlight_on:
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
                highlight_mask = np.isin(shown_indices_actual, highlight_indices) if highlight_indices and highlight_on else np.zeros(len(shown_indices_actual), dtype=bool)
                data = []

                if color_mode in ["argmax", "argmin"]:
                    if color_mode == "argmax":
                        idxs_attr = np.argmax(arrs_stack, axis=0)
                        legend_title = "Dominant Attribute"
                    else:
                        idxs_attr = np.argmin(arrs_stack, axis=0)
                        legend_title = "Minimum Attribute"
                    idxs_attr = np.asarray(idxs_attr).astype(int)
                    cmap = px.colors.qualitative.Set3  # or Alphabet, etc.
                    discrete_colorscale = [(i / max(1, len(cmap)-1), c) for i, c in enumerate(cmap)]
                    unique_attrs = np.unique(idxs_attr)
                    for i in unique_attrs:
                        mask = (idxs_attr == i)
                        name = attrs_valid[i] if i < len(attrs_valid) else str(i)
                        group_highlight = highlight_mask[mask]
                        if group_highlight.any():
                            group = filtered_embed.loc[mask & highlight_mask]
                            data.append(go.Scatter3d(
                                x=group[cols[0]],
                                y=group[cols[1]],
                                z=group[cols[2]],
                                mode='markers',
                                marker=dict(
                                    size=marker_kwargs.get('size', 8),
                                    color=cmap[i % len(cmap)],
                                    line=dict(width=4, color='red')
                                ),
                                name=f"{name} (selected)"
                            ))
                        if (~group_highlight).any():
                            group = filtered_embed.loc[mask & ~highlight_mask]
                            data.append(go.Scatter3d(
                                x=group[cols[0]],
                                y=group[cols[1]],
                                z=group[cols[2]],
                                mode='markers',
                                marker=dict(
                                    size=marker_kwargs.get('size', 8),
                                    color=cmap[i % len(cmap)],
                                    line=dict(width=0)
                                ),
                                name=name
                            ))
                    fig = go.Figure(data)
                    fig.update_layout(
                        scene=dict(
                            xaxis_title=cols[0], yaxis_title=cols[1], zaxis_title=cols[2]
                        ),
                        height=800, width=1100,
                        margin=dict(l=30, r=30, t=40, b=10),
                        showlegend=True,
                        legend_title_text=legend_title
                    )
                else:  # weighted
                    # Regular highlight/non-highlight split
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
            else:  # 2D
                cols = filtered_embed.columns[:2]
                if color_mode in ["argmax", "argmin"]:
                    if color_mode == "argmax":
                        idxs_attr = np.argmax(arrs_stack, axis=0)
                        legend_title = "Dominant Attribute"
                    else:
                        idxs_attr = np.argmin(arrs_stack, axis=0)
                        legend_title = "Minimum Attribute"
                    idxs_attr = np.asarray(idxs_attr).astype(int)
                    cmap = px.colors.qualitative.Set3
                    unique_attrs = np.unique(idxs_attr)
                    data = []
                    for i in unique_attrs:
                        mask = (idxs_attr == i)
                        name = attrs_valid[i] if i < len(attrs_valid) else str(i)
                        idxs = np.where(mask)[0]
                        if highlight_indices and highlight_on:
                            highlight_mask2 = np.isin(np.array(shown_indices_actual)[mask], highlight_indices)
                        else:
                            highlight_mask2 = np.zeros(mask.sum(), dtype=bool)
                        # Highlighted trace
                        if highlight_mask2.any():
                            group = filtered_embed.iloc[idxs[highlight_mask2]]
                            data.append(go.Scattergl(
                                x=group[cols[0]], y=group[cols[1]],
                                mode='markers',
                                marker=dict(
                                    size=marker_kwargs.get('size', 8),
                                    color=cmap[i % len(cmap)],
                                    line=dict(width=1.5, color='red')
                                ), name=f"{name} (selected)"
                            ))
                        # Non-highlighted
                        if (~highlight_mask2).any():
                            group = filtered_embed.iloc[idxs[~highlight_mask2]]
                            data.append(go.Scattergl(
                                x=group[cols[0]], y=group[cols[1]],
                                mode='markers',
                                marker=dict(
                                    size=marker_kwargs.get('size', 8),
                                    color=cmap[i % len(cmap)],
                                    line=dict(width=0)
                                ), name=name
                            ))
                    fig = go.Figure(data)
                    fig.update_layout(
                        xaxis_title=cols[0], yaxis_title=cols[1],
                        height=700, width=900,
                        margin=dict(l=30, r=30, t=40, b=10),
                        showlegend=True,
                        legend_title_text=legend_title
                    )
                else:
                    cols = filtered_embed.columns[:2]
                    fig = go.Figure(go.Scattergl(
                        x=filtered_embed[cols[0]], y=filtered_embed[cols[1]],
                        mode='markers',
                        marker=marker_kwargs,
                        unselected=dict(marker=dict(opacity=0.6))
                    ))
                    fig.update_layout(
                        xaxis_title=cols[0], yaxis_title=cols[1],
                        height=700, width=900,
                        margin=dict(l=30, r=30, t=40, b=10),
                        showlegend=False#(color_mode == "argmax")  # show legend in 2D argmax  
                    )
 
            return fig, shown_indices_actual
    # Dimension dropdown: update options and value
    @app.callback(
        Output({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding_panel_SOP-plot', 'index': MATCH, 'group': MATCH}, 'id')  # dummy trigger
    )
    def update_dimension_dropdown(_):
        dims = get_dimensions(embeddings)
        return [{'label': d, 'value': d} for d in dims], dims[0]if dims else None

    # Method dropdown: dependent on dimension
    @app.callback(
        Output({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        State({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        )
    def update_method_dropdown(dim_value, curr_method):
        if not dim_value:
            return [], None
        methods = get_methods(embeddings, dim_value)
        opts = [{'label': m, 'value': m} for m in methods]
        if curr_method in methods:
            return opts, curr_method
        return opts, (methods if methods else None)

    # Name dropdown: dep. on dim+method  
    @app.callback(
        Output({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        State({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        )
    def update_name_dropdown(dim_value, method_value, curr_name):
        if not dim_value or not method_value:
            return [], None
        names = get_names(embeddings, dim_value, method_value)
        opts = [{'label': n, 'value': n} for n in names]
        if curr_name in names:
            return opts, curr_name
        return opts, (names if names else None)
            

    @app.callback(
        Output({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
        [
        Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-normmode', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'embedding-colormode', 'index': MATCH, 'group': MATCH}, 'value'),
        ],
        State({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
        prevent_initial_call=False
        )
    def persist_embeddings_panel_state(dim, method, name, weighted_attrs, weighted_weights, norm_mode, color_mode, prev_state):
        state = dict(prev_state or {})
        if dim is not None: state['dimension'] = dim
        if method is not None: state['method'] = method
        if name is not None: state['name'] = name
        if weighted_attrs is not None: state['weighted_attrs'] = weighted_attrs

        if weighted_weights is not None:
            raw = [x.strip() for x in (weighted_weights or "").split(",") if x.strip() != ""]
            attrs = state.get('weighted_attrs') or []
            if len(raw) < len(attrs):
                raw += ['1'] * (len(attrs) - len(raw))
            state['weighted_weights'] = ",".join(raw[:len(attrs)])

        if norm_mode is not None: state['norm_mode'] = norm_mode
        if color_mode is not None: state['color_mode'] = color_mode
        return state