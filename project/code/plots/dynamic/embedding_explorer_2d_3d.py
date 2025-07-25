#embeddingpanel
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update,ALL
import plotly.express as px
from plots.dynamic.framework import SelectableOptionsPanel  
from utils.cfg import embeddings  
import numpy as np
import plotly.graph_objs as go
from utils.cfg import original_dataframe

def get_dimensions(embeddings):
    return sorted(list(embeddings.keys()))

def get_methods(embeddings, dimension):
    return sorted(list(embeddings[dimension].keys()))

def get_names(embeddings, dimension, method):
    return sorted(list(embeddings[dimension][method].keys()))

class EmbeddingsPanel(SelectableOptionsPanel):
    panel_type = "embeddings"
    def __init__(self, id=None, group='default'):
        super().__init__(title="Embeddings Explorer", id=id, group=group, width=2)
        print(f'EMBPANEL: Created dcc.Graph with id={{"type": "embedding-plot", "index": {self.id!r}, "group": {self.group!r}}}')

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = self.create_embeddings_component(state=state)
        return base_layout

    
    def create_embeddings_component(self, state=None):
        # get possible defaults
        state = state or {}
        dims = get_dimensions(embeddings)
        dim_value = state.get('dimension', dims[0] if dims else None)
        method_list = get_methods(embeddings, dim_value) if dim_value else []
        method_value = state.get('method', method_list[0] if method_list else None)
        name_list = get_names(embeddings, dim_value, method_value) if (dim_value and method_value) else []
        name_value = state.get('name', name_list[0] if name_list else None)
        color_cols = [c for c in original_dataframe.columns if c not in ['index', 'id'] and original_dataframe[c].nunique() > 1]
        color_col_value = state.get("color_column", color_cols[0] if color_cols else None)
 
        all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
        attr_dropdown = dcc.Dropdown(
            id={'type': 'embedding-weightedattrs-dropdown', 'index': self.id, 'group': self.group},
            options=[{'label': a, 'value': a} for a in all_attrs],
            value=state.get("weighted_attrs", all_attrs[:2] if len(all_attrs) >= 2 else all_attrs),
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

        return html.Div([
            dcc.Store(id={'type': 'panel-state-embeddings', 'index': self.id, 'group': self.group}),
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
                html.Label("Multi-Attribute Coloring (optional):"),
                attr_dropdown,
                html.Label("Weights:"),
                weight_input
            ], style={'display': 'flex', "marginBottom":"12px", "marginTop":"0px"}),
            dcc.Graph(
                id={'type': 'embedding-plot', 'index': self.id, 'group': self.group},
                style={'height': '90vh', 'width': '100%', 'maxWidth': '100%'}
            ),

            html.Div(id={'type': 'expand-message', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'current-level-array', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'selected-datapoint-indices', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'current-indices', 'index': self.id, 'group': self.group}),
        ])

def register_callbacks_embeddingspanel(app):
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

    # Main plot
    @app.callback(
        Output({'type': 'embedding-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
        [
            Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'), 
            Input({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': 'current-indices', 'group': MATCH}, 'data'),
            Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
            Input({'type': 'clustersizes', 'group': MATCH}, 'data'),
        ]
    )
    def update_embedding_plot(
        dim, method, name, 
        panel_state, shown_indices,
        selected_indices, clustersizes
    ):
        import numpy as np
        import plotly.graph_objs as go

        if not (dim and method and name and shown_indices):
            return go.Figure()
        df = embeddings[dim][method][name]
        plot_df = df.iloc[shown_indices]
        marker_kwargs = {}
        highlight_selected = panel_state.get('highlight_selected', False) if panel_state else False

        # Sizing
        show_clustersize = panel_state.get('show_clustersize', False) if panel_state else False
        if show_clustersize and clustersizes is not None:
            raw_sizes = [clustersizes.get(idx, 1) for idx in shown_indices]
            log_sizes = np.log1p(raw_sizes)
            s_min, s_max = min(log_sizes), max(log_sizes)
            min_size, max_size = 8, 40
            if s_max == s_min:
                scaled_sizes = [20 for _ in log_sizes]
            else:
                scaled_sizes = [min_size + (max_size-min_size)*(x-s_min)/(s_max-s_min) for x in log_sizes]
            marker_kwargs['size'] = scaled_sizes
            marker_kwargs['sizemin'] = min_size
        else:
            marker_kwargs['size'] = 8

        all_attrs = [c for c in original_dataframe.columns if c not in ["index", "id"]]
        weighted_attrs = (panel_state or {}).get('weighted_attrs')
        weighted_weights = (panel_state or {}).get('weighted_weights')
		
        if not weighted_attrs or len(weighted_attrs) == 0:
            weighted_attrs = all_attrs[:2] if len(all_attrs) >= 2 else all_attrs
            weighted_weights = ','.join(['1'] * len(weighted_attrs))

        showscale = False
        colormap_title = "Weighted Mean"
        attrs_valid = [a for a in weighted_attrs if a in original_dataframe.columns]
        arrs = [original_dataframe.iloc[shown_indices][a].astype(float).values for a in attrs_valid]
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
        marker_kwargs['colorbar'] = dict(title=colormap_title)
        showscale = True

        if dim == "3d" and plot_df.shape[1] >= 3:
            cols = plot_df.columns[:3]
            fig = go.Figure(go.Scatter3d(
                x=plot_df[cols[0]], y=plot_df[cols[1]], z=plot_df[cols[2]],
                mode='markers',
                marker=marker_kwargs,
                hoverinfo='all'
                # Don't set selected/unselected here!
            ))
            fig.update_layout(
                scene=dict(
                    xaxis_title=cols[0], yaxis_title=cols[1], zaxis_title=cols[2]
                ),
                height=800, width=1100,
                margin=dict(l=30, r=30, t=40, b=10),
                showlegend=False
            )
            if showscale:
                fig.update_traces(marker_colorbar=dict(title=colormap_title))
        else:
            cols = plot_df.columns[:2]
            fig = go.Figure(go.Scatter(
                x=plot_df[cols[0]], y=plot_df[cols[1]],
                mode='markers',
                marker=marker_kwargs,
                hoverinfo='all',
                selected=dict(marker=dict(opacity=1, color='#FF7F0E')),
                unselected=dict(marker=dict(opacity=0.6))
            ))
            fig.update_layout(
                xaxis_title=cols[0], yaxis_title=cols[1],
                height=700, width=900,
                margin=dict(l=30, r=30, t=40, b=10),
                showlegend=False
            )
        return fig
            
    @callback(
        Output({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({'type': 'current-indices', 'index': ALL, 'group': MATCH}, 'data'),
    )
    def aggregate_indices(all_panel_indices):
        # Combine (e.g. last non-empty, or union, or intersection...)
        # Here: last non-None that is not []
        out = None
        for data in reversed(all_panel_indices):
            if data not in (None, []):
                out = data
                break
        return out
    @app.callback(
        Output({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
        [
            Input({'type': 'embedding-dimension-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-name-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'selectpanel-checklist', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'selectpanel-radio', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'selectpanel-extra-options', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'embedding-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
        ],
        State({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
    )
    def persist_embeddings_panel_state(dim, method, name, checklist, radio, extra, weighted_attrs, weighted_weights, prev_state):
        state = dict(prev_state or {})
        state['dimension'] = dim
        state['method'] = method
        state['name'] = name
        state['highlight_selected'] = 'highlight' in (checklist or [])
        state['restrict_mode'] = radio
        state['expand'] = 'expand' in (extra or [])
        state['collapse'] = 'collapse' in (extra or [])
        state['show_clustersize'] = 'show_clustersize' in (extra or []) 
        state['weighted_attrs'] = weighted_attrs
        state['weighted_weights'] = weighted_weights
        return state
	
    #selections
    @app.callback(
        [
            Output({'type': 'selected-datapoint-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'current-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'current-level-array', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'expand-message', 'index': MATCH, 'group': MATCH}, 'children'),
        ],
        [Input({'type': 'embedding-plot', 'index': MATCH, 'group': MATCH}, 'selectedData')],
        [
            State({'type': 'panel-state-embeddings', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'current-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'current-level-array', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        ],
        prevent_initial_call=True,
    )
    def handle_embedding_panel_selection_local(
        selectedData, panel_state, current_indices, current_level_array, selected_algorithm
    ):
        print("\n--[handle_embedding_panel_selection]--")
        print("selectedData['points']:", selectedData.get('points', [])[:10])
        print("panel_state:", panel_state)
        print("current_indices:", current_indices)
        print("current_level_array:", current_level_array)
        print("selected_algorithm:", selected_algorithm)

        if not selectedData or 'points' not in selectedData or not panel_state:
            return [no_update]*4

        # Get selection inside overlay
        selected_point_idxs = [pt['pointIndex'] for pt in selectedData['points']]
        shown_indices = current_indices or list(range(len(original_dataframe)))
        selected_dataset_indices = [shown_indices[i] for i in selected_point_idxs if i < len(shown_indices)]

        restrict_mode = panel_state.get('restrict_mode', 'n')
        msg = []

        # Restrict logic:
        if restrict_mode == 'restrict':
            result_current = selected_dataset_indices
            msg.append(f"Restricted to {len(result_current)} points.")
        else:
            result_current = shown_indices

        result_selected = selected_dataset_indices
        result_level_array = no_update
        result_msg = " | ".join(msg) if msg else "No change."
        return (
            result_selected,
            result_current,
            result_level_array,
            result_msg
        )
        @app.callback(
            [
                Output({'type': 'current-level-array', 'group': MATCH}, 'data', allow_duplicate=True),
                Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data', allow_duplicate=True),
                Output({'type': 'current-indices', 'group': MATCH}, 'data', allow_duplicate=True),
            ],
            [
                Input({'type': 'current-level-array', 'index': ALL, 'group': MATCH}, 'data'),
                Input({'type': 'selected-datapoint-indices', 'index': ALL, 'group': MATCH}, 'data'),
                Input({'type': 'current-indices', 'index': ALL, 'group': MATCH}, 'data'),
            ]
        )
        def aggregate_panel_data(all_levels, all_selected, all_current):
            def last_non_empty(seq):
                for val in reversed(seq):
                    if val not in (None, [], {}):
                        return val
                return no_update

            group_level = last_non_empty(all_levels)
            group_selected = last_non_empty(all_selected)
            group_current = last_non_empty(all_current)
            print("[Aggregator] group_level:", type(group_level), "group_selected:", type(group_selected), "group_current:", type(group_current))
            return group_level, group_selected, group_current


def create_embedding_figure(df, dimension, method, name):
    # Only first 2 or 3 columns considered, sample if large
    if df.shape[0]> 1000:
        plot_df = df.sample(n=1000, random_state=42)
    else:
        plot_df = df
    if dimension == '3d' and plot_df.shape[1] >= 3:
        cols = plot_df.columns[:3]
        fig = px.scatter_3d(
            plot_df, x=cols[0], y=cols[1], z=cols[2],
            title=f"Sample of '{name}' - {method} ({dimension})"
        )
    else:
        cols = plot_df.columns[:2]
        fig = px.scatter(
            plot_df, x=cols[0], y=cols[1],
            title=f"Sample of '{name}' - {method} ({dimension})"
        )
    return fig