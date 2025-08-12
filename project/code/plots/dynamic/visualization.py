from plots.dynamic.framework import Panel
import plotly.graph_objects as go
import numpy as np
from utils.dimension_reduction import get_reduced_dataset_cached
import os
import pandas as pd
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
from utils.cfg import original_dataframe, computated_columns, all_cluster_data
from utils.utils import get_attribute_options
from dash import ALL


# Global variable to store selected points
current_selected_points = None

class VisualizationPanel(Panel):
    panel_type='visualization'
    def __init__(self, id: str = None, state=None):
        super().__init__(title="Reduced Data Visualization", id=id, width=1, state=state)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Get the content div
        content_div.children = self.create_reduced_data_component(state)
        return base_layout

    def create_reduced_data_component(self,state):
        print("TOBIAS", state.get('selected_points'))
        """Create the reduced data visualization component."""
        return html.Div([
            dcc.Store(id={'type': 'panel-state-visualization', 'index': self.id, 'group': self.group}),
            html.Div([
                html.Div([
                html.Label('Reduction Method:', className='dropdown-label'),
                    dcc.Dropdown(
                        id={'type': 'reduction-method', 'group': self.group},
                        options=[
                            {'label': 'PCA', 'value': 'pca_2d_embeddings'},
                            {'label': 'Autoencoder1', 'value': 'other_AE_embeddings_2d_with_variances'},
                            {'label': 'Autoencoder2', 'value': 'all_autoencoder_embeddings_all_points'},
                            {'label': 'Autoencoder3', 'value': 'all_autoencoder_embeddings_with_pca2d'}
                        ],
                        value=state.get('reduction_method', 'pca_2d_embeddings')
                    ),
                ], style={'width': '100%', 'display': 'inline-block'}),
                html.Div([
                    html.Label('Colored attribute:', className='dropdown-label'),
                    dcc.Dropdown(
                        id={'type': 'colored-attribute', 'group': self.group},
                        options=get_attribute_options(original_dataframe),
                        value=state.get('colored_attribute', 'KS1295[%]')
                    )
                ], style={'width': '100%', 'display': 'inline-block'}),
            ], style={'display': 'flex', 'width': '100%', 'gap': '20px'}),
            html.Div([
                dcc.Checklist(
                    id={'type': 'expand-cluster-checkbox', 'group': self.group},
                    options=[{'label': 'Expand cluster points', 'value': 'expand'}],
                    value=state.get('expand_clusters', []),
                    style={'marginTop': '15px'}
                )
            ]),
            dcc.Graph(id={"type":'reduced-data-plot', 'group': self.group}, selectedData=state.get('selected_points', {}))
        ])
def register_callbacks_visualization_panel(app):
    @app.callback(
        Output({'type': 'current-indices', 'group': MATCH}, 'data', allow_duplicate=True),
        Input({'type': 'reduced-data-plot', 'group': MATCH}, 'selectedData'),
        Input({'type': 'expand-cluster-checkbox', 'group': MATCH}, 'value'),
        State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        prevent_initial_call=True
    )
    def update_selection_filter(selected_points, expand_clusters, algorithm):
        if algorithm == None:
            return no_update
        #TODO this needs to be changed to expand clusters with the new datas structure
        cluster_size = str(get_next_cluster_size(algorithm, None))
        dictionary = all_clusterdicts[algorithm][cluster_size]
        keys = list(dictionary.keys())
        selected_cluster_indices = [keys[p['pointIndex']] for p in selected_points['points']] if selected_points and 'points' in selected_points else []
        member_indices = [i for k in selected_cluster_indices if k in dictionary for i in dictionary[k]]

        if len(selected_cluster_indices) == 0:
            return no_update

        return member_indices if expand_clusters else selected_cluster_indices

    @app.callback(
        Output({'type': 'reduced-data-plot', 'group': MATCH}, 'figure'),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({'type': 'reduction-method', 'group': MATCH}, 'value'),
        Input({'type': 'colored-attribute', 'group': MATCH}, 'value'),
    )
    def update_reducted_data_plot(indices, reduction_method, colored_attribute):
        if not indices:
            return go.Figure()

        #cluster_size = str(get_next_cluster_size(algorithm, None))
        #cluster_indices = get_indices(os.path.join(algorithm, cluster_size))
        
        return create_reduced_data_plot(indices, reduction_method, colored_attribute)


def create_reduced_data_plot(indices, reduction_method, colored_attribute, selected_points=None):
    if reduction_method not in computated_columns or not indices or None in indices:
        return go.Figure()
    
    embedding = computated_columns[reduction_method]

    if selected_points and len(selected_points) > 0:
        title = f'2D Visualization of Clustered Data ({len(selected_points)} clusters selected)'
    else:
        title = '2D Visualization of Clustered Data'
    
    marker_colors = original_dataframe.loc[indices][colored_attribute].values
    coords = embedding.loc[indices].values  # shape: (n_rows, 2)
    reduced_fig = go.Figure()
    reduced_fig.add_trace(go.Scatter(
        x=coords[:, 0],
        y=coords[:, 1],
        mode='markers',
        marker=dict(
            size=5,
            color=marker_colors,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=colored_attribute)
        ),
        text=[f"Point {i}" for i in embedding.index],
        hoverinfo='text',
    ))
    reduced_fig.update_layout(
        title=title,
        xaxis_title='Dimension 1',
        yaxis_title='Dimension 2',
        showlegend=False,
        dragmode='select'
    )
    return reduced_fig