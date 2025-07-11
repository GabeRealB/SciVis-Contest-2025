from plots.dynamic.framework import Panel
import plotly.graph_objects as go
import numpy as np
from utils.dimension_reduction import get_reduced_dataset_cached
import os
import pandas as pd
from dash import html, dcc, callback, Input, Output, State, MATCH
from utils.cfg import original_dataframe, computated_columns, all_clusterdicts
from utils.utils import get_attribute_options, get_next_cluster_size, get_indices
from dash import ALL


# Global variable to store selected points
current_selected_points = None

class VisualizationPanel(Panel):
    def __init__(self, title: str = "Reduced Data Visualization", id: str = None, width: int = 2,group="default"):
        super().__init__(title=title, id=id, width=width, group=group)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Get the content div
        content_div.children = self.create_reduced_data_component(state)
        return base_layout

    def create_reduced_data_component(self,state):
        """Create the reduced data visualization component."""
        return html.Div([
            html.Label('Reduction Method:'),
            dcc.Dropdown(
                id={'type': 'reduction-method', 'group': self.group},
                options=[
                    {'label': 'PCA', 'value': 'pca_2d_embeddings'},
                    {'label': 'Autoencoder1', 'value': 'other_AE_embeddings_2d_with_variances'},
                    {'label': 'Autoencoder2', 'value': 'all_autoencoder_embeddings_all_points'},
                    {'label': 'Autoencoder3', 'value': 'all_autoencoder_embeddings_with_pca2d'}
                ],
                value='pca_2d_embeddings'
            ),
            html.Label('Colored attribute:'),
            dcc.Dropdown(
                id={'type': 'colored-attribute', 'group': self.group},
                options=get_attribute_options(original_dataframe),
                value='KS1295[%]'
            ),
            html.Div([
                html.Div([
                    html.H3('Original Data'),
                    dcc.Graph(id={"type":'reduced-data-plot', 'group': self.group})
                ], style={'width': '50%', 'display': 'inline-block'}),
                html.Div([
                    html.H3('Selected Cluster Members'),
                    dcc.Graph(id={"type":'selected-members-plot', 'group': self.group})
                ], style={'width': '50%', 'display': 'inline-block'})
            ], style={'display': 'flex', 'flexDirection': 'row'})
        ])

@callback(
    Output({'type': 'reduced-data-plot', 'group': MATCH}, 'figure'),
    Output({'type': 'current-indices', 'group': MATCH}, 'data', allow_duplicate=True),
    Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    Input({'type': 'reduction-method', 'group': MATCH}, 'value'),
    Input({'type': 'colored-attribute', 'group': MATCH}, 'value'),
    Input({"type": 'reduced-data-plot', 'group': MATCH}, 'selectedData'),
    prevent_initial_call=True
)
def update_reducted_data_plot(algorithm, reduction_method, colored_attribute, selected_points):
    if algorithm == None:
        return go.Figure(), None

    cluster_size = str(get_next_cluster_size(algorithm, None))
    cluster_indices = get_indices(os.path.join(algorithm, cluster_size))
    
    dict = all_clusterdicts[algorithm][cluster_size]
    selected_cluster_indices = [p['pointIndex'] for p in selected_points['points']] if selected_points and 'points' in selected_points else []
    member_indices = [i for k in selected_cluster_indices if k in dict for i in dict[k]]
    
    return create_reduced_data_plot(cluster_indices, reduction_method, colored_attribute, selected_points), member_indices

@callback(
    Output({'type': 'selected-members-plot', 'group': MATCH}, 'figure'),
    Input({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({'type': 'reduction-method', 'group': MATCH}, 'value'),
    Input({'type': 'colored-attribute', 'group': MATCH}, 'value')
)
def update_selected_members_plot(indices, reduction_method, colored_attribute):
    return create_reduced_data_plot(indices, reduction_method, colored_attribute)

def create_reduced_data_plot(indices, reduction_method, colored_attribute, selected_points=None):
    if reduction_method not in computated_columns or not indices:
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