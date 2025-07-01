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
import dash

# Global variable to store selected points
current_selected_points = None

class VisualizationPanel(Panel):
    def __init__(self, title: str = "Reduced Data Visualization", id: str = None, width: int = 2,group="default"):
        super().__init__(title=title, id=id, width=width)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = self.create_reduced_data_component(state)
        return base_layout

    def create_reduced_data_component(self,state):
        """Create the reduced data visualization component."""
        return html.Div([
            html.Label('Reduction Method:'),
            dcc.Dropdown(
                id={'type': 'reduction-method', 'group': self.group},
                options=[
                    {'label': 'PCA', 'value': 'PCA'},
                    {'label': 'Autoencoder', 'value': 'AE'},
                    {'label': 'UMAP', 'value': 'UMAP'}
                ],
                value='PCA'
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
        ], style={'width': '100%'})

@callback(
    [Output({"type":'reduced-data-plot', 'group': MATCH}, 'figure'),
     Output({"type":'selected-members-plot', 'group': MATCH}, 'figure')],
    [
        Input({'type': 'reduction-method', 'group': MATCH}, 'value'),
        Input({'type': 'colored-attribute', 'group': MATCH}, 'value'),
        Input({"type": 'reduced-data-plot', 'group': MATCH}, 'selectedData'),
        Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data'),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),  # <-- Use indices from Store
        Input({'type': 'current-columns', 'group': MATCH}, 'data'),  # <-- Optionally, for added safety/filtering
    ],
    [State({"type":'reduced-data-plot', 'group': MATCH}, 'selectedData')]
)
def update_reduced_data_visualization(
    reduction_method, colored_attribute, selected_points, selected_algorithm,
    cluster_size, indices, columns, current_selection
):
    global current_selected_points

    if not reduction_method or not colored_attribute or not selected_algorithm or not cluster_size or not indices:
        return go.Figure(), go.Figure()

    # If you want to limit to selected columns (optional)
    filtered_df = original_dataframe.iloc[indices]
    if columns:
        filtered_df = filtered_df[[col for col in columns if col in filtered_df.columns]]

    # (SETUP for selection logic - unchanged)
    # Gather selected indices from selection or fallback
    selected_indices = []
    if selected_points and selected_points.get('points'):
        current_selected_points = selected_points
    elif current_selection and current_selection.get('points'):
        current_selected_points = current_selection
    if current_selected_points and 'points' in current_selected_points:
        selected_indices = [p['pointIndex'] for p in current_selected_points['points'] or []]

    # Create reduced data plot using the **filtered indices**
    reduced_fig = create_reduced_data_plot(
        filtered_df, reduction_method, colored_attribute, selected_indices
    )

    # Process selected members plot if user has selected points
    selected_members_fig = go.Figure()
    if selected_indices:
        # Get cluster members using the new system
        cluster_members = get_cluster_members(selected_indices, selected_algorithm, cluster_size)
        if cluster_members:
            # Get the data for cluster members
            cluster_members_df = original_dataframe.iloc[cluster_members]
            selected_members_fig = create_selected_members_plot(
                cluster_members_df,
                reduction_method,
                colored_attribute
            )

    return reduced_fig, selected_members_fig

def create_reduced_data_plot(df, reduction_method, colored_attribute, selected_indices=None):
    """
    Create the main reduced data visualization plot.
    
    Args:
        indices (numpy.ndarray): Array of indices for the points to plot
        reduction_method (str): The dimensionality reduction method to use
        colored_attribute (str): The attribute to color the points by
        selected_indices (list): Optional list of selected point indices
    
    Returns:
        go.Figure: The reduced data plot
    """ 
    # Map method to Dict key
    reduction_method_key = {
        "PCA": "pca_2d_embeddings",
    }

    key = reduction_method_key.get(reduction_method)
    if key and key in computated_columns:
        embedding = computated_columns[key]
        # Get the embedding for the indices in the df (order preserved)
        coords = embedding.loc[df.index].values  # shape: (n_rows, 2)
    else:
        # Fallback: compute on the fly
        print("Fallback to manual Comp")
        coords = get_reduced_dataset_cached(df.index, method=reduction_method)
    
    if selected_indices and len(selected_indices) > 0:
        title = f'2D Visualization of Clustered Data ({len(selected_indices)} clusters selected)'
    else:
        title = '2D Visualization of Clustered Data'
    
    marker_colors = df[colored_attribute].values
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
        text=[f"Point {i}" for i in df.index],
        hoverinfo='text',
        selectedpoints=selected_indices if selected_indices else [],
        selected=dict(marker=dict(size=8)),
        unselected=dict(marker=dict(size=5))
    ))
    reduced_fig.update_layout(
        title=title,
        xaxis_title='Dimension 1',
        yaxis_title='Dimension 2',
        showlegend=False,
        dragmode='select'
    )
    return reduced_fig

def create_selected_members_plot(df, reduction_method, colored_attribute):
    """
    Create the plot for selected cluster members.
    
    Args:
        df: DataFrame containing the cluster members data
        reduction_method: The dimensionality reduction method to use
        colored_attribute: The attribute to color the points by
    
    Returns:
        go.Figure: The selected members plot
    """
    if df.empty:
        return go.Figure()
    
    # Get reduced data for the cluster members
    reduced_data = get_reduced_dataset_cached(df.index, method=reduction_method)
    
    selected_members_fig = go.Figure()
    selected_members_fig.add_trace(go.Scatter(
        x=reduced_data[:, 0],
        y=reduced_data[:, 1],
        mode='markers',
        marker=dict(
            size=2,
            color=df[colored_attribute],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=colored_attribute)
        ),
        text=[f"Point {i}" for i in df.index],
        hoverinfo='text'
    ))
    selected_members_fig.update_layout(
        title=f'Selected Cluster Members ({len(df)} points)',
        xaxis_title='Dimension 1',
        yaxis_title='Dimension 2',
        showlegend=False
    )
    return selected_members_fig

def get_cluster_members(selected_indices, selected_algorithm, cluster_size):
    """
    Get all points that belong to the clusters of the selected points.
    
    Args:
        selected_indices: List of selected point indices
        selected_algorithm: Name of the selected algorithm (e.g., 'kmeans')
        cluster_size: Size of the cluster (e.g., 500)
    
    Returns:
        list: List of indices of all points that belong to the selected clusters
    """ 
    try:
        cluster_dict = all_clusterdicts[selected_algorithm][str(cluster_size)]
        all_members = []
        for idx in selected_indices:
            cluster_ids = [cid for cid, members in cluster_dict.items() if idx in members]
            for cid in cluster_ids:
                all_members.extend(cluster_dict[cid])
        return list(set(all_members))
    except (KeyError, NameError):
        # Fallback if cluster data is not available
        print(f"Warning: Could not find cluster data for {selected_algorithm}/{cluster_size}")
        return []
         