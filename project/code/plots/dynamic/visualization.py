from plots.dynamic.framework import Panel
import plotly.graph_objects as go
import numpy as np
from utils.dimension_reduction import get_reduced_dataset_cached
import os
import pandas as pd
from dash import html, dcc, callback, Input, Output, State
from utils.cfg import *
from utils.utils import get_attribute_options, get_next_cluster_size, get_indices

# Global variable to store selected points
current_selected_points = None

class VisualizationPanel(Panel):
    def __init__(self, title: str = "Reduced Data Visualization", id: str = None, width: int = 2):
        super().__init__(title=title, id=id, width=width)

    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = create_reduced_data_component()
        return base_layout

def create_reduced_data_component():
    """Create the reduced data visualization component."""
    return html.Div([
        html.Label('Reduction Method:'),
        dcc.Dropdown(
            id='reduction-method',
            options=[
                {'label': 'PCA', 'value': 'PCA'},
                {'label': 'Autoencoder', 'value': 'AE'},
                {'label': 'UMAP', 'value': 'UMAP'}
            ],
            value='PCA'
        ),
        html.Label('Colored attribute:'),
        dcc.Dropdown(
            id='colored-attribute',
            options=get_attribute_options(original_dataframe),
            value='KS1295[%]'
        ),
        html.Div([
            html.Div([
                html.H3('Original Data'),
                dcc.Graph(id='reduced-data-plot')
            ], style={'width': '50%', 'display': 'inline-block'}),
            html.Div([
                html.H3('Selected Cluster Members'),
                dcc.Graph(id='selected-members-plot')
            ], style={'width': '50%', 'display': 'inline-block'})
        ], style={'display': 'flex', 'flexDirection': 'row'})
    ])

@callback(
    [Output('reduced-data-plot', 'figure'),
     Output('selected-members-plot', 'figure')],
    [Input('reduction-method', 'value'),
     Input('colored-attribute', 'value'),
     Input('reduced-data-plot', 'selectedData'),
     Input('selected-algorithm', 'data')],
    [State('reduced-data-plot', 'selectedData')]
)
def update_reduced_data_visualization(reduction_method, colored_attribute, selected_points, selected_algorithm, current_selection):
    """Update reduced data visualization and selected members plot."""
    global current_selected_points
    
    if not reduction_method or not colored_attribute or not selected_algorithm:
        return go.Figure(), go.Figure()
    
    # Initialize selected_indices
    selected_indices = []
    full_filename = os.path.join(selected_algorithm, str(get_next_cluster_size(selected_algorithm, None)))
    indices = get_indices(full_filename)
    
    # Update selected points if new selection is made
    if selected_points and selected_points.get('points'):  # Only update if there are actually points selected
        current_selected_points = selected_points
        print(f"[DEBUG] New selection made: {len(selected_points['points'])} points selected")
    elif current_selection and current_selection.get('points'):  # Only use current selection if it has points
        current_selected_points = current_selection
        print(f"[DEBUG] Using current selection: {len(current_selection['points'])} points selected")
    
    # Update selected_indices if we have selected points
    if current_selected_points and 'points' in current_selected_points:
        points = current_selected_points['points']
        if points:
            selected_indices = [p['pointIndex'] for p in points]
    
    # Initialize selected_members_fig
    selected_members_fig = go.Figure()

    try:
        # Create reduced data plot using clustered indices
        reduced_fig = create_reduced_data_plot(
            indices,
            reduction_method,
            colored_attribute,
            selected_indices
        )

        # Process selected points
        if current_selected_points and 'points' in current_selected_points:
            points = current_selected_points['points']
            if points:
                selected_indices = [p['pointIndex'] for p in points]
                print(f"[DEBUG] Processing {len(selected_indices)} selected points")
                
                # Get cluster members for selected points
                cluster_members = get_cluster_members(selected_indices, full_filename)
                if cluster_members:
                    # Create selected members plot
                    selected_members_fig = create_selected_members_plot(
                        cluster_members, reduction_method, colored_attribute
                    )

        return reduced_fig, selected_members_fig
    except Exception as e:
        print(f"Error in visualization: {e}")
        return go.Figure(), go.Figure()

def create_reduced_data_plot(indices, reduction_method, colored_attribute, selected_indices=None):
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
    # Berechne die Reduktion für die gegebenen Indizes
    reduced_data = get_reduced_dataset_cached(indices, method=reduction_method)
    
    # Titel dynamisch anpassen
    if selected_indices and len(selected_indices) > 0:
        title = f'2D Visualization of Clustered Data ({len(selected_indices)} clusters selected)'
    else:
        title = '2D Visualization of Clustered Data'

    reduced_fig = go.Figure()
    reduced_fig.add_trace(go.Scatter(
        x=reduced_data[:, 0],
        y=reduced_data[:, 1],
        mode='markers',
        marker=dict(
            size=5,
            color=original_dataframe.iloc[indices][colored_attribute],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=colored_attribute)
        ),
        text=[f"Point {i}" for i in range(len(reduced_data))],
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

def create_selected_members_plot(cluster_members, reduction_method, colored_attribute):
    """
    Create the plot for selected cluster members.
    
    Args:
        cluster_members: List of indices of cluster members
        reduction_method: The dimensionality reduction method to use
        colored_attribute: The attribute to color the points by
    
    Returns:
        go.Figure: The selected members plot
    """
    if not cluster_members:
        return go.Figure()
    
    # Get reduced data for the cluster members
    reduced_data = get_reduced_dataset_cached(cluster_members, method=reduction_method)
    
    selected_members_fig = go.Figure()
    selected_members_fig.add_trace(go.Scatter(
        x=reduced_data[:, 0],
        y=reduced_data[:, 1],
        mode='markers',
        marker=dict(
            size=2,
            color=original_dataframe.iloc[cluster_members][colored_attribute],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=colored_attribute)
        ),
        text=[f"Point {i}" for i in cluster_members],
        hoverinfo='text'
    ))
    selected_members_fig.update_layout(
        title=f'Selected Cluster Members ({len(cluster_members)} points)',
        xaxis_title='Dimension 1',
        yaxis_title='Dimension 2',
        showlegend=False
    )
    return selected_members_fig

def get_cluster_members(selected_indices, selected_dataset):
    """
    Get all points that belong to the clusters of the selected points.
    
    Args:
        selected_indices: List of selected point indices
        selected_dataset: Name of the selected dataset (e.g. 'Dataset-kmeans-500.txt')
    
    Returns:
        list: List of indices of all points that belong to the selected clusters
    """
    # Lade die Dictionary-Datei
    dict_path = data(os.path.join(selected_dataset, "dict.txt"))
    
    if not os.path.exists(dict_path):
        print(f"[DEBUG] No dictionary file found at {dict_path}")
        return None

    # Lese die Dictionary-Datei und sammle alle Cluster-Mitglieder
    all_members = []
    with open(dict_path, 'r') as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if i in selected_indices:
                indices = [int(idx) for idx in line.strip().split('\t')[1].split(',')]
                all_members.extend(indices)
    
    return all_members
         