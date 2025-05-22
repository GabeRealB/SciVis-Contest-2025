import dash
from dash import html, dcc, callback, Input, Output, State
import pandas as pd
import os
from utils.cfg import data
from utils.utils import get_available_cluster_sizes, get_next_cluster_size

def get_available_algorithms():
    """Get list of available clustering algorithms."""
    algorithms = []
    base_dir = data("")
    for algorithm in os.listdir(base_dir):
        algorithm_path = os.path.join(base_dir, algorithm)
        if os.path.isdir(algorithm_path):
            # Check if there are any cluster size folders
            cluster_sizes = [size for size in os.listdir(algorithm_path) 
                           if os.path.isdir(os.path.join(algorithm_path, size)) 
                           and os.path.exists(os.path.join(algorithm_path, size, 'data.txt'))]
            if cluster_sizes:
                algorithms.append(algorithm)
    return sorted(algorithms)

def create_dataset_selector():
    """Create the dataset selector component."""
    algorithms = get_available_algorithms()
    
    return html.Div([
        html.H2('Dataset Selection'),
        html.Div([
            html.Div([
                html.Label('Select Algorithm:'),
                dcc.Dropdown(
                    id='algorithm-dropdown',
                    options=[{'label': algo, 'value': algo} for algo in algorithms],
                    placeholder='Select an algorithm...',
                    style={'width': '100%'}
                )
            ], style={'width': '45%', 'marginRight': '20px'}),
            html.Div([
                html.Label('Select Number of Clusters:'),
                dcc.Dropdown(
                    id='cluster-size-dropdown',
                    options=[],
                    placeholder='Select number of clusters...',
                    style={'width': '100%'}
                )
            ], style={'width': '45%'})
        ], style={
            'display': 'flex',
            'justifyContent': 'space-between',
            'alignItems': 'flex-start',
            'margin': '20px'
        }),
        html.Div([
            html.Button(
                'Next Larger Cluster Size',
                id='next-cluster-size-button',
                style={
                    'margin': '10px',
                    'padding': '10px 20px',
                    'backgroundColor': '#4CAF50',
                    'color': 'white',
                    'border': 'none',
                    'borderRadius': '4px',
                    'cursor': 'pointer'
                }
            )
        ], style={'textAlign': 'center'})
    ], style={
        'margin': '20px',
        'border': '1px solid #ccc',
        'padding': '20px',
        'border-radius': '8px',
        'background-color': 'white'
    })

@callback(
    [Output('cluster-size-dropdown', 'options'),
     Output('cluster-size-dropdown', 'value')],
    Input('algorithm-dropdown', 'value')
)
def update_cluster_size_dropdown(selected_algorithm):
    """Update the cluster size dropdown based on the selected algorithm."""
    if not selected_algorithm:
        return [], None
    
    cluster_sizes = get_available_cluster_sizes(selected_algorithm)
    if not cluster_sizes:
        return [], None
    
    options = [{'label': str(size), 'value': size} for size in sorted(cluster_sizes)]
    return options, cluster_sizes[0]

@callback(
    Output('cluster-size-dropdown', 'value', allow_duplicate=True),
    [Input('next-cluster-size-button', 'n_clicks')],
    [State('algorithm-dropdown', 'value'),
     State('cluster-size-dropdown', 'value')],
    prevent_initial_call=True
)
def update_to_next_cluster_size(n_clicks, selected_algorithm, current_size):
    """Update to the next larger cluster size when the button is clicked."""
    if not n_clicks or not selected_algorithm or not current_size:
        return dash.no_update
    
    next_size = get_next_cluster_size(selected_algorithm, current_size)
    return next_size if next_size else current_size

@callback(
    [Output('selected-dataset', 'data'),
     Output('clustered-indices', 'data')],
    [Input('algorithm-dropdown', 'value'),
     Input('cluster-size-dropdown', 'value')]
)
def update_dataframe(selected_algorithm, cluster_size):
    """Update the dataframe based on the selected algorithm and cluster size."""
    if not selected_algorithm or not cluster_size:
        return None, None
    
    cluster = os.path.join(selected_algorithm, str(cluster_size))
    
    # Load the cluster indices
    dict_file = os.path.join(data(cluster), 'dict.txt')

    with open(dict_file, 'r') as f:
        indices = []
        for line in f:
            indices.append(int(line.strip().split('\t')[0]))

    return cluster, indices
