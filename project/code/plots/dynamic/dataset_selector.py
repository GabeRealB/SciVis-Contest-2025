import dash
from dash import html, dcc, callback, Input, Output, State
import pandas as pd
import os
from utils.cfg import data
from utils.utils import get_available_cluster_sizes, get_next_cluster_size, get_indices


def get_available_algorithms():
    """Get list of available clustering algorithms, guarding missing paths."""
    base_dir = data()  # your base clustering results path

    if not os.path.isdir(base_dir):
        print(f"Warning: Clustering results directory does not exist: {base_dir}")
        return []

    try:
        algorithms = [
            algo for algo in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, algo))
        ]
    except Exception as e:
        print(f"Error accessing directory {base_dir}: {e}")
        return []

    return sorted(algorithms)

 

def create_dataset_selector():
    """Create the dataset selector component."""
    algorithms = get_available_algorithms()

    return html.Div([
        html.Div(
            style={
                'overflowX': 'auto',
                'overflowY': 'visible',  # Wichtig für Dropdowns
                'paddingBottom': '10px'  # Um den Scrollbalken sichtbar zu machen
            },
            children=[
                html.Div([
                    html.Div([
                        html.Label('Select Algorithm:'),
                        dcc.Dropdown(
                            id='algorithm-dropdown',
                            options=[{'label': algo, 'value': algo} for algo in algorithms],
                            placeholder='Select an algorithm...',
                            style={'width': '100%'}
                        )
                    ], style={'width': '45%', 'minWidth': '200px', 'marginRight': '20px'}),
                    html.Div([
                        html.Label('Select Number of Clusters:'),
                        dcc.Dropdown(
                            id='cluster-size-dropdown',
                            options=[],
                            placeholder='Select number of clusters...',
                            style={'width': '100%'}
                        )
                    ], style={'width': '45%', 'minWidth': '200px'})
                ], style={
                    'display': 'flex',
                    'justifyContent': 'space-between',
                    'alignItems': 'flex-start',
                    'margin': '20px',
                    'minWidth': 'fit-content'  # Verhindert, dass der Inhalt schrumpft
                })
            ]
        ),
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
    ])

@callback(
    Output('cluster-size-dropdown', 'options', allow_duplicate=True),
    Output('cluster-size-dropdown', 'value', allow_duplicate=True),
    Input('algorithm-dropdown', 'value'),
    prevent_initial_call=True
)
def update_cluster_size_dropdown(selected_algorithm):
    if not selected_algorithm:
        return [], None

    cluster_sizes = get_available_cluster_sizes(selected_algorithm)
    if not cluster_sizes:
        return [], None

    options = [{'label': str(size), 'value': size} for size in sorted(cluster_sizes)]
    return options, get_next_cluster_size(selected_algorithm, None)

@callback(
    Output('cluster-size-dropdown', 'value', allow_duplicate=True),
    Input('next-cluster-size-button', 'n_clicks'),
    State('algorithm-dropdown', 'value'),
    State('cluster-size-dropdown', 'value'),
    prevent_initial_call=True
)
def update_to_next_cluster_size(n_clicks, selected_algorithm, current_size):
    if not n_clicks or not selected_algorithm or not current_size:
        return no_update
    next_size = get_next_cluster_size(selected_algorithm, current_size)
    return next_size if next_size else current_size

# New callback to set shared dcc.Stores with selections and indices
@callback(
    Output('selected-algorithm', 'data'),
    Output('selected-cluster-size', 'data'),
    Output('clustered-indices', 'data'),
    Input('algorithm-dropdown', 'value'),
    Input('cluster-size-dropdown', 'value')
)
def update_selection_data(selected_algorithm, cluster_size):
    if not selected_algorithm or not cluster_size:
        return None, None, None
    
    full_path = os.path.join(selected_algorithm, str(cluster_size))
    indices = get_indices(full_path)
    
    return selected_algorithm, cluster_size, indices
		