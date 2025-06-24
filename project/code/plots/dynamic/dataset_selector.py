import dash
from dash import html, dcc, callback, Input, Output, State
import pandas as pd
import numpy as np
import os
from utils.cfg import data, original_dataframe
from utils.utils import get_available_cluster_sizes, get_next_cluster_size, get_indices, get_categories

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
    print("Created dataset selector!!!")
    return html.Div([
        html.Label("Dataset:"),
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
                    'marginTop': '10px',
                    'marginBottom': '10px',
                    'padding': '10px 20px',
                    'backgroundColor': '#4CAF50',
                    'color': 'white',
                    'border': 'none',
                    'borderRadius': '4px',
                    'cursor': 'pointer'
                }
            )
        ], style={'textAlign': 'center'}),

        html.Label("Features:"),
        html.Div(
            style={
                'overflowX': 'auto',
                'overflowY': 'visible',  # Wichtig für Dropdowns
                'paddingBottom': '10px'  # Um den Scrollbalken sichtbar zu machen
            },
            children=[
                html.Div([
                    html.Label('Select Category:'),
                    dcc.Dropdown(
                        id='feature-category-dropdown',
                        options=[{'label': cat, 'value': cat} for cat in get_categories(original_dataframe)],
                        value='Properties',
                        placeholder='Select category...'
                    ),
                    html.Label('Select Attributes:'),
                    dcc.Dropdown(
                        id='features-dropdown',
                        multi=True,
                        placeholder='Select attributes...'
                    )
                    ], style={'width': '95%', 'minWidth': '250px', 'margin': '20px'}) # Adjusted minWidth for controls
            ]
        )
    ])

@callback(
    [Output('cluster-size-dropdown', 'options'),
     Output('cluster-size-dropdown', 'value')],
    Input('algorithm-dropdown', 'value')
)
def update_cluster_size_dropdown(selected_algorithm):
    """Update the cluster size dropdown based on the selected algorithm."""
    print("Update sizes!!!")
    if not selected_algorithm:
        return [], None
    
    cluster_sizes = get_available_cluster_sizes(selected_algorithm)
    if not cluster_sizes:
        return [], None
    
    options = [{'label': str(size), 'value': size} for size in sorted(cluster_sizes)]
    return options, get_next_cluster_size(selected_algorithm, None)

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
    [Output('selected-algorithm', 'data'),
     Output('selected-cluster-size', 'data'),
     Output('clustered-indices', 'data')],
    [Input('algorithm-dropdown', 'value'),
     Input('cluster-size-dropdown', 'value')]
)
def update_dataframe(selected_algorithm, cluster_size):
    """Update the dataframe based on the selected algorithm and cluster size."""
    if not selected_algorithm or not cluster_size:
        return None, None, None
    full_filename = os.path.join(selected_algorithm, str(cluster_size))
    indices = get_indices(full_filename)
    return selected_algorithm, cluster_size, indices

@callback(
    [Output('features-dropdown', 'options'),
     Output('features-dropdown', 'value')],
    [Input('selected-algorithm', 'data'),
     Input('selected-cluster-size', 'data'),
     Input('feature-category-dropdown', 'value')]
)
def update_features(selected_algorithm, cluster_size, selected_category):
    """Update available attributes based on the selected dataset and category."""
    if not selected_algorithm:
        return [], []
    # Load the dataset
    full_filename = os.path.join(selected_algorithm, str(cluster_size), "data.txt")
    df = pd.read_csv(data(full_filename), sep='\t', encoding='latin1')
    
    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Filter by category if one is selected
    if selected_category:
        categories = get_categories(df)
        category_attrs = categories[selected_category]
        numeric_cols = [col for col in numeric_cols if col in category_attrs]
    
    # Create options for dropdown
    options = [{'label': col, 'value': col} for col in numeric_cols]
    
    # Select first 5 numeric columns by default if no category is selected
    # If category is selected, select all attributes in that category
    default_values = numeric_cols[:5] if not selected_category else numeric_cols
    
    return options, default_values

@callback(
    Output('selected-features', 'data'),
    Input('features-dropdown', 'value')
)
def update_selected_features(selected_features):
    return selected_features    
