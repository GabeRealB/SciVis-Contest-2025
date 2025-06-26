import dash
from dash import html, dcc, callback, Input, Output, State
import pandas as pd
import numpy as np
import os
from utils.cfg import data, original_dataframe
from utils.utils import get_available_cluster_sizes, get_next_cluster_size, get_indices, get_categories
from plots.dynamic.framework import Panel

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
    dropdown_style = {'width': '100%', 'marginLeft': '0px'}
    label_style = {'marginLeft': '0px', 'display': 'block'}
    return html.Div([
        html.Label("Dataset:", style=label_style),
        html.Div([
            html.Div([
                html.Label('Select Algorithm:', style=label_style),
                dcc.Dropdown(
                    id='algorithm-dropdown',
                    options=[{'label': algo, 'value': algo} for algo in algorithms],
                    placeholder='Select an algorithm...',
                    style=dropdown_style
                )
            ], style={'flex': 1, 'marginRight': '20px'}),
            html.Div([
                html.Label('Select Number of Clusters:', style=label_style),
                dcc.Dropdown(
                    id='cluster-size-dropdown',
                    options=[],
                    placeholder='Select number of clusters...',
                    style=dropdown_style
                )
            ], style={'flex': 1})
        ], style={'display': 'flex', 'alignItems': 'center', 'margin': '20px 0 0 0', 'gap': '20px', 'width': '100%'}),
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
                    'cursor': 'pointer',
                    'textAlign': 'left',
                    'display': 'block'
                }
            )
        ], style={'textAlign': 'left', 'width': '100%'}),
        html.Label("Features:", style=label_style),
        html.Div([
            html.Div([
                html.Label('Select Category:', style=label_style),
                dcc.Dropdown(
                    id='feature-category-dropdown',
                    options=[{'label': cat, 'value': cat} for cat in get_categories(original_dataframe)],
                    value='Properties',
                    placeholder='Select category...',
                    style=dropdown_style
                )
            ], style={'flex': 1, 'marginRight': '20px'}),
            html.Div([
                html.Label('Select Attributes:', style=label_style),
                dcc.Dropdown(
                    id='features-dropdown',
                    multi=True,
                    placeholder='Select attributes...',
                    style=dropdown_style
                )
            ], style={'flex': 1})
        ], style={'display': 'flex', 'alignItems': 'center', 'margin': '20px 0 0 0', 'gap': '20px', 'width': '100%'})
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

class DatasetSelectorPanel(Panel):
    def __init__(self, title: str = "Dataset Selector", id: str = None, width: int = 1):
        super().__init__(title=title, id=id, width=width)

    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]
        content_div.children = create_dataset_selector()
        return base_layout    
