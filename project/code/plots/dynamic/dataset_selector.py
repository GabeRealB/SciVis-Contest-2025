import dash
from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL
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
                           and os.path.exists(os.path.join(algorithm_path, size, 'dict.txt'))]
            if cluster_sizes:
                algorithms.append(algorithm)
    return sorted(algorithms)





import os
import re
from utils.cfg import data

import os
import re
from utils.cfg import data
import os
import re
from utils.cfg import data

def get_available_cluster_sizes_and_labels(algorithm):
    import os
    import re
    from utils.cfg import data

    results = []
    algorithm_path = data(algorithm)
    if not os.path.exists(algorithm_path):
        return []
    for dirname in os.listdir(algorithm_path):
        dirpath = os.path.join(algorithm_path, dirname)
        if not os.path.isdir(dirpath):
            continue
        dictfile = os.path.join(dirpath, 'dict.txt')
        if not os.path.exists(dictfile):
            continue
        if dirname.isdigit():
            results.append((f"{dirname} clusters", dirname))
        else:
            m = re.match(r'level_(\d+)_(\d+)', dirname)
            if m:
                level = m.group(1)
                size = m.group(2)
                results.append((f"Level {level}: {size} clusters", dirname))
    # Sort level first, then classic numerically
    def sortkey(t):
        v = t[1]
        if v.isdigit():
            return (0, int(v))
        elif v.startswith('level_'):
            parts = v.split('_')
            return (1, int(parts[1]), int(parts[2]))
        return (2, 0, 0)
    results.sort(key=sortkey)
    return results
@callback(
    [
        Output({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Output({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    ],
    Input({'type': 'algorithm-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    State({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
)
def update_cluster_size_dropdown(selected_algorithm, prev_cluster_size):
    """Update the cluster size dropdown based on the selected algorithm."""
    
    # check if the algorithm selection indeed changed 
    # to prevent overwriting the persistent state of the cluster size dropdown
    algorithm_updated = ctx.triggered_id is not None and ctx.triggered_id["type"] == "algorithm-dropdown"

    print("Update sizes!!!")
    if not selected_algorithm:
        return [], None if algorithm_updated else prev_cluster_size
    
    cluster_sizes = get_available_cluster_sizes(selected_algorithm)
    if not cluster_sizes:
        return [], None if algorithm_updated else prev_cluster_size

    options = [{'label': str(size), 'value': size} for size in sorted(cluster_sizes)]
    return options, get_next_cluster_size(selected_algorithm, None) if algorithm_updated else prev_cluster_size    

@callback(
    Output({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value', allow_duplicate=True),
    [Input({'type': 'next-cluster-size-button', 'index': MATCH, 'group': MATCH}, 'n_clicks')],
    [State('algorithm-dropdown', 'value'),
     State({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value')],
    prevent_initial_call=True
)
def update_to_next_cluster_size(n_clicks, selected_algorithm, current_size):
    """Update to the next larger cluster size when the button is clicked."""
    if not n_clicks or not selected_algorithm or not current_size:
        return dash.no_update
    
    next_size = get_next_cluster_size(selected_algorithm, current_size)
    return next_size if next_size else current_size

@callback(
    [Output({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
     Output({'type': 'selected-cluster-size', 'group': MATCH}, 'data')],
    [
        Input({'type': 'algorithm-dropdown', 'index': ALL, 'group': MATCH}, 'value'),
        Input({'type': 'cluster-size-dropdown', 'index': ALL, 'group': MATCH}, 'value')
    ]
)
def update_group_selection(algorithm_values, cluster_size_values):
    selected_algorithm = next((v for v in reversed(algorithm_values) if v is not None), None)
    selected_cluster_size = next((v for v in reversed(cluster_size_values) if v is not None), None)
    # Force cluster_size to string here for safety
    if selected_cluster_size is not None:
        selected_cluster_size = str(selected_cluster_size)
    return selected_algorithm, selected_cluster_size

@callback(
    [Output({'type': 'features-dropdown',  'index': MATCH, 'group': MATCH}, 'options'),
     Output({'type': 'features-dropdown',  'index': MATCH, 'group': MATCH}, 'value')],
    Input({'type': 'feature-category-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    State({'type': 'features-dropdown', 'index': MATCH, 'group': MATCH}, 'value')
)
def update_features(selected_category, prev_values):
    """Update available attributes based on the selected dataset and category."""
    print("Update features", selected_category)
    
    df = original_dataframe
    
    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Filter by category if one is selected
    if selected_category:
        categories = get_categories(df)
        category_attrs = categories[selected_category]
        numeric_cols = [col for col in numeric_cols if col in category_attrs]
    
    # Create options for dropdown
    options = [{'label': col, 'value': col} for col in numeric_cols]
    
    # Select no columns by default if no category is selected
    # If category is selected, select all attributes in that category
    default_values = [] if not selected_category else numeric_cols
    
    # this prevents overwriting the persistent state of the feature selection dropdown
    out_values = prev_values
    if ctx.triggered_id is not None and ctx.triggered_id["type"] == "feature-category-dropdown":
        out_values = default_values

    return options, out_values 

@callback(
    Output({'type': 'selected-features', 'group': MATCH}, 'data'),
    Input({'type': 'features-dropdown','index': ALL, 'group': MATCH}, 'value')
)
def update_selected_features(selected_features):
    print("UPDATE SELECTED FEATUZRES",selected_features)
    if not selected_features:
        return None
    return selected_features[0]#only the first one... TODO change this maybe?    

class DatasetSelectorPanel(Panel):
    panel_type = "dataset"
    def __init__(self, title: str = "Dataset Selector", id: str = None, width: int = 1, group: str = 'default'):
        super().__init__(title=title, id=id, width=width, group=group)
        

    def create_dataset_selector(self, state=None):
        state = state or {}  # fallback to empty dict
        algorithms = get_available_algorithms()
        dropdown_style = {'width': '100%', 'marginLeft': '0px'}
        label_style = {'marginLeft': '0px', 'display': 'block'}

        return html.Div([
            html.Label("Dataset:", style=label_style),
            html.Div([
                dcc.Store(id={'type': 'panel-state-dataset', 'index': self.id, 'group': self.group}),
                html.Div([
                    html.Label('Select Algorithm:', style=label_style),
                    dcc.Dropdown(
                        id={'type': 'algorithm-dropdown', 'index': self.id, 'group': self.group},
                        options=[{'label': algo, 'value': algo} for algo in algorithms],
                        placeholder='Select an algorithm...',
                        style=dropdown_style,
                        value=state.get('algorithm-dropdown', None)  
                    )
                ], style={'flex': 1, 'marginRight': '20px'}),
                html.Div([
                    html.Label('Select Number of Clusters:', style=label_style),
                    dcc.Dropdown(
                        id={'type': 'cluster-size-dropdown', 'index': self.id, 'group': self.group},
                        options=state.get('cluster-size-dropdown-options', []),
                        placeholder='Select number of clusters...',
                        style=dropdown_style,
                        value=state.get('cluster-size-dropdown', None)   
                    )
                ], style={'flex': 1})
            ], style={'display': 'flex', 'alignItems': 'center', 'margin': '20px 0 0 0', 'gap': '20px', 'width': '100%'}),
            html.Div([
                html.Button(
                    'Next Larger Cluster Size',
                    id={'type': 'next-cluster-size-button', 'index': self.id, 'group': self.group},
                    n_clicks=state.get('next-cluster-size-button', 0),  # <--- persist n_clicks if desired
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
                        id={'type': 'feature-category-dropdown', 'index': self.id, 'group': self.group},
                        options=[{'label': cat, 'value': cat} for cat in get_categories(original_dataframe)],
                        value=state.get('feature-category-dropdown', None),  # <--- persist value
                        placeholder='Select category...',
                        style=dropdown_style
                    )
                ], style={'flex': 1, 'marginRight': '20px'}),
                html.Div([
                    html.Label('Select Attributes:', style=label_style),
                    dcc.Dropdown(
                        id={'type': 'features-dropdown', 'index': self.id, 'group': self.group},
                        multi=True,
                        placeholder='Select attributes...',
                        style=dropdown_style,
                        options=state.get('features-dropdown-options', []),
                        value=state.get('features-dropdown', [])  # <--- persist value
                    )
                ], style={'flex': 1})
            ], style={'display': 'flex', 'alignItems': 'center', 'margin': '20px 0 0 0', 'gap': '20px', 'width': '100%'})
        ])

    def get_layout(self, state=None):
        print(f"get_layout called for panel: {self.id}, group: {self.group}, type: {type(self).__name__}")
        base_layout = super().get_layout()
        # Pass state to create_dataset_selector
        content_div = base_layout.children[2]
        content_div.children = self.create_dataset_selector(state=state)
        return base_layout
