import dash
from dash import html, dcc, Input, Output, State, no_update, ctx, ALL, MATCH, callback
import pandas as pd
import plotly.express as px
import os
import uuid

# Your panel imports (make sure these are accessible)
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.metrics import create_metrics_component
from plots.dynamic.visualization import create_reduced_data_component
from plots.dynamic.correlation import create_correlation_component
from plots.dynamic.framework import PanelSelector, EmbeddingPanel

# -------------------------
# Helper functions for clustering data
# -------------------------

def data(file=None):
    base_dir = r"F:/repos/group-01/project/data"
    if file is None:
        return base_dir
    else:
        return os.path.join(base_dir, file)
def get_available_algorithms():
    base_dir = data()
    if not os.path.isdir(base_dir):
        print(f"Warning: Clustering results directory not found: {base_dir}")
        return []
    try:
        return sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    except Exception as e:
        print(f"Error listing algorithms in {base_dir}: {e}")
        return []

def get_available_cluster_sizes(algorithm):
    base_dir = data()
    algo_path = os.path.join(base_dir, algorithm)
    if not os.path.isdir(algo_path):
        return []
    try:
        sizes = []
        for item in os.listdir(algo_path):
            size_path = os.path.join(algo_path, item)
            if os.path.isdir(size_path) and os.path.exists(os.path.join(size_path, "data.txt")):
                sizes.append(item)
        return sorted(sizes, key=lambda x: int(x) if x.isdigit() else x)
    except Exception as e:
        print(f"Error listing cluster sizes in {algo_path}: {e}")
        return []

def get_next_cluster_size(algorithm, current_size):
    sizes = get_available_cluster_sizes(algorithm)
    if not sizes:
        return None
    if current_size is None:
        return sizes[0]
    for size in sizes:
        try:
            if int(size) > int(current_size):
                return size
        except Exception:
            continue
    return sizes[-1]

def get_indices(full_filename):
    base_dir = data()
    path = os.path.join(base_dir, full_filename, "data.txt")
    if not os.path.exists(path):
        print(f"Indices file not found: {path}")
        return []
    try:
        with open(path, "r") as f:
            return [int(line.strip()) for line in f if line.strip().isdigit()]
    except Exception as e:
        print(f"Error reading indices from {path}: {e}")
        return []

# -------------------------
# Dash app and panel selector
# -------------------------

app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)
server = app.server

panel_selector = PanelSelector()
panel_selector.available_panels['Embedding Panel'] = EmbeddingPanel

_embedding_cache = {}

# -------------------------
# App layout
# -------------------------

app.layout = html.Div([
    # Stores to hold shared data
    dcc.Store(id='selected-algorithm', storage_type='session'),
    dcc.Store(id='selected-cluster-size', storage_type='session'),
    dcc.Store(id='clustered-indices', storage_type='session'),
    dcc.Store(id='panels-store', data=[], storage_type='session'),

    # Controls and panel selector row
    html.Div([
        html.Div([
            html.Label('Select Algorithm:'),
            dcc.Dropdown(
                id='algorithm-dropdown',
                options=[{'label': a, 'value': a} for a in get_available_algorithms()],
                placeholder='Select an algorithm...',
                style={'width': '250px'}
            ),
        ], style={'display': 'inline-block', 'marginRight': '30px', 'verticalAlign': 'bottom'}),

        html.Div([
            html.Label('Select Number of Clusters:'),
            dcc.Dropdown(
                id='cluster-size-dropdown',
                options=[],
                placeholder='Select number of clusters...',
                style={'width': '250px'}
            ),
        ], style={'display': 'inline-block', 'marginRight': '30px', 'verticalAlign': 'bottom'}),

        html.Button(
            'Next Larger Cluster Size',
            id='next-cluster-size-button',
            style={
                'padding': '6px 12px',
                'backgroundColor': '#4CAF50',
                'color': 'white',
                'border': 'none',
                'borderRadius': '4px',
                'cursor': 'pointer',
                'verticalAlign': 'bottom'
            }
        ),

        html.Div([
            html.Label('Add Panel:'),
            panel_selector.get_layout(),  # Contains dropdown with id='panel-selector' and add button
        ], style={'display': 'inline-block', 'marginLeft': '40px', 'verticalAlign': 'bottom'}),
    ], style={
        'margin': '20px',
        'whiteSpace': 'nowrap',
        'alignItems': 'center',
        'display': 'flex',
        'flexWrap': 'wrap'
    }),

    # Container to render panels dynamically
    html.Div(
        id='panels-container',
        style={
            'display': 'grid',
            'gridTemplateColumns': 'repeat(auto-fill, minmax(500px, 1fr))',
            'gap': '20px',
            'padding': '20px',
            'width': '100%',
            'boxSizing': 'border-box',
            'overflow': 'visible',
            'alignItems': 'start',
        }
    ),

    # Debug info output
    html.Div(id='debug-output', style={'margin': '20px', 'whiteSpace': 'pre-wrap', 'fontFamily': 'monospace'}),
])

# -------------------------
# Callback to update cluster sizes when algorithm changes
# -------------------------

@callback(
    Output('cluster-size-dropdown', 'options'),
    Output('cluster-size-dropdown', 'value'),
    Input('algorithm-dropdown', 'value'),
    prevent_initial_call=True
)
def update_cluster_sizes(selected_algorithm):
    if not selected_algorithm:
        return [], None
    sizes = get_available_cluster_sizes(selected_algorithm)
    if not sizes:
        return [], None
    options = [{'label': size, 'value': size} for size in sizes]
    default_val = get_next_cluster_size(selected_algorithm, None)
    return options, default_val

# -------------------------
# Callback to bump cluster size to next bigger on button click
# -------------------------

@callback(
    Output('cluster-size-dropdown', 'value'),
    Input('next-cluster-size-button', 'n_clicks'),
    State('algorithm-dropdown', 'value'),
    State('cluster-size-dropdown', 'value'),
    prevent_initial_call=True
)
def bump_cluster_size(n_clicks, selected_algorithm, current_size):
    if not n_clicks or not selected_algorithm or not current_size:
        return no_update
    next_size = get_next_cluster_size(selected_algorithm, current_size)
    return next_size if next_size else current_size

# -------------------------
# Callback to update selected algorithm, cluster size, and indices stores
# -------------------------

@callback(
    Output('selected-algorithm', 'data'),
    Output('selected-cluster-size', 'data'),
    Output('clustered-indices', 'data'),
    Input('algorithm-dropdown', 'value'),
    Input('cluster-size-dropdown', 'value'),
    prevent_initial_call=True
)
def update_selection(algorithm, cluster_size):
    if not algorithm or not cluster_size:
        return None, None, None
    full_path = os.path.join(algorithm, str(cluster_size))
    indices = get_indices(full_path)
    return algorithm, cluster_size, indices

# -------------------------
# Callbacks to add and remove panels dynamically
# -------------------------

@callback(
    Output('panels-store', 'data'),
    Input('add-panel-button', 'n_clicks'),
    State('panel-selector', 'value'),
    State('panels-store', 'data'),
    prevent_initial_call=True
)
def add_panel(n_clicks, selected_panel, current_panels):
    if not n_clicks or not selected_panel:
        return no_update
    if current_panels is None:
        current_panels = []
    panel_class = panel_selector.available_panels.get(selected_panel)
    if not panel_class:
        return no_update
    new_panel = panel_class()
    current_panels.append({
        'type': selected_panel,
        'id': new_panel.id,
        'width': new_panel.width
    })
    return current_panels

@callback(
    Output('panels-store', 'data'),
    Input({'type': 'delete-panel', 'index': ALL}, 'n_clicks'),
    State('panels-store', 'data'),
    prevent_initial_call=True
)
def delete_panel(n_clicks_list, current_panels):
    if not current_panels or not n_clicks_list or all(click is None for click in n_clicks_list):
        raise dash.exceptions.PreventUpdate
    triggered_id = ctx.triggered_id
    if triggered_id:
        panel_id = triggered_id['index']
        current_panels = [p for p in current_panels if p['id'] != panel_id]
    return current_panels

@callback(
    Output('panels-container', 'children'),
    Input('panels-store', 'data'),
)
def render_panels(panels_data):
    if not panels_data:
        return []
    children = []
    for p in panels_data:
        panel_class = panel_selector.available_panels.get(p['type'])
        if panel_class is None:
            continue
        panel = panel_class()
        panel.id = p['id']
        panel.width = p.get('width', 1)
        children.append(panel.get_layout())
    return children

# -------------------------
# Embedding panel callbacks
# -------------------------

@callback(
    Output({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    Input({'type': 'embedding-file-dropdown', 'index': MATCH}, 'value'),
    prevent_initial_call=True
)
def load_embedding_file(filepath):
    if filepath not in _embedding_cache:
        if not os.path.isfile(filepath):
            return no_update
        _embedding_cache[filepath] = pd.read_csv(filepath)
    df = _embedding_cache[filepath]
    return df.to_json(date_format='iso', orient='split')

@callback(
    Output({'type': 'embedding-column-dropdown', 'index': MATCH}, 'options'),
    Output({'type': 'embedding-column-dropdown', 'index': MATCH}, 'value'),
    Input({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    prevent_initial_call=True
)
def update_columns_options(jsonified_df):
    if jsonified_df is None:
        return [], None
    df = pd.read_json(jsonified_df, orient='split')
    col_names = df.columns
    options = []
    for col in col_names:
        if col.endswith('_1') and (col[:-2] + '_2') in col_names:
            embed_name = col[:-2]
            options.append({'label': embed_name, 'value': embed_name})
    if options:
        return options, options[0]['value']
    else:
        return [], None

@callback(
    Output({'type': 'embedding-graph', 'index': MATCH}, 'figure'),
    Input({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    Input({'type': 'embedding-column-dropdown', 'index': MATCH}, 'value'),
    prevent_initial_call=True
)
def update_embedding_graph(jsonified_df, selected_embedding_name):
    if jsonified_df is None or selected_embedding_name is None:
        return {}
    df = pd.read_json(jsonified_df, orient='split')
    xcol = selected_embedding_name + '_1'
    ycol = selected_embedding_name + '_2'
    if xcol not in df.columns or ycol not in df.columns:
        return {}
    fig = px.scatter(
        df,
        x=xcol,
        y=ycol,
        title=f"Embedding: {selected_embedding_name}"
    )
    return fig

# -------------------------
# Debug info display
# -------------------------

@callback(
    Output('debug-output', 'children'),
    Input('selected-algorithm', 'data'),
    Input('selected-cluster-size', 'data'),
    Input('clustered-indices', 'data'),
    Input('panels-store', 'data')
)
def show_debug_info(algorithm, cluster_size, indices, panels):
    lines = [
        f"Algorithm: {algorithm}",
        f"Cluster size: {cluster_size}",
        f"Number of indices: {len(indices) if indices else 0}",
        f"Panels: {panels}",
    ]
    return "\n".join(str(line) for line in lines)

# -------------------------
# Run app
# -------------------------

if __name__ == '__main__':
    app.run(debug=True)