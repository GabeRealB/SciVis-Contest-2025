import numpy as np
import json
import os
import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output, MATCH, State, ALL
from utils.cfg import data,DATA_DIR
from plots.dynamic.framework import Panel
def get_metrics_folders(base_path):
    """Return a list of all subfolders in base_path."""
    return sorted([
        name for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name))
    ])
def load_metrics(metrics_path):
    """
    Load metrics from a JSON file.
    
    Args:
        metrics_path: Path to the metrics JSON file
    
    Returns:
        dict: Dictionary containing the loaded metrics
    """
    with open(metrics_path, 'r') as f:
        return json.load(f)

def create_metrics_display(metrics_data):
    """
    Create an HTML display for the metrics.
    
    Args:
        metrics_data: Dictionary containing the metrics
    
    Returns:
        html.Div: HTML display of the metrics
    """
    return html.Div([
        html.Div([
            html.H3('Distance Metrics'),
            html.Table([
                html.Tr([html.Td('Minimum Distance:'), html.Td(f"{metrics_data['min_min_distance']:.4f}")]),
                html.Tr([html.Td('Average Distance:'), html.Td(f"{metrics_data['avg_min_distance']:.4f}")]),
                html.Tr([html.Td('Median Distance:'), html.Td(f"{metrics_data['median_min_distance']:.4f}")]),
                html.Tr([html.Td('Maximum Distance:'), html.Td(f"{metrics_data['max_min_distance']:.4f}")]),
                html.Tr([html.Td('Reconstruction Error:'), html.Td(f"{metrics_data['reconstruction_error']:.4f}")])
            ])
        ])
    ])

def create_coverage_fig(metrics_data):
    """
    Create a figure showing the coverage distribution.
    
    Args:
        metrics_data: Dictionary containing the metrics or list of distances
    
    Returns:
        go.Figure: The coverage distribution plot
    """
    # Create figure
    fig = go.Figure()
    
    # Extract coverage_distribution from metrics
    if isinstance(metrics_data, dict) and 'coverage_distribution' in metrics_data:
        coverage_data = metrics_data['coverage_distribution']
    else:
        coverage_data = metrics_data
    
    # If coverage_data is a dictionary (new format)
    if isinstance(coverage_data, dict):
        xs = [float(eps) for eps in coverage_data.keys()]
        ys = [float(val) for val in coverage_data.values()]
        # Sort by x
        xs, ys = zip(*sorted(zip(xs, ys)))
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode='lines+markers',
            line=dict(color='#1f77b4', width=2),
            marker=dict(color='#1f77b4', size=4),
            name='Coverage'
        ))
    elif isinstance(coverage_data, list):
        # Fallback: Histogram as before
        hist, bin_edges = np.histogram(coverage_data, bins=50, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        fig.add_trace(go.Scatter(
            x=bin_centers,
            y=hist,
            mode='lines',
            line=dict(color='#1f77b4', width=2),
            name='Coverage Distribution'
        ))
    else:
        # Old format (dictionary with floats as keys)
        for dist, freq in coverage_data.items():
            dist_float = float(dist)
            fig.add_trace(go.Scatter(
                x=[dist_float],
                y=[freq],
                mode='markers',
                marker=dict(color='#1f77b4', size=4),
                name=f'Distance {dist_float:.2f}'
            ))
    
    fig.update_layout(
        title='',
        xaxis_title='Distance',
        yaxis_title='Fraction of Points Covered',
        showlegend=False,
        xaxis_type='log'
    )
    
    return fig 

METRICS_BASE_PATH = os.path.join(DATA_DIR, "clusters", "pyramid")

def create_metrics_component(state=None):
    """Create the metrics dropdown, display, and coverage component."""
    state = state or {}
    folders = get_metrics_folders(METRICS_BASE_PATH)
    value = state.get('metrics_folder', None)
    return html.Div([
        html.Div([
            html.Label('Metrics Dataset:'),
            dcc.Dropdown(
                id={'type': 'metrics-folder-dropdown', 'group': 'default'},
                options=[{'label': name, 'value': name} for name in folders],
                value=value,
                clearable=False,
            )
        ], style={'paddingBottom': '16px', 'width': '300px'}),
        html.Div([
            html.Div(id={'type': 'metrics-display', 'group': 'default'})
        ]),
        html.Div([
            html.H3('Coverage Distribution'),
            dcc.Graph(id={'type': 'coverage-plot', 'group': 'default'}),
            html.P("The earlier the graph reaches 1, the better", style={'marginTop': '8px', 'fontStyle': 'italic', 'color': '#666'})
        ])
    ], style={'display': 'flex', 'flexDirection': 'column'})


def register_callbacks_metrics(app):
    @app.callback(
        [
            Output({'type': 'metrics-display', 'group': MATCH}, 'children'),
            Output({'type': 'coverage-plot', 'group': MATCH}, 'figure'),
        ],
        [
            Input({'type': 'metrics-folder-dropdown', 'group': MATCH}, 'value'),
        ]
    )
    def update_metrics(selected_folder):
        if not selected_folder:
            return html.Div('Please select a metrics set'), go.Figure()
        # Construct the path to the metrics.json
        metrics_path = os.path.join(METRICS_BASE_PATH, selected_folder, 'metrics_leaf_clusters.json')
        if not os.path.exists(metrics_path):
            return html.Div('No metrics found for this dataset'), go.Figure()
        try:
            metrics_data = load_metrics(metrics_path)
            metrics_display = create_metrics_display(metrics_data)
            coverage_fig = create_coverage_fig(metrics_data)
            return metrics_display, coverage_fig
        except Exception as e:
            print(f"Error loading metrics: {e}")
            return html.Div('Error loading metrics'), go.Figure()
            
class MetricsPanel(Panel):
    panel_type = "metrics"

    def __init__(self, id: str = None, state=None):
        super().__init__(title="Metrics & Coverage", id=id, width=2, state=state)

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Panel content div
        # Use the existing component for display
        content_div.children = create_metrics_component()
        return base_layout 