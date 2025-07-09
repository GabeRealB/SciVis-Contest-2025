import numpy as np
import json
import os
import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output, MATCH, State, ALL
from utils.cfg import data
from plots.dynamic.framework import Panel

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
    # Erstelle Figure
    fig = go.Figure()
    
    # Extrahiere die coverage_distribution aus den Metriken
    if isinstance(metrics_data, dict) and 'coverage_distribution' in metrics_data:
        coverage_data = metrics_data['coverage_distribution']
    else:
        coverage_data = metrics_data
    
    # Wenn coverage_data ein Dictionary ist (neues Format)
    if isinstance(coverage_data, dict):
        xs = [float(eps) for eps in coverage_data.keys()]
        ys = [float(val) for val in coverage_data.values()]
        # Nach x sortieren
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
        # Fallback: Histogramm wie bisher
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
        # Altes Format (Dictionary mit floats als keys)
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

def create_metrics_component():
    """Create the metrics and coverage component."""
    return html.Div([
        html.Div([
            html.Div(id={'type': 'metrics-display', 'group': 'default'})
        ]),
        html.Div([
            html.H3('Coverage Distribution'),
            dcc.Graph(id={'type': 'coverage-plot', 'group': 'default'})
        ])
    ], style={'display': 'flex', 'flexDirection': 'column'})

@callback(
    [Output({'type': 'metrics-display', 'group': MATCH}, 'children'),
     Output({'type': 'coverage-plot', 'group': MATCH}, 'figure')],
    [Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
     Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data')]
)
def update_metrics(selected_algorithm, selected_cluster_size):
    print("MOIN MOIN MOIN MOIN MOIN MOIN METRICS", selected_algorithm, selected_cluster_size)
    """Update metrics display and coverage plot when dataset changes."""
    if not selected_algorithm or not selected_cluster_size:
        return html.Div('Please select a dataset'), go.Figure()
    
    try:
        # Load metrics from the JSON file
        metrics_path = os.path.join(data(selected_algorithm), str(selected_cluster_size), 'metrics.json')
        if not os.path.exists(metrics_path):
            return html.Div('No metrics found for this dataset'), go.Figure()
        
        metrics_data = load_metrics(metrics_path)
        metrics_display = create_metrics_display(metrics_data)
        coverage_fig = create_coverage_fig(metrics_data)
        print(f"[Timing] Metrics: loaded from {metrics_path}")
        
        return metrics_display, coverage_fig
    except Exception as e:
        print(f"Error loading metrics: {e}")
        return html.Div('Error loading metrics'), go.Figure() 

class MetricsPanel(Panel):
    panel_type = "metrics"

    def __init__(self, title: str = "Metrics & Coverage", id: str = None, width: int = 1, group: str = "default"):
        super().__init__(title=title, id=id, width=width, group=group)

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Panel-Content-Div
        # Nutze die bestehende Komponente für die Anzeige
        content_div.children = create_metrics_component()
        return base_layout 