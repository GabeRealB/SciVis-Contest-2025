import numpy as np
import json
import os
import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output
from utils.cfg import data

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
            ], style={'margin': '20px'})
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
        title='Coverage Distribution',
        xaxis_title='Distance',
        yaxis_title='Fraction of Points Covered',
        showlegend=False,
        xaxis_type='log'
    )
    
    return fig 

def create_metrics_component():
    """Create the metrics and coverage component."""
    return html.Div([
        html.H2('Metrics and Coverage'),
        html.Div([
            html.Div([
                html.Div(id='metrics-display')
            ], style={'width': '30%', 'display': 'inline-block', 'vertical-align': 'top'}),
            html.Div([
                html.H3('Coverage Distribution'),
                dcc.Graph(id='coverage-plot')
            ], style={'width': '70%', 'display': 'inline-block'})
        ], style={'display': 'flex', 'flexDirection': 'row'})
    ], style={
        'margin': '20px',
        'border': '1px solid #ccc',
        'padding': '20px',
        'border-radius': '8px',
        'background-color': 'white'
    })

@callback(
    [Output('metrics-display', 'children'),
     Output('coverage-plot', 'figure')],
    [Input('selected-algorithm', 'data'),
     Input('selected-cluster-size', 'data')]
)
def update_metrics(selected_algorithm, selected_cluster_size):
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