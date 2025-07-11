import plotly.graph_objs as go
import plotly.subplots as sp
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from utils.cfg import data, original_dataframe
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
from utils.utils import get_categories, get_next_cluster_size
from plots.dynamic.framework import Panel

class CorrelationPanel(Panel):
    panel_type = "correlation"
    def __init__(self, id=None, group='default'):
        super().__init__(title="Correlation Matrix", id=id, group=group, width=2)
        
    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = self.create_correlation_component(state=state)
        return base_layout

    def create_correlation_component(self, state=None):
        state = state or {}
        return html.Div([
            
            dcc.Store(id={'type': 'panel-state-correlation', 'index': self.id, 'group': self.group}),
            html.Div(
                style={
                    'overflowX': 'auto',
                    'overflowY': 'visible',
                    'paddingBottom': '10px'
                },
                children=[
                    html.Div([
                        html.Label('Correlation Method:'),
                        dcc.Dropdown(
                            id={'type': 'correlation-method', 'index': self.id, 'group': self.group},
                            options=[
                                {'label': 'Pearson',  'value': 'pearson'},
                                {'label': 'Spearman', 'value': 'spearman'},
                                {'label': 'Kendall',  'value': 'kendall'}
                            ],
                            value=state.get('correlation-method', 'pearson')
                        )
                    ], style={'width': '50%', 'minWidth': '250px', 'margin': '20px'}),
                    dcc.Graph(
                        id={'type': 'correlation-matrix', 'index': self.id, 'group': self.group},
                        style={'minWidth': '500px'}
                    )
                ]
            )
        ])


# Callback: Setze die Attribut-Optionen dynamisch basierend auf Kategorie und DataFrame
@callback(
    Output({'type': 'correlation-matrix', 'index': MATCH, 'group': MATCH}, 'figure'),
    Input({'type': 'correlation-method', 'index': MATCH, 'group': MATCH}, 'value'),
    Input({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({'type': 'current-columns', 'group': MATCH}, 'data'),
)
def update_correlation_matrix(correlation_method, indices, columns):    
    if not indices:
        return no_update

    df = original_dataframe.iloc[indices]
    # Nutze nur die ersten 10 Spalten
    selected_columns = list(df.columns)[:10]
    fig = create_correlation_matrix(df, selected_columns, correlation_method)
    return fig

def create_correlation_matrix(df, selected_attributes, correlation_method='pearson'):
    """
    Create a correlation scatter matrix visualization.
    
    Args:
        df (pd.DataFrame): Input dataframe
        selected_attributes (list): List of attributes to include in the matrix
        correlation_method (str): Correlation method to use ('pearson', 'spearman', or 'kendall')
    
    Returns:
        go.Figure: The correlation matrix plot
    """
    if not selected_attributes or len(selected_attributes) < 2:
        return go.Figure()
        
    df = df[selected_attributes].copy()
    df = df.fillna(df.mean())
    corr_matrix = df.corr(method=correlation_method)
    
    n = len(selected_attributes)
    max_spacing = 1 / (n - 1) if n > 1 else 1
    spacing = min(0.001, max_spacing - 1e-8)
    fig = sp.make_subplots(rows=n, cols=n, shared_xaxes=False, shared_yaxes=False,
                      horizontal_spacing=spacing, vertical_spacing=spacing)
    
    # Use Viridis colormap
    viridis = plt.colormaps['viridis']
    
    def corr_to_color(val):
        # Map correlation [-1,1] to [0,1] for colormap
        rgba = viridis((val + 1) / 2)
        # Convert to plotly rgb string
        return f'rgb({int(rgba[0]*255)},{int(rgba[1]*255)},{int(rgba[2]*255)})'
    
    for i in range(n):
        for j in range(n):
            if i < j:
                # Upper triangle: colored background + correlation value as text
                val = corr_matrix.iloc[i, j]
                color = corr_to_color(val)
                # Add colored box (as a big marker)
                fig.add_trace(
                    go.Scatter(
                        x=[0.5], y=[0.5],
                        mode='markers',
                        marker=dict(size=120, color=color, opacity=1, symbol='square', showscale=False),
                        showlegend=False, hoverinfo='none', name=''),
                    row=i+1, col=j+1
                )
                # Add text on top
                rgba = viridis((val + 1) / 2)
                brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = 'black' if brightness > 0.5 else 'white'
                fig.add_trace(
                    go.Scatter(x=[0.5], y=[0.5], text=[f'{val:.2f}'], mode='text',
                            textfont=dict(color=text_color, size=16), showlegend=False, name=''),
                    row=i+1, col=j+1
                )
            elif i == j:
                # Diagonal: variable name
                fig.add_trace(
                    go.Scatter(x=[0.5], y=[0.5], text=[selected_attributes[i]], mode='text',
                            textfont=dict(size=13, color='black'), showlegend=False, name=''), 
                    row=i+1, col=j+1
                )
            else:
                # Lower triangle: scatter plot, color by correlation
                x = df[selected_attributes[j]]
                y = df[selected_attributes[i]]
                corr_val = corr_matrix.iloc[i, j]
                color = corr_to_color(corr_val)
                fig.add_trace(
                    go.Scattergl(x=x, y=y, mode='markers', marker=dict(size=3, opacity=0.5, color=color),
                                showlegend=False, hoverinfo='none', name=''),
                    row=i+1, col=j+1
                )
    
    fig.update_layout(
        height=120 + 120 * n,
        width=120 + 120 * n,
        title=f'Correlation Scatter Matrix ({correlation_method.capitalize()})',
        margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode=False,
        showlegend=True
    )
    
    # Hide axis labels and add gray background only to scatter plot cells
    for i in range(n):
        for j in range(n):
            fig.update_xaxes(showticklabels=False, row=i+1, col=j+1)
            fig.update_yaxes(showticklabels=False, row=i+1, col=j+1)
    
    return fig 
