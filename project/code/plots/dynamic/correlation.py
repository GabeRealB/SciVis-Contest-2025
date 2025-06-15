import plotly.graph_objs as go
import plotly.subplots as sp
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from utils.cfg import data
import dash
from dash import html, dcc, callback, Input, Output, State
from utils.utils import get_categories, get_next_cluster_size
from utils.cfg import original_dataframe

def create_correlation_component():
    """Create the correlation matrix component."""
    return html.Div([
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
                        id='correlation-category',
                        options=[{'label': cat, 'value': cat} for cat in get_categories(original_dataframe)],
                        value='Properties',
                        placeholder='Select category...'
                    ),
                    html.Label('Select Attributes:'),
                    dcc.Dropdown(
                        id='correlation-attributes',
                        multi=True,
                        placeholder='Select attributes...'
                    ),
                    html.Label('Correlation Method:'),
                    dcc.Dropdown(
                        id='correlation-method',
                        options=[
                            {'label': 'Pearson', 'value': 'pearson'},
                            {'label': 'Spearman', 'value': 'spearman'},
                            {'label': 'Kendall', 'value': 'kendall'}
                        ],
                        value='pearson'
                    )
                ], style={'width': '50%', 'minWidth': '250px', 'margin': '20px'}), # Adjusted minWidth for controls
                dcc.Graph(id='correlation-matrix', style={'minWidth': '500px'}) # Ensure graph has minWidth
            ]
        )
    ])

@callback(
    [Output('correlation-attributes', 'options'),
     Output('correlation-attributes', 'value')],
    [Input('selected-algorithm', 'data'),
     Input('selected-cluster-size', 'data'),
     Input('correlation-category', 'value')]
)
def update_correlation_attributes(selected_algorithm, cluster_size, selected_category):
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
    [Output('correlation-matrix', 'figure')],
    [Input('correlation-attributes', 'value'),
     Input('correlation-method', 'value'),
     Input('selected-algorithm', 'data'),
     Input('selected-cluster-size', 'data')],
)
def update_correlation_matrix(selected_attributes, correlation_method, algorithm, cluster_size):
    """Update correlation matrix based on selected attributes and method."""
    if not selected_attributes or not algorithm or not cluster_size:
        return [go.Figure()]

    # Load the dataset
    full_filename = os.path.join(algorithm, str(cluster_size), "data.txt")
    df = pd.read_csv(data(full_filename), sep='\t', encoding='latin1')
    
    # Create correlation matrix
    fig = create_correlation_matrix(df, selected_attributes, correlation_method)
    
    return [fig]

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
    fig = sp.make_subplots(rows=n, cols=n, shared_xaxes=False, shared_yaxes=False,
                          horizontal_spacing=0.02, vertical_spacing=0.02)
    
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