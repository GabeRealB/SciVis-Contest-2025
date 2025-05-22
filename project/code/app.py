import dash
from dash import html, dcc
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.metrics import create_metrics_component
from plots.dynamic.visualization import create_reduced_data_component
from plots.dynamic.correlation import create_correlation_component

# Initialize the Dash app
app = dash.Dash(__name__, 
                prevent_initial_callbacks=True,
                suppress_callback_exceptions=True)

# Common style for graph containers
graph_container_style = {
    'margin': '20px',
    'border': '1px solid #ccc',
    'padding': '20px',
    'border-radius': '8px',
    'background-color': 'white'
}

# Layout of the app
app.layout = html.Div([
    # Hidden stores for clustered data and indices
    dcc.Store(id='selected-dataset'),
    dcc.Store(id='clustered-indices'),
    
    # Dataset selection dropdown
    create_dataset_selector(),
    
    # Metrics and Coverage Distribution
    create_metrics_component(),
    
    # Reduced data visualization
    create_reduced_data_component(),
    
    # Correlation matrix
    create_correlation_component()
])

if __name__ == '__main__':
    app.run_server(debug=True) 