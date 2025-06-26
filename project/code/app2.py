import dash
from dash import html, dcc, Input, Output, State, no_update, ctx,ALL, MATCH
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.metrics import create_metrics_component
from plots.dynamic.visualization import create_reduced_data_component
from plots.dynamic.correlation import create_correlation_component
from plots.dynamic.framework import PanelSelector, EmbeddingPanel

# Initialize the Dash app
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)

# Create panel selector instance
panel_selector = PanelSelector()
panel_selector.available_panels['Embedding Panel'] = EmbeddingPanel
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
    dcc.Store(id='selected-algorithm'),
    dcc.Store(id='clustered-indices'),
    dcc.Store(id='selected-cluster-size'),
    dcc.Store(id='panels-store', data=[]),  # Store for panels
    
    # Container for all panels
    html.Div(
        id='panels-container',
        style={
            'display': 'grid',
            'gridTemplateColumns': '1fr 1fr',
            'gap': '20px',
            'padding': '20px',
            'width': '100%',
            'boxSizing': 'border-box',
            'overflow': 'visible'
        }
    ),
    
    # Panel selector
    panel_selector.get_layout(),
])

# Callback for delete button
@app.callback(
    Output('panels-store', 'data', allow_duplicate=True),
    Input({'type': 'delete-panel', 'index': ALL}, 'n_clicks'),
    State('panels-store', 'data'),
    prevent_initial_call=True
)
def delete_panel(n_clicks_list, current_panels):
    if n_clicks_list == [None] * len(n_clicks_list):
        raise dash.exceptions.PreventUpdate

    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0]
    button_data = eval(triggered_id)
    panel_id = button_data['index']

    if current_panels:
        current_panels = [panel for panel in current_panels if panel['id'] != panel_id]
    
    return current_panels

# Callback to add new panel
@app.callback(
    Output('panels-store', 'data'),
    Input('panel-selector', 'value'),
    State('panels-store', 'data'),
    prevent_initial_call=True
)
def add_panel(selected_panel, current_panels):
    if not selected_panel:
        return no_update
    
    if not current_panels:
        current_panels = []
    
    panel_class = panel_selector.available_panels[selected_panel]
    new_panel = panel_class()
    
    # Add new panel to the list
    current_panels.append({
        'type': selected_panel,
        'id': new_panel.id,
        'width': new_panel.width
    })
    
    return current_panels

# Callback to render panels
@app.callback(
    Output('panels-container', 'children'),
    Input('panels-store', 'data')
)
def render_panels(panels_data):
    if not panels_data:
        return []
    
    rendered_panels = []
    for panel_data in panels_data:
        panel_class = panel_selector.available_panels[panel_data['type']]
        panel = panel_class()
        # Setze die gespeicherte ID und Breite
        panel.id = panel_data['id']
        panel.width = panel_data.get('width', 1)  # Default to 1 if width not specified
        rendered_panels.append(panel.get_layout())
    
    return rendered_panels


import pandas as pd
import plotly.express as px
import os

_embedding_cache = {}  # Cache loaded CSVs

@app.callback(
    Output({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    Input({'type': 'embedding-file-dropdown', 'index': MATCH}, 'value'),
    prevent_initial_call=True
)
def load_embedding_file(filepath):
    if not filepath or not os.path.isfile(filepath):
        return no_update
    if filepath not in _embedding_cache:
        try:
            df = pd.read_csv(filepath)
            _embedding_cache[filepath] = df
        except:
            return no_update
    df = _embedding_cache[filepath]
    return df.to_json(date_format='iso', orient='split')

@app.callback(
    Output({'type': 'embedding-column-dropdown', 'index': MATCH}, 'options'),
    Output({'type': 'embedding-column-dropdown', 'index': MATCH}, 'value'),
    Input({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    prevent_initial_call=True
)
def update_embedding_columns(jsonified_df):
    if jsonified_df is None:
        return [], None
    df = pd.read_json(jsonified_df, orient='split')
    col_names = df.columns
    options = []
    for col in col_names:
        if col.endswith('_1') and (col[:-2] + '_2') in col_names:
            options.append({'label': col[:-2], 'value': col[:-2]})
    if options:
        return options, options[0]['value']
    return [], None

@app.callback(
    Output({'type': 'embedding-graph', 'index': MATCH}, 'figure'),
    Input({'type': 'embedding-data-store', 'index': MATCH}, 'data'),
    Input({'type': 'embedding-column-dropdown', 'index': MATCH}, 'value'),
    prevent_initial_call=True
)
def update_embedding_plot(jsonified_df, selected_embedding_name):
    if jsonified_df is None or selected_embedding_name is None:
        return {}
    df = pd.read_json(jsonified_df, orient='split')
    x_col = selected_embedding_name + '_1'
    y_col = selected_embedding_name + '_2'
    if x_col not in df.columns or y_col not in df.columns:
        return {}
    fig = px.scatter(df, x=x_col, y=y_col, title=f"Embedding: {selected_embedding_name}", template='plotly_white')
    return fig



if __name__ == '__main__':
    app.run (debug=True) 