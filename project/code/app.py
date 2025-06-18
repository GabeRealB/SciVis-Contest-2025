import dash
from dash import html, dcc, Input, Output, State, no_update, ctx,ALL, MATCH
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.metrics import create_metrics_component
from plots.dynamic.visualization import create_reduced_data_component
from plots.dynamic.correlation import create_correlation_component
from plots.dynamic.framework import PanelSelector

# Initialize the Dash app
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)

# Create panel selector instance
panel_selector = PanelSelector()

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
    dcc.Store(id='selected-features'),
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

if __name__ == '__main__':
    app.run(debug=True)
