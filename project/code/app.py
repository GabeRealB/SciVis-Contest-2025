import dash
from dash import html, dcc, Input, Output, State, no_update, ctx, ALL
from plots.dynamic.panel_selector import PanelSelector
from plots.dynamic.dataset_selector import DatasetSelectorPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
import pandas as pd
import os
from utils.cfg import data,original_dataframe,DATA_DIR
from utils.utils import create_dictionaries
import numpy as np 
# Initialize the Dash app
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)
all_clusterdicts, row_masks=create_dictionaries(original_dataframe,DATA_DIR) 



# Create panel selector instance
panel_selector = PanelSelector()
dataset_selector = DatasetSelectorPanel()
dataset_info = DatasetInfoPanel()
dataframe_cache = {}

# Dictionary to store panel objects
panel_objects = {}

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
    dcc.Store(id='panels-store', data=[]),
    dcc.Store(id='current-filter', data={}),
    dcc.Store(id='current-df', data=None),
    dcc.Store(id='column-selection', data=None),
    dcc.Store(id='selected-features'),
    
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
    
    # Panel selector at the bottom with consistent spacing
    html.Div(
        panel_selector.get_layout(),
        style={
            'padding': '0 20px 20px 20px'
        }
    ),
])


def filter_mask_for_df(df, filter_dict):
    if not filter_dict:
        return np.ones(len(df), dtype=bool)
    mask = np.ones(len(df), dtype=bool)
    for attr, (min_val, max_val) in filter_dict.items():
        if attr in df.columns:
            mask &= df[attr].between(min_val, max_val)
    return mask.values if hasattr(mask, "values") else mask

# Callback für column-selection Store
@app.callback(
    Output('column-selection', 'data'),
    Input({'type': 'column-selector-dropdown', 'index': ALL}, 'value'),
    prevent_initial_call=True
)
def update_column_selection(values_list):
    # Nimm die letzte nicht-leere Auswahl (falls mehrere Panels)
    for values in reversed(values_list):
        if values:
            return values
    return None

# Zentraler DataFrame-Callback
@app.callback(
    Output('current-df', 'data'),
    [Input('selected-algorithm', 'data'),
     Input('selected-cluster-size', 'data'),
     Input('current-filter', 'data'),
     Input('column-selection', 'data')]
)
def update_current_df(selected_algorithm, cluster_size, filter_dict, column_selection): 
    if not selected_algorithm or not cluster_size:
        return None
    
    # Check if masks/cluster exist and then fetch from loaded bitmasks for filters
    try:
        cluster_mask = row_masks[selected_algorithm][str(cluster_size)]
    except KeyError:
        try:  # maybe cluster_size was int in the dicts
            cluster_mask = row_masks[selected_algorithm][int(cluster_size)]
        except Exception:
            return None
    
    # Compute filter mask 
    filter_mask = filter_mask_for_df(original_dataframe, filter_dict)

    # Combine by AND  with the cluster mask from the selected algorithm as well as cluster size
    combined_mask = cluster_mask & filter_mask

    # Slice the DataFrame ONCE
    df_filtered = original_dataframe[combined_mask]
    
    # If columns selected, narrow it
    if column_selection:
        all_possible_cols = set(original_dataframe.columns)
        cols = [col for col in column_selection if col in all_possible_cols]
        if cols:
            df_filtered = df_filtered.reindex(columns=cols)
    
    # Return result
    return df_filtered.to_dict('records')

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
    [Output('panels-store', 'data'),
     Output('panel-selector', 'value')],  # Add output for the dropdown
    Input('panel-selector', 'value'),
    State('panels-store', 'data'),
    prevent_initial_call=True
)
def add_panel(selected_panel, current_panels):
    if not selected_panel:
        return no_update, no_update
    
    if not current_panels:
        current_panels = []
    
    panel_class = panel_selector.available_panels[selected_panel]
    new_panel = panel_class()
    
    # Create panel data object
    panel_data = {
        'type': selected_panel,
        'id': new_panel.id,
        'width': new_panel.width
    }
    
    # Store panel object in dictionary
    panel_objects[new_panel.id] = new_panel
    
    # Optimize panel placement
    if new_panel.width == 1 and current_panels:
        # Find a suitable position for the width-1 panel
        insert_index = None
        current_row_width = 0
        
        for i, panel in enumerate(current_panels):
            panel_width = panel['width']
            
            # If we're at the start of a new row
            if current_row_width == 0:
                # If this panel is width-1, we can potentially place our new panel after it
                if panel_width == 1:
                    # Check the next panel (if it exists)
                    if i + 1 < len(current_panels) and current_panels[i + 1]['width'] == 2:
                        # We found a width-1 panel followed by a width-2 panel
                        insert_index = i + 1
                        break
                current_row_width = panel_width
            else:
                # If we're in the middle of a row
                if current_row_width + panel_width > 2:
                    # Start a new row
                    current_row_width = panel_width
                else:
                    current_row_width += panel_width
        
        if insert_index is not None:
            # Insert the new panel at the found position
            current_panels.insert(insert_index, panel_data)
        else:
            # If no suitable position found, append at the end
            current_panels.append(panel_data)
    else:
        # For width-2 panels or empty layout, just append
        current_panels.append(panel_data)
    
    return current_panels, None  # Return None to reset the dropdown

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
        panel = panel_objects[panel_data['id']]
        rendered_panels.append(panel.get_layout())
    
    return rendered_panels

if __name__ == '__main__':
    app.run(debug=True)
