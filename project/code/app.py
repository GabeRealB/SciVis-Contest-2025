import dash
from dash import html, dcc, Input, Output, State, no_update, ctx, ALL, MATCH
from plots.dynamic.panel_selector import PanelSelector
from plots.dynamic.dataset_selector import DatasetSelectorPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
import pandas as pd
import os
from utils.cfg import data,original_dataframe,DATA_DIR
from utils.utils import create_dictionaries,load_computed_columns
import numpy as np 
# Initialize the Dash app and load global data
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)
all_clusterdicts, row_masks=create_dictionaries(original_dataframe,DATA_DIR) 



# Create panel selector instance
panel_selector = PanelSelector()
""" dataset_selector = DatasetSelectorPanel(group='default')
dataset_info = DatasetInfoPanel(group='default') """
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

""" dcc.Store(id='selected-algorithm'),
    dcc.Store(id='selected-cluster-size'),#for compat """

# Layout of the app
app.layout = html.Div([
    # Hidden stores for clustered data and indices 
    dcc.Store(id={'type':'panels-store'}, data=[]),#current panels
    dcc.Store(id={'type':'current-filter', 'group': 'default'}, data={}),#current filter 
    dcc.Store(id={'type':'current-indices', 'group': 'default'}, data=None),#indices with applied filters (combo of cluster and selection)
    dcc.Store(id={'type':'current-columns', 'group': 'default'}, data=None),#selected columns TODO diff
    dcc.Store(id={'type':'column-selection', 'group': 'default'}, data=None),#selected columns TODO diff
    dcc.Store(id={'type':'selected-features', 'group': 'default'}),# selected columns/features
    dcc.Store(id={'type':'selected-input-mixture', 'group': 'default'}),# selected input mixture
    dcc.Store(id={'type':'selected-target-mixture', 'group': 'default'}),# selected target mixture
    dcc.Store(id={'type':'sampled-datapoint-indices', 'group': 'default'}),# indices of sampled datapoints for input segment analysis
    dcc.Store(id={'type':'sampled-datapoint-ids', 'group': 'default'}),# ids of the sampled datapoints for input segment analysis
    dcc.Store(id={'type':'ftopt-interval', 'group': 'default'}),# datapoint interval for feature optimizer 
    dcc.Store(id={'type': 'selected-algorithm', 'group': 'default'}, data=None),# selected clustering_algorithm for filter
    dcc.Store(id={'type': 'selected-cluster-size', 'group': 'default'}, data=None),#selected filter true size
	dcc.Store(id='panel_registry', data=[]), # panel registry for states 
    dcc.Store(id={'type':'selected-datapoint-indices', 'group': 'default'}),
    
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

from dash import no_update
from dash import callback, Output, Input, State, ALL, MATCH, no_update

@app.callback(
    Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
    Input({'type': 'reduced-data-plot', 'group': ALL}, 'selectedData'),
    [State({'type': 'reduced-data-plot', 'group': ALL}, 'id'),
    State({'type':'current-indices', 'group': 'default'},'data')],
    prevent_initial_call=True,
)
def update_group_selected_indices(all_selected_datas, all_ids,current_indices):
    """
    Responds to selection (box/lasso/click) in any reduced-data-plot in the group.
    Updates the group-wide selected-datapoint-indices Store with the latest selection.
    """
    for sel_data, sel_id in zip(reversed(all_selected_datas), reversed(all_ids)):
        if sel_data and "points" in sel_data and sel_data["points"]:
            indices = [pt["pointIndex"] for pt in sel_data["points"]]
            print(f"Selected {len(indices)} points in plot {sel_id}")
            print("INDICES SELECTED",indices)
            indices=[current_indices[i] for i in indices]
            return indices
    return no_update
def update_group_selected_indices(
    reduced_selections, corr_selections,
    reduced_ids, corr_ids,
):
    # Combine all possible selections from all plots
    all_selections = list(zip(reduced_selections, reduced_ids)) + list(zip(corr_selections, corr_ids))
    # Prefer most recent non-empty (loop reversed)
    for sel_data, sel_id in reversed(all_selections):
        if sel_data and 'points' in sel_data:
            indices = [pt['pointIndex'] for pt in sel_data['points']]
            print(f"SELECTED {len(indices)} points in plot {sel_id}")
            return indices
    return no_update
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
    Input('column-selector-dropdown', 'value'),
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
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    Output({'type': 'current-columns', 'group': MATCH}, 'data'),
    Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data'),
    Input({'type': 'current-filter', 'group': MATCH}, 'data'),
    Input({'type': 'column-selection', 'group': MATCH}, 'data')
) 
def update_current_indices(selected_algorithm, cluster_size, filter_dict, column_selection):
    print("[DB] update current INDICES",filter_dict)
    
    if not selected_algorithm or not cluster_size:
        return None, None

    algo = selected_algorithm
    size = cluster_size

    try:
        cluster_mask = row_masks[algo][str(size)]
    except KeyError:
        try:
            cluster_mask = row_masks[algo][int(size)]
        except Exception:
            return None, None

    filter_mask = filter_mask_for_df(original_dataframe, filter_dict or {})
    print("cluster_mask shape:", cluster_mask.shape)
    print("filter_mask shape:", filter_mask.shape)
    
    if len(cluster_mask) != len(filter_mask):
        raise ValueError("Incompatible mask lengths! Check your logic.")
    combined_mask = cluster_mask & filter_mask
    print("masksum",np.sum(combined_mask))
    indices = np.where(combined_mask)[0].tolist()
    print("[DB] #indices", len(indices), column_selection)
    return indices, column_selection

# Callback for delete button
@app.callback(
    Output({'type':'panels-store'}, 'data', allow_duplicate=True),
    Input({'type': 'delete-panel', 'index': ALL, 'group': ALL}, 'n_clicks'),
    State({'type':'panels-store'}, 'data'),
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
    [Output({'type':'panels-store'}, 'data'),
     Output('panel-selector', 'value')],  # Add output for the dropdown
    Input('panel-selector', 'value'),
    State({'type':'panels-store'}, 'data'),
    prevent_initial_call=True
)
def add_panel(selected_panel, current_panels):
    if not selected_panel:
        return no_update, no_update
    
    if not current_panels:
        current_panels = []
    
    panel_class = panel_selector.available_panels[selected_panel]
    new_panel = panel_class(group='default')
    
    # Create panel data object
    panel_data = {
        'type': selected_panel,
        'panel_type': getattr(new_panel, 'panel_type', None),
        'id': new_panel.id,
        'width': new_panel.width,
        'group': getattr(new_panel, "group", 'default')
    }
    print("Created new panel", panel_data)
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
    print("new curren_panels length", len(current_panels))
    return current_panels, selected_panel  # Return selected_panel to keep the dropdoen!

# Callback to render panels
@app.callback(
    Output('panels-container', 'children'),
    Input({'type':'panels-store'}, 'data'),
    State('panel_registry', 'data')
)
def render_panels(panels_data, registry):
    if not panels_data:
        return []
    rendered_panels = []
    for panel_data in panels_data:
        panel_id = panel_data['id']
        panel_group = panel_data['group']
        panel = panel_objects[panel_id]
        # Use explicit panel_type class var for state/reg lookup/store!
        panel_type = getattr(panel, 'panel_type', None) or panel_data.get('panel_type') or panel_data.get('type')
        state = {}
        if registry:
            key = f"{panel_id}::{panel_group}"
            panel_reg = registry.get(key, {})
            state = panel_reg.get(panel_type, {})   # <--- CORRECT: get just the namespaced sub-state
        print(f"[RENDER] id={panel_id} group={panel_group} panel_type={panel_type} state={state}")
        rendered_panels.append(panel.get_layout(state=state))
        print("[PANEL LAYOUT] state passed to correlation panel:", state)
    print(f"Returning {len(rendered_panels)} panels")
    return rendered_panels
         
# ----------------- PERSISTANCE ---------------------   

import json

@app.callback(
    Output('panel_registry', 'data'),
    [
        Input({'type': 'panel-state-dataset', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-correlation', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-ftopt_datapoint_filter', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-input_mixture', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-target_mixture', 'index': ALL, 'group': ALL}, 'data'),
    ],
    [
        State({'type': 'panel-state-dataset', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-correlation', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-ftopt_datapoint_filter', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-input_mixture', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-target_mixture', 'index': ALL, 'group': ALL}, 'id'),
    ]
)
def update_panel_registry(
    states_datasets, 
    states_correlations,
    states_ftopt_filters,
    states_input_mixture, 
    states_target_mixture, 
    ids_datasets, 
    ids_correlations,
    ids_ftopt_filters,
    ids_input_mixture, 
    ids_target_mixture
):
    registry = {}

    # Dataset Panels
    for state, idd in zip(states_datasets, ids_datasets):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['dataset'] = state  # panel_type "dataset"

    # Correlation Panels
    for state, idd in zip(states_correlations, ids_correlations):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['correlation'] = state  # panel_type "correlation"

    # Feature Optimizer Datapoint Filter Panels
    for state, idd in zip(states_ftopt_filters, ids_ftopt_filters):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['ftopt_datapoint_filter'] = state  # panel_type "ftopt_datapoint_filter"
    
    # Input Mixture Panels
    for state, idd in zip(states_input_mixture, ids_input_mixture):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['input_mixture'] = state  # panel_type "input_mixture"

    # Target Mixture Panels
    for state, idd in zip(states_target_mixture, ids_target_mixture):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['target_mixture'] = state  # panel_type "target_mixture"

    print(f"[REGISTRY] {json.dumps(registry, indent=2)}")  # Debug print for registry state
    return registry
@app.callback(
    Output({'type': 'panel-state-dataset', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'algorithm-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Input({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'feature-category-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'features-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Input({'type': 'features-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
    ],
    State({'type': 'panel-state-dataset', 'index': MATCH, 'group': MATCH}, 'data'),
)
def persist_datasetselector_state(algo, clustersize_opt, clustersize, cat, features_opt, features, prev_state):
    state = dict(prev_state or {})
    
    state['algorithm-dropdown'] = algo
    state['cluster-size-dropdown-options'] = clustersize_opt
    state['cluster-size-dropdown'] = clustersize
    state['feature-category-dropdown'] = cat
    state['features-dropdown-options'] = features_opt
    state['features-dropdown'] = features
    
    return state

@app.callback(
    Output({'type': 'panel-state-correlation', 'index': MATCH, 'group': MATCH}, 'data'),
    Input({'type': 'correlation-method', 'index': MATCH, 'group': MATCH}, 'value'),
    State({'type': 'panel-state-correlation', 'index': MATCH, 'group': MATCH}, 'data'),
)
def persist_corrpanel_state(method, prev_state):
    print(f"[PERSIST CORR] method={method} prev_state={prev_state}")
    # Only update store if method actually changed or store never existed
    if prev_state is None or method != prev_state.get('correlation-method'):
        return {'correlation-method': method}
    return dash.no_update
if __name__ == '__main__':
    app.run(debug=True)
