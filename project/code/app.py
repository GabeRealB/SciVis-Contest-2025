import dash
from dash import html, dcc, callback, Input, Output, State, no_update, ctx, ALL, MATCH
from plots.dynamic.panel_selector import PanelSelector
from plots.dynamic.dataset_selector import DatasetSelectorPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
from plots.dynamic.save_load_panel import SaveLoadPanel
import pandas as pd
import os
from utils.cfg import data,original_dataframe,row_masks
from utils.utils import create_dictionaries,load_computed_columns
import numpy as np 
import base64
import glob

# Initialize the Dash app and load global data
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)

# Create panel selector instance
panel_selector = PanelSelector()
# Create save/load panel instance
save_load_panel = SaveLoadPanel()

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
    dcc.Store(id={'type':'panels-store'}, data=[]),#current panels
    dcc.Store(id={'type':'current-filter', 'group': 'default'}, data={}),#current filter 
    dcc.Store(id={'type':'current-indices', 'group': 'default'}, data=None),#indices with applied filters (combo of cluster and selection)
    dcc.Store(id={'type':'current-columns', 'group': 'default'}, data=None),#selected columns TODO diff
    dcc.Store(id={'type':'column-selection', 'group': 'default'}, data=None),#selected columns TODO diff
    dcc.Store(id={'type':'selected-features', 'group': 'default'}),# selected columns/features
    dcc.Store(id={'type':'selected-input-mixture', 'group': 'default'}),# selected input mixture
    dcc.Store(id={'type':'selected-target-mixture', 'group': 'default'}),# selected target mixture
    dcc.Store(id={'type':'selected-datapoint-indices', 'group': 'default'}),# selected datapoint indices (relative to cfg.original_dataframe)
    dcc.Store(id={'type':'sampled-datapoint-indices', 'group': 'default'}),# indices of sampled datapoints for input segment analysis
    dcc.Store(id={'type':'sampled-datapoint-ids', 'group': 'default'}),# ids of the sampled datapoints for input segment analysis
    dcc.Store(id={'type':'ftopt-interval', 'group': 'default'}),# datapoint interval for feature optimizer 
    dcc.Store(id={'type': 'selected-algorithm', 'group': 'default'}, data=None),# selected clustering_algorithm for filter
    dcc.Store(id={'type': 'selected-cluster-size', 'group': 'default'}, data=None),#selected filter true size
	dcc.Store(id='panel_registry', data=[]), # panel registry for states 
    
    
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
    
    # Panel selector and Save/Load panel at the bottom, side by side
    html.Div([
        html.Div(panel_selector.get_layout(), style={'flex': '1', 'marginRight': '20px', 'marginBottom': '0', 'height': '100%'}),
        html.Div(save_load_panel.get_layout(), style={'flex': '1', 'marginRight': '0', 'marginBottom': '0', 'height': '100%'})
    ], style={
        'display': 'flex',
        'flexDirection': 'row',
        'gap': '0px',
        'paddingLeft': '20px',
        'paddingRight': '20px',
        'paddingBottom': '20px',
        'paddingTop': '0',
        'boxSizing': 'border-box',
        'width': '100%',
        'margin': '0',
        'alignItems': 'stretch',
        'height': 'auto',
    }),
])


def filter_mask_for_df(df, filters):
    if not filters:
        return np.ones(len(df), dtype=bool)
    
    mask = np.ones(len(df), dtype=bool)
    for attr, info in filters.items():
        if attr in df.columns and isinstance(info, dict):
            min_val = info.get('current_min', info.get('original_min', 0))
            max_val = info.get('current_max', info.get('original_max', 100))
            mask &= df[attr].between(min_val, max_val)
    return mask.values if hasattr(mask, "values") else mask

# Central DataFrame Callback
@app.callback(
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data'),
    Input({'type': 'current-filter', 'group': MATCH}, 'data'),
) 
def update_current_indices(selected_algorithm, cluster_size, filter_dict):
    if not selected_algorithm or not cluster_size:
        return None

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
    #print("cluster_mask shape:", cluster_mask.shape)
    #print("filter_mask shape:", filter_mask.shape)
    
    if len(cluster_mask) != len(filter_mask):
        raise ValueError("Incompatible mask lengths! Check your logic.")
    combined_mask = cluster_mask & filter_mask
    #print("masksum",np.sum(combined_mask))
    indices = np.where(combined_mask)[0].tolist()
    return indices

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
categories = list(panel_selector.available_panels.keys())
@app.callback(
    [Output({'type':'panels-store'}, 'data', allow_duplicate=True)] +
    [Output(f'panel-selector-{cat.lower().replace(" ", "-")}', 'value') for cat in categories],
    [Input(f'panel-selector-{cat.lower().replace(" ", "-")}', 'value') for cat in categories],
    State({'type':'panels-store'}, 'data'),
    prevent_initial_call=True
)
def add_panel(*args):
    current_panels = args[-1]
    values = args[:-1]
    triggered = ctx.triggered_id
    if triggered is None:
        return [no_update] * (1 + len(categories))
    selected_panel = None
    selected_category = None
    for value, cat in zip(values, categories):
        if value:
            selected_panel = value
            selected_category = cat
            break
    if not selected_panel or not selected_category:
        return [no_update] * (1 + len(categories))
    if not current_panels:
        current_panels = []
    panel_class = panel_selector.available_panels[selected_category][selected_panel]
    new_panel = panel_class()
    panel_data = {
        'panel_type': getattr(new_panel, 'panel_type', None),
        'id': new_panel.id,
        'width': new_panel.width,
    }
    print(f"[ADD PANEL] {panel_data}")
    panel_objects[new_panel.id] = new_panel
    # Optimize panel placement (wie vorher)
    if new_panel.width == 1 and current_panels:
        insert_index = None
        current_row_width = 0
        for i, panel in enumerate(current_panels):
            panel_width = panel['width']
            if current_row_width == 0:
                if panel_width == 1:
                    if i + 1 < len(current_panels) and current_panels[i + 1]['width'] == 2:
                        insert_index = i + 1
                        break
                current_row_width = panel_width
            else:
                if current_row_width + panel_width > 2:
                    current_row_width = panel_width
                else:
                    current_row_width += panel_width
        if insert_index is not None:
            current_panels.insert(insert_index, panel_data)
        else:
            current_panels.append(panel_data)
    else:
        current_panels.append(panel_data)

    reset_values = [no_update] * len(categories)
    idx = categories.index(selected_category)
    reset_values[idx] = None

    #print("new curren_panels length", len(current_panels))
    return [current_panels] + reset_values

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
        panel_group = "default"
        panel_type = panel_data.get('panel_type')

        panel = panel_objects[panel_id]

        state = {}
        if registry:
            key = f"{panel_id}::{panel_group}"
            panel_reg = registry.get(key, {})
            state = panel_reg.get(panel_type, {})
        print(f"[RENDER] id={panel_id} group={panel_group} panel_type={panel_type} state={state}")
        rendered_panels.append(panel.get_layout(state=state))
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
        Input({'type': 'panel-state-filter', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-column', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-visualization', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-radviz', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-parallel_coordinates', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-ft_sequence', 'index': ALL, 'group': ALL}, 'data'),
    ],
    [
        State({'type': 'panel-state-dataset', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-correlation', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-ftopt_datapoint_filter', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-input_mixture', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-target_mixture', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-filter', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-column', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-visualization', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-radviz', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-parallel_coordinates', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-ft_sequence', 'index': ALL, 'group': ALL}, 'id'),
    ]
)
def update_panel_registry(
    states_datasets, 
    states_correlations,
    states_ftopt_filters,
    states_input_mixture, 
    states_target_mixture, 
    states_filter,
    states_column,
    states_visualization,
    states_radviz,
    states_pc,
    states_ft_seq,
    ids_datasets, 
    ids_correlations,
    ids_ftopt_filters,
    ids_input_mixture, 
    ids_target_mixture,
    ids_filter,
    ids_column,
    ids_visualization,
    ids_radviz,
    ids_pc,
    ids_ft_seq,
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

    # Filter Panels
    for state, idd in zip(states_filter, ids_filter):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['filter'] = state  # panel_type "filter"

    # Column Panels
    for state, idd in zip(states_column, ids_column):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['column'] = state  # panel_type "column"

    # Visualization Panels
    for state, idd in zip(states_visualization, ids_visualization):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['visualization'] = state  # panel_type "visualization"

    # RadViz Panels
    for state, idd in zip(states_radviz, ids_radviz):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['radviz'] = state  # panel_type "radviz"

    # Parallel Coordinates Panels
    for state, idd in zip(states_pc, ids_pc):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['parallel_coordinates'] = state  # panel_type "parallel_coordinates"

    # Feature Sequence Panels 
    for state, idd in zip(states_ft_seq, ids_ft_seq):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['ft_sequence'] = state  # panel_type "ft_sequence"

    #print(f"[REGISTRY] {json.dumps(registry, indent=2)}")  # Debug print for registry state
    return registry


@app.callback(
    Output({'type': 'panel-state-dataset', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'algorithm-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'options'),
        Input({'type': 'cluster-size-dropdown', 'index': MATCH, 'group': MATCH}, 'value')
    ],
    State({'type': 'panel-state-dataset', 'index': MATCH, 'group': MATCH}, 'data'),
)
def persist_datasetselector_state(algo, clustersize_opt, clustersize, prev_state):
    state = dict(prev_state or {})
    
    state['algorithm-dropdown'] = algo
    state['cluster-size-dropdown-options'] = clustersize_opt
    state['cluster-size-dropdown'] = clustersize
    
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

@callback(
    Output({'type': 'panel-state-filter', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'current-filter', 'group': MATCH}, 'data'),
        #Input({'type': 'filter-hist', 'index': MATCH}, 'figure'),
    ],
    State({'type': 'panel-state-filter', 'index': MATCH, 'group': MATCH}, 'data'),
)
def persist_filter_state(filters, prev_state):
    state = dict(prev_state or {})

    state['filters'] = filters
    #state['filter-hist'] = hist //TODO: MAKE THIS WORK
    print(f"[PERSIST FILTER] state={state}")

    return state

@callback(
    Output({'type': 'panel-state-column', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'column-selector-dropdown', 'group': MATCH}, 'value'),
        Input({'type': 'column-category-dropdown', 'group': MATCH}, 'value')
    ],
    State({'type': 'panel-state-column', 'index': MATCH, 'group': MATCH}, 'data')
)
def persist_column_selector(columns, category, prev_state):
    print(f"[PERSIST COLUMNS] count={len(columns)}")
    state = dict(prev_state or {})

    state['columns'] = columns
    state['category'] = category

    return state

@callback(
    Output({'type': 'panel-state-visualization', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'expand-cluster-checkbox', 'group': MATCH}, 'value'),
         Input({'type': 'reduced-data-plot', 'group': MATCH}, 'selectedData'),
    ],
    State({'type': 'panel-state-visualization', 'index': MATCH, 'group': MATCH}, 'data')
)
def persist_column_selector(expand_clusters, selected_points, prev_state):
    state = dict(prev_state or {})

    state['expand_clusters'] = expand_clusters
    state['selected_points'] = selected_points

    return state

# --- Save Button Callback (SaveLoadPanel) ---
from dash import no_update
import json
from utils.cfg import data

@app.callback(
    Output('panel-selector-save-download', 'data'),
    Input('panel-selector-save-btn', 'n_clicks'),
    State({'type': 'panels-store'}, 'data'),
    State('panel_registry', 'data'),
    State('panel-selector-save-filename', 'value'),
    prevent_initial_call=True
)
def on_save_button_click(n_clicks, panels_store, registry, filename):
    try:
        panels_to_save = []
        for panel in panels_store:
            panel_id = panel['id']
            panel_type = panel.get('panel_type') or panel.get('type')
            reg_key = f"{panel_id}::default"
            state = None
            if registry and reg_key in registry:
                state = registry[reg_key].get(panel_type)
            panels_to_save.append({
                'id': panel_id,
                'panel_type': panel_type,
                'width': panel.get('width', 1),
                'state': state
            })
        # Download als JSON-Datei
        fname = filename or "panels_store"
        if fname.lower().endswith('.json'):
            fname = fname[:-5]
        fname = fname + '.json'
        return dict(
            content=json.dumps(panels_to_save, indent=2),
            filename=fname
        )
    except Exception as e:
        print(f'[Save] Fehler beim Speichern: {e}')
        return dash.no_update

# --- Load Button Callback (SaveLoadPanel) ---
@app.callback(
    [Output({'type': 'panels-store'}, 'data', allow_duplicate=True),
     Output('panel_registry', 'data', allow_duplicate=True)],
    Input('panel-selector-load-upload', 'contents'),
    State('panel-selector-load-upload', 'filename'),
    prevent_initial_call=True
)
def on_load_button_upload(contents, filename):
    # Lade panels_store.json aus hochgeladener Datei und baue registry
    if contents is None:
        return dash.no_update, dash.no_update
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        panels_to_load = json.loads(decoded.decode('utf-8'))
        print(f'[Load] Datei {filename} erfolgreich geladen.')
        print(f'[Load] {panels_to_load}')
        # type_to_class automatisch aus panel_selector.available_panels generieren
        type_to_class = {}
        for category, panels in panel_selector.available_panels.items():
            for name, PanelClass in panels.items():
                panel_type = getattr(PanelClass, 'panel_type', None)
                if panel_type is None:
                    # Fallback: Name der Klasse als panel_type
                    panel_type = PanelClass.__name__.replace('Panel', '').lower()
                type_to_class[panel_type] = PanelClass
        global panel_objects
        panel_objects.clear()
        panels_store = []
        registry = {}
        for panel in panels_to_load:
            panel_id = panel['id']
            panel_type = panel.get('panel_type') or panel.get('type')
            panel_width = panel.get('width', 1)
            state = panel.get('state')
            PanelClass = type_to_class.get(panel_type)
            if PanelClass is not None:
                panel_objects[panel_id] = PanelClass(id=panel_id)
            else:
                print(f"[Load] Unbekannter panel_type: {panel_type}")
            panels_store.append({'id': panel_id, 'panel_type': panel_type, 'width': panel_width})
            reg_key = f"{panel_id}::default"
            registry[reg_key] = {panel_type: state}
        return panels_store, registry
    except Exception as e:
        print(f'[Load] Fehler beim Laden: {e}')
        return dash.no_update, dash.no_update

@app.callback(
    Output('panel-selector-preset-dropdown', 'options'),
    Input('panel-selector-preset-dropdown', 'id')
)
def update_preset_dropdown(_):
    # Suche nach Preset-Dateien im data/states-Ordner
    preset_dir = data('states')
    try:
        files = glob.glob(os.path.join(preset_dir, '*.json'))
        options = [
            {'label': os.path.basename(f), 'value': os.path.basename(f)}
            for f in files
        ]
        return options
    except Exception as e:
        print(f'[Preset Dropdown] Fehler beim Lesen der Presets: {e}')
        return []

if __name__ == '__main__':
    app.run(debug=True)
