# app.py
import dash
from dash import html, dcc, callback, Input, Output, State, no_update, ctx, ALL, MATCH
from plots.dynamic.panel_selector import PanelSelector
from plots.dynamic.dataset_selector import ClusterSelectorPanel,register_callbacks_dataset_select 
from plots.dynamic.dataset_info import DatasetInfoPanel
from plots.dynamic.save_load_panel import SaveLoadPanel
import pandas as pd
import os
from utils.cfg import data,original_dataframe,all_cluster_data#,row_masks
from utils.utils import create_dictionaries,load_computed_columns
from plots.dynamic.dataset_info import DatasetInfoPanel, register_callbacks_dataset_info
from plots.dynamic.radviz import register_callbacks_radviz
from plots.dynamic.mixture_selector import register_callbacks_mixture_selector
from plots.dynamic.dataset_filter import register_df_filter_callbacks
from plots.dynamic.column_selector import register_callbacks_columselector
from plots.dynamic.visualization import register_callbacks_visualization_panel
from plots.dynamic.correlation import register_callbacks_correlationpanel 
from plots.dynamic.metrics import register_callbacks_metrics 
from plots.dynamic.embedding_explorer_2d_3d import SelectableOptionsPanel,register_embeddings_panel_plot_callback
from plots.dynamic.embedding_metrics import register_callbacks_embedding_compare_panel
from plots.dynamic.latent_explorer_vae import register_callbacks_latentexplorerpanel 
from plots.dynamic.optimize_score_selector import register_intervalscorepanel_callbacks 
from plots.dynamic.mi_matrix import register_callbacks_sensitivity_heatmap_panel
from plots.dynamic.attr_influence_graph import register_callbacks_attr_graph_panel
from plots.dynamic.point_table import register_table_callback



import numpy as np 
import base64
import glob

# Initialize the Dash app and load global data
app = dash.Dash(__name__, prevent_initial_callbacks=True, suppress_callback_exceptions=True)
register_callbacks_dataset_select(app)
register_callbacks_dataset_info(app)
register_callbacks_radviz(app)
register_callbacks_mixture_selector(app)
register_df_filter_callbacks(app)
register_callbacks_columselector(app)
register_callbacks_visualization_panel(app)
register_callbacks_correlationpanel(app) 
register_callbacks_metrics(app) 
register_embeddings_panel_plot_callback(app)
register_callbacks_sensitivity_heatmap_panel(app)
register_callbacks_attr_graph_panel(app)
register_table_callback(app)
SOP_BASEPREFIXES=["embedding_panel_SOP","intervalscore-SOP"]
for prefix in SOP_BASEPREFIXES:
    SelectableOptionsPanel.register_selection_callback(app, original_dataframe, base_prefix=prefix)
    SelectableOptionsPanel.register_selection_persistence_callback(app, base_prefix=prefix)
 
register_callbacks_embedding_compare_panel(app)
register_callbacks_latentexplorerpanel(app)
register_intervalscorepanel_callbacks(app)#,original_dataframe)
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
    dcc.Store(id={'type':'current-indices', 'group': 'default'}, data=[1,2,3]),#indices with applied filters (combo of cluster and selection)
    dcc.Store(id={'type':'current-columns', 'group': 'default'}, data=list(original_dataframe.columns)),#selected columns TODO diff
    dcc.Store(id={'type':'column-selection', 'group': 'default'}, data=None),#selected columns TODO diff
    dcc.Store(id={'type':'selected-features', 'group': 'default'}),# selected columns/features
    dcc.Store(id={'type':'selected-input-mixture', 'group': 'default'}),# selected input mixture
    dcc.Store(id={'type':'selected-target-mixture', 'group': 'default'}),# selected target mixture
    dcc.Store(id={'type':'sampled-datapoint-indices', 'group': 'default'}),# indices of sampled datapoints for input segment analysis
    dcc.Store(id={'type':'sampled-datapoint-ids', 'group': 'default'}),# ids of the sampled datapoints for input segment analysis
    dcc.Store(id={'type': 'selected-algorithm', 'group': 'default'}, data=None),# selected clustering_algorithm for filter
    dcc.Store(id={'type': 'selected-cluster-size', 'group': 'default'}, data=None),#selected filter true size
	dcc.Store(id='panel_registry', data=[]), # panel registry for states  
	dcc.Store(id='panel_registry_updates', data=[]), # panel registry for states  
    dcc.Store(id={'type': 'minimal-level-array', 'group': 'default'}),# min level for cluster popout in hierarchy
    dcc.Store(id={'type': 'max-level-array', 'group': 'default'}),# max level for cluster popout in hierarchy
    dcc.Store(id={'type': 'current-level-array', 'group': 'default'}),
    dcc.Store(id={'type':'debug-print','group':'default'}),#for sanity debug
    dcc.Store(id={'type': 'clustersizes', 'group': 'default'}, data=None),

    dcc.Store(id={'type': 'group-restricted', 'group': 'default'}, data=[]),     # indices after "restrict"
    dcc.Store(id={'type': 'group-expanded', 'group': 'default'}, data=[]),       # indices/clusters after "expand"
    dcc.Store(id={'type': 'group-collapsed', 'group': 'default'}, data=[]),      # indices after collapse
    dcc.Store(id={'type':'selected-datapoint-indices', 'group': 'default'},data=[]), # selected datapoint indices (relative to cfg.original_dataframe)

    html.Div(id='dum'),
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
def filter_mask_for_df(df, filter_dict):
    if not filter_dict:
        return np.ones(len(df), dtype=bool)
    
    mask = np.ones(len(df), dtype=bool)
    for attr, info in filter_dict.items():
        if attr in df.columns and isinstance(info, dict):
            min_val = info.get('current_min', info.get('original_min', 0))
            max_val = info.get('current_max', info.get('original_max', 100))
            mask &= df[attr].between(min_val, max_val)
    return mask.values if hasattr(mask, "values") else mask


 
@app.callback(
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    [
        Input({'type': 'current-level-array', 'group': MATCH}, 'data'),
        Input({'type': 'group-restricted', 'group': MATCH}, 'data'),
        Input({'type': 'current-filter', 'group': MATCH}, 'data'),
    ]
)
def compute_final_indices(level_array, group_restricted, filter_dict):
    all_indices = np.arange(len(original_dataframe))
    if level_array is not None:
        level_array = np.array(level_array)
        allowed_level_indices = all_indices[level_array[all_indices] >= 0]
    else:
        allowed_level_indices = all_indices

    if group_restricted and len(group_restricted) > 0:
        allowed_level_indices = np.intersect1d(allowed_level_indices, group_restricted)

    if filter_dict:
        filter_mask = filter_mask_for_df(original_dataframe, filter_dict or {})
        allowed_level_indices = allowed_level_indices[filter_mask[allowed_level_indices]]

    return allowed_level_indices.tolist()
# For expand/collapse on embedding panels (any panel can fire expand or collapse)
@app.callback(
    Output({'type': 'current-level-array', 'group': MATCH}, 'data'),
    Input({'type': 'group-expanded', 'group': MATCH}, 'data'),   # indices/reps/selectedData etc
    Input({'type': 'group-collapsed', 'group': MATCH}, 'data'),
    State({'type': 'current-level-array', 'group': MATCH}, 'data'),
    State({'type': 'minimal-level-array', 'group': MATCH}, 'data'),
    State({'type': 'max-level-array', 'group': MATCH}, 'data'),
    State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),   # so you know which clusters!
    prevent_initial_call=True,
)
def update_current_level_array(expand_indices, collapse_indices, curr_level_array, min_level_array, max_level_array, method):
    levels = np.array(curr_level_array)
    min_levels = np.array(min_level_array)
    max_levels = np.array(max_level_array)
    updated = False

    # -- EXPAND --
    if expand_indices and len(expand_indices) > 0:
        # For each selected index (could be rep or point)
        for idx in expand_indices:
            # Increase level if not at max
            if levels[idx] < max_levels[idx]:
                levels[idx] += 1
                updated = True
            # If it's a cluster rep, also set its children/members to this level
            for lvl, repset in all_cluster_data[method]['level_reps'].items():
                if idx in repset:
                    key = (lvl, idx)
                    popinfo = all_cluster_data[method]['full_popout_dict'].get(key)
                    if popinfo:
                        for cl, cr in popinfo['children'] or []:
                            if levels[cr] < max_levels[cr]:
                                levels[cr] = min(levels[cr]+1, max_levels[cr])
                                updated = True
                        # also bring leaf members up
                        for m in popinfo.get('leaf_members') or []:
                            if levels[m] < max_levels[m]:
                                levels[m] = min(levels[m]+1, max_levels[m])
                                updated = True
    # -- COLLAPSE --
    if collapse_indices and len(collapse_indices) > 0:
        for idx in collapse_indices:
            if levels[idx] > min_levels[idx]:
                levels[idx] -= 1
                updated = True
            # the other part here is if we wanted to collapse all children
            """ for lvl, repset in all_cluster_data[method]['level_reps'].items():
                if idx in repset:
                    key = (lvl, idx)
                    popinfo = all_cluster_data[method]['full_popout_dict'].get(key)
                    if popinfo:
                        all_desc = popinfo.get('all_descendant_members') or []
                        for m in all_desc:
                            if levels[m] > min_levels[m]:
                                levels[m] = min_levels[m]  
                                updated = True """

    if updated:
        return levels.tolist()
    else:
        return dash.no_update
 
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
""" @app.callback(
    Output('panel_registry', 'data', allow_duplicate=True),
    Input({'type':'panels-store'}, 'data'),
    State('panel_registry', 'data')
)
def clean_panel_registry(panels_store, panel_registry):
    print("\n[clean_panel_registry] called")
    print(f"  panels_store: {[panel['id'] for panel in (panels_store or [])]}")
    print(f"  panel_registry: {list((panel_registry or {}).keys())}")
    if not panels_store:
        print("  CLEAR: No panels, clearing panel_objects and registry")
        panel_objects.clear()
        return {}
    # Which panels should exist
    present = set(f"{panel['id']}::default" for panel in panels_store)
    print(f"  present registry keys: {sorted(present)}")

    # Which keys are being removed from registry (i.e. not present)
    prev_keys = set((panel_registry or {}).keys())
    removed = sorted(prev_keys - present)
    if removed:
        print(f"  Removing registry keys: {removed}")

    cleaned = {k: v for k, v in (panel_registry or {}).items() if k in present}

    # Clean up panel_objects
    live_ids = set(panel['id'] for panel in panels_store)
    obj_before = set(panel_objects.keys())
    removed_objs = [oid for oid in list(panel_objects) if oid not in live_ids]
    for oid in removed_objs:
        del panel_objects[oid]
    if removed_objs:
        print(f"  Removed objects from panel_objects: {removed_objs}")
    obj_after = set(panel_objects.keys())

    print(f"  Registry after cleaning: {sorted(cleaned.keys())}")
    print(f"  panel_objects live now: {sorted(obj_after)}")

    return cleaned """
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
    State('panel_registry', 'data'),
    State({'type': 'current-indices', 'group': 'default'}, 'data'),
)
def render_panels(panels_data, registry,current_indices):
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
            state = registry.get(key, {})
            if not state:
                state = {}
            #state = panel_reg.get(panel_type, {})
            state['current_indices'] = current_indices
            selection_state = state.get('selection', {})
            if selection_state:
                state['selection'] = selection_state
        print(f"[RENDER] id={panel_id} group={panel_group} panel_type={panel_type}")# state={state}")
        rendered_panels.append(panel.get_layout(state=state))
    return rendered_panels 
""" def render_panels(panels_data, registry, current_indices):
    rendered_panels = []
    for panel_data in panels_data:
        panel_id = panel_data['id']
        panel = panel_objects.get(panel_id)
        state = {}
        if registry:
            state = dict(registry.get(f"{panel_id}::default") or {})
            if state=={}:
                print("passing empty to",panel_id)
        state['current_indices'] = current_indices
        rendered_panels.append(html.Div(panel.get_layout(state=state), key=panel_id))
    return rendered_panels """
# ----------------- PERSISTANCE ---------------------   

import json 

 
import pprint
 

def miniprint_state(state, max_key_len=25, max_list_keys=('current_indices',), max_list_shown=8):
    """Print state, but summarize large list fields (like 'current_indices')."""
    if not isinstance(state, dict):
        return repr(state)
    display = {}
    for k, v in state.items():
        if k in max_list_keys and isinstance(v, (list, tuple)):
            display[k] = f"<list: len={len(v)}>"
        elif isinstance(v, dict):
            display[k] = miniprint_state(v, max_key_len, max_list_keys, max_list_shown)
        else:
            display[k] = v
    return display 
generalized_inputs = [
    Input({'type': f'{prefix}-state', 'index': ALL, 'group': ALL}, 'data') for prefix in SOP_BASEPREFIXES
]
generalized_states = [
    State({'type': f'{prefix}-state', 'index': ALL, 'group': ALL}, 'id') for prefix in SOP_BASEPREFIXES
]
static_inputs =[
        Input({'type': 'panel-state-dataset', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-correlation', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-input_mixture', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-target_mixture', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-filter', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-column', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-visualization', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-radviz', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-cluster-selector', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-embeddings', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'selectable-options-panel-state', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-intervalscore', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-parallel_coordinates', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-ft_sequence', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'vae-latent-panel-state', 'index': ALL, 'group': ALL}, 'data'),
    ]
static_states=[
        State({'type': 'panel-state-dataset', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-correlation', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-input_mixture', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-target_mixture', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-filter', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-column', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-visualization', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-radviz', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-cluster-selector', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-embeddings', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'selectable-options-panel-state', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-intervalscore', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-parallel_coordinates', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-ft_sequence', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'vae-latent-panel-state', 'index': ALL, 'group': ALL}, 'id'),
    ]
import pprint
from itertools import zip_longest
import pprint

def summarize_state(state):
    if state is None:
        return "None"
    if isinstance(state, dict) and any(isinstance(v, list) for v in state.values()):
        result = {}
        for k, v in state.items():
            if isinstance(v, list) and len(v) > 10:
                result[k] = f"<list len={len(v)}>"
            else:
                result[k] = v
        return result
    return state

@app.callback(
    Output('panel_registry', 'data'),
    static_inputs + static_states + generalized_inputs + generalized_states
)
def update_panel_registry(
    # static states (order matches static_inputs)
    states_datasets, states_correlations, states_input_mixture, states_target_mixture,
    states_filter, states_column, states_visualization, states_radviz,
    states_cluster_selectors, states_embeddings, states_selection, states_intervalscore,
    states_pc, states_ft_seq, states_vaebeta,
    # static panel IDs
    ids_datasets, ids_correlations, ids_input_mixture, ids_target_mixture, ids_filter, ids_column,
    ids_visualization, ids_radviz, ids_cluster_selectors, ids_embeddings, ids_selection,
    ids_intervalscore, ids_pc, ids_ft_seq, ids_vaebeta,
    # dynamic: *args = all dynamic prefix states, then all dynamic prefix ids
    *args
):
    print("\n" + "="*50)
    print("[update_panel_registry] Called")

    # You must set this equal to the order of static_inputs!
    STATIC_TYPE_TO_REGISTRY_KEY = [
        'panel-state-dataset',
        'panel-state-correlation',
        'panel-state-input_mixture',
        'panel-state-target_mixture',
        'panel-state-filter',
        'panel-state-column',
        'panel-state-visualization',
        'panel-state-radviz',
        'panel-state-cluster-selector',
        'panel-state-embeddings',
        'selectable-options-panel-state',
        'panel-state-intervalscore',
        'panel-state-parallel_coordinates',
        'panel-state-ft_sequence',
        'vae-latent-panel-state'
    ]
    STATIC_STORE_TYPES = STATIC_TYPE_TO_REGISTRY_KEY

    static_state_lists = [
        states_datasets, states_correlations, states_input_mixture, states_target_mixture,
        states_filter, states_column, states_visualization, states_radviz,
        states_cluster_selectors, states_embeddings, states_selection, states_intervalscore,
        states_pc, states_ft_seq,states_vaebeta
    ]
    static_id_lists = [
        ids_datasets, ids_correlations, ids_input_mixture, ids_target_mixture, ids_filter, ids_column,
        ids_visualization, ids_radviz, ids_cluster_selectors, ids_embeddings, ids_selection,
        ids_intervalscore, ids_pc, ids_ft_seq, ids_vaebeta
    ]

    n_dynamics = len(SOP_BASEPREFIXES)
    dyn_state_lists = args[:n_dynamics]
    dyn_id_lists    = args[n_dynamics:]

    # --- GATHER/PREPARE ---
    merged_states_per_panel = {}

    # Merge all statics (by panel id)
    for states, ids in zip(static_state_lists, static_id_lists):
        for state, idd in zip_longest(states, ids):
            if state is not None and idd is not None:
                key = f"{idd['index']}::{idd['group']}"
                merged_states_per_panel.setdefault(key, []).append(state)

    # Merge all dynamics (by panel id)
    for states, ids in zip(dyn_state_lists, dyn_id_lists):
        for state, idd in zip_longest(states, ids):
            if state is not None and idd is not None:
                key = f"{idd['index']}::{idd['group']}"
                merged_states_per_panel.setdefault(key, []).append(state) 
    
    # --- BUILD REGISTRY (panel id:key → full merged dict) ---
    
    def shorten_state(state):
        # Recursively shortens dicts/lists 
        if isinstance(state, dict):
            return {k: (f"<list len={len(v)}>" if isinstance(v, list) and len(v) > 10 else shorten_state(v))
                    for k, v in state.items()}
        if isinstance(state, list) and len(state) > 10:
            return f"<list len={len(state)}>"
        return state
    from dash import callback_context as ctx
    import ast

    # Start with pre-existing registry
    registry = ctx.states.get('panel_registry.data', {}) if hasattr(ctx, "states") else {}
    registry = dict(registry or {})

    # for every key in merged_states_per_panel, merge all its partials
    for key in set(registry) | set(merged_states_per_panel):
        prev_state = dict(registry.get(key, {}))
        partials = merged_states_per_panel.get(key, [])
        any_update = False
        for partial in partials:
            if partial:
                prev_state.update(partial)
                any_update = True
        if any_update:
            registry[key] = prev_state

    # triggered panel (most up-to-date)—overlay!
    trig = ctx.triggered
    if trig:
        trig_id = trig[0]['prop_id'].split('.')[0]
        try:
            triggered_dict = ast.literal_eval(trig_id) if trig_id.startswith('{') else None
            if triggered_dict and 'index' in triggered_dict:
                triggered_key = f"{triggered_dict['index']}::{triggered_dict.get('group', 'default')}"
                trig_val = trig[0]['value']
                if triggered_key is not None and isinstance(trig_val, dict) and trig_val:
                    registry[triggered_key] = {**registry.get(triggered_key, {}), **trig_val}
        except Exception:
            pass

    # Orphan panel cleaner
    live_keys = set(merged_states_per_panel.keys())
    for k in list(registry):
        if k not in live_keys:
            del registry[k]

    print("\nMerged full registry:")
    import pprint
    pprint.pprint({k: shorten_state(v) for k, v in registry.items()})
    return registry

    """  registry = {}
    for key, state_dicts in merged_states_per_panel.items():
        merged = {}
        for partial in state_dicts:
            merged.update(partial)
        registry[key] = merged 

    # Debug:
    print("\nMerged full registry:")
    def shorten_state(state):
        # Recursively shortens dicts/lists 
        if isinstance(state, dict):
            return {k: (f"<list len={len(v)}>" if isinstance(v, list) and len(v) > 10 else shorten_state(v))
                    for k, v in state.items()}
        if isinstance(state, list) and len(state) > 10:
            return f"<list len={len(state)}>"
        return state

    print("\nMerged full registry:")
    import pprint
    pprint.pprint({k: shorten_state(v) for k, v in registry.items()})
    return registry """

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
    print("persist_datasetselector_state", {"algo": algo, "clustersize_opt": clustersize_opt, "clustersize": clustersize, "prev_state": prev_state})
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
        Input({'type': 'reduction-method', 'group': MATCH}, 'value'),
        Input({'type': 'colored-attribute', 'group': MATCH}, 'value'),
    ],
    State({'type': 'panel-state-visualization', 'index': MATCH, 'group': MATCH}, 'data')
)
def persist_column_selector(expand_clusters, selected_points, reduction_method, colored_attribute, prev_state):
    state = dict(prev_state or {})

    state['expand_clusters'] = expand_clusters
    state['selected_points'] = selected_points
    state['reduction_method'] = reduction_method
    state['colored_attribute'] = colored_attribute

    return state
@app.callback(
    Output({'type': 'panel-state-cluster-selector', 'index': MATCH, 'group': MATCH}, 'data'),
    [
        Input({'type': 'cluster-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'value'),
    ],
    State({'type': 'panel-state-cluster-selector', 'index': MATCH, 'group': MATCH}, 'data'),
    prevent_initial_call=True,
)
def persist_cluster_selector_state(method, level, prev_state):
    print("call preserve",method,level,"prev: ",prev_state )
    state = dict(prev_state or {})
    state['algorithm'] = method
    state['level'] = level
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
    print(f"[MOIN] Registry: {registry}")
    try:
        panels_to_save = []
        for panel in panels_store:
            panel_id = panel['id']
            panel_type = panel.get('panel_type') or panel.get('type')
            reg_key = f"{panel_id}::default"
            state = None
            if registry and reg_key in registry:
                print(f"[MOIN] Key: {reg_key}, Type: {panel_type}")
                state = registry[reg_key]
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
    [Input('panel-selector-load-upload', 'contents'),
     Input('panel-selector-preset-dropdown', 'value')],
    [State('panel-selector-load-upload', 'filename')],
    prevent_initial_call=True
)
def on_load_button_upload(contents, preset_value, filename):
    # Handle both upload and preset dropdown
    panels_to_load = None
    
    # Check if triggered by upload
    if contents is not None:
        try:
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)
            panels_to_load = json.loads(decoded.decode('utf-8'))
            print(f'[Load] Datei {filename} erfolgreich geladen.')
            print(f'[Load] {panels_to_load}')
        except Exception as e:
            print(f'[Load] Fehler beim Laden der hochgeladenen Datei: {e}')
            return dash.no_update, dash.no_update
    
    # Check if triggered by preset dropdown
    elif preset_value is not None:
        try:
            preset_dir = data('states')
            file_path = os.path.join(preset_dir, preset_value)
            with open(file_path, 'r') as f:
                panels_to_load = json.load(f)
            print(f'[Load] Preset {preset_value} erfolgreich geladen.')
            print(f'[Load] {panels_to_load}')
        except Exception as e:
            print(f'[Load] Fehler beim Laden des Presets {preset_value}: {e}')
            return dash.no_update, dash.no_update
    
    # If neither upload nor preset was triggered
    if panels_to_load is None:
        return dash.no_update, dash.no_update
    
    try:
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
                panel_objects[panel_id] = PanelClass(id=panel_id, state=state)
            else:
                print(f"[Load] Unbekannter panel_type: {panel_type}")
            panels_store.append({'id': panel_id, 'panel_type': panel_type, 'width': panel_width})
            reg_key = f"{panel_id}::default"
            registry[reg_key] = state
        return panels_store, registry
    except Exception as e:
        print(f'[Load] Fehler beim Laden: {e}')
        return dash.no_update, dash.no_update
 
if __name__ == '__main__':
    app.run(debug=False)
