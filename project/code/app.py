# app.py
import dash
from dash import html, dcc, callback, Input, Output, State, no_update, ctx, ALL, MATCH
from plots.dynamic.panel_selector import PanelSelector
from plots.dynamic.dataset_selector import ClusterSelectorPanel,register_callbacks_dataset_select 
from plots.dynamic.dataset_info import DatasetInfoPanel
import pandas as pd
import os
from utils.cfg import data,original_dataframe#,row_masks
from utils.utils import create_dictionaries,load_computed_columns
from plots.dynamic.dataset_info import DatasetInfoPanel, register_callbacks_dataset_info
from plots.dynamic.radviz import register_callbacks_radviz
from plots.dynamic.mixture_selector import register_callbacks_mixture_selector
from plots.dynamic.dataset_filter import register_df_filter_callbacks
from plots.dynamic.column_selector import register_callbacks_columselector
from plots.dynamic.visualization import register_callbacks_visualization_panel
from plots.dynamic.correlation import register_callbacks_correlationpanel
from plots.dynamic.input_segment_feature_plots import register_callbacks_feature_plots
from plots.dynamic.metrics import register_callbacks_metrics
from plots.dynamic.feature_optimizer import register_callbacks_feature_optimizer
from plots.dynamic.embedding_explorer_2d_3d import register_callbacks_embeddingspanel
from plots.dynamic.embedding_metrics import register_callbacks_embedding_compare_panel
from plots.dynamic.latent_explorer_vae import register_callbacks_latentexplorerpanel 




import numpy as np 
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
register_callbacks_feature_plots(app)
register_callbacks_metrics(app)
register_callbacks_feature_optimizer(app)
register_callbacks_embeddingspanel(app)
register_callbacks_embedding_compare_panel(app)
register_callbacks_latentexplorerpanel(app)
# Create panel selector instance
panel_selector = PanelSelector()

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
    dcc.Store(id={'type':'selected-datapoint-indices', 'group': 'default'}),# selected datapoint indices (relative to cfg.original_dataframe)
    dcc.Store(id={'type':'sampled-datapoint-indices', 'group': 'default'}),# indices of sampled datapoints for input segment analysis
    dcc.Store(id={'type':'sampled-datapoint-ids', 'group': 'default'}),# ids of the sampled datapoints for input segment analysis
    dcc.Store(id={'type':'ftopt-interval', 'group': 'default'}),# datapoint interval for feature optimizer 
    dcc.Store(id={'type': 'selected-algorithm', 'group': 'default'}, data=None),# selected clustering_algorithm for filter
    dcc.Store(id={'type': 'selected-cluster-size', 'group': 'default'}, data=None),#selected filter true size
	dcc.Store(id='panel_registry', data=[]), # panel registry for states  
    dcc.Store(id={'type': 'minimal-level-array', 'group': 'default'}),# min level for cluster popout in hierarchy
    dcc.Store(id={'type': 'max-level-array', 'group': 'default'}),# max level for cluster popout in hierarchy
    dcc.Store(id={'type': 'current-level-array', 'group': 'default'}),
    dcc.Store(id={'type':'debug-print','group':'default'}),#for sanity debug
    dcc.Store(id={'type': 'clustersizes', 'group': 'default'}, data=None),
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
    
    # Panel selector at the bottom with consistent spacing
    html.Div(
        panel_selector.get_layout(),
        style={
            'padding': '0 20px 20px 20px'
        }
    ),
])
""" @callback(Output('dum', 'children'), Input({'type':'current-indices', 'group': MATCH}, 'data'))
def dbg(indices): print("CB received indices:", repr(indices) if indices ==None else len(indices))
@app.callback(
    Output({'type':'debug-print','group':MATCH},'data'),
    Input({'type':'current-indices','group':MATCH},'data'))
def dbg(indices):
    print("CB received indices:", repr(indices) if indices ==None else len(indices))
    return no_update """
@app.callback(
    Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data',allow_duplicate=True),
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







# Central DataFrame Callback
# now for level picks:
@app.callback(
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    [
        Input({'type': 'current-level-array', 'group': MATCH}, 'data'),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({'type': 'current-filter', 'group': MATCH}, 'data'),
        Input({'type': 'reset-selection-checkbox',  'group': MATCH}, 'value'),  
    ],
)
def filter_indices_by_current_level(current_level_array, current_indices, filter_dict, reset_value):
    print("current indices when filtering", repr(current_indices) if current_indices is None else len(current_indices))
    if current_level_array is None:
        return []

    # Determine whether to ignore preselection
    ignore_preselection = bool(reset_value and 'reset' in reset_value)

    current_level_array = np.array(current_level_array)
    if not ignore_preselection and current_indices not in (None, []):
        current_indices = np.array(current_indices, dtype=int)
        level_mask = current_level_array[current_indices] >= 0
    else:
        current_indices = np.arange(len(current_level_array))
        level_mask = current_level_array >= 0

    filter_mask = filter_mask_for_df(original_dataframe, filter_dict or {})
    if len(filter_mask) != len(current_level_array):
        raise ValueError("Filter mask and current_level_array must have the same length!")
    combined_mask = level_mask & filter_mask[current_indices]
    filtered_indices = current_indices[combined_mask]
    return filtered_indices.tolist()
'''@app.callback(
    Output({'type': 'clustersizes', 'group': MATCH}, 'data'),
    [
        Input({'type': 'current-level-array', 'group': MATCH}, 'data'),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({'type': 'selected-algorithm', 'group': MATCH}, 'data')
    ]
)
def update_clustersizes(level_array, current_indices, method):
    if level_array is None or not current_indices or not method:
        return {}
    all_cluster_data
    # Your cluster dict for the current method
    result = all_cluster_data[method]
    # You should get the "current level"
    current_level = get_current_level_somehow()  # Pass this in or infer it; depends on your setup

    clustersizes = get_clustersizes_for_indices(result, current_level, current_indices)
    return clustersizes
'''
#and for traversal
'''@callback(
    [
        Output({'type': 'current-level-array', 'group': MATCH}, 'data', allow_duplicate=True),
        Output({'type': 'current-indices', 'group': MATCH}, 'data'),
        Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),   # For highlight
        Output({'type': 'expand-message', 'group': MATCH}, 'children'),
    ],
    [
        Input({'type': 'selectpanel-action-modes', 'index': MATCH, 'group': MATCH}, 'value'),  # e.g. Checklist: ['restrict','popout',...]
        Input({'type': 'embedding-plot', 'index': MATCH, 'group': MATCH}, 'selectedData'),
    ],
    [
        State({'type': 'current-level-array', 'group': MATCH}, 'data'),
        State({'type': 'current-indices', 'group': MATCH}, 'data'),
        State({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
        State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    ],
    prevent_initial_call=True,
)
def process_select_actions(action_modes, selectedData, current_level_array, current_indices, highlighted_indices, method):
    """
    General callback to process selection on clusters/items with multiple possible actions:
    - restrict: restrict current_indices to selection
    - exclude: remove selected from current_indices
    - highlight: update highlighted_indices
    - popout: advance levels in hierarchy
    - popin: collapse levels in hierarchy
    Actions are processed in order: restrict, exclude, highlight, popout, popin
    """
    from dash import no_update
    import numpy as np

    out_msg = []
    # Defensive: handle basics
    if not action_modes or not selectedData or not selectedData.get('points') or not method:
        return [no_update]*4

    # Convert selected plot indices to global
    selected_idxs = [pt['pointIndex'] for pt in selectedData['points']]
    sel_custom = [pt.get('customdata') for pt in selectedData['points']]

    # Start with current state arrays for mutation
    cla = np.array(current_level_array) if current_level_array is not None else None
    current = list(current_indices) if current_indices is not None else None
    highlights = set(highlighted_indices or [])

    # Use cluster hierarchy if needed
    from utils.cfg import all_cluster_data
    cluster_info = all_cluster_data[method]
    popout_dict = cluster_info['full_popout_dict']
    upper_bound_array = cluster_info['depth_array']

    # RESTRICT (keep only selected in current_indices)
    if 'restrict' in action_modes and current is not None:
        new_current = [idx for idx in current if idx in selected_idxs]
        out_msg.append(f"Restricted to {len(new_current)} points.")
        current = new_current

    # EXCLUDE (remove selected from current_indices)
    if 'exclude' in action_modes and current is not None:
        new_current = [idx for idx in current if idx not in selected_idxs]
        out_msg.append(f"Excluded {len(selected_idxs)} points.")
        current = new_current

    # HIGHLIGHT (set highlighted_indices array)
    if 'highlight' in action_modes:
        highlights = set(selected_idxs)
        out_msg.append(f"Highlighted {len(selected_idxs)} points.")

    # Prepare cluster (L,R) keys for popout/popin; try to fetch from customdata if present
    selected_clusters = []
    for cd in sel_custom:
        if cd and isinstance(cd, (list, tuple)) and len(cd) == 2:
            try:
                L, R = int(cd[0]), int(cd[1])
                selected_clusters.append((L, R))
            except Exception:
                continue

    N = len(cla) if cla is not None else 0

    # POPOUT: for each selected cluster, popout to next level
    if 'popout' in action_modes and cla is not None:
        changed = set()
        for L, R in selected_clusters:
            key = (L, R)
            if key not in popout_dict:
                continue
            children = popout_dict[key].get("children", [])
            leaf_members = popout_dict[key].get("leaf_members", [])
            if not children and leaf_members:  # leaf: popout its members
                for idx in leaf_members:
                    if 0 <= idx < N:
                        new_level = L+1
                        max_allowed = upper_bound_array[idx]
                        if cla[idx] < new_level and new_level <= max_allowed:
                            cla[idx] = new_level
                            changed.add(idx)
            else:  # internal: pop its children
                for child_key in children:
                    cl, cr = child_key
                    new_level = L+1
                    if 0 <= cr < N:
                        max_allowed = upper_bound_array[cr]
                        if cla[cr] < new_level and new_level <= max_allowed:
                            cla[cr] = new_level
                            changed.add(cr)
        if changed: out_msg.append(f"Popped out {len(changed)} cluster members/subclusters.")

    # POPIN: for each selected cluster, collapse (set level = -1)
    if 'popin' in action_modes and cla is not None:
        changed = set()
        for L, R in selected_clusters:
            cla[R] = -1
            changed.add(R)
        if changed: out_msg.append(f"Collapsed {len(changed)} clusters.")

    # Prepare output in expected types
    out_cla = cla.tolist() if cla is not None else no_update
    out_current = current if current is not None else no_update
    out_highlights = list(highlights) if highlights else []
    msg = " ".join(out_msg) if out_msg else "No action."
    return out_cla, out_current, out_highlights, msg'''
""" 

@app.callback(
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data'),
    Input({'type': 'current-filter', 'group': MATCH}, 'data'),
) 
def update_current_indices(selected_algorithm, cluster_size, filter_dict):
    print("[DB] update current INDICES",filter_dict)
    
    if not selected_algorithm or not cluster_size:
        return None

    algo = selected_algorithm
    size = cluster_size
    #TODO row mask by clustering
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
    return indices """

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
    [Output({'type':'panels-store'}, 'data')] +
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
    new_panel = panel_class(group='default')
    panel_data = {
        'type': selected_panel,
        'panel_type': getattr(new_panel, 'panel_type', None),
        'id': new_panel.id,
        'width': new_panel.width,
        'group': getattr(new_panel, "group", 'default')
    }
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
        panel_group = panel_data['group']
        panel = panel_objects[panel_id]
        # Use explicit panel_type class var for state/reg lookup/store!
        panel_type = getattr(panel, 'panel_type', None) or panel_data.get('panel_type') or panel_data.get('type')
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
        Input({'type': 'panel-state-cluster-selector', 'index': ALL, 'group': ALL}, 'data'),
        Input({'type': 'panel-state-embeddings', 'index': ALL, 'group': ALL}, 'data'),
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
        State({'type': 'panel-state-cluster-selector', 'index': ALL, 'group': ALL}, 'id'),
        State({'type': 'panel-state-embeddings', 'index': ALL, 'group': ALL}, 'id'),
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
    states_cluster_selectors,
    states_embeddings,

    ids_datasets, 
    ids_correlations,
    ids_ftopt_filters,
    ids_input_mixture, 
    ids_target_mixture,
    ids_filter,
    ids_column,
    ids_visualization,
    ids_radviz,
    ids_cluster_selectors,
    ids_embeddings
):
    registry = {}

     # Embeddings Panels
    for state, idd in zip(states_embeddings, ids_embeddings):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['embeddings'] = state  
    # Cluster Selector Panels (persisted state, this instead of dataset panel)
    for state, idd in zip(states_cluster_selectors, ids_cluster_selectors):
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['cluster-selector'] = state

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
    print("call preserve")
    state = dict(prev_state or {})
    state['algorithm'] = method
    state['level'] = level
    return state

if __name__ == '__main__':
    app.run(debug=True)