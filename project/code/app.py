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
from plots.dynamic.input_segment_feature_plots import register_callbacks_feature_plots
from plots.dynamic.metrics import register_callbacks_metrics
from plots.dynamic.feature_optimizer import register_callbacks_feature_optimizer
from plots.dynamic.embedding_explorer_2d_3d import SelectableOptionsPanel,register_embeddings_panel_plot_callback
from plots.dynamic.embedding_metrics import register_callbacks_embedding_compare_panel
from plots.dynamic.latent_explorer_vae import register_callbacks_latentexplorerpanel 
from plots.dynamic.optimize_score_selector import register_intervalscorepanel_callbacks 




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
register_callbacks_feature_plots(app)
register_callbacks_metrics(app)
register_callbacks_feature_optimizer(app)
register_embeddings_panel_plot_callback(app)
SelectableOptionsPanel.register_selection_callback(app, original_dataframe)
SelectableOptionsPanel.register_selection_persistence_callback(app)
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
""" @callback(Output('dum', 'children'), Input({'type':'current-indices', 'group': MATCH}, 'data'))
def dbg(indices): print("CB received indices:", repr(indices) if indices ==None else len(indices))
@app.callback(
    Output({'type':'debug-print','group':MATCH},'data'),
    Input({'type':'current-indices','group':MATCH},'data'))
def dbg(indices):
    print("CB received indices:", repr(indices) if indices ==None else len(indices))
    return no_update """

@app.callback(
    Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data', allow_duplicate=True),
    [
        Input({'type': 'reduced-data-plot', 'group': ALL}, 'selectedData'),
    ],
    [
        State({'type': 'reduced-data-plot', 'group': ALL}, 'id'),
        State({'type': 'current-indices', 'group': MATCH}, 'data'),
    ],
    prevent_initial_call=True,
)
def update_group_selected_indices(all_selected_datas, all_ids, current_indices):
    ctx = dash.callback_context
    if not ctx.triggered:
        return no_update
    prop_id = ctx.triggered[0]['prop_id']
    # Plot selection
    if "selectedData" in prop_id:
        for sel_data, sel_id in zip(reversed(all_selected_datas), reversed(all_ids)):
            if sel_data and "points" in sel_data and sel_data["points"]:
                indices = [pt["pointIndex"] for pt in sel_data["points"]]
                indices = [current_indices[i] for i in indices]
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
    for attr, info in filters.items():
        if attr in df.columns and isinstance(info, dict):
            min_val = info.get('current_min', info.get('original_min', 0))
            max_val = info.get('current_max', info.get('original_max', 100))
            mask &= df[attr].between(min_val, max_val)
    return mask.values if hasattr(mask, "values") else mask







# Central DataFrame Callback
# now for level picks:
""" @app.callback(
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
        print("no curr level")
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
    return filtered_indices.tolist() """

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
""" @app.callback(
    Output({'type': 'current-indices', 'group': MATCH}, 'data'),
    [
        Input({'type': 'group-restricted',  'group': MATCH}, 'data'), # indices to restrict to either from prior exclusion or restriction
        Input({'type': 'group-expanded',  'group': MATCH}, 'data'), # indices to do expand action on
        Input({'type': 'group-collapsed',  'group': MATCH}, 'data'), # indices to do collapse action on 
        Input({'type': 'current-level-array', 'group': MATCH}, 'data'),
        Input({'type': 'current-filter', 'group': MATCH}, 'data'), 
    ]
)
def compute_final_indices(group_restricted, group_expanded, group_collapsed, level_array, filter_dict):
    # Start with restriction, if present
    if group_restricted and len(group_restricted) > 0:
        # --> Use restrict indices as our "base"
        print("group restrict callback in app")
        indices = np.array(group_restricted, dtype=int)
    else:
        indices = np.arange(len(original_dataframe))
    
    # Apply expansion if present
    if group_expanded and len(group_expanded) > 0:
        # --- TODO: Expand indices logic ---
        # For example, you might add in children/descendents/cluster members
        # indices = expand_indices(indices, group_expanded, ...)
        pass

    # Apply collapse if present
    if group_collapsed and len(group_collapsed) > 0:
        # --- TODO: Collapse indices logic ---
        # For example, you might remove certain clusters/members
        # indices = collapse_indices(indices, group_collapsed, ...)
        pass

    # Apply level logic (if any)
    if level_array is not None:
        level_array = np.array(level_array)
        indices = indices[level_array[indices] >= 0]

    # Apply filter logic
    if filter_dict:
        filter_mask = filter_mask_for_df(original_dataframe, filter_dict or {})
        indices = indices[filter_mask[indices]]

    print("final indices num", len(indices))
    return indices.tolist() """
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
            panel_reg = registry.get(key, {})
            state = panel_reg.get(panel_type, {})
            state['current_indices'] = current_indices
            selection_state = panel_reg.get('selection', {})
            if selection_state:
                state['selection'] = selection_state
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
    ],
    [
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
    ]
)
def update_panel_registry(
    states_datasets, 
    states_correlations,
    states_input_mixture, 
    states_target_mixture, 
    states_filter,
    states_column,
    states_visualization,
    states_radviz,
    states_cluster_selectors,
    states_embeddings,
    states_selection,
    states_intervalscore,

    states_pc,
    states_ft_seq,
    ids_datasets, 
    ids_correlations,
    ids_input_mixture, 
    ids_target_mixture,
    ids_filter,
    ids_column,
    ids_visualization,
    ids_radviz,
    ids_cluster_selectors,
    ids_embeddings,
    ids_selection,   
    ids_intervalscore,   
    ids_pc,
    ids_ft_seq,
):
    registry = {}

    #selectable panel baseclass
    for state, idd in zip(states_selection, ids_selection): 
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['intervalscore'] = state
                

        #print("preserve selectionstate")
        if state is not None:
            key = f"{idd['index']}::{idd['group']}"
            if key not in registry:
                registry[key] = {}
            registry[key]['selection'] = state

     # Embeddings Panels
    for state, idd in zip(states_embeddings, ids_embeddings):
        #print("persisted embeddings")#thisd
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
