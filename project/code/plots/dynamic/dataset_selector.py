# plots/dynamic/dataset_selector.py

import dash
from dash import html, dcc, callback, Input, Output, State, no_update, ctx, ALL, MATCH
import pandas as pd
import numpy as np
from utils.cfg import data, original_dataframe, all_cluster_data
from plots.dynamic.framework import Panel

print("Imported dataset_selector.py")

class ClusterSelectorPanel(Panel):
    panel_type = "cluster-selector"
    
    def __init__(self, title="Cluster Selector", id=None, width=1, group='default'):
        super().__init__(title=title, id=id, width=width, group=group)
        print('DatasetSelectClusterPanel', self.id, self.group)
        self.all_clusterdicts = all_cluster_data

    def create_selector(self, state=None):
        state = state or {}
        methods = sorted(self.all_clusterdicts)
        initial_method = state.get('algorithm', methods[0] if methods else None) 
        levels = sorted(self.all_clusterdicts[initial_method]['level_reps']) if initial_method else [0]
        min_level = min(levels) if levels else 0
        max_level = max(levels) if levels else 1
        initial_level = state.get('level', min_level)
        if initial_level is None:
            initial_level = min_level
        slider_marks = {lvl: str(lvl) for lvl in levels}
        return html.Div([ 
            html.Label('Clustering Method:', style={'margin': '0.5em 0 0 0'}),
            dcc.Dropdown(
                id={'type': 'cluster-method-dropdown',"index":self.id,   'group': self.group},
                options=[{'label': m, 'value': m} for m in methods],
                value=initial_method,
                clearable=False,
                style={'marginBottom': '1em'}
            ),
            html.Label('Cluster Hierarchy Level:'),
            dcc.Checklist(
                options=[{'label': 'Filter from scratch (ignore current selection)', 'value': 'reset'}],
                value=['reset'],  # default: use preselection
                id={'type': 'reset-selection-checkbox',  'group': self.group},# TODO this is per group atm
                inline=True
            ),
            dcc.Slider(
                id={'type': 'cluster-level-slider', "index":self.id,  'group': self.group},
                min=min_level,
                max=max_level,
                step=1,
                value=initial_level,
                marks=slider_marks,
                tooltip={'always_visible': True},
                included=False,
            ),
            html.Button(
                "Reset Selectionrestictions",
                id={'type': 'cluster-selector-reset-selection-btn', 'index': self.id, 'group': self.group},
                n_clicks=0,
                style={'marginTop': '1em'}
            ),
            dcc.Store(id={'type': 'panel-state-cluster-selector', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'minimal-level-array', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'max-level-array', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'current-level-array', 'index': self.id, 'group': self.group}),
        
        ], style={'width': '24em', 'margin': '1em 0'})

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = self.create_selector(state=state)
        return base_layout

# --- REGISTER CALLBACKS FUNCTION ---
def register_callbacks_dataset_select(app):
    @app.callback(
        Output({'type': 'group-restricted', 'group': MATCH}, 'data', allow_duplicate=True),
        Input({'type': 'cluster-selector-reset-selection-btn', 'index': ALL, 'group': MATCH}, 'n_clicks'),
        prevent_initial_call=True,
    )
    def reset_group_restricted(n_clicks_list):
        # Only trigger if *any* button was pressed (i.e. n_clicks > 0)
        triggered = dash.callback_context.triggered
        if not triggered or all(nc == 0 or nc is None for nc in n_clicks_list):
            raise dash.exceptions.PreventUpdate
        # "Reset" means clear restriction = empty list
        return []
    # Slider update callback (update slider UI based on dropdown)
    @app.callback(
        [
            Output({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'min'),
            Output({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'max'),
            Output({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'marks'),
            Output({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'value')
        ],
        [
            Input({'type': 'cluster-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            State({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'value')
        ]
    )
    def update_slider(selected_method, current_slider_value):
        print("update_slider was called!")
        if not selected_method:
            return 0, 1, {0: '0', 1: '1'}, 0
        levels = sorted(all_cluster_data[selected_method]['level_reps'].keys())
        if not levels:
            return 0, 1, {0: '0', 1: '1'}, 0
        min_level = min(levels)
        max_level = max(levels)
        value = current_slider_value if current_slider_value in levels else min_level
        marks = {lvl: str(lvl) for lvl in levels}
        return min_level, max_level, marks, value

    # Update the three arrays for *each* panel instance
    @app.callback(
        [
            Output({'type': 'minimal-level-array', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'max-level-array', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'current-level-array', 'index': MATCH, 'group': MATCH}, 'data', allow_duplicate=True),
        ],
        [
            Input({'type': 'cluster-method-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'cluster-level-slider', 'index': MATCH, 'group': MATCH}, 'value'),
        ]
    )
    def update_level_arrays(selected_method, selected_level):
        print(f"\n=== [level_arrays] ===")
        print(f"Selected method: {selected_method}, Selected level: {selected_level}")
        info = all_cluster_data[selected_method]
        N = len(original_dataframe)
        print(f"N (dataset size): {N}")
        minimal_level_array = np.full(N, -1, dtype=int)
        level_0_ids = [reps for level, reps in info["level_reps"].items() if level == 0] [0]
        print(f"Level 0 rep indices: {level_0_ids[:10]}{'...' if len(level_0_ids)>10 else ''}", len(level_0_ids))
        minimal_level_array[level_0_ids] = 0
        if isinstance(info['depth_array'], pd.Series):
            max_level_array = info['depth_array'].to_numpy()
        else:
            max_level_array = np.array(info['depth_array'])
        if len(max_level_array) != N: 
            print(f"!!! ERROR: depth_array length mismatch ({len(max_level_array)} != {N})")
            raise ValueError("depth_array length mismatch!")
        current_level_array = np.full(N, -1, dtype=int)
        reps_at_sel_level = info["level_reps"].get(selected_level, [])
        for rep in reps_at_sel_level:
            current_level_array[rep] = selected_level  # <--- ONLY the rep idx
        print(f"Assigned selected_level to {len(reps_at_sel_level)} indices.") # should be 100 if 100 reps
        # (you can keep the rest, for deeper/lower level assignments if desired)
        lower_level_count = 0
        for level in sorted(info["level_reps"]):
            if level >= selected_level:
                continue
            for rep in info["level_reps"][level]:
                if current_level_array[rep] == -1:
                    current_level_array[rep] = level
                    lower_level_count += 1
        print(f"Assigned lower (<selected) levels to {lower_level_count} more indices.")
        print(f"Unique values in minimal_level_array: {np.unique(minimal_level_array)}")
        print(f"Unique values in max_level_array: {np.unique(max_level_array)}")
        print(f"Unique values in current_level_array: {np.unique(current_level_array)}")
        print(f"Sample minimal (non-neg): {np.where(minimal_level_array>=0) [0][:10]}")
        print(f"Sample current (non-neg): {np.where(current_level_array>=0) [0][:10]}")
        print(f"=== [end level_arrays] ===\n")
        print("BIG0",np.sum(current_level_array >= 0) )

        return (
            minimal_level_array.tolist(),
            max_level_array.tolist(),
            current_level_array.tolist()
        ) 

    # AGGREGATOR: copy/aggregate all panels' local stores to a global store
    @app.callback(
        [
            Output({'type': 'minimal-level-array', 'group': 'default'}, 'data'),
            Output({'type': 'max-level-array', 'group': 'default'}, 'data'),
            Output({'type': 'current-level-array', 'group': 'default'}, 'data', allow_duplicate=True),
        ],
        [
            Input({'type': 'minimal-level-array', 'index': ALL, 'group': 'default'}, 'data'),
            Input({'type': 'max-level-array', 'index': ALL, 'group': 'default'}, 'data'),
            Input({'type': 'current-level-array', 'index': ALL, 'group': 'default'}, 'data'),
            Input({'type': 'panels-store'}, 'data')  # (optional, to decide "active" panel)
        ]
    )
    def aggregate_level_arrays(min_arrays, max_arrays, curr_arrays, panels_data):
        # Just pick *the first* panel as "active"; change logic to select any/all/aggregate
        if not min_arrays or not max_arrays or not curr_arrays:
            return no_update, no_update, no_update
        active_idx = 0
        return (
            min_arrays[active_idx] if min_arrays else None,
            max_arrays[active_idx] if max_arrays else None,
            curr_arrays[active_idx] if curr_arrays else None,
        )
    @app.callback(
        Output({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        [Input({'type': 'cluster-method-dropdown', 'index': ALL, 'group': MATCH}, 'value')],
    )
    def aggregate_selected_algorithm(method_list):
        # Just use last non-None
        for method in reversed(method_list):
            if method not in (None, ''):
                return method
        return no_update