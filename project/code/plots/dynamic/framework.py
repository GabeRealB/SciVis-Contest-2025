#framework.py holds the panel blueprints for the app
from dash import html, dcc, Output, Input, State, MATCH, ALL,no_update
import uuid 
from utils.cfg import original_dataframe,all_cluster_data
import numpy as np
import dash
class Panel:
    def __init__(self, title: str = "Panel", id: str = None, width: int = 1, state: dict = None,group=None):
        """
        Base class for all graph panels in the project.
        Args:
            title (str): The title of the panel, displayed in the top-left corner
            id (str): Optional ID for the panel. If not provided, a new UUID will be generated.
            width (int): Width of the panel in columns (1 or 2)
            group (str): A group name/id for group-specific behavior/callbacks
        """
        self.title = title
        self.id = id if id is not None else str(uuid.uuid4())
        self.group = "default" if group is None else str(group)
        self.width = min(max(width, 1), 2)
        self.state = state or {}  # hold this panel's state variables

    def get_layout(self, state=None):
        """
        Returns the Dash layout for the panel.
        Override this method in subclasses to implement specific panel layouts.
        """
        # Use group in all ids!
        common_id = {'type': 'panel-state', 'index': self.id, 'group': self.group}
        content_id = {'type': 'panel-content', 'index': self.id, 'group': self.group}
        delete_id = {'type': 'delete-panel', 'index': self.id, 'group': self.group}

        return html.Div(
            [
                dcc.Store(id=common_id, data=self.state),
                
                html.Div([
                    html.H3(
                        self.title,
                        style={
                            'margin': '0',
                            'fontSize': '1.2em',
                            'fontWeight': 'bold',
                            'flex': '1'
                        }
                    ),
                    html.Button(
                        '×',
                        id=delete_id,
                        style={
                            'margin': '0',
                            'fontSize': '1.5em',
                            'backgroundColor': 'transparent',
                            'border': 'none',
                            'color': '#666',
                            'cursor': 'pointer',
                            'padding': '0'
                        }
                    )
                ], style={
                    'display': 'flex',
                    'justifyContent': 'space-between',
                    'alignItems': 'center',
                    'minWidth': '0',
                    'marginBottom': '10px'
                }),
                html.Div(
                    id=content_id,
                    style={
                        'width': '100%',
                        'minWidth': '0'
                    }
                )
            ],
            style={
                'width': '100%',
                'backgroundColor': 'white',
                'borderRadius': '10px',
                'border': '1px solid #ddd',
                'padding': '20px',
                'boxSizing': 'border-box',
                'gridColumn': f'span {self.width}',
                'minWidth': '0'
            }
        ) 
class SelectableOptionsPanel:
    base_prefix = "selectable-options-panel" 
    def __init__(self, title="Selectable Panel", id=None, state=None, width=1):
        self.id = id or str(uuid.uuid4())
        self.group = "default"
        self.width = width
        self.title = title
        self.state = state

    def get_selection_controls(self, state=None):
        # Default control states or from provided state 
        selection = (state or {})
        if "selection" in selection and isinstance(selection["selection"], dict):
            selection = selection["selection"]
        highlight = ['highlight'] if selection.get('highlight_selected', False) else []
        restrict_radio = selection.get('restrict_mode', 'n')
        expand_radio = selection.get('expand_collapse', 'n')
        show_clustersize = ['show_clustersize'] if selection.get('show_clustersize', False) else []
        
        return html.Div([
            html.Span('Selections:', style={'fontWeight': 'bold', 'marginRight': '8px'}),
            dcc.Checklist(
                options=[{'label': 'Highlight', 'value': 'highlight'}],
                value=highlight,
                id={'type': f'{self.base_prefix}-checklist', 'index': self.id, 'group': self.group},
                inline=True,
                style={'display': 'inline-block'}
            ),
            dcc.RadioItems(
                options=[
                    {'label': 'Restrict', 'value': 'restrict'},
                    {'label': 'N', 'value': 'n'},
                    {'label': 'Exclude', 'value': 'exclude'}
                ],
                value=restrict_radio,
                id={'type': f'{self.base_prefix}-restrict', 'index': self.id, 'group': self.group},
                inline=True,
                style={'display': 'inline-block'}
            ),
            dcc.RadioItems(
                options=[
                    {'label': 'Expand', 'value': 'expand'},
                    {'label': 'N', 'value': 'n'},
                    {'label': 'Collapse', 'value': 'collapse'}
                ],
                value=expand_radio,
                id={'type': f'{self.base_prefix}-expandcollapse', 'index': self.id, 'group': self.group},
                inline=True,
                style={'display': 'inline-block'}
            ),
            dcc.Checklist(
                options=[
                    {'label': 'Show Clustersize', 'value': 'show_clustersize'}
                ],
                value=show_clustersize,
                id={'type': f'{self.base_prefix}-clustersize', 'index': self.id, 'group': self.group},
                inline=True,
                style={'display': 'inline-block'}
            )
        ], style={
                'width': '100%',
                'backgroundColor': 'white',
                'borderRadius': '10px',
                'border': '1px solid #ddd',
                'padding': '20px',
                'boxSizing': 'border-box',
                'gridColumn': f'span {self.width}',
                'minWidth': '0'
            })

    def get_content(self, state=None):
        # Override in subclass to return the main plot/figure/anything for this panel
        # Should use the up-to-date state if needed for selection controls
        return html.Div("Override get_content in subclass", style={'minHeight':'220px'})

    def get_layout(self, state=None):
        # Compose main panel layout with header, controls, panel store, and content
        controls = self.get_selection_controls(state)
        store = dcc.Store(id={'type': f'{self.base_prefix}-state', 'index': self.id, 'group': self.group}, data=state or {})
        print("Adding Store:", store.id)
        #print("Initial data for Store:", store.data)
        return html.Div([
            html.Div([
                html.H3(self.title, style={'margin': '0', 'fontSize': '1.15em', 'fontWeight':'bold', 'flex':'1'}),
                html.Button('×', id={'type':'delete-panel','index':self.id,'group':self.group},
                            style={
                                'margin': '0',
                                'fontSize': '1.5em',
                                'backgroundColor': 'transparent',
                                'border': 'none',
                                'color': '#666',
                                'cursor': 'pointer',
                                'padding': '0'
                            })
            ], style={'display': 'flex','justifyContent':'space-between','alignItems':'center','minWidth':'0','marginBottom':'8px'}),
            html.Div([
                controls,
                self.get_content(state),
                store,
                html.Pre(id={'type': f'{self.base_prefix}-debug', 'index': self.id, 'group': self.group},
                         style={'marginTop':'16px','fontSize':'0.93em', 'color':'#4B5F9A'})
            ], style={'position':'relative'}),
            dcc.Store(
                id={'type': f'{self.base_prefix}-selection', 'index': self.id, 'group': self.group},
                data={'restrict_mode': 'n', 'current_indices': list(range(len(original_dataframe)))}
            ),
            dcc.Store(id={'type': f'{self.base_prefix}-restrict-panel', 'index': self.id, 'group': self.group}, data=[]),
            dcc.Store(id={'type': f'{self.base_prefix}-expand-panel', 'index': self.id, 'group': self.group}, data=[]),
            dcc.Store(id={'type': f'{self.base_prefix}-collapse-panel', 'index': self.id, 'group': self.group}, data=[]),
            dcc.Store(id={'type': f'{self.base_prefix}-selection-panel', 'index': self.id, 'group': self.group}, data=[]),
            
            dcc.Store(id={'type': 'per-trace-customdata', 'index': self.id, 'group': self.group}, data=[]),
        ],
        style={
            'backgroundColor': 'white',
            'borderRadius': '10px',
            'border': '1px solid #ddd',
            'padding': '20px',
            'boxSizing': 'border-box',
            'gridColumn': f'span {self.width}',
            'minWidth': '0',
            'margin':'0px'
        })
    def shown_indices_store(self, shown_indices,prefix):
        return dcc.Store(
            id={'type': f'{prefix}-shown-indices', 'index': self.id, 'group': self.group},
            data=shown_indices
        )
    @classmethod
    def register_selection_callback(cls, app, original_dataframe, base_prefix=None):
        prefix = base_prefix or cls.base_prefix
        # This is for ALL inheriting panels, thus as classmethod run once!
        """
        This is for ALL inheriting panels.
        Handles conversion from plot-local selected indices to global/original indices using shown_indices.
        """
         
        

        @app.callback(
            Output({'type': f'{prefix}-restrict-panel', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': f'{prefix}-plot', 'index': MATCH, 'group': MATCH}, 'selectedData'),
            Input({'type': f'{prefix}-restrict', 'index': MATCH, 'group': MATCH}, 'value'),
            State({'type': f'{prefix}-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'current-level-array', 'group': MATCH}, 'data'),   
            State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),    
        )
        def handle_panel_restrict(selectedData, restrict_mode, shown_indices, level_array, method):
            if restrict_mode == "n":
                return []
            selected = set()
            if not (selectedData and shown_indices and selectedData.get("points") and method and level_array):
                return []
            level_array = np.asarray(level_array)
            cluster_reps_by_level = {
                lvl: set(all_cluster_data[method]['level_reps'].get(lvl, []))
                for lvl in all_cluster_data[method]['level_reps']
            }
            for pt in selectedData["points"]:
                #idx = shown_indices[pt["pointIndex"]]
                idx = pt["customdata"] if "customdata" in pt else shown_indices[pt["pointIndex"]]
                level = int(level_array[idx])
                if (level in cluster_reps_by_level) and (idx in cluster_reps_by_level[level]):
                    descendants = all_cluster_data[method]['full_popout_dict'][(level, idx)]['all_descendant_members']
                    selected.update(descendants)
                else:
                    selected.add(idx)
            selected = sorted(selected)
            if restrict_mode == "restrict":
                return selected
            elif restrict_mode == "exclude":
                retain = [i for i in shown_indices if i not in selected]
                return sorted(retain)
            return []
                

 
        @app.callback(
            Output({'type': f'{prefix}-selection-panel', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': f'{prefix}-plot', 'index': MATCH, 'group': MATCH}, 'selectedData'),
            State({'type': f'{prefix}-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': f'per-trace-customdata', 'index': MATCH, 'group': MATCH}, 'data')
        )
        def store_panel_raw_selection(selectedData, shown_indices, per_trace_customdatas):
            print("selectedData callback: selectedData =", selectedData)
            if selectedData is None or shown_indices is None:
                print("return dash.no_update")
                return no_update
            if "points" in selectedData and len(selectedData["points"]) > 0:
                sel = []
                for pt in selectedData["points"]:
                    if "customdata" in pt:
                        # If Plotly (rarely) sends customdata, just use it
                        sel.append(pt["customdata"])
                    elif ("curveNumber" in pt) and ("pointNumber" in pt) and (per_trace_customdatas is not None) and per_trace_customdatas!=[]:
                        try:
                            sel.append(per_trace_customdatas[pt["curveNumber"]][pt["pointNumber"]])
                        except Exception as e:
                            print("Error using per-trace customdata mapping:", e)
                            sel.append(shown_indices[pt["pointIndex"]])  # fallback
                    else:
                        # fallback for old code or single trace (should be rare)
                        sel.append(shown_indices[pt["pointIndex"]])
                print("return sel", sel)
                return sel
            print("return dash.no_update")
            # For all other cases (including {points: []})—do nothing
            return no_update

        @app.callback(
            Output({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data', allow_duplicate=True),
            [
                Input({'type': f'{prefix}-selection-panel', 'index': ALL, 'group': MATCH}, 'data'), 
                Input({'type': f'{prefix}-state', 'index': ALL, 'group': MATCH}, 'data'),
            ],
            prevent_initial_call=True,
        )
        def update_group_selected_indices(selection_lists, state_lists):
            # Always re-scan all panels for most recent active highlight
            for sel, panelstate in zip(reversed(selection_lists), reversed(state_lists)):
                if panelstate and panelstate.get('highlight_selected') and sel is not None and len(sel) > 0:
                    print("send to highlighting store:", len(sel))
                    return sel
            # If nobody has highlight_selected ON, clear
            if not any(ps and ps.get('highlight_selected', False) for ps in state_lists):
                print("RESET group select, no one has it ON")
                return []
            # Else: return [], sticky if needed
            print("empty list to highlight indices (nothing to show)")
            return no_update
        @app.callback(
            Output({'type': f'{prefix}-collapse-panel', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': f'{prefix}-plot', 'index': MATCH, 'group': MATCH}, 'selectedData'),
            Input({'type': f'{prefix}-expandcollapse', 'index': MATCH, 'group': MATCH}, 'value'),
            State({'type': f'{prefix}-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'current-level-array', 'group': MATCH}, 'data'),
            State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        )
        def handle_collapse(selectedData, expand_mode, shown_indices, level_array, method):
            if expand_mode != "collapse" or not (selectedData and shown_indices and selectedData.get("points") and method and level_array):
                return []
            level_array = np.asarray(level_array)
            collapse_indices = set()
            cluster_reps_by_level = {
                lvl: set(all_cluster_data[method]['level_reps'].get(lvl, []))
                for lvl in all_cluster_data[method]['level_reps']
            }
            for pt in selectedData["points"]:
                #idx = shown_indices[pt["pointIndex"]]
                idx = pt["customdata"] if "customdata" in pt else shown_indices[pt["pointIndex"]]
                level = int(level_array[idx])
                if (level in cluster_reps_by_level) and (idx in cluster_reps_by_level[level]):
                    collapse_indices.add(idx)
                else:
                    collapse_indices.add(idx)
            return sorted(collapse_indices)

        @app.callback(
            Output({'type': f'{prefix}-expand-panel', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': f'{prefix}-plot', 'index': MATCH, 'group': MATCH}, 'selectedData'),
            Input({'type': f'{prefix}-expandcollapse', 'index': MATCH, 'group': MATCH}, 'value'),
            State({'type': f'{prefix}-shown-indices', 'index': MATCH, 'group': MATCH}, 'data'),
            State({'type': 'current-level-array', 'group': MATCH}, 'data'),   
            State({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
        )
        def handle_expand(selectedData, expand_mode, shown_indices, level_array, method):
            if expand_mode != "expand" or not (selectedData and shown_indices and selectedData.get("points") and method and level_array):
                return []
            level_array = np.asarray(level_array)
            expand_indices = set()
            cluster_reps_by_level = {
                lvl: set(all_cluster_data[method]['level_reps'].get(lvl, []))
                for lvl in all_cluster_data[method]['level_reps']
            }
            for pt in selectedData["points"]:
                #idx = shown_indices[pt["pointIndex"]]
                idx = pt["customdata"] if "customdata" in pt else shown_indices[pt["pointIndex"]]
                level = int(level_array[idx])
                if (level in cluster_reps_by_level) and (idx in cluster_reps_by_level[level]):
                    # It's a cluster rep at this level.
                    # Option 1: Add just the rep (and parent will handle children via popout in the central expand logic)
                    expand_indices.add(idx)
                else:
                    # for points, just increase their own level
                    expand_indices.add(idx)
            return sorted(expand_indices)


        @app.callback(
            Output({'type': 'group-restricted', 'group': MATCH}, 'data',allow_duplicate=True),
            Input({'type': f'{prefix}-restrict-panel', 'index': ALL, 'group': MATCH}, 'data'),
            State({'type': 'group-restricted', 'group': MATCH}, 'data'),
        )
        def aggregate_restrict(all_panel_restricts, prev_group_restricted):
            import dash
            # New: Only consider inputs that are a real, non-empty list
            valid = [
                restrict for restrict in all_panel_restricts
                if isinstance(restrict, (list, np.ndarray)) and len(restrict) > 0 and restrict is not dash.no_update
            ]
            if valid:
                # Use the last valid restrict store (most recent panel)
                restrict = valid[-1]
                print("restrict to", len(restrict))
                return restrict
            # Otherwise, keep sticky if previous restriction exists
            if prev_group_restricted is not None and len(prev_group_restricted) > 0:
                print("aggregate: all panels empty, staying STICKY.")
                return no_update
            print("aggregate: all panels empty and no previous restriction; show ALL.")
            return []

            
        @app.callback(
            Output({'type': 'group-expanded', 'group': MATCH}, 'data',allow_duplicate=True),
            Input({'type': f'{prefix}-expand-panel', 'index': ALL, 'group': MATCH}, 'data'),
        )
        def aggregate_expand(all_panel_expands):
            for expand in reversed(all_panel_expands):
                if expand:
                    return expand
            return []
        @app.callback(
            Output({'type': 'group-collapsed', 'group': MATCH}, 'data',allow_duplicate=True),
            Input({'type': f'{prefix}-collapse-panel', 'index': ALL, 'group': MATCH}, 'data'),
        )
        def aggregate_collapse(all_panel_collapses):
            for collapse in reversed(all_panel_collapses):
                if collapse:
                    return collapse
            return []
                
    @classmethod
    def register_selection_persistence_callback(cls, app, base_prefix):
        prefix = base_prefix or cls.base_prefix
        @app.callback( 
            Output({'type': f'{prefix}-state', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': f'per-trace-customdata', 'index': MATCH, 'group': MATCH}, 'data',allow_duplicate=True),
            [
                Input({'type': f'{prefix}-checklist', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': f'{prefix}-restrict', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': f'{prefix}-expandcollapse', 'index': MATCH, 'group': MATCH}, 'value'),
                Input({'type': f'{prefix}-clustersize', 'index': MATCH, 'group': MATCH}, 'value'),
            ],
            State({'type': f'{prefix}-state', 'index': MATCH, 'group': MATCH}, 'data'),
            prevent_initial_call=True
        )
        def persist_selection_state(checklist, restrict, expandcollapse, clustersize, prev_state):
            print("Preserve selection in selectorpanel base class for ", prefix)
            state = dict(prev_state or {})
            resetstore=no_update
            """  if "highlight_selected" in prev_state and prev_state['highlight_selected']==False and 'highlight' in (checklist or []):
                #reset the selectionstore of this panel
                print("reset")
                resetstore=[] """
            state['highlight_selected'] = 'highlight' in (checklist or [])
            state['restrict_mode'] = restrict
            state['expand_collapse'] = expandcollapse
            state['show_clustersize'] = 'show_clustersize' in (clustersize or [])
            return state, resetstore
