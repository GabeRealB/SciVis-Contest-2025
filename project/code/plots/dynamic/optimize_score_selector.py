

from dash import html, dcc, callback, Input, Output, State, MATCH, ALL, no_update
import dash
import numpy as np
import uuid
import plotly.graph_objs as go 
from plots.dynamic.framework import SelectableOptionsPanel  
from utils.cfg import original_dataframe

class IntervalScorePanel(SelectableOptionsPanel):
    panel_type = "intervalscore"
    base_prefix="intervalscore-SOP"
    def __init__(self, id=None, group='default'):
        super().__init__(title="Interval Score Explorer", id=id, group=group, width=2)

    def get_content(self, state=None):
        shown_indices = state.get("current_indices", list(range(len(original_dataframe))))
        print("Restoring intervalscore panel state:",  state.keys if state  is not None else None)
        all_attrs = [
            c for c in original_dataframe.columns
            if c not in {"index", "id"} and np.issubdtype(original_dataframe[c].dtype, np.number)
        ]
        selected = state.get('score_attrs', []) if state else []
        intervals = state.get('interval_settings', {}) if state else {}
        return html.Div([
            dcc.Dropdown(
                id={'type':'intervalscore-attr-dropdown', 'index':self.id, 'group':self.group},
                options=[{'label':a, 'value':a} for a in all_attrs],
                value=selected,
                multi=True,
                placeholder="Select attributes to score",
                style={'minWidth':'180px'}
            ),
            html.Div(id={'type':'intervalscore-controls', 'index':self.id, 'group':self.group}),
            html.Button("Plot", id={'type':'intervalscore-plot-btn','index':self.id,'group':self.group}, n_clicks=0),
            dcc.Graph(id={'type':f'{self.base_prefix}-plot','index':self.id,'group':self.group}, style={'height':'380px'}),
            dcc.Store(id={'type':'intervalscore-localstore','index':self.id,'group':self.group},
                    data={'score_attrs':selected, 'interval_settings':intervals}),
            dcc.Store(
            id={
                'type': 'panel-state-intervalscore',
                'index': self.id,
                'group': self.group,
            },
            data=state or {},   
            storage_type="memory"  # or "local"/"session" if browser persistence
        ),
        self.shown_indices_store(shown_indices,self.base_prefix),
            html.Pre(id={'type':'intervalscore-debug','index':self.id,'group':self.group},
                    style={'fontSize':'0.85em', 'marginTop':'12px', 'color':'#4B5F9A', 'maxHeight':'90px', 'overflow':'auto'})
        ])

# Registration for app/callbacks ----------------

def register_intervalscorepanel_callbacks(app):
    base_prefix="intervalscore-SOP"

    @app.callback(
        Output({'type':'intervalscore-controls','index':MATCH,'group':MATCH}, 'children'),
        Input({'type':'intervalscore-attr-dropdown','index':MATCH,'group':MATCH},'value'),
        Input({'type':'intervalscore-localstore','index':MATCH,'group':MATCH}, 'data'),
        State({'type':'intervalscore-controls','index':MATCH,'group':MATCH}, 'id'),
    )
    def render_controls(selected, store, cid):
        # group, panel_id etc
        group = cid['group']
        selected = selected or []
        intervals = (store or {}).get('interval_settings', {})
        controls = []
        for attr in selected:
            colmin = float(original_dataframe[attr].min())
            colmax = float(original_dataframe[attr].max())
            current = intervals.get(attr, {'min': '', 'max': ''})
            controls.append(
                html.Div([
                    html.B(attr), html.Br(),
                    html.Span(f"min: {colmin:.4f} | max: {colmax:.4f}"), html.Br(),
                    dcc.Input(
                        id={'type':'intervalscore-min','index':attr,'group':group},
                        placeholder='-', value=current.get('min',''),
                        type='number', style={'width':'70px'}
                    ),
                    dcc.Input(
                        id={'type':'intervalscore-max','index':attr,'group':group},
                        placeholder='+', value=current.get('max',''),
                        type='number', style={'width':'70px'}
                    ), 
                    html.Br()
                ], style={'marginBottom':'10px','borderBottom':'1px solid #eee'})
            )
        return controls

    @app.callback(
        Output({'type':'intervalscore-localstore','index':MATCH,'group':MATCH}, 'data'),
        [
            Input({'type':'intervalscore-attr-dropdown','index':MATCH,'group':MATCH},'value'),
            Input({'type':'intervalscore-min','index':ALL,'group':MATCH},'value'),
            Input({'type':'intervalscore-max','index':ALL,'group':MATCH},'value'),
        ],
        State({'type':'intervalscore-localstore','index':MATCH,'group':MATCH},'data'),
        prevent_initial_call=True
    )
    def update_intervals_and_attrs(selected, mins, maxs, store):
        store = dict(store or {})
        selected = selected or []
        intervals = dict(store.get('interval_settings', {}))

        ctx = dash.callback_context
        triggered = ctx.triggered
        ctxid = ctx.triggered_id

        intervals_new = {}

        # Attribute selection event (dropdown changed):
        if ctxid is not None and ctxid.get('type') == 'intervalscore-attr-dropdown':
            # preserve old for present, new blank for new
            for i, attr in enumerate(selected):
                if attr in intervals and i < len(mins) and i < len(maxs):
                    # Preserve input values if existed already
                    intervals_new[attr] = {
                        'min': mins[i],
                        'max': maxs[i]
                    }
                else:
                    intervals_new[attr] = {'min':'', 'max':''}
        # Input field edited
        elif ctxid is not None and ctxid.get('type') in ('intervalscore-min', 'intervalscore-max'):
            for i, attr in enumerate(selected):
                intervals_new[attr] = {
                    'min': mins[i] if i < len(mins) else intervals.get(attr, {}).get('min', ''),
                    'max': maxs[i] if i < len(maxs) else intervals.get(attr, {}).get('max', '')
                }
        # Fallback: preserve everything
        else:
            for i, attr in enumerate(selected):
                intervals_new[attr] = intervals.get(attr, {'min':'','max':''})

        store['interval_settings'] = intervals_new
        store['score_attrs'] = selected
        return store

    @app.callback(
        Output({'type':'panel-state-intervalscore', 'index':MATCH, 'group':MATCH}, 'data'),
        Input({'type':'intervalscore-attr-dropdown', 'index':MATCH, 'group':MATCH}, 'value'),
        Input({'type':'intervalscore-min', 'index':ALL, 'group':MATCH}, 'value'),
        Input({'type':'intervalscore-max', 'index':ALL, 'group':MATCH}, 'value'),
        Input({'type':'intervalscore-plot-btn', 'index':MATCH, 'group':MATCH}, 'n_clicks'),
        prevent_initial_call=True
    )
    def persist_intervalscore_state(attrs, mins, maxs, n_plot):
        intervals = {}
        for i, attr in enumerate(attrs or []):
            intervals[attr] = {
                'min': mins[i] if i < len(mins) else '',
                'max': maxs[i] if i < len(maxs) else ''
            }
        print("saving", {
            'score_attrs': attrs,
            'interval_settings': intervals
        })
        return {
            'score_attrs': attrs,
            'interval_settings': intervals
        }
    @app.callback(
        Output({'type':f'{base_prefix}-plot','index':MATCH,'group':MATCH},'figure'),
        Output({'type':f'{base_prefix}-shown-indices','index':MATCH,'group':MATCH},'data'),
        [
            Input({'type':'intervalscore-plot-btn','index':MATCH,'group':MATCH},'n_clicks'),
            Input({'type':'intervalscore-attr-dropdown', 'index':MATCH, 'group':MATCH}, 'value'),
            Input({'type':'intervalscore-min','index':ALL,'group':MATCH},'value'),
            Input({'type':'intervalscore-max','index':ALL,'group':MATCH},'value'),
            Input({'type': 'current-indices', 'group': MATCH}, 'data'),   # <--- NEW
            Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
            Input({'type': f'{base_prefix}-state', 'index': MATCH, 'group': MATCH}, 'data'),
            Input({'type': f'{base_prefix}-checklist', 'index': MATCH, 'group': MATCH}, 'value')
        ],
        State({'type':'intervalscore-localstore','index':MATCH,'group':MATCH},'data'),
        prevent_initial_call=True
    )
    def plot_scored_points(
        n_clicks, selected, mins, maxs, current_indices,
        highlight_indices, panel_state, checklist, 
        store
    ):
        if not selected:
            return go.Figure(), []

        # --- Filter to only the displayed indices ---
        if current_indices is not None and len(current_indices) > 0:
            df = original_dataframe.loc[current_indices]
        else:
            df = original_dataframe

        N = df.shape[0]
        K = len(selected)
        score_matrix = np.ones((N, K))
        for j, attr in enumerate(selected):
            if attr not in df.columns:
                continue
            col = df[attr].astype(float).values
            colmin, colmax = col.min(), col.max()
            try:
                minstr = mins[j] if mins and len(mins) > j else ''
                imin = float(minstr) if minstr not in ('',None) else -np.inf
            except Exception:
                imin = -np.inf
            try:
                maxstr = maxs[j] if maxs and len(maxs) > j else ''
                imax = float(maxstr) if maxstr not in ('',None) else np.inf
            except Exception:
                imax = np.inf
            for i in range(N):
                if imin <= col[i] <= imax:
                    score_matrix[i,j] = 1
                elif col[i] < imin and np.isfinite(imin):
                    score_matrix[i,j] = max(0, 1 - abs((col[i] - imin)/(imin - colmin + 1e-8)))
                elif col[i] > imax and np.isfinite(imax):
                    score_matrix[i,j] = max(0, 1 - abs((col[i] - imax)/(colmax - imax + 1e-8)))
                else:
                    score_matrix[i,j]=0
        xvals = score_matrix.mean(axis=1)
        yvals = np.abs(score_matrix - xvals[:,None]).mean(axis=1)
        shown_indices_actual = df.index.tolist()  # Now reflects the filtered/ordered subset

        # --- HIGHLIGHTING LOGIC ---
        highlight_on = checklist and 'highlight' in checklist
        highlight_color = 'red'
        nonhigh_color = 'rgba(0,0,0,0)'

        marker_kwargs = dict(
            size=7,
            color=xvals,
            colorscale='RdYlGn',
            cmin=0,
            cmax=1,
            colorbar={'title':'Score'},
            line=dict(width=0)
        )

        if highlight_indices and highlight_on:
            highlight_mask = np.isin(shown_indices_actual, highlight_indices)
            marker_kwargs['line'] = dict(
                width=np.where(highlight_mask, 2, 0),
                color=np.where(highlight_mask, highlight_color, nonhigh_color)
            )
        else:
            marker_kwargs['line'] = dict(width=0)

        fig = go.Figure(go.Scattergl(
            x = xvals,
            y = yvals,
            mode = 'markers',
            marker = marker_kwargs
        ))
        fig.update_layout(
            xaxis_title="Average Score (0-1)",
            yaxis_title="Heterogeneity (avg abs diff)",
            title="Interval-Scored Data",
            margin=dict(l=40, r=30, t=50, b=30)
        )

        return fig, shown_indices_actual
    """ @callback(
        Output({'type':f'{base_prefix}-plot','index':MATCH,'group':MATCH},'figure'),
        Output({'type':f'{base_prefix}-shown-indices','index':MATCH,'group':MATCH},'data'),
        [
            Input({'type':'intervalscore-plot-btn','index':MATCH,'group':MATCH},'n_clicks'),
            Input({'type':'intervalscore-attr-dropdown', 'index':MATCH, 'group':MATCH}, 'value'),
            Input({'type':'intervalscore-min','index':ALL,'group':MATCH},'value'),
            Input({'type':'intervalscore-max','index':ALL,'group':MATCH},'value'),
            Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
            Input({'type': f'{base_prefix}-state', 'index': MATCH, 'group': MATCH}, 'data'),
            
            Input({'type': f'{base_prefix}-checklist', 'index': MATCH, 'group': MATCH}, 'value')
        ],
        State({'type':'intervalscore-localstore','index':MATCH,'group':MATCH},'data'),
        prevent_initial_call=True
    )
    def plot_scored_points(n_clicks, selected, mins, maxs, highlight_indices, panel_state,highlight_on_set, store):
        highlight_on = panel_state and panel_state.get('highlight_selected', False) and highlight_on_set
        dbg = []
        if not selected:
            dbg.append("No attributes selected")
            return go.Figure(), "\n".join(dbg)
        df = original_dataframe
        N = df.shape[0]
        K = len(selected)
        score_matrix = np.ones((N, K))
        for j, attr in enumerate(selected):
            if attr not in df.columns:
                dbg.append(f"Warning: {attr} not in dataframe!")
                continue
            col = df[attr].astype(float).values
            colmin, colmax = col.min(), col.max()
            # Use direct input if present, else fallback to store
            try:
                minstr = mins[j] if mins and len(mins) > j else ''
                imin = float(minstr) if minstr not in ('',None) else -np.inf
            except Exception:
                imin = -np.inf
            try:
                maxstr = maxs[j] if maxs and len(maxs) > j else ''
                imax = float(maxstr) if maxstr not in ('',None) else np.inf
            except Exception:
                imax = np.inf
            dbg.append(f"{attr}: interval [{imin}, {imax}], data=[{colmin}, {colmax}]")
            for i in range(N):
                if imin <= col[i] <= imax:
                    score_matrix[i,j] = 1
                elif col[i] < imin and np.isfinite(imin):
                    score_matrix[i,j] = max(0, 1 - abs((col[i] - imin)/(imin - colmin + 1e-8)))
                elif col[i] > imax and np.isfinite(imax):
                    score_matrix[i,j] = max(0, 1 - abs((col[i] - imax)/(colmax - imax + 1e-8)))
                else:
                    score_matrix[i,j]=0
        xvals = score_matrix.mean(axis=1)
        yvals = np.abs(score_matrix - xvals[:,None]).mean(axis=1)
        N2show = min(8,len(xvals))
        dbg.append(f"xvals: {xvals[:N2show]}")
        dbg.append(f"yvals: {yvals[:N2show]}") 
        return (
            go.Figure(go.Scattergl(
                x = xvals,
                y = yvals,
                mode = 'markers',
                marker = dict(
                    size=7,
                    color=xvals,
                    colorscale='RdYlGn',
                    cmin=0,
                    cmax=1,
                    colorbar={'title':'Score'}
                ),
            )).update_layout(
                xaxis_title="Average Score (0-1)",
                        yaxis_title="Heterogenity (avg abs diff)",
                        title="Interval-Scored Data"
            ),""
            #"\n".join(dbg)
        ) """