import dash
from dash import html, dcc, Input, Output, State, ALL, MATCH, ctx, no_update
import pandas as pd
import numpy as np
import plotly.express as px
import uuid

# --- Sample data/config ---
df = pd.DataFrame({
    'pop_lvl_0': np.random.choice(['0','1','2'], 500),
    'pop_lvl_1': np.random.choice(['0','1','2','3'], 500),
    'pop_lvl_2': np.random.choice(['0','1','2'], 500),
    'YS(MPa)': np.random.normal(200, 20, 500),
    'Density(g/cm3)': np.random.normal(2.7, 0.1, 500),
    'Z1': np.random.randn(500),
    'Z2': np.random.randn(500),
})
cluster_levels = [col for col in df.columns if col.startswith('pop_lvl_')]
attributes = ['YS(MPa)', 'Density(g/cm3)']
GROUPS = ['A', 'B', 'C']
GROUP_COLORS = {'A': '#eaf6fb', 'B': '#ffe7e7', 'C': '#ecffd3'}
GROUP_BORDER = {'A': '#32afed', 'B': '#ee5151', 'C': '#7fbb00'}

### -- PANEL CLASSES --

class Panel:
    registry = {}

    def __init_subclass__(cls, **kwargs):
        if hasattr(cls, 'panel_type'):
            Panel.registry[cls.panel_type] = cls

    def __init__(self, id, group):
        self.id = id
        self.group = group

    @classmethod
    def make(cls, kind, id, group):
        return Panel.registry[kind](id, group)

    def render(self):
        raise NotImplementedError()

class InputPanel(Panel):
    panel_type = 'input'
    def render(self):
        bg = GROUP_COLORS.get(self.group, '#f8f8f8')
        border = GROUP_BORDER.get(self.group, '#cccccc')
        return html.Div([
            html.Strong(f"Input Panel — Group {self.group}"),
            html.Div([
                html.Label("Cluster Level"),
                dcc.Dropdown(
                    id={'type': 'input-cluster-dropdown', 'id': self.id, 'group': self.group, 'paneltype': 'input'},
                    options=[{'label': k, 'value': k} for k in cluster_levels],
                    value=cluster_levels[0],
                    style={'width': '180px', 'display': 'inline-block'}
                ),
                html.Label("Color", style={'marginLeft': '22px'}),
                dcc.Dropdown(
                    id={'type': 'input-attr-dropdown', 'id': self.id, 'group': self.group, 'paneltype': 'input'},
                    options=[{'label': a, 'value': a} for a in attributes],
                    value=attributes[0],
                    style={'width': '150px', 'display': 'inline-block', 'marginLeft': '5px'}
                ),
            ], style={'marginTop': '5px', 'marginBottom': '5px'}),
            html.Button("Remove", id={'type': 'remove-panel', 'id': self.id, 'paneltype': 'input'},
                        n_clicks=0, style={'marginTop': '5px'}),
        ], style={
            'border': f'3px solid {border}',
            'borderRadius': '8px',
            'margin': '7px 0', 'padding': '16px 20px',
            'backgroundColor': bg,
            'width': '100%',
            'boxSizing': 'border-box'
        }, key=self.id)

class OutputPanel(Panel):
    panel_type = 'output'
    def render(self):
        bg = GROUP_COLORS.get(self.group, '#f8f8f8')
        border = GROUP_BORDER.get(self.group, '#cccccc')
        return html.Div([
            html.Strong(f"Output Panel — Group {self.group}"),
            dcc.Graph(id={'type': 'output-graph', 'id': self.id, 'group': self.group, 'paneltype': 'output'},
                      style={'height': '350px', 'width': '100%'}),
            html.Button("Remove", id={'type': 'remove-panel', 'id': self.id, 'paneltype': 'output'},
                        n_clicks=0, style={'marginTop': '5px'})
        ], style={
            'border': f'3px solid {border}',
            'borderRadius': '8px',
            'margin': '7px 0', 'padding': '16px 20px',
            'backgroundColor': bg,
            'width': '100%',
            'boxSizing': 'border-box'
        }, key=self.id)

class HelloPanel(Panel):
    panel_type = 'hello'
    def render(self):
        bg = GROUP_COLORS.get(self.group, '#f8f8f8')
        return html.Div([
            html.H4(f"Custom Panel! (Group {self.group})", style={'margin': 0}),
            html.Button("Remove", id={'type': 'remove-panel', 'id': self.id, 'paneltype': 'hello'}, n_clicks=0)
        ], style={
            'border': '3px solid #888', 'borderRadius': '8px',
            'margin': '7px 0', 'padding': '20px 23px',
            'backgroundColor': bg, 'width': '100%', 'boxSizing': 'border-box'
        }, key=self.id)

# --- Initial panels ---
init_panels = [
    {'id': str(uuid.uuid4()), 'type': 'input', 'group': 'A'},
    {'id': str(uuid.uuid4()), 'type': 'output', 'group': 'A'},
]

app = dash.Dash(__name__)
app.layout = html.Div([
    html.H2("Dynamic, Extensible Panel List Dashboard Prototype"),
    dcc.Store(id='panel-store', data=init_panels),
    html.Div([
        dcc.Dropdown(
            id='panel-type',
            options=[
                {'label': 'Input Panel', 'value': 'input'},
                {'label': 'Output Panel', 'value': 'output'},
                {'label': 'Hello Custom Panel', 'value': 'hello'}
            ],
            placeholder="Panel Type", style={'width': '200px', 'display': 'inline-block'}
        ),
        dcc.Dropdown(
            id='panel-group',
            options=[{'label': grp, 'value': grp} for grp in GROUPS],
            placeholder="Group", style={'width': '100px', 'display': 'inline-block', 'marginLeft': '12px'}
        ),
        html.Button("+ Add Panel", id='add-panel-btn', n_clicks=0, style={'marginLeft': '20px'})
    ], style={'marginBottom': '16px'}),
    html.Hr(),
    html.Div(id='dynamic-panels', style={'width': '98%', 'margin': 'auto'}),
], style={'marginTop': 40, 'marginLeft': 'auto', 'marginRight': 'auto', 'width': '99vw'})

# ---- ADD PANEL ----
@app.callback(
    Output('panel-store', 'data', allow_duplicate=True),
    Input('add-panel-btn', 'n_clicks'),
    State('panel-type', 'value'),
    State('panel-group', 'value'),
    State('panel-store', 'data'),
    prevent_initial_call=True
)
def add_panel(nclick, panel_type, group, data):
    data = list(data) if data else []
    if not (panel_type and group):
        return no_update
    new_id = str(uuid.uuid4())
    return data + [{'id': new_id, 'type': panel_type, 'group': group}]

# ---- REMOVE PANEL ----
@app.callback(
    Output('panel-store', 'data', allow_duplicate=True),
    Input({'type': 'remove-panel', 'id': ALL, 'paneltype': ALL}, 'n_clicks'),
    State('panel-store', 'data'),
    prevent_initial_call=True
)
def rm_panel(nclicks, panels):
    if not panels:
        return no_update
    triggered = ctx.triggered_id
    if not triggered or not isinstance(triggered, dict) or 'id' not in triggered:
        return no_update
    target_id = triggered['id']
    target_type = triggered.get('paneltype')
    return [p for p in panels if not (p['id'] == target_id and p['type'] == target_type)]

# ---- RENDER ALL PANELS (NO PANEL REPLACEMENT) ----
@app.callback(
    Output('dynamic-panels', 'children'),
    Input('panel-store', 'data')
)
def make_panels(paneldata):
    if not paneldata:
        return []
    children = []
    for pconf in paneldata:
        pclass = Panel.registry.get(pconf['type'])
        if not pclass:
            continue
        # Use unique key to force React to treat as new/removal, not swap
        children.append(pclass(pconf['id'], pconf['group']).render())
    return children

# ---- SYNC OUTPUTS WITH INPUTS BY GROUP ----
# Each output panel listens to all inputs (ALL), but matches to its own output-graph id (MATCH)
@app.callback(
    Output({'type': 'output-graph', 'id': MATCH, 'group': MATCH, 'paneltype': 'output'}, 'figure'),
    Input({'type': 'input-cluster-dropdown', 'id': ALL, 'group': ALL, 'paneltype': 'input'}, 'value'),
    Input({'type': 'input-attr-dropdown', 'id': ALL, 'group': ALL, 'paneltype': 'input'}, 'value'),
    State({'type': 'input-cluster-dropdown', 'id': ALL, 'group': ALL, 'paneltype': 'input'}, 'id'),
    State({'type': 'input-attr-dropdown', 'id': ALL, 'group': ALL, 'paneltype': 'input'}, 'id'),
    State({'type': 'output-graph', 'id': MATCH, 'group': MATCH, 'paneltype': 'output'}, 'id')
)
def update_grouped_plot(all_clusters, all_attrs, all_cluster_ids, all_attr_ids, this_output_id):
    group = this_output_id['group']
    # Find all input indices with matching group
    group_input_indices = [i for i, cid in enumerate(all_cluster_ids) if cid['group'] == group]
    if not group_input_indices:
        return px.scatter(title="No input panels in this group")
    # Use the latest (last in order) input for this group
    idx = group_input_ind34ices[-1]
    cluster = all_clusters[idx]
    attr = all_attrs[idx]
    fig = px.scatter(df, x='Z1', y='Z2', color=attr,
                     title=f'Scatter: {attr} at {cluster}')
    return fig

if __name__ == "__main__":
    app.run(debug=True,port=8051)