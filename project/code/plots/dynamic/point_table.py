from dash import html, dcc
from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Output, Input, State, MATCH, ALL, no_update
from utils.cfg import original_dataframe as df
import dash

class TableViewPanel(Panel):
    panel_type = "tableview"
    def __init__(self, id=None, group='default'):
        super().__init__(title="Table View (Selected Points)", id=id, group=group, width=2)
    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]
        page = (state or {}).get('page', 0)
        show_columns = (state or {}).get('columns', list(df.columns)[:5])  # first 5 columns by default
        content_div.children = html.Div([
            dcc.Store(id={'type': 'tableview-panel-state', 'index': self.id, 'group': self.group}, data={'page': page, 'columns': show_columns}),
            html.Div([
                dcc.Dropdown(
                    id={'type': 'tableview-column-dropdown', 'index': self.id, 'group': self.group},
                    options=[{'label': col, 'value': col} for col in df.columns],
                    value=show_columns,
                    multi=True,
                    placeholder='Select columns to show...',
                    style={'width': '100%', 'marginBottom': '8px'}
                )
            ]),
            html.Div(id={'type': 'tableview-table', 'index': self.id, 'group': self.group},
                     style={'overflowX':'auto', 'maxWidth':'100%'}),
            html.Div([
                html.Button("Back", id={'type': 'tableview-back', 'index': self.id, 'group': self.group}, n_clicks=0, style={'marginRight': '10px'}),
                html.Button("Next", id={'type': 'tableview-next', 'index': self.id, 'group': self.group}, n_clicks=0)
            ], style={'marginTop': '10px'})
        ])
        return base_layout

# ---- DYNAMIC CALLBACK ----
def register_table_callback(app):
    @app.callback(
        [
            Output({'type': 'tableview-panel-state', 'index': MATCH, 'group': MATCH}, 'data'),
            Output({'type': 'tableview-table', 'index': MATCH, 'group': MATCH}, 'children'),
            Output({'type': 'tableview-column-dropdown', 'index': MATCH, 'group': MATCH}, 'value')
        ],
        [
            Input({'type': 'tableview-back', 'index': MATCH, 'group': MATCH}, 'n_clicks'),
            Input({'type': 'tableview-next', 'index': MATCH, 'group': MATCH}, 'n_clicks'),
            Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
            Input({'type': 'selected-features', 'group': MATCH}, 'data'),
            Input({'type': 'tableview-column-dropdown', 'index': MATCH, 'group': MATCH}, 'value')
        ],
        State({'type': 'tableview-panel-state', 'index': MATCH, 'group': MATCH}, 'data'),
        prevent_initial_call=True
    )
    def update_tableview(n_clicks_back, n_clicks_next, selected_indices, selected_features, dropdown_columns, panel_state):
        ctx = dash.callback_context
        trigger = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
        # Get previously stored page and columns
        page = (panel_state or {}).get('page', 0)
        prev_columns = (panel_state or {}).get('columns', list(df.columns)[:5])
        # Use dropdown value if set, else stored, else selected_features, else default
        if dropdown_columns is not None and len(dropdown_columns)>0:
            show_columns = dropdown_columns
        elif selected_features:
            show_columns = selected_features
        elif prev_columns:
            show_columns = prev_columns
        else:
            show_columns = list(df.columns)[:6]
        # Paging logic
        if 'back' in (trigger or ''):
            page = max(0, page-1)
        elif 'next' in (trigger or ''): 
            page += 1
        # Reset page to 0 if new selection/cols
        elif 'selected-datapoint-indices' in (trigger or '') or 'selected-features' in (trigger or '') or (dropdown_columns is not None and dropdown_columns!=prev_columns):
            page = 0
        # Gather indices
        if not selected_indices or not isinstance(selected_indices, list) or len(selected_indices)==0:
            return {'page': 0, 'columns': show_columns}, html.Div("No points selected."), show_columns
        # Subset paging
        start = page * 10
        end = start + 10
        subset_indices = selected_indices[start:end]
        if not subset_indices and page>0:
            page = page - 1
            start = page * 10
            end = start + 10
            subset_indices = selected_indices[start:end]
        if not subset_indices:
            return {'page': page, 'columns': show_columns}, html.Div("No more points."), show_columns
        # Subset DataFrame for display
        show_df = df.loc[subset_indices, show_columns]
        # Table
        table = html.Div([
            html.Table([
                html.Thead(
                    html.Tr([html.Th(col) for col in show_df.columns])
                ),
                html.Tbody([
                    html.Tr([html.Td(show_df.iloc[i,j]) for j in range(len(show_df.columns))])
                    for i in range(len(show_df))
                ])
            ], style={'minWidth':'600px'})
        ], style={'overflowX':'auto', 'width':'100%'})
        nav = html.Div(
            f"Showing points {start+1}-{start+len(show_df)} of {len(selected_indices)} | Page {page+1}",
            style={'marginTop': '10px', 'fontSize': '1em'}
        )
        return {'page': page, 'columns': show_columns}, html.Div([table, nav]), show_columns