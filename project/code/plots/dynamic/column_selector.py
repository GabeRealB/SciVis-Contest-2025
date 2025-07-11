from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH
import pandas as pd
from utils.cfg import original_dataframe

class ColumnSelectorPanel(Panel):
    panel_type='column'
    def __init__(self, title: str = "Column Selector", id: str = None, width: int = 1,group="default"):
        super().__init__(title=title, width=width)

    def get_layout(self,state=None):
        print("DIETER", state)
        column_selection = state.get('columns', list(original_dataframe.columns))
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-column', 'index': self.id, 'group': self.group}),
            html.Label('Select Columns:'),
            dcc.Dropdown(
                id={'type':'column-selector-dropdown', 'group': self.group},
                options=[{'label': col, 'value': col} for col in original_dataframe.columns],
                value=column_selection,
                multi=True,
                placeholder="Select columns..."
            ),
            html.Button(
                'Apply',
                id={'type': 'column-selector-apply', 'group': self.group},
                n_clicks=0,
                className='primary-button',
                style={
                    'marginTop': '10px',
                    'float': 'right'
                }
            )
        ], style={})
        return base_layout

@callback(
    Output({'type': 'current-columns', 'group': MATCH}, 'data'),
    Input({'type': 'column-selector-apply', 'group': MATCH}, 'n_clicks'),
    State({'type': 'column-selector-dropdown', 'group': MATCH}, 'value'),
    prevent_initial_call=True
)
def update_current_collumns(n_clicks, columns):
    return columns