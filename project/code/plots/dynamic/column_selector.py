from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
import pandas as pd
from utils.cfg import original_dataframe
from utils.utils import get_categories

class ColumnSelectorPanel(Panel):
    panel_type='column'
    def __init__(self, title: str = "Column Selector", id: str = None, width: int = 1,group="default"):
        super().__init__(title=title, width=width)

    def get_layout(self,state=None):
        print("DIETER", state)
        category_selection = state.get('category', 'All')
        column_selection = state.get('columns', list(original_dataframe.columns))
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        categories = get_categories(original_dataframe)
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-column', 'index': self.id, 'group': self.group}),
            html.Div([
                html.Div([
                    html.Label('Select Category'),
                    dcc.Dropdown(
                        id={'type': 'column-category-dropdown', 'group': self.group},
                        options=[{'label': 'All', 'value': 'All'}] + [{'label': cat, 'value': cat} for cat in categories],
                        value=category_selection,
                        placeholder="Select category...",
                        clearable=False
                    )
                ], style={'flex': 1, 'marginRight': '20px'}),
                html.Div([
                    html.Label('Select Columns'),
                    dcc.Dropdown(
                        id={'type':'column-selector-dropdown', 'group': self.group},
                        options=[{'label': col, 'value': col} for col in original_dataframe.columns],
                        value=column_selection,
                        multi=True,
                        placeholder="Select columns..."
                    )
                ], style={'flex': 1})
            ], style={'display': 'flex', 'alignItems': 'center', 'gap': '20px', 'width': '100%'}),
            html.Div([
                dcc.Checklist(
                    id={'type': 'expand-cluster-checkbox', 'group': self.group},
                    options=[{'label': 'Expand cluster points', 'value': 'expand'}],
                    value=[],
                    style={'marginTop': '15px'}
                )
            ])
        ])
        return base_layout

@callback(
    Output({'type': 'column-selector-dropdown', 'group': MATCH}, 'value'),
    Input({'type': 'column-category-dropdown', 'group': MATCH}, 'value'),
    prevent_initial_call=True
)
def set_columns_by_category(selected_category):
    if not selected_category:
        return no_update
    if selected_category == 'All':
        return list(original_dataframe.columns)
    categories = get_categories(original_dataframe)
    return categories[selected_category]

@callback(
    Output({'type': 'current-columns', 'group': MATCH}, 'data'),
    Input({'type': 'column-selector-dropdown', 'group': MATCH}, 'value'),
    prevent_initial_call=True
)
def update_current_collumns(columns):
    return columns