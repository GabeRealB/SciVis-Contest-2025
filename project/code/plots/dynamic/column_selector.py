from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH
import pandas as pd
from utils.cfg import original_dataframe

class ColumnSelectorPanel(Panel):
    def __init__(self, title: str = "Column Selector", id: str = None, width: int = 1,group="default"):
        super().__init__(title=title, id=id, width=width)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            html.Label('Select Columns:'),
            dcc.Dropdown(
                id={'type':'column-selector-dropdown', 'group': self.group},
                options=[],
                value=[],
                multi=True,
                placeholder="Select columns..."
            )
        ], style={})
        return base_layout

@callback(
    Output({'type':'column-selector-dropdown', 'group': MATCH}, 'options'),
    Output({'type':'column-selector-dropdown', 'group': MATCH}, 'value'),
    Input({'type': 'selected-algorithm', 'group': MATCH}, 'data'),
    Input({'type': 'selected-cluster-size', 'group': MATCH}, 'data')  
)
def update_column_selector_options(selected_algorithm, selected_cluster_size):
    print("UPD COLUMN CALL")
    # Ignoriere die Auswahl, nimm immer original_dataframe
    df = original_dataframe
    options = [{'label': col, 'value': col} for col in df.columns]
    values = list(df.columns)
    return options, values 
