from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH
import pandas as pd
import uuid
import os
from utils.cfg import data,original_dataframe

class DatasetInfoPanel(Panel):
    def __init__(self, title="Dataset Info", id=None, width=1, group="default"):
        super().__init__(title=title, id=id, width=width, group=group)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Get the content div
        content_div.children = html.Div([
            html.P(id={'type': 'n-rows', 'index': self.id, 'group': self.group}),
            html.P(id={'type': 'n-cols', 'index': self.id, 'group': self.group}),
            html.Div([
                html.Button("Show sample", id={'type': 'show-sample-btn', 'index': self.id, 'group': self.group}, n_clicks=0, style={'marginRight': '10px'}),
                html.Button("Show bounds", id={'type': 'show-bounds-btn', 'index': self.id, 'group': self.group}, n_clicks=0)
            ], style={'marginTop': '10px'}),
            html.Div(id={'type': 'sample-modal', 'index': self.id, 'group': self.group}, style={'display': 'none'}),
            html.Div(id={'type': 'bounds-modal', 'index': self.id, 'group': self.group}, style={'display': 'none'}),
            html.P('Datapoint Selection: None', id={'type': 'info-datapoint-selection', 'index': self.id, 'group': self.group})
        ], id={'type': 'panel-content', 'index': self.id}, style={
            'width': '100%',
            'minWidth': '0'
        })
        return base_layout

# Callback, um Zeilen-/Spaltenanzahl dynamisch anzuzeigen
@callback(
    Output({'type': 'n-rows', 'index': MATCH, 'group': MATCH}, 'children'),
    Output({'type': 'n-cols', 'index': MATCH, 'group': MATCH}, 'children'),
    Output({'type': 'info-datapoint-selection', 'index': MATCH, 'group': MATCH}, 'children'),
    Input({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({'type': 'selected-datapoint-indices', 'group': MATCH}, 'data'),
    Input({'type': 'current-columns', 'group': MATCH}, 'data')
)
def update_info_panel(indices, selected_indices, selected_columns):
    #print("dataset info update")
    selection_info = f"Datapoint Selection: {selected_indices}"
    if not indices:
        return "Rows: -", "Columns: -", selection_info
    df = original_dataframe.iloc[indices]
    if selected_columns:
        df = df[[col for col in selected_columns if col in df.columns]]
    return f"Rows: {df.shape[0]}", f"Columns: {df.shape[1]}", selection_info
		
