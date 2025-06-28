from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH
import pandas as pd
import uuid
import os
from utils.cfg import data,original_dataframe

class DatasetInfoPanel(Panel):
    def __init__(self, title: str = "Dataset Info", id: str = None, width: int = 1):
        super().__init__(title=title, id=id, width=width)

    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = html.Div([
            html.P(id={'type': 'n-rows', 'index': self.id}),
            html.P(id={'type': 'n-cols', 'index': self.id}),
            html.Div([
                html.Button("Show sample", id={'type': 'show-sample-btn', 'index': self.id}, n_clicks=0, style={'marginRight': '10px'}),
                html.Button("Show bounds", id={'type': 'show-bounds-btn', 'index': self.id}, n_clicks=0)
            ], style={'marginTop': '10px'}),
            html.Div(id={'type': 'sample-modal', 'index': self.id}, style={'display': 'none'}),
            html.Div(id={'type': 'bounds-modal', 'index': self.id}, style={'display': 'none'})
        ], id={'type': 'panel-content', 'index': self.id}, style={
            'width': '100%',
            'minWidth': '0'
        })
        return base_layout

# Callback, um Zeilen-/Spaltenanzahl dynamisch anzuzeigen
@callback(
    Output({'type': 'n-rows', 'index': MATCH}, 'children'),
    Output({'type': 'n-cols', 'index': MATCH}, 'children'),
    Input('current-indices', 'data'),
    Input('current-columns', 'data')
)
def update_info_panel(indices, selected_columns):
    if not indices:
        return "Rows: -", "Columns: -"
    df = original_dataframe.iloc[indices]
    if selected_columns:
        df = df[[col for col in selected_columns if col in df.columns]]
    return f"Rows: {df.shape[0]}", f"Columns: {df.shape[1]}"
		
		