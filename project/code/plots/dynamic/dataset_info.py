#dataset info.py
from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
import pandas as pd
import uuid
import os
from utils.cfg import data,original_dataframe

class DatasetInfoPanel(Panel):
    def __init__(self, title="Dataset Info", id=None, width=1, group="default"):
        super().__init__(title=title, id=id, width=width, group=group)
        print('DatasetInfoPanel', self.id, self.group)

    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            html.Div([
                html.Div([
                    html.Div([
                        html.Div(id={'type': 'n-rows', 'index': self.id, 'group': self.group}, style={'fontSize': '5em', 'fontWeight': 'bold', 'textAlign': 'center'}),
                        html.Div("Rows", style={'fontSize': '1em', 'color': '#7A7A7A', 'textAlign': 'center'})
                    ], style={'display': 'flex', 'flexDirection': 'column', 'alignItems': 'center', 'marginRight': '40px'}),
                    html.Div([
                        html.Div(id={'type': 'n-cols', 'index': self.id, 'group': self.group}, style={'fontSize': '5em', 'fontWeight': 'bold', 'textAlign': 'center'}),
                        html.Div("Columns", style={'fontSize': '1em', 'color': '#7A7A7A', 'textAlign': 'center'})
                    ], style={'display': 'flex', 'flexDirection': 'column', 'alignItems': 'center'})
                ], style={'display': 'flex', 'flexDirection': 'row', 'justifyContent': 'center', 'alignItems': 'center', 'marginBottom': '20px'})
            ]),
        ], id={'type': 'panel-content', 'index': self.id}, style={
            'width': '100%',
            'minWidth': '0',
            'display': 'flex',
            'flexDirection': 'column',
            'justifyContent': 'center',
            'alignItems': 'center',
            'height': '100%',
            'minHeight': '200px',
        })
        return base_layout
def register_callbacks_dataset_info(app):
    # Callback to dynamically display row/column count
    @app.callback(
        Output({'type': 'n-rows', 'index': MATCH, 'group': MATCH}, 'children'),
        Output({'type': 'n-cols', 'index': MATCH, 'group': MATCH}, 'children'),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({'type': 'current-columns', 'group': MATCH}, 'data')
    )
    def update_info_panel(indices, selected_columns):
        print("dsinfo called with ", repr(indices))
        if not indices:
            return "-", "-"
        else:
            df = original_dataframe.iloc[indices]
        if selected_columns:
            df = df[[col for col in selected_columns if col in df.columns]]
        return str(df.shape[0]), str(df.shape[1])
