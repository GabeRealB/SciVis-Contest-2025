from plots.dynamic.framework import Panel
from dash import html, dcc, Input, Output, State, MATCH
import plotly.express as px
import numpy as np
import pandas as pd
from utils.cfg import original_dataframe, mi_matrix 
class SensitivityHeatmapPanel(Panel):
    panel_type = "mutual_info"
    def __init__(self, id=None, state=None):
        super().__init__(title="Mutual Info Matrix", id=id, width=2, state=state)
        self.mi_matrix = mi_matrix 

    def get_layout(self, state=None):
        state = state or {}
        options = [{"label": c, "value": c} for c in self.mi_matrix.columns]
        selected_cols = state.get("selected_cols", list(self.mi_matrix.columns)[:min(25, len(self.mi_matrix.columns))])
        # Allow for any default selection
        return html.Div([
            html.Div([
                html.Div("MI between features", style={"fontWeight": "bold"}),
                dcc.Dropdown(
                    id={'type': 'mi-attr-select', 'index': self.id, 'group': self.group},
                    options=options,
                    value=selected_cols,
                    multi=True,
                    style={"minWidth": "300px", "marginBottom": "20px"},
                ),
            ]),
            dcc.Graph(id={'type': 'mi-heatmap', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'panel-state-mutual_info', 'index': self.id, 'group': self.group}, data=state)
        ],
            style={"maxWidth": "1100px", "margin": "0 auto"}
        )

def register_callbacks_sensitivity_heatmap_panel(app):
    @app.callback(
        Output({'type': 'panel-state-mutual_info', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({'type': 'mi-attr-select', 'index': MATCH, 'group': MATCH}, 'value'),
        State({'type': 'panel-state-mutual_info', 'index': MATCH, 'group': MATCH}, 'data'),
    )
    def persist_panel_state(selected_cols, prev_state):
        state = dict(prev_state or {})
        state['selected_cols'] = selected_cols
        return state

    @app.callback(
        Output({'type': 'mi-heatmap', 'index': MATCH, 'group': MATCH}, 'figure'),
        Input({'type': 'mi-attr-select', 'index': MATCH, 'group': MATCH}, 'value'),
    )
    def update_heatmap(selected_cols):
        # Defensive fallback
        if not selected_cols or len(selected_cols) < 2:
            return {}
        submat = mi_matrix.loc[selected_cols, selected_cols]
        # For big matrices, clean up, set diagonal to zero/nan if needed
        mat_np = submat.to_numpy()
        np.fill_diagonal(mat_np, np.nan)  # Optional: visually mask the diagonal

        fig = px.imshow(
            mat_np,
            x=selected_cols, y=selected_cols,
            color_continuous_scale="viridis",
            aspect="auto",
            labels={'x':"Feature", 'y':"Feature", 'color':"Mutual Info"},
        )
        fig.update_layout(margin=dict(l=30,r=30,t=30,b=30), height=800)
        return fig
