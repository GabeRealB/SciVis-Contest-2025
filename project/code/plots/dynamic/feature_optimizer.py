from dash import html, dcc
from plots.dynamic.framework import Panel



class FtOptimizeDatapointFilterPanel(Panel):
    panel_type="ftopt_datapoint_filter"
    
    
    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Optimizer: Datapoint Filter", id=id, group=group, width=1)


    def get_layout(self, state=None):
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[1]
        content_div.children = html.Div([
            dcc.RangeSlider(
                id={"type": "ftopt-datapoint-interval", "index": self.id, "group": self.group},
                min=0,
                max=4999,
                step=1,
                value=[0, 4999],
                marks={i: str(i) for i in range(0, 5000, 250)},
                allowCross=False
            ),

            html.Div([
                dcc.Input(
                    id={"type": "ftopt-datapoint-interval-lower", "index": self.id, "group": self.group}, 
                    type='number',
                    min=0, max=4999, value=0, step=1
                ),
                dcc.Input(
                    id={"type": "ftopt-datapoint-interval-upper", "index": self.id, "group": self.group}, 
                    type='number',
                    min=0, max=4999, value=4999, step=1
                ),
            ], style={'display': 'flex', 'gap': '10px'}),
        ])
        return base_layout
