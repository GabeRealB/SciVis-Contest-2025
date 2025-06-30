from dash import html, dcc, callback, ctx, Input, Output, MATCH, ALL

from utils.cfg import original_dataframe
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


@callback(
    Output({"type": "ftopt-datapoint-interval", "index": MATCH, "group": MATCH}, "max"),
    Output({"type": "ftopt-datapoint-interval-lower", "index": MATCH, "group": MATCH}, "max"),
    Output({"type": "ftopt-datapoint-interval-upper", "index": MATCH, "group": MATCH}, "max"),
    Output({"type": "ftopt-datapoint-interval", "index": MATCH, "group": MATCH}, "marks"),
    Output({"type": "ftopt-datapoint-interval", "index": MATCH, "group": MATCH}, "value"),
    Output({"type": "ftopt-datapoint-interval-lower", "index": MATCH, "group": MATCH}, "value"),
    Output({"type": "ftopt-datapoint-interval-upper", "index": MATCH, "group": MATCH}, "value"),
    Input({'type': 'current-indices', 'group': MATCH}, 'data'),
    Input({"type": "ftopt-datapoint-interval", "index": MATCH, "group": MATCH}, "value"),
    Input({"type": "ftopt-datapoint-interval-lower", "index": MATCH, "group": MATCH}, "value"),
    Input({"type": "ftopt-datapoint-interval-upper", "index": MATCH, "group": MATCH}, "value")
)
def sync_datapoint_filter(indices, datapoint_interval, datapoint_interval_lower, datapoint_interval_upper):
    dp_count = 5000

    if indices is not None and len(indices) > 0:
        df = original_dataframe.iloc[indices]
        dp_count = len(df) 

    output_values = []

    output_values.append(dp_count-1)
    output_values.append(dp_count-1)
    output_values.append(dp_count-1)
    output_values.append({i: str(i) for i in range(0, dp_count, dp_count // 20)})
    
    if ctx.triggered_id is not None:
        if ctx.triggered_id["type"] == "current-indices":
            datapoint_interval = [0, dp_count-1]
        if ctx.triggered_id["type"] == "ftopt-datapoint-interval-lower" and datapoint_interval_lower is not None:
            if datapoint_interval_lower <= datapoint_interval_upper:
                datapoint_interval[0] = datapoint_interval_lower
        if ctx.triggered_id["type"] == "ftopt-datapoint-interval-upper" and datapoint_interval_upper is not None:
            if datapoint_interval_upper >= datapoint_interval_lower:
                datapoint_interval[1] = datapoint_interval_upper

    output_values.append(datapoint_interval)
    output_values.append(datapoint_interval[0])
    output_values.append(datapoint_interval[1])

    return tuple(output_values)


@callback(
    Output({"type": "ftopt-interval", "group": MATCH}, "data"),
    Input({"type": "ftopt-datapoint-interval-lower", "index": ALL, "group": MATCH}, "value"),
    Input({"type": "ftopt-datapoint-interval-upper", "index": ALL, "group": MATCH}, "value")
)
def update_datapoint_filter(lower, upper):
    if len(lower) < 1 or len(upper) < 1:
        return None

    return (lower[0], upper[0])
