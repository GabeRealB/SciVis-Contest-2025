import plotly.graph_objects as go
import plotly.express as px
from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel
from plots.dynamic.radviz import RadVizPlotly
from plots.dynamic.parallel_coordinates import ParallelCoordinatesPlotly



class FtOptimizeDatapointFilterPanel(Panel):
    panel_type="ftopt_datapoint_filter"
    
    
    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Optimizer: Datapoint Filter", id=id, group=group, width=1)


    def get_layout(self, state=None):
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={"type": "panel-state-ftopt_datapoint_filter", "index": self.id, "group": self.group}),

            dcc.RangeSlider(
                id={"type": "ftopt-datapoint-interval", "index": self.id, "group": self.group},
                min=0,
                max=4999,
                step=1,
                value=state.get("ftopt-interval", [0, 4999]),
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


class FtOptimizeRadVizPanel(Panel):
    panel_type="ftopt_radviz"
    

    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Optimizer: RadViz", id=id, group=group, width=1)

    
    def get_layout(self, state=None):
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Graph(
                id={"type": "ftopt-radviz", "index": self.id, "group": self.group},
                style={"width": "100%", "height": "80vh"}
            )
        ])

        return base_layout


class FtOptimizeFeaturePlotsPanel(Panel):
    panel_type="ftopt_ftplots"

    
    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Optimizer: Feature Behavior", id=id, group=group, width=1)

    
    def get_layout(self, state=None):
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div(
            id={"type": "ftopt-feature-plots", "index": self.id, "group": self.group}, 
            style={"flex": "1"}
        )

        return base_layout


class FtOptimizeParallelCoordinatesPanel(Panel):
    panel_type="ftopt_parallel_coordinates"


    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Optimizer: Parallel Coordinates", id=id, group=group, width=1)


    def get_layout(self, state=None):
        state = state or {}

        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Graph(id={"type": "ftopt-parallel-coordinates", "index": self.id, "group": self.group})
        ])

        return base_layout

def register_callbacks_feature_optimizer(app):
    @app.callback(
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
                if datapoint_interval is not None and datapoint_interval[0] > dp_count - 1:
                    datapoint_interval[0] = dp_count-1
                if datapoint_interval is not None and datapoint_interval[1] > dp_count - 1:
                    datapoint_interval[1] = dp_count-1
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


    @app.callback(
        Output({"type": "ftopt-interval", "group": MATCH}, "data"),
        Input({"type": "ftopt-datapoint-interval-lower", "index": ALL, "group": MATCH}, "value"),
        Input({"type": "ftopt-datapoint-interval-upper", "index": ALL, "group": MATCH}, "value")
    )
    def update_datapoint_filter(lower, upper):
        if len(lower) < 1 or len(upper) < 1:
            return None

        return (lower[0], upper[0])


    @app.callback(
        Output({"type": "ftopt-radviz", "index": MATCH, "group": MATCH}, "figure"),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({"type": "selected-features", "group": MATCH}, "data"),
        Input({"type": "ftopt-interval", "group": MATCH}, "data")
    )
    def update_radviz(indices, features, interval):
        if indices is None or features is None or len(features) < 1 or interval is None:
            return go.Figure()

        df = original_dataframe.iloc[indices]

        sorted_df = df.sort_values(features, ignore_index=True)[interval[0]:interval[1]+1].reset_index(drop=True)
            
        color_ids = list(range(0, len(sorted_df)))
            
        inpt_fts = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

        radviz = RadVizPlotly(
            sorted_df[inpt_fts],
            inpt_fts,
            marked_points=color_ids,
            marked_points_color=color_ids,
            limits = "percentage"
        )
        
        return radviz.fig


    @app.callback(
        Output({"type": "ftopt-feature-plots", "index": MATCH, "group": MATCH}, "children"),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({"type": "selected-features", "group": MATCH}, "data"),
        Input({"type": "ftopt-interval", "group": MATCH}, "data")
    )
    def update_feature_plots(indices, features, interval):
        if indices is None or features is None or len(features) < 1 or interval is None:
            return []

        df = original_dataframe.iloc[indices]

        sorted_df = df.sort_values(features, ignore_index=True)[interval[0]:interval[1]+1].reset_index(drop=True)
            
        color_ids = list(range(0, len(sorted_df)))
        ft_plot_figs = []

        for i in range(len(features)):
            ft_plot = go.Figure()
            ft_plot.add_trace(
                go.Scatter(
                    x = list(range(interval[0], interval[1]+1, 1)),
                    y = sorted_df[features[i]],
                    marker = dict(
                        color=color_ids,
                        colorscale="Jet",
                        size=10
                    )
                )
            )
            
            ft_plot.update_layout(
                yaxis = dict(
                    title=dict(
                        text=features[i]
                    )
                )
            )

            ft_plot_figs.append(ft_plot)
        
        ft_plot_graphs = [
            dcc.Graph(
                figure = ft_plot_figs[i]
            )
            for i in range(0, len(ft_plot_figs))
        ]

        return ft_plot_graphs


    @app.callback(
        Output({"type": "ftopt-parallel-coordinates", "index": MATCH, "group": MATCH}, "figure"),
        Input({'type': 'current-indices', 'group': MATCH}, 'data'),
        Input({"type": "selected-features", "group": MATCH}, "data"),
        Input({"type": "ftopt-interval", "group": MATCH}, "data")
    )
    def update_parallel_coordinates(indices, features, interval):
        if indices is None or features is None or len(features) < 1 or interval is None:
            return go.Figure()

        df = original_dataframe.iloc[indices]

        sorted_df = df.sort_values(features, ignore_index=True)[interval[0]:interval[1]+1].reset_index(drop=True)
            
        color_ids = list(range(0, len(sorted_df)))
            
        inpt_fts = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

        parallel_coordinates = ParallelCoordinatesPlotly(
            sorted_df,
            inpt_fts+features,
            color=color_ids,
            color_scale=px.colors.sequential.Jet,
            show_colormap=False
        )

        return parallel_coordinates.fig


    @app.callback(
        Output({'type': 'panel-state-ftopt_datapoint_filter', 'index': MATCH, 'group': MATCH}, 'data'),
        State({'type': 'panel-state-ftopt_datapoint_filter', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({"type": "ftopt-datapoint-interval", "index": MATCH, "group": MATCH}, "value"),
    )
    def persist_ftopt_datapoint_filter_state(prev_state, interval):
        state = dict(prev_state or {})
        
        # Update only if not None
        if interval is not None:
            state["ftopt-interval"] = interval 
        
        return state
