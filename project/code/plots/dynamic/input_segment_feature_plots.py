import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output, MATCH

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel



class InputSegmentFeaturePlotsPanel(Panel):
    panel_type = "input_segment_feature_plots"
    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Behaviour on Given Input Segment", id=id, group=group, width=1)

    
    def get_layout(self, state=None) -> html.Div:
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div(
            id={"type": "input-segment-feature-plots", "index": self.id, "group": self.group}, 
            style={"flex": "1"}
        )
        return base_layout

def register_callbacks_feature_plots(app):
    @app.callback(
        Output({"type": "input-segment-feature-plots", "index": MATCH, "group": MATCH}, "children"),
        Input({"type": "current-indices", "group": MATCH}, "data"),
        Input({"type": "selected-features", "group": MATCH}, "data"),
        Input({"type": "sampled-datapoint-ids", "group": MATCH}, "data"),
        Input({"type": "sampled-datapoint-indices", "group": MATCH}, "data")
    )
    def update_feature_plots(
        indices,
        selected_fts, 
        sample_ids,
        sample_indices
    ):
        if indices is None or selected_fts is None or sample_ids is None or sample_indices is None or len(selected_fts) < 1 or len(sample_ids) < 1 or len(sample_indices) < 1:
            return []

        df = original_dataframe.iloc[indices]

        nearest_datapoints = df.iloc[sample_indices].reset_index(drop=True)

        ft_plots = []

        for i in range(len(selected_fts)):
            ft_plot = go.Figure()
            ft_plot.add_trace(
                go.Scatter(
                    x = sample_ids,
                    y = nearest_datapoints[selected_fts[i]],
                    marker = {
                        "color": sample_ids,
                        "colorscale": "Jet",
                        "size": 10
                    }
                )
            )
            
            ft_plot.update_layout(
                yaxis = dict(
                    title=dict(
                        text=selected_fts[i]
                    )
                )
            )

            ft_plots.append(ft_plot)

        ft_plot_graphs = [
            dcc.Graph(
                id="input-segment-feature-plot" + str(i),
                figure = ft_plots[i]
            )
            for i in range(len(selected_fts))
        ]

        return ft_plot_graphs 
