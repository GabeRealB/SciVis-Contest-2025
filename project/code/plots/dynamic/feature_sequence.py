import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output, State, MATCH

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel



class FeatureSequencePanel(Panel):
    panel_type = "ft_sequence"
    def __init__(self, id=None, group="default"):
        super().__init__(title="Feature Sequence", id=id, group=group, width=1)

    
    def get_layout(self, state=None) -> html.Div:
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div(
            id={"type": "ft_sequence-plots", "index": self.id, "group": self.group}, 
            style={"flex": "1"}
        )
        return base_layout


@callback(
    Output({"type": "ft_sequence-plots", "index": MATCH, "group": MATCH}, "children"),
    State({"type": "ft_sequence-plots", "index": MATCH, "group": MATCH}, "id"),
    Input({"type": "current-indices", "group": MATCH}, "data"),
    Input({"type": "current-columns", "group": MATCH}, "data"),
)
def update_ft_sequence(
    panel_id,
    indices,
    selected_fts, 
):
    if indices is None or selected_fts is None  or len(selected_fts) < 1:
        return []

    df = original_dataframe.iloc[indices]

    ft_plots = []

    for i in range(len(selected_fts)):
        ft_plot = go.Figure()
        ft_plot.add_trace(
            go.Scatter(
                x = list(range(len(df))),
                y = df[selected_fts[i]]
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
            id={"type": "ft_sequence-plots", "index": panel_id["index"], "subindex": i, "group": panel_id["group"]}, 
            figure = ft_plots[i]
        )
        for i in range(len(selected_fts))
    ]

    return ft_plot_graphs
