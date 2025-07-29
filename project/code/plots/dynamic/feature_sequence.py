import plotly.graph_objects as go
from dash import html, dcc, callback, Input, Output, State, MATCH

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel



class FeatureSequencePanel(Panel):
    panel_type = "ft_sequence"
    def __init__(self, id=None, state=None):
        super().__init__(title="Feature Sequence", id=id, width=1, state=state)

    
    def get_layout(self, state=None) -> html.Div:
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            dcc.Store(id={'type': 'panel-state-ft_sequence', 'index': self.id, 'group': self.group}),

            html.Label("Sequence Type:"),
            dcc.Dropdown(
                id={"type": "ft_sequence-sequence", "index": self.id, "group": self.group},
                options=["Occurence Order in Dataset", "Feature Order", "Occurence Order on Input Segment"],
                value=state.get("sequence", "Occurence Order in Dataset"),
                clearable=False
            ),

            html.Div(
                id={"type": "ft_sequence-plots", "index": self.id, "group": self.group}, 
                style={"flex": "1"}
            ),
        ])
        return base_layout


@callback(
    Output({"type": "ft_sequence-plots", "index": MATCH, "group": MATCH}, "children"),
    State({"type": "ft_sequence-plots", "index": MATCH, "group": MATCH}, "id"),
    Input({"type": "ft_sequence-sequence", "index": MATCH, "group": MATCH}, "value"),
    Input({"type": "current-indices", "group": MATCH}, "data"),
    Input({"type": "selected-datapoint-indices", "group": MATCH}, "data"),
    Input({"type": "current-columns", "group": MATCH}, "data"),
    Input({"type": "sampled-datapoint-ids", "group": MATCH}, "data"),
)
def update_ft_sequence(
    panel_id,
    mode_str,
    indices,
    sel_indices,
    selected_fts,
    sample_ids,
):
    print("\n\n\nupdate ft_sequence:")
    if indices is None or selected_fts is None  or len(selected_fts) < 1 or len(indices) < 1:
        return []

    mode = None
    match mode_str:
        case "Occurence Order on Input Segment":
            mode = "inseg"
        case "Feature Order":
            mode = "ft"
        case _:
            mode = "dataset"

    if mode == "inseg":
        if sample_ids is None or len(sample_ids) < 1:
            return []
    
    x = None
    df = None
    
    match mode:
        case "dataset":
            df = original_dataframe.iloc[indices]
            x = list(range(len(df)))
        case "inseg":
            x = sample_ids
            df = original_dataframe.iloc[sel_indices]
        case "ft":
            df = original_dataframe.iloc[indices]
            df = df.sort_values(selected_fts, ignore_index=True)
            x = list(range(len(df)))

    ft_plots = []

    for i in range(len(selected_fts)):
        ft_plot = go.Figure()
        ft_plot.add_trace(
            go.Scatter(
                x = x,
                y = df[selected_fts[i]],
                marker = dict(
                    color=df[selected_fts[0]],
                    colorscale="Viridis",
                    cmin = original_dataframe.iloc[indices][selected_fts[0]].min(),
                    cmax = original_dataframe.iloc[indices][selected_fts[0]].max(),
                    size=10
                )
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


@callback(
    Output({"type": "panel-state-ft_sequence", "index": MATCH, "group": MATCH}, "data"),
    State({"type": "panel-state-ft_sequence", "index": MATCH, "group": MATCH}, "data"),
    Input({"type": "ft_sequence-sequence", "index": MATCH, "group": MATCH}, "value"),
)
def persist_ft_sequence(
    prev_state,
    sequence,
):
    state = dict(prev_state or {})
    
    state["sequence"] = sequence 
    
    return state
