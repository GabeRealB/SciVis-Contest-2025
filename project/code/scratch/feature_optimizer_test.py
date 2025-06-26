import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html, dcc, Input, Output, ctx
import plotly.graph_objects as go
import plotly.express as px

import utils.utils as utils

from plots.dynamic.radviz import RadVizPlotly
from plots.dynamic.parallel_coordinates import ParallelCoordinatesPlotly



app = dash.Dash(__name__)

df = utils.load_data_to_dataframe()
df_reduced = df[::60]
df_kmeans50 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-50.txt"))
df_kmeans5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-5000.txt"))
df_sample5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-5000.txt"))
df_sample50000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-50000.txt"))

dataframes = {
    "kmeans5000" : df_kmeans5000,
    "kmeans50"   : df_kmeans50,
    "sample5000" : df_sample5000,
    "sample50000": df_sample50000,
    "reduced"    : df_reduced,
    "all"        : df
}

fts = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]
target_fts = [ft for ft in list(df.columns) if ft not in fts]

app.layout = html.Div([
    html.Label("Dataset:"),
    dcc.Dropdown(
        id="selected-dataset",
        options=[
            {"label": ds, "value": ds} for ds in dataframes.keys()
        ],
        value=next(iter(dataframes)),
        clearable = False,
        disabled = len(dataframes) == 1
    ),
    html.Label("Target Features:"),
    dcc.Dropdown(
        id="selected-target-features",
        options=[
            {"label": ft, "value": ft}
            for ft in target_fts
        ],
        value=None,
        clearable=True,
        multi=True
    ),
    html.Label("Datapoint Filter:"),
    dcc.RangeSlider(
        id="datapoint-interval",
        min=0,
        max=4999,
        step=1,
        value=[0, 4999],
        marks={i: str(i) for i in range(0, 5000, 250)},
        allowCross=False
    ),
    html.Div([
        dcc.Input(
            id='datapoint-interval-lower', type='number',
            min=0, max=4999, value=0, step=1
        ),
        dcc.Input(
            id='datapoint-interval-upper', type='number',
            min=0, max=4999, value=4999, step=1
        ),
    ], style={'display': 'flex', 'gap': '10px'}),
    html.Div([
        html.Div(id="input-plots", style={"flex": "1"}),
        html.Div(id="feature-plots", style={"flex": "1"})
    ], style={"width": "100%", "display": "flex", "flexDirection": "row", "alignItems": "center"} 
    )
])



@app.callback(
    Output("datapoint-interval", "max"),
    Output("datapoint-interval-lower", "max"),
    Output("datapoint-interval-upper", "max"),
    Output("datapoint-interval", "marks"),
    Output("datapoint-interval", "value"),
    Output("datapoint-interval-lower", "value"),
    Output("datapoint-interval-upper", "value"),
    Output("input-plots", "children"),
    Output("feature-plots", "children"),
    Input("selected-dataset", "value"),
    Input("datapoint-interval", "value"),
    Input("datapoint-interval-lower", "value"),
    Input("datapoint-interval-upper", "value"),
    Input("selected-target-features", "value"),
)
def update(selected_df_id, datapoint_interval, datapoint_interval_lower, datapoint_interval_upper, selected_target_fts):
    output_values = []
    
    selected_df = dataframes[selected_df_id]

    output_values.append(len(selected_df)-1)
    output_values.append(len(selected_df)-1)
    output_values.append(len(selected_df)-1)
    output_values.append({i: str(i) for i in range(0, len(selected_df), len(selected_df) // 20)})

    if ctx.triggered_id == "selected-dataset":
        datapoint_interval = [0, len(selected_df)-1]
    if ctx.triggered_id == "datapoint-interval-lower" and datapoint_interval_lower is not None:
        if datapoint_interval_lower <= datapoint_interval_upper:
            datapoint_interval[0] = datapoint_interval_lower
    if ctx.triggered_id == "datapoint-interval-upper" and datapoint_interval_upper is not None:
        if datapoint_interval_upper >= datapoint_interval_lower:
            datapoint_interval[1] = datapoint_interval_upper

    output_values.append(datapoint_interval)
    output_values.append(datapoint_interval[0])
    output_values.append(datapoint_interval[1])
    
    sorted_df = selected_df

    ft_plot_figs = []
    input_graphs = []
    if selected_target_fts is not None and len(selected_target_fts) > 0:
        sorted_df = selected_df.sort_values(selected_target_fts, ignore_index=True)[datapoint_interval[0]:datapoint_interval[1]+1].reset_index(drop=True)
        
        color_ids = list(range(0, len(sorted_df)))

        for i in range(len(selected_target_fts)):
            ft_plot = go.Figure()
            ft_plot.add_trace(
                go.Scatter(
                    x = list(range(datapoint_interval[0], datapoint_interval[1]+1, 1)),
                    y = sorted_df[selected_target_fts[i]],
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
                        text=selected_target_fts[i]
                    )
                )
            )

            ft_plot_figs.append(ft_plot)

        radviz = RadVizPlotly(
            sorted_df[fts],
            fts,
            marked_points=color_ids,
            marked_points_color=color_ids,
            limits = "percentage"
        )

        parallel_coordinates = ParallelCoordinatesPlotly(
            sorted_df,
            fts+selected_target_fts,
            color=color_ids,
            color_scale=px.colors.sequential.Jet,
            show_colormap=False
        )

        input_graphs.append(
            dcc.Graph(
                id="radviz",
                figure = radviz.fig,
                style={"width": "100%", "height": "80vh"}
            )
        )

        input_graphs.append(
            dcc.Graph(
                id="parallel-coordinates",
                figure = parallel_coordinates.fig
            )
        )

    output_values.append(input_graphs)

    ft_plot_graphs = [
        dcc.Graph(
            id="feature-plot" + str(i),
            figure = ft_plot_figs[i]
        )
        for i in range(0, len(ft_plot_figs))
    ]
    
    output_values.append(ft_plot_graphs)

    return tuple(output_values) 



app.run(debug=True)
