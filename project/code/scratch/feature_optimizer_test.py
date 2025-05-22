import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html, dcc, Input, Output
import plotly.graph_objects as go

import utils.utils as utils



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
    html.Div(id="feature-plots")
])



@app.callback(
    Output("feature-plots", "children"),
    Input("selected-dataset", "value"),
    Input("selected-target-features", "value"),
)
def update(selected_df_id, selected_target_fts):
    selected_df = dataframes[selected_df_id]
    
    sorted_df = selected_df

    ft_plot_figs = []
    if selected_target_fts is not None and len(selected_target_fts) > 0:
        sorted_df = selected_df.sort_values(selected_target_fts)

        for i in range(len(selected_target_fts)):
            ft_plot = go.Figure()
            ft_plot.add_trace(
                go.Scatter(
                    x = list(range(len(sorted_df))),
                    y = sorted_df[selected_target_fts[i]]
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

    ft_plot_graphs = [
        dcc.Graph(
            id="feature-plot" + str(i),
            figure = ft_plot_figs[i]
        )
        for i in range(0, len(selected_target_fts) if selected_target_fts else 0)
    ]
    
    return ft_plot_graphs 



app.run(debug=True)
