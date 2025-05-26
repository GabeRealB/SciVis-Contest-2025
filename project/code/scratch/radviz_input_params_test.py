import sys
import os
import copy
import warnings
import json
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html, dcc, Input, Output, ctx
import plotly.graph_objects as go
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from plots.dynamic.radviz import RadVizPlotly

import utils.utils as utils



app = dash.Dash(__name__)

df = utils.load_data_to_dataframe()
df_reduced = df[::60]
df_kmeans50 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-50.txt"))
df_kmeans5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-5000.txt"))
df_sample5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-5000.txt"))
df_sample50000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-50000.txt"))

inpt_sens_vol_corr = None
with open("../data/inpt_sens-vol-corr_dict.json") as json_file:
    inpt_sens_vol_corr = json.load(json_file)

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

slider_ids = {
    ft: ft[:-3].lower()
    for ft in fts
}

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
    html.Label("Unlocked Element:"),
    dcc.RadioItems(
        id="unlocked-element",
        options=[
            {
                "label": ft,
                "value": slider_ids[ft]
            }
            for ft in fts
        ],
        value="4032",
        inline=True
    ),
    html.Div([
        html.Div([
            html.Label(ft[:-3] + ":"),
            html.Div([
                html.Div([
                    dcc.Slider(
                        id=slider_ids[ft],
                        min = 0.0,
                        max = 100.0,
                        step = 1.0,
                        value = 0.0 if ft == "4032[%]" else 20.0,
                        marks = {i: (str(int(i)) + "%" if i % 5 == 0 else "") for i in range(0, 101, 1)}
                    )
                ], style={"flex": "1"}
                ),
                
                html.Div([
                    dcc.Slider(
                        id=slider_ids[ft] + "-target",
                        min = 0.0,
                        max = 100.0,
                        step = 1.0,
                        value = 0.0 if ft == "4032[%]" else 20.0,
                        marks = {i: (str(int(i)) + "%" if i % 5 == 0 else "") for i in range(0, 101, 1)}
                    )
                ], style={"flex": "1"}
                )
                ], style={"width": "100%", "display": "flex", "flexDirection": "row", "alignItems": "center"} 
            )
        ])
        for ft in fts
    ]),
    html.Label("Target Features:"),
    dcc.Dropdown(
        id="target-feature",
        options=[
            {"label": ft, "value": ft}
            for ft in target_fts
        ],
        value=None,
        clearable=True,
        multi=True
    ),
    html.Label("Samples:"),
    dcc.Slider(
        id="samples-selection",
        min = 1000,
        max = 100000,
        step = 1000,
        value = 1000,
        marks = {i: (str(int(i)) if i % 10000 == 0 or i == 1000 else "") for i in range(1000, 100001, 1000)}
    ),
    html.Div([
        html.Div([
            dcc.Graph(
                id="radviz",
                style={"width": "100%", "height": "80vh"}
            )
        ], style={"flex": "1"}
        ),
        html.Div(id="feature-plots", style={"flex": "1"})
    ], style={"width": "100%", "display": "flex", "flexDirection": "row", "alignItems": "center"} 
    )
])



@app.callback(
    [Output(slider_ids[ft], "disabled") for ft in fts],
    [Output(slider_ids[ft]+"-target", "disabled") for ft in fts],
    Input("unlocked-element", "value")
)
def toggle_unlocked_element(selection):
    return  [slider_ids[ft] == selection for ft in fts] + [slider_ids[ft] == selection for ft in fts]


@app.callback(
    [Output(slider_ids[ft], "value") for ft in fts],
    [Output(slider_ids[ft] + "-target", "value") for ft in fts],
    Output("radviz", "figure"),
    Output("feature-plots", "children"),
    Input("selected-dataset", "value"),
    Input("unlocked-element", "value"),
    Input("samples-selection", "value"),
    Input("target-feature", "value"),
    [Input(slider_ids[ft], "value") for ft in fts],
    [Input(slider_ids[ft]+"-target", "value") for ft in fts],
)
def rebalance_sliders(selected_df_id, unlocked, samples, target_ft, *values):
    use_colored_feature = False
    selected_df = dataframes[selected_df_id]
    changed = ctx.triggered_id
    
    out_values = list(values)[0:len(slider_ids)]
    target_values = list(values)[len(slider_ids):]
    sid2value = dict(zip(slider_ids.values(), out_values))
    sid2value2 = dict(zip(slider_ids.values(), target_values))
    sid2idx = dict(zip(slider_ids.values(), range(0, len(slider_ids))))

    if changed:
        if changed.endswith("-target"):
            if sum(target_values) - sid2value2[unlocked] > 100.0:
                # invalid input
                target_values[sid2idx[changed[:-7]]] = 0.0
                target_values[sid2idx[changed[:-7]]] = 100.0 - sum(target_values)
            else:
                target_values[sid2idx[unlocked]] = 0.0
                target_values[sid2idx[unlocked]] = 100.0 - sum(target_values)
        else:
            if sum(out_values) - sid2value[unlocked] > 100.0:
                # invalid input
                out_values[sid2idx[changed]] = 0.0
                out_values[sid2idx[changed]] = 100.0 - sum(out_values)
            else:
                out_values[sid2idx[unlocked]] = 0.0
                out_values[sid2idx[unlocked]] = 100.0 - sum(out_values)
   
    out_values.extend(target_values)

    marker = {
        ft: out_values[sid2idx[slider_ids[ft]]]
        for ft in fts
    }

    marker_dir = {
        ft: target_values[sid2idx[slider_ids[ft]]] - out_values[sid2idx[slider_ids[ft]]]
        for ft in fts
    }

    # Calculate 1D feature plot
    sample_ids = list(range(1, samples+1))
    nearest_datapoints = [0] * samples
   
    origin_vec = np.array([
        marker[ft] 
        for ft in fts
    ])
    
    dir_vec = np.array([ 
        marker_dir[ft]
        for ft in fts
    ])

    indices = None
    if target_ft is not None and len(target_ft) > 0:
        datapoints = selected_df[fts].to_numpy()

        ts = np.linspace(0, 1, samples)
        sample_points = origin_vec + dir_vec[None, :] * ts[:, None]

        tree = cKDTree(datapoints)

        distances, indices = tree.query(sample_points)
        
        sample_ids = [0]
        filtered_indices = [indices[0]]
        last_index = indices[0]
        for i in range(1, samples):
            if indices[i] != indices[i-1]:
                last_index = indices[i]
                sample_ids.append(i+1)
                filtered_indices.append(indices[i])
        indices = filtered_indices

        nearest_datapoints = selected_df.iloc[indices].reset_index(drop=True)
       
    ft_plots = []
    
    ft_arrows = None

    if target_ft and len(target_ft) > 0:
        isvc_entry = inpt_sens_vol_corr[target_ft[0]]
        
        cmap = plt.get_cmap("cool")

        ft_arrows = {
            ft: (isvc_entry[ft]["correlation"], isvc_entry[ft]["volatility"]*10.0+1, mcolors.to_hex(cmap(isvc_entry[ft]["sensitivity"])))
            for ft in fts
        }

        for i in range(len(target_ft)):
            ft_plot = go.Figure()
            ft_plot.add_trace(
                go.Scatter(
                    x = sample_ids,
                    y = nearest_datapoints[target_ft[i]],
                    marker = {
                        "color": "blue" if indices is None else sample_ids,
                        "colorscale": "Jet",
                        "size": 10
                    }
                )
            )
            
            ft_plot.update_layout(
                yaxis = dict(
                    title=dict(
                        text=target_ft[i]
                    )
                )
            )

            ft_plots.append(ft_plot)

    ft_plot_graphs = [
        dcc.Graph(
            id="feature-plot" + str(i),
            figure = ft_plots[i]
        )
        for i in range(0, len(target_ft) if target_ft else 0)
    ]

    all_fts = copy.deepcopy(fts)
    
    colored_ft = None

    if use_colored_feature and target_ft is not None and len(target_ft) > 0:
        colored_ft = target_ft[0]
        all_fts.append(colored_ft)

    # Radviz
    radviz = RadVizPlotly(
        selected_df[all_fts],
        fts,
        feature_arrows = ft_arrows,
        marker_pos = marker,
        marker_dir = marker_dir,
        marked_points = indices,
        marked_points_coloring = sample_ids,
        colored_feature = colored_ft,
        dot_size = 2,
        dot_opacity = 0.75,
        limits = "percentage"
    )
    
    out_values.append(radviz.fig)
    out_values.append(ft_plot_graphs)
    
    return tuple(out_values)



app.run(debug=True)
