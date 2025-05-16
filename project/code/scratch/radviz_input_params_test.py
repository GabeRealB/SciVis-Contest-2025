import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html, dcc, Input, Output, ctx

from plots.dynamic.radviz import RadVizPlotly

import utils.utils as utils



app = dash.Dash(__name__)

df = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-5000.txt"))

fts = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

slider_ids = {
    ft: ft[:-3].lower()
    for ft in fts
}

app.layout = html.Div([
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
    dcc.Graph(
        id="radviz",
        style={"width": "100%", "height": "80vh"}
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
    Input("unlocked-element", "value"),
    [Input(slider_ids[ft], "value") for ft in fts],
    [Input(slider_ids[ft]+"-target", "value") for ft in fts],
)
def rebalance_sliders(unlocked, *values):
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

    radviz = RadVizPlotly(
        df[fts],
        fts,
        marker_pos = marker,
        marker_dir = marker_dir,
        limits = "percentage"
    )
    out_values.append(radviz.fig)
    
    return tuple(out_values)



app.run(debug=True)
