import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import dash
from dash import dcc, html, Output, Input


import utils.cfg as cfg
import utils.utils as utils

from plots.dynamic.radviz import radviz



ft_categories = utils.get_categories(cfg.dataframe)
ft_categories["Chemistry (without Al)"] = [i for i in ft_categories["Chemistry"] if i != "Al"]
ft_categories["Some Properties"] = ["CSC", "YS(MPa)", "hardness(Vickers)", "Density(g/cm3)", "Volume(m3/mol)", "El.conductivity(S/m)", "Si"]

app = dash.Dash(__name__)

app.layout = html.Div([
    html.Label("Feature Category:"),
    dcc.Dropdown(
        id="radviz-in-feature-category",
        options=[
            {"label": cat, "value": cat}
            for cat in ft_categories.keys()
        ],
        value="Inputs",
        clearable=False
    ),
    html.Label("Colored Feature:"),
    dcc.Dropdown(
        id="radviz-in-colored-feature",
        options=[
            {"label": ft, "value": ft}
            for ft in list(cfg.dataframe.columns)
        ],
        value="hardness(Vickers)",
        clearable=True
    ),
    dcc.Checklist(
        id="radviz-in-optimize-order",
        options=[
            {"label": "Optimize Feature Order with TSP heuristics", "value": "optimize"}
        ],
        value=[]
    ),
    dcc.Graph(
        id="radviz-out-graph",
    )
])



@app.callback(
    Output("radviz-out-graph", "figure"),
    Input("radviz-in-feature-category", "value"),
    Input("radviz-in-colored-feature", "value"),
    Input("radviz-in-optimize-order", "value")
)
def update_radviz(feature_category, colored_feature, optimize_order):
    fig = radviz(
        cfg.dataframe,
        ft_categories[feature_category],
        colored_feature = colored_feature,
        optimize_order = len(optimize_order) > 0,
        limits = "percentage"
    )

    return fig



app.run(debug=True)
