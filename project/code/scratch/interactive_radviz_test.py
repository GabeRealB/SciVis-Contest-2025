import sys
import os
import warnings
import copy
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import dash
from dash import dcc, html, Output, Input


import utils.utils as utils

from plots.dynamic.radviz import radviz



df = utils.load_data_to_dataframe()
df_reduced = df[::60]
df_kmeans50 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-50.txt"))
df_kmeans5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-kmeans-5000.txt"))
df_sample5000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-5000.txt"))
df_sample50000 = utils.load_data_to_dataframe(os.path.join("../data", "Dataset-sample-50000.txt"))

dataframes = {
    "all":         df,
    "reduced":     df_reduced,
    "kmeans50":    df_kmeans50,
    "kmeans5000":  df_kmeans5000,
    "sample5000":  df_sample5000,
    "sample50000": df_sample50000
}

ft_categories = utils.get_categories(df)
ft_categories["Chemistry (without Al)"] = [i for i in ft_categories["Chemistry"] if i != "Al"]
ft_categories["Chemistry (without Al, order manually optimized)"] = ["Si", "Ni", "Cu", "Ti", "Zn", "Mg", "Cr", "Mn", "Zr", "V", "Fe"]
ft_categories["Some Properties"] = ["CSC", "YS(MPa)", "hardness(Vickers)", "Density(g/cm3)", "Volume(m3/mol)", "El.conductivity(S/m)"]

app = dash.Dash(__name__)

app.layout = html.Div([
    html.Label("Dataset:"),
    dcc.Dropdown(
        id="radviz-in-dataframe",
        options=[
            {"label": ds, "value": ds} for ds in dataframes.keys()
        ],
        value="kmeans5000",
        clearable = False
    ),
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
            for ft in list(df.columns)
        ],
        value=None,
        clearable=True
    ),
    html.Label("Dot Size:"),
    dcc.Slider(
        id="radviz-in-dotsize",
        min = 1,
        max = 10,
        step = 1,
        value = 2,
    ),
    html.Label("Dot Opacity:"),
    dcc.Slider(
        id="radviz-in-dot-opacity",
        min = 0.01,
        max = 1.0,
        step = 0.01,
        value = 1.0,
        marks = {i / 100.0: (str(i) + "%" if i % 5 == 0 else "") for i in range(1, 101, 1)}
    ),
    dcc.Checklist(
        id="radviz-in-bools",
        options=[
            {"label": "Optimize Feature Order with TSP heuristics", "value": "optimize"},
            {"label": "Use correlation-based distances", "value": "corr_dist"}
        ],
        value=[]
    ),
    dcc.Graph(
        id="radviz-out-graph",
        style={"width": "100%", "height": "80vh"}
    )
])



@app.callback(
    Output("radviz-out-graph", "figure"),
    Input("radviz-in-dataframe", "value"),
    Input("radviz-in-feature-category", "value"),
    Input("radviz-in-colored-feature", "value"),
    Input("radviz-in-dotsize", "value"),
    Input("radviz-in-dot-opacity", "value"),
    Input("radviz-in-bools", "value")
)
def update_radviz(dataset, feature_category, colored_feature, dot_size, dot_opacity, bools):
    fts = ft_categories[feature_category]
    all_fts = copy.deepcopy(fts)

    if colored_feature:
        all_fts.append(colored_feature)

    limits = None

    if feature_category in [
        "Inputs", 
        "Chemistry", 
        "Chemistry (without Al)",
        "Chemistry (without Al, order manually optimized)"
    ]:
        limits = "percentage"

    fig = radviz(
        dataframes[dataset][all_fts],
        fts,
        colored_feature = colored_feature,
        optimize_order = "optimize" in bools,
        corr_dist = "corr_dist" in bools, 
        dot_size = dot_size,
        dot_opacity = dot_opacity,
        limits = limits 
    )

    return fig



app.run(debug=True)
