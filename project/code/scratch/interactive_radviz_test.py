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



app = dash.Dash(__name__)

app.layout = html.Div([
    dcc.Dropdown(
        id="radviz-in-colored-feature",
        options=[
            {"label": ft, "value": ft}
            for ft in list(cfg.dataframe.columns)
        ],
        value="hardness(Vickers)",
        clearable=True
    ),
    dcc.Graph(
        id="radviz-out-graph",
    )
])



@app.callback(
    Output("radviz-out-graph", "figure"),
    Input("radviz-in-colored-feature", "value")
)
def update_radviz(colored_feature):
    fig = radviz(
        cfg.dataframe,
        utils.get_categories(cfg.dataframe)["Inputs"],
        colored_feature = colored_feature,
        limits = "percentage"
    )

    return fig



app.run(debug=True)
