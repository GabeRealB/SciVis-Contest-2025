import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import dash
from dash import dcc, html


import utils.cfg as cfg
import utils.utils as utils

from plots.dynamic.radviz import radviz



fig = radviz(
    cfg.dataframe,
    utils.get_categories(cfg.dataframe)["Inputs"],
    colored_feature = "hardness(Vickers)",
    limits = "percentage",
    title = "Input Parameters (Color Encoded Hardness)"
)

app = dash.Dash(__name__)

app.layout = html.Div([
    dcc.Graph(
        id="radviz",
        figure=fig
    )
])

app.run(debug=True)
