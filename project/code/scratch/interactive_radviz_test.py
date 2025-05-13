import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html

from plots.dynamic.radviz import RadViz 



app = dash.Dash(__name__)
radviz = RadViz(app, "test-radviz") 

app.layout = html.Div([
    radviz.layout()
]) 

app.run(debug=True)
