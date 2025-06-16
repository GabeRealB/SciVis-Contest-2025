import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dash
from dash import html

from plots.dynamic.radviz import RadVizViewer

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

ft_categories = utils.get_categories(df)
ft_categories["Chemistry (without Al)"] = [i for i in ft_categories["Chemistry"] if i != "Al"]
ft_categories["Chemistry (without Al, order manually optimized)"] = ["Si", "Ni", "Cu", "Ti", "Zn", "Mg", "Cr", "Mn", "Zr", "V", "Fe"]
ft_categories["Some Properties"] = ["CSC", "YS(MPa)", "hardness(Vickers)", "Density(g/cm3)", "Volume(m3/mol)", "El.conductivity(S/m)"]
ft_categories["Microstructure (Volume Fractions)"] = [c for c in df.columns if c.startswith("Vf_")]


radviz = RadVizViewer(app, dataframes, ft_categories, "test-radviz") 

app.layout = html.Div([
    radviz.layout()
]) 

app.run(debug=True)
