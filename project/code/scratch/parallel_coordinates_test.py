import sys
import os
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))



import plotly.express as px

import utils.cfg as cfg
import utils.utils as utils
cfg.dataframe = utils.load_data_to_dataframe().head(5000)

import plots.dynamic.parallel_coordinates as ipc



diagram = ipc.ParallelCoordinatesPlotly(
    cfg.dataframe,
    utils.get_categories(cfg.dataframe)["Inputs"],
    color = "hardness(Vickers)",
    color_scale = px.colors.diverging.Tealrose
)

diagram.fig.show()
