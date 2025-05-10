import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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

fig.show()
