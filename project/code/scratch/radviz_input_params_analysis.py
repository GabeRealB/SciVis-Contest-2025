import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import utils.utils as utils
from plots.static.radviz import radviz



df = utils.load_data_to_dataframe()
df["id"] = range(len(df)) # add row id

radviz(
    df[["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]", "id"]],
    limits="percentage",
    colored_feature = "id",
    dot_opacity = 0.1,
    title = "Input Parameters"
)
