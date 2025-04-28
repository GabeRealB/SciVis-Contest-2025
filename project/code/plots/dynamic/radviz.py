from typing import List

from radviz_plotly import RadViz2D
import plotly.io as pio

import cfg



# TODO: Somehow this function only works for <990 records
def radviz(features: List[str]) -> None:
    df = cfg.DATA_FRAME[features].head(989)
    df["Category"] = "Datapoints"
    
    y = df["Category"]
    X = df.drop(["Category"], axis=1)
    
    RadViz2D(y, X, 1000)
