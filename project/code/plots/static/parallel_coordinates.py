import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt

import utils.utils as utils
import utils.cfg as cfg



def parallel_coordinates(features: List[str], title: str = None, filename: str = None) -> None:
    df = cfg.dataframe[features]
    df["Class"] = "Datapoints"

    pd.plotting.parallel_coordinates(df, "Class")
    if title:
        plt.title(title)
    
    if filename:
        plt.savefig(os.path.join(cfg.OUTPUT_DIR, filename + ".png"))
    else:
        plt.show()
    
    plt.close()


def parallel_coordinates_for_category(category: str, title: str = None, filename: str = None) -> None:
    parallel_coordinates(utils.get_categories(cfg.dataframe)[category], title, filename)
