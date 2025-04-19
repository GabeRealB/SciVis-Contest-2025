import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt

import utils.utils as utils



DEBUG_MODE = False
DATA_FILE = "../data/Dataset_VisContest_Rapid_Alloy_development_v3.txt"
OUTPUT_DIR = "../out"
DATA_FRAME = utils.load_data_to_dataframe(DATA_FILE)
if DEBUG_MODE:
    DATA_FRAME = DATA_FRAME.head(5000)



def radviz(features: List[str], limits: dict[str, tuple[float, float]], title: str, filename: str) -> None:
    df = DATA_FRAME[features]
    
    min_row = df.min()
    max_row = df.max()

    df.loc[len(df)] = min_row
    df.loc[len(df)] = max_row

    for c in limits:
        df.loc[len(df)-2, c] = limits[c][0]
        df.loc[len(df)-1, c] = limits[c][1]
    
    df["Category"] = "Datapoints"

    df.loc[len(df)-2, "Category"] = ""
    df.loc[len(df)-1, "Category"] = ""
    
    fig, ax = plt.subplots()
    pd.plotting.radviz(df, "Category", ax, color=["blue", "#00000000"])
    ax.axis("off")
    plt.title(title)
    plt.legend().remove()
    plt.savefig(os.path.join(OUTPUT_DIR, filename + ".png"))
    plt.close()


def radviz_percentages(features: List[str], title: str, filename: str) -> None:
    limits: dict[str, tuple[float, float]] = {}
    for f in features:
        limits[f] = (0, 100)
    radviz(features, limits, title, filename)


def radviz_composition_all() -> None:
    radviz_percentages(
        ["Si", "Al", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"], 
        "Chemical Composition", 
        "radviz_composition"
    )


def radviz_composition_no_al() -> None:
    radviz_percentages(
        ["Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"], 
        "Chemical Composition (without Al)", 
        "radviz_composition_no_al"
    )


def radviz_input_params() -> None:
    radviz_percentages(
        ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"], 
        "Input Parameters", 
        "radviz_input"
    )


def radviz_properties() -> None:
    radviz(
        ["CSC", "YS(MPa)", "hardness(Vickers)", "Density(g/cm3)", "Volume(m3/mol)", "El.conductivity(S/m)"],
        {},
        "Some Properties",
        "radviz_properties"
    )
