import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt

import cfg



def radviz(features: List[str], limits: dict[str, tuple[float, float]] = None, title: str = None, filename: str = None) -> None:
    df = cfg.df()[features]
    
    if limits:
        min_row = df.min()
        max_row = df.max()

        df.loc[len(df)] = min_row
        df.loc[len(df)] = max_row

        for c in limits:
            df.loc[len(df)-2, c] = limits[c][0]
            df.loc[len(df)-1, c] = limits[c][1]
    
    df["Category"] = "Datapoints"
    
    if limits:
        df.loc[len(df)-2, "Category"] = ""
        df.loc[len(df)-1, "Category"] = ""
    
    fig, ax = plt.subplots()
    pd.plotting.radviz(df, "Category", ax, color=["blue", "#00000000"])
    ax.axis("off")
    plt.title(title)
    plt.legend().remove()
    
    if filename:
        plt.savefig(os.path.join(cfg.OUTPUT_DIR, filename + ".png"))
    else:
        plt.show()

    plt.close()


def radviz_percentages(features: List[str], title: str = None, filename: str = None) -> None:
    limits: dict[str, tuple[float, float]] = {}
    for f in features:
        limits[f] = (0, 100)
    radviz(features, limits, title, filename)


def radviz_composition_all(filename: str = None) -> None:
    radviz_percentages(
        ["Si", "Al", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"], 
        "Chemical Composition",
        filename
    )


def radviz_composition_no_al(filename: str = None) -> None:
    radviz_percentages(
        ["Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"], 
        "Chemical Composition (without Al)",
        filename
    )


def radviz_input_params(filename: str = None) -> None:
    radviz_percentages(
        ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"], 
        "Input Parameters",
        filename
    )


def radviz_properties(filename: str = None) -> None:
    radviz(
        ["CSC", "YS(MPa)", "hardness(Vickers)", "Density(g/cm3)", "Volume(m3/mol)", "El.conductivity(S/m)"],
        {},
        "Some Properties",
        filename
    )
