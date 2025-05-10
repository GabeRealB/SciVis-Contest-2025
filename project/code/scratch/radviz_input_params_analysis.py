import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import matplotlib.pyplot as plt
import pandas as pd

import utils.utils as utils
from plots.static.radviz import radviz



df = utils.load_data_to_dataframe()
df["id"] = range(len(df)) # add row id
subset = df.iloc[0:len(df)]
subset = pd.concat([subset, df.iloc[[ 0]]])
subset = pd.concat([subset, df.iloc[[-1]]])

radviz(
    subset[["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]", "id"]],
    limits="percentage",
    colored_feature = "id",
    dot_opacity = 0.1,
    title = "Input Parameters"
)

subset = subset.iloc[:-2]

# List of columns to plot
columns = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

# Create figure and subplots
fig, axes = plt.subplots(nrows=6, ncols=1, figsize=(10, 12), sharex=True)

# Normalize id values for color mapping
norm = plt.Normalize(df["id"].min(), df["id"].max())
cmap = plt.cm.viridis

for ax, col in zip(axes, columns):
    sc = ax.scatter(subset["id"], subset[col], c=subset["id"], cmap=cmap, norm=norm, s=1, alpha=0.1)
    ax.set_ylabel(col)
    ax.grid(True)

axes[-1].set_xlabel("id")

# Add a shared colorbar
#fig.colorbar(sc, ax=axes, orientation='vertical', label='id')

plt.tight_layout()
plt.show()
