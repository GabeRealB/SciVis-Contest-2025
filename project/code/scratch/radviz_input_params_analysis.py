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
df["color"] = [0]*len(df) # add color id

count = 46376 

subset = df.iloc[0:count]

coloring = "6082[%]"
colors = [0]
c = 0
steps = 0 
for i in range(1, count):
    if subset.at[i, coloring] > subset.at[i - 1, coloring]:
        steps += 1
    if steps == 8:
        steps = 0
        c += 1
    colors.append(c)

subset["color"] = colors

radviz(
    subset[["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]", "color"]],
    limits="percentage",
    colored_feature = "color",
    dot_opacity = 1,
    dot_size = 5,
    title = "Input Parameters"
)

# List of columns to plot
columns = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

# Create figure and subplots
fig, axes = plt.subplots(nrows=6, ncols=1, figsize=(10, 12), sharex=True)

# Normalize id values for color mapping
norm = plt.Normalize(subset["color"].min(), subset["color"].max())
cmap = plt.cm.viridis

for ax, col in zip(axes, columns):
    sc = ax.scatter(subset["id"], subset[col], c=subset["color"], cmap=cmap, norm=norm, s=10, alpha=1)
    ax.set_ylabel(col)
    ax.grid(True)

axes[-1].set_xlabel("id")

# Add a shared colorbar
#fig.colorbar(sc, ax=axes, orientation='vertical', label='id')

plt.tight_layout()
plt.show()
