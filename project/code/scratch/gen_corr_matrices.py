import sys
import os
import warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt

from utils.utils import get_categories
from utils.cfg import original_dataframe
from plots.static.correlation_scatter_matrix import plot_correlation_scatter_matrix



ft_cats = get_categories(original_dataframe)
inpt_fts = ft_cats["Inputs"]
comp_fts = ft_cats["Chemistry"]
mcstr_fts = ft_cats["Microstructure"]
prop_fts = ft_cats["Properties"]

plot_correlation_scatter_matrix(columns=inpt_fts)
plt.show()
