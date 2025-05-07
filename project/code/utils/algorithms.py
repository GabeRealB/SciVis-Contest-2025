from typing import List

from python_tsp.exact import solve_tsp_dynamic_programming
import numpy as np
import pandas as pd



# Solves the Travelling Salesman Problem to compute a suitable order of features for a RadViz diagram
# Input: Pandas DataFrame with desired features (columns)
# Returns: List of feature names (as strings) in TSP-optimal order
def radviz_optimal_ft_order(df: pd.DataFrame) -> List[str]:
    features = list(df.columns)
    correlation_matrix = df.corr()
    distance_matrix = 1.0 - correlation_matrix.values

    permutation, distance = solve_tsp_dynamic_programming(distance_matrix)

    ordered_features = list(correlation_matrix.columns[list(permutation)])

    return ordered_features
