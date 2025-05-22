import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform

def analyze_dataframe(df, sample_size=None):
    """
    Analysiert ein DataFrame und gibt die Varianz, Durchschnitt und durchschnittliche Distanz
    zwischen den Datenpunkten aus.

    Parameters:
    -----------
    df : pandas.DataFrame
        Das zu analysierende DataFrame. Sollte nur numerische Werte enthalten.
    sample_size : int, optional
        Falls angegeben und kleiner als die Anzahl der Zeilen im DataFrame,
        wird eine zufällige Stichprobe der Datenpunkte für die Distanzberechnung verwendet.
        Dies ist nützlich für sehr große DataFrames, um die Berechnungszeit zu reduzieren.

    Returns:
    --------
    dict
        Ein Dictionary mit den berechneten Statistiken
    """
    # Prüfen, ob DataFrame nur numerische Werte enthält
    if not all(pd.api.types.is_numeric_dtype(df[col]) for col in df.columns):
        print("Warnung: Einige Spalten enthalten nicht-numerische Werte. Diese werden übersprungen.")
        df = df.select_dtypes(include=['number'])

    # Berechnung der Varianz für jede Spalte
    variances = df.var(axis=0)
    avg_variance = variances.mean()

    # Berechnung des Durchschnitts für jede Spalte
    averages = df.mean(axis=0)

    # Berechnung der durchschnittlichen Distanz zwischen den Punkten
    # Bei großen DataFrames kann die Distanzberechnung sehr speicher- und zeitintensiv sein
    if sample_size is not None and len(df) > sample_size:
        print(f"Stichprobe von {sample_size} Punkten wird für die Distanzberechnung verwendet.")
        sample_df = df.sample(n=sample_size, random_state=42)
        distances = pdist(sample_df.values, metric='euclidean')
    else:
        distances = pdist(df.values, metric='euclidean')

    avg_distance = np.mean(distances)

    # Ergebnisse ausgeben
    print("\n===== DATAFRAME ANALYSE =====")
    print(f"Anzahl der Datenpunkte: {len(df)}")
    print(f"Anzahl der Dimensionen: {len(df.columns)}")
    print("\n--- Varianz ---")
    print(f"Durchschnittliche Varianz über alle Features: {avg_variance:.4f}")
    print("Varianz pro Feature:")
    for col, var in variances.items():
        print(f"  {col}: {var:.4f}")

    print("\n--- Durchschnitte ---")
    print("Durchschnitt pro Feature:")
    for col, avg in averages.items():
        print(f"  {col}: {avg:.4f}")

    print("\n--- Distanzen ---")
    print(f"Durchschnittliche euklidische Distanz zwischen den Punkten: {avg_distance:.4f}")
    print(f"Minimale Distanz: {np.min(distances):.4f}")
    print(f"Maximale Distanz: {np.max(distances):.4f}")

    return {
        "avg_variance": avg_variance,
        "variances": variances,
        "averages": averages,
        "avg_distance": avg_distance,
        "min_distance": np.min(distances),
        "max_distance": np.max(distances)
    }