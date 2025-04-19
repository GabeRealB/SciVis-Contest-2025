import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

def load_data_to_dataframe(filepath="../../data/Dataset.txt", encoding="latin-1"):
    """
    Loads data from a text file into a Pandas DataFrame.
    Attempts to convert all columns to numeric, replacing non-numeric values with NaN.
    Optionally filters out columns with too many NaN values.
    """
    try:
        # Read the data from the file with specified encoding
        with open(filepath, "r", encoding=encoding) as f:
            lines = f.readlines()

        # Extract the header row
        header = lines[0].strip().split("\t")

        # Extract the data rows
        data = lines[1:]

        # Split each data line into fields
        data = [[field.strip() for field in line.strip().split("\t")] for line in data]

        # Create the DataFrame
        df = pd.DataFrame(data, columns=header)

        # Replace "nan" strings with NaN values
        df = df.replace("nan", np.nan)

        # Attempt to convert all columns to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        nan_threshold = 0.5  # Filter out columns with > 50% NaN values
        for col in df.columns:
            if df[col].isnull().sum() / len(df) > nan_threshold:
                print("DROP",col,"nan percentage",df[col].isnull().sum() / len(df))
                df = df.drop(col, axis=1)  # Drop the column

        return df

    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def get_categories(df):
    """ Get a mapping for the columns that are semantically connected
    """
    input_cols = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]
    chem_cols = ["Al", "Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"]
    micro_cols = [
        c
        for c in df.columns
        if c.startswith("Vf_")
        or c.startswith("T_")
        or c.startswith("eut.")
        or c.startswith("delta_T")
        or c.strip() == "CSC"
    ]
    property_cols = [
        "YS(MPa)",
        "hardness(Vickers)",
        "CTEvol(1/K)(20.0-300.0°C)",
        "Density(g/cm3)",
        "Volume(m3/mol)",
        "El.conductivity(S/m)",
        "El. resistivity(ohm m)",
        "heat capacity(J/(mol K))",
        "Therm.conductivity(W/(mK))",
        "Therm. diffusivity(m2/s)",
        "Therm.resistivity(mK/W)",
        "Linear thermal expansion (1/K)(20.0-300.0°C)",
        "Technical thermal expansion (1/K)(20.0-300.0°C)",
    ]

    existing_columns = set(df.columns)

    filtered_input_cols = [col for col in input_cols if col in existing_columns]
    filtered_chem_cols = [col for col in chem_cols if col in existing_columns]
    filtered_property_cols = [col for col in property_cols if col in existing_columns]

    category_dict = {
        "Inputs": filtered_input_cols,
        "Chemistry": filtered_chem_cols,
        "Microstructure": micro_cols,
        "Properties": filtered_property_cols,
    }

    return category_dict

def get_subset_df(df,num_rows=5000):
    return df.head(50000)


def normalize(df):
    return pd.DataFrame(
        StandardScaler().fit_transform(df.copy()),
        columns=df.columns,
        index=df.index
    )


def simplify_data(df, k, algorithm='kmeans', output_dir='../../data'):

    # Test if given algorithm is supported
    supported_algorithms = ['kmeans']
    if algorithm not in supported_algorithms:
        raise ValueError(f"'{algorithm}' is not supported.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[numeric_cols].fillna(df.mean())

    if algorithm == 'kmeans':
        clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusterer.fit(df)
        centers = clusterer.cluster_centers_
    else:
        centers = []

    # Simplify the data frame
    simplified_df = pd.DataFrame(centers, columns=df.columns)

    # Save the data frame to a file
    filename = os.path.join(output_dir, f"Dataset-{k}.txt")
    simplified_df.to_csv(filename, sep='\t', index=False)

    print(f"Simplified data frame with {k} clusters was successfully stored in '{filename}'.")

    return simplified_df


def plot_correlation_scatter_matrix(df, columns=None, method='pearson', figsize=(18, 14),
                                    cmap='coolwarm', save_path=None):
    """
    Creates a matrix showing correlation coefficients in the upper triangle
    and scatter plots between the corresponding variables in the lower triangle.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame for which the correlation matrix will be created
    columns : list or None, default=None
        List of columns to include in the matrix.
        If None, all numeric columns will be used.
    method : str, default='pearson'
        The method for calculating correlation:
        - 'pearson': Standard correlation coefficient
        - 'kendall': Kendall Tau correlation coefficient
        - 'spearman': Spearman rank correlation
    figsize : tuple, default=(18, 14)
        Size of the figure (width, height) in inches
    cmap : str, default='coolwarm'
        Color palette for the correlation matrix
    save_path : str or None, default=None
        If specified, the figure will be saved at this path

    Returns:
    --------
    matplotlib.figure.Figure
        The created Matplotlib figure
    """
    # Select columns to use
    if columns is None:
        # Use only numeric columns
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        # Check if all specified columns exist in the DataFrame
        non_existing = [col for col in columns if col not in df.columns]
        if non_existing:
            raise ValueError(f"The following columns do not exist in the DataFrame: {', '.join(non_existing)}")

    # Limit the number of columns to ensure readability
    if len(columns) > 15:
        print(f"Warning: {len(columns)} columns were selected. The matrix might be cluttered.")

    # Create a subset of the DataFrame with the selected columns
    df_subset = df[columns].copy()

    # Handle NaN values - temporarily fill with mean for visualization
    df_subset_filled = df_subset.fillna(df_subset.mean())

    # Calculate correlation matrix
    corr_matrix = df_subset_filled.corr(method=method)

    # Number of columns
    n = len(columns)

    # Create a figure with subplots
    fig, axes = plt.subplots(nrows=n, ncols=n, figsize=figsize)

    # Color palette for correlation values
    cmap_obj = cm.get_cmap(cmap)
    norm = Normalize(vmin=-1, vmax=1)

    # For each subplot
    for i in range(n):
        for j in range(n):
            # Remove axis labels for inner subplots
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

            # Add labels only at the edges
            if i == n - 1:  # Last row
                axes[i, j].set_xlabel(columns[j], fontsize=10, rotation=45, ha='right')
            if j == 0:  # First column
                axes[i, j].set_ylabel(columns[i], fontsize=10, rotation=0, ha='right')

            # Upper triangle: Correlation coefficients
            if i < j:
                corr_val = corr_matrix.iloc[i, j]
                axes[i, j].text(0.5, 0.5, f'{corr_val:.2f}',
                                ha='center', va='center', fontsize=12,
                                color='white' if abs(corr_val) > 0.5 else 'black')
                axes[i, j].set_facecolor(cmap_obj(norm(corr_val)))

            # Main diagonal: Variable names
            elif i == j:
                axes[i, j].text(0.5, 0.5, columns[i],
                                ha='center', va='center', fontsize=11, fontweight='bold')
                axes[i, j].set_facecolor('lightgray')

            # Lower triangle: Scatter plots
            else:
                # Extract data for the scatter plot
                x = df_subset_filled[columns[j]].values
                y = df_subset_filled[columns[i]].values

                # Remove NaN values
                mask = ~np.isnan(x) & ~np.isnan(y)
                x = x[mask]
                y = y[mask]

                # Plot the data if available
                if len(x) > 0 and len(y) > 0:
                    # Calculate and plot the linear regression
                    corr_val = corr_matrix.iloc[i, j]
                    color = cmap_obj(norm(corr_val))

                    # Create a scatter plot with reduced point size and alpha
                    axes[i, j].scatter(x, y, s=3, alpha=0.3, color=color)

                    # Optional: Add linear regression line
                    if len(x) > 1:  # At least 2 points for a line
                        try:
                            z = np.polyfit(x, y, 1)
                            p = np.poly1d(z)
                            x_range = np.linspace(min(x), max(x), 100)
                            axes[i, j].plot(x_range, p(x_range), color='black', linewidth=1)
                        except Exception:
                            # Ignore errors in linear regression
                            pass

    # General figure adjustments
    plt.suptitle(f'Correlation Matrix with Scatter Plots ({method.capitalize()})', fontsize=16, y=0.92)
    plt.tight_layout(rect=[0, 0, 0.9, 0.9])  # Adjust layout, but leave space for title and colorbar

    # Add a color scale for correlation values
    cbar_ax = fig.add_axes([0.92, 0.3, 0.02, 0.4])  # Position [left, bottom, width, height]
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    cbar.set_label('Correlation Coefficient')

    # If a save_path is specified, save the figure
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation matrix with scatter plots has been saved at '{save_path}'.")

    # Return the figure
    return fig