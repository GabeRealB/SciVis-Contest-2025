from utils import *
import matplotlib.pyplot as plt

if __name__ == '__main__':
    df = load_data_to_dataframe(filepath="../../data/Dataset.txt")
    plot_correlation_scatter_matrix(df, columns=get_categories(df)["Inputs"], cmap="viridis", save_path="chemistry_correlation.png")

    plt.show()