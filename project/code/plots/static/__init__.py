from correlation_scatter_matrix import *

if __name__ == '__main__':
    plot_correlation_scatter_matrix(columns=get_categories(dataframe)["Inputs"], cmap="viridis", save_path="matrix")
    plt.show()