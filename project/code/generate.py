from utils.clustering import *
from utils.cfg import *
from plots.static.correlation_scatter_matrix import *
from plots.static.dendogram import plot_dendrogram

def generate_simplified_data():
    # simplify_data(original_dataframe, k=5000, algorithm='sample')
    # simplify_data(original_dataframe, k=50000, algorithm='sample')
    # simplify_data(original_dataframe, k=50, algorithm='kmeans')
    # simplify_data(original_dataframe, k=5000, algorithm='kmeans')
    simplify_data(original_dataframe, k=50000, algorithm='kmeans')
    simplify_data(original_dataframe, k=5000, algorithm='dbscan')
    simplify_data(original_dataframe, k=50000, algorithm='dbscan')

def generate_diagrams():
    plot_correlation_scatter_matrix(columns=get_categories(dataframe)["Properties"], cmap="viridis", save_path="matrix")
    plt.show()

    linkage_matrix, cluster_labels = hierarchical_cluster(dataframe, method='ward', n_clusters=3)

    fig = plot_dendrogram(linkage_matrix, dataframe, selected_dims=['Density(g/cm3)', 'hardness(Vickers)'],
                          cluster_labels=cluster_labels,
                          title="Beispiel Dendrogramm")

    plt.show()

if __name__ == '__main__':
    generate_simplified_data()