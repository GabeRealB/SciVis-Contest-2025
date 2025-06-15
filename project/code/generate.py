from utils.clustering import *
from utils.cfg import *
from sklearn.preprocessing import StandardScaler

def generate_simplified_data():
    #simplify_data(original_dataframe, k=5000, algorithm='random')
    #simplify_data(original_dataframe, k=50000, algorithm='random')
    #simplify_data(original_dataframe, k=50, algorithm='kmeans')
    simplify_data(original_dataframe, k=[100_000, 50_000, 25_000, 12_500, 6_250, 3_125, 1_562, 500], algorithm='kmeans')
    
    #simplify_data(original_dataframe, k=50000, algorithm='kmeans')
    #simplify_data(original_dataframe, k=5000, algorithm='dbscan')
    #simplify_data(original_dataframe, k=50000, algorithm='dbscan')
    #simplify_data(original_dataframe, k=5000, algorithm='hierarchical')
    #simplify_data(original_dataframe, k=5000, algorithm='hierarchical')

def generate_dim_reductions_for_all():
    """
    Reduziert original_dataframe (aus cfg.py) mit PCA und UMAP und speichert die Ergebnisse als Dataset-pca.txt und Dataset-umap.txt im data-Verzeichnis.
    Die Daten werden vorher normalisiert.
    """
    import pandas as pd
    from sklearn.decomposition import PCA
    import umap

    df = original_dataframe.copy()
    X = df.values
    # Normalisierung
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    output_pca_path = data('Dataset-pca.txt')
    output_umap_path = data('Dataset-umap.txt')

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df_pca = pd.DataFrame(X_pca, columns=['PCA1', 'PCA2'])
    df_pca.to_csv(output_pca_path, sep='\t', index=False)

    # UMAP
    reducer = umap.UMAP(n_components=2, random_state=42)
    X_umap = reducer.fit_transform(X_scaled)
    df_umap = pd.DataFrame(X_umap, columns=['UMAP1', 'UMAP2'])
    df_umap.to_csv(output_umap_path, sep='\t', index=False)

    print(f"PCA und UMAP Dateien wurden erstellt: {output_pca_path}, {output_umap_path}")

if __name__ == '__main__':
    generate_simplified_data()
    #generate_dim_reductions_for_all()