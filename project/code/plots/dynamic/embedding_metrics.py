import os
import numpy as np
import plotly.graph_objects as go
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc 
from utils.cfg import embeddings,DATA_DIR  , zscored_dataframe 
 
from tqdm import tqdm
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "6" 

import os
import json
X = zscored_dataframe.values
METRICS_BASE = os.path.join(DATA_DIR , "embedding_metrics")


def get_embedding_coordinate_cols(df, dim=2):
    # Accept only columns ending in *_[1,2,(3)] but exclude those containing 'std'
    coord_cols = []
    for d in range(1, dim+1):
        for col in df.columns:
            if col.lower().endswith(f'_{d}') and 'std' not in col.lower():
                coord_cols.append(col)
    if len(coord_cols) != dim:
        # Fallback: select first dim columns that aren't junk
        coord_cols = [col for col in df.columns if (col not in ['orig_idx', 'label', 'class', 'target'] and 'std' not in col.lower())][:dim]
    assert len(coord_cols) == dim, \
        f"Couldn't find {dim} coords in columns {df.columns.tolist()}"
    return coord_cols

def evaluate_embedding(
    X, X_emb, X_recon=None, labels=None, n_neighbors=5, pairwise_sample=2000, random_state=0
):
    """
    Compute embedding metrics, using a random subsample for all-pairs stuff.
    """
    import numpy as np
    rng = np.random.RandomState(random_state)
    n = X.shape[0]
    if pairwise_sample is not None and n > pairwise_sample:
        idx = rng.choice(n, pairwise_sample, replace=False)
        X_pw = X[idx]
        X_emb_pw = X_emb[idx]
    else:
        X_pw = X
        X_emb_pw = X_emb

    results = {}
 
    try:
        tw = trustworthiness(X_pw, X_emb_pw, n_neighbors=min(n_neighbors, X_pw.shape[0]-1))
        results['Trustworthiness'] = (tw, "Fraction of local neighborhoods in original space preserved in the embedding (1=perfect).")
    except Exception as e: print("Trustworthiness failed:", e)

    try:
        cont = continuity(X_pw, X_emb_pw, n_neighbors=min(n_neighbors, X_pw.shape[0]-1))
        results['Continuity'] = (cont, "Fraction of neighborhoods in the embedding that exist in original space (1=perfect).")
    except Exception as e: print("Continuity failed:", e)
    try:
        orig_dist = pdist(X_pw)
        emb_dist = pdist(X_emb_pw)
        stress = np.sqrt(np.sum((orig_dist - emb_dist) ** 2) / np.sum(orig_dist ** 2))
        results['Stress'] = (stress, "Normalized root mean squared error between original and embedded pairwise distances (lower=better).")
    except Exception as e: print("Stress failed:", e)
    try:
        knnp = knn_preservation(X_pw, X_emb_pw, n_neighbors=min(n_neighbors, X_pw.shape[0]-1))
        results['KNN Preservation'] = (knnp, "Average fraction of nearest neighbors preserved (1=all preserved).")
    except Exception as e: print("KNN preservation failed:", e)

    # --- metrics requiring pdist (global structure) ---
    try:
        dcor = pearsonr(pdist(X_pw), pdist(X_emb_pw))[0]
        results['Distance correlation'] = (dcor, "Pearson correlation between all pairwise distances (1=perfect global structure preservation).")
    except Exception as e: print("Distance correlation failed:", e)
    try:
        sdcor = spearmanr(pdist(X_pw), pdist(X_emb_pw)).correlation
        results['Spearman distance correlation'] = (sdcor, "Spearman (rank-based) correlation between pairwise distances (robust to scaling).")
    except Exception as e: print("Spearman distance correlation failed:", e)

    if X_recon is not None:
        try:
            mse = mean_squared_error(X_pw, X_recon)
            r2 = r2_score(X_pw, X_recon)
            results['Reconstruction MSE'] = (mse, "Mean squared error between original and reconstructed data (lower is better).")
            results['Reconstruction R^2'] = (r2, "Coefficient of determination for reconstruction (1 is perfect).")
        except Exception as e: print("Reconstruction failed:", e)

    if labels is not None and X_emb_pw.shape[1]>1:
        try:
            sil = silhouette_score(X_emb_pw, labels[idx] if n > pairwise_sample else labels)
            results["Silhouette score"] = (sil, "Separation and tightness of clusters in embedding, if labels are given (higher is better).")
        except Exception as e: print("Silhouette failed:", e)

    return results

def metrics_json_path(dimension, method, name):
    folder = os.path.join(METRICS_BASE, dimension, method)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{name}.json")

def save_metrics(metrics, dim, method, name):
    path = metrics_json_path(dim, method, name)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[METRICS] Saved metrics: {path}")

def load_metrics(dim, method, name):
    path = metrics_json_path(dim, method, name)
    with open(path, "r") as f:
        return json.load(f)

def metrics_exist(dim, method, name):
    return os.path.exists(metrics_json_path(dim, method, name))

def knn_preservation(X, X_emb, n_neighbors=5):
    nn1 = NearestNeighbors(n_neighbors=n_neighbors+1).fit(X)
    nn2 = NearestNeighbors(n_neighbors=n_neighbors+1).fit(X_emb)
    inds_X = nn1.kneighbors(return_distance=False)[:,1:]
    inds_Xemb = nn2.kneighbors(return_distance=False)[:,1:]
    preserved = [len(set(a).intersection(set(b))) / n_neighbors
                 for a, b in zip(inds_X, inds_Xemb)]
    return float(np.mean(preserved))

def continuity(X, X_emb, n_neighbors=5):
    n = X.shape[0]
    nn1 = NearestNeighbors(n_neighbors=n_neighbors+1).fit(X)
    nn2 = NearestNeighbors(n_neighbors=n_neighbors+1).fit(X_emb)
    inds_X = nn1.kneighbors(return_distance=False)[:, 1:]
    inds_Xemb = nn2.kneighbors(return_distance=False)[:, 1:]
    ranks = np.zeros((n, n), dtype=int)
    for i in range(n):
        for rank, j in enumerate(np.argsort(np.linalg.norm(X_emb[i,:]-X_emb, axis=1))):
            ranks[i, j] = rank
    loss = 0
    for i in range(n):
        for v in set(inds_X[i]) - set(inds_Xemb[i]):
            loss += ranks[i,v] - n_neighbors
    continuity_val = 1 - (2/(n*n_neighbors*(2*n - 3*n_neighbors - 1))) * loss
    return continuity_val


print("Precomputing metrics for all available embeddings...")

for dim in tqdm(sorted(embeddings.keys()), desc="Dims"):
    for method in tqdm(sorted(embeddings[dim].keys()), desc=f"Method {dim}", leave=False):
        for name in tqdm(sorted(embeddings[dim][method].keys()), desc=f"Name {dim}/{method}", leave=False):
            if metrics_exist(dim, method, name):
                print(f"  [Cache hit] metrics for {dim}/{method}/{name} already exist. Skipping.")
            else:
                emb_df = embeddings[dim][method][name]
                try:
                    if '2' in dim:
                        n_dim = 2
                    elif '3' in dim:
                        n_dim = 3
                    else:
                        # fallback on auto-detect
                        coord_cols_guess = [col for col in emb_df.columns if (col not in ['orig_idx','label','class','target']) and ('std' not in col.lower())]
                        n_dim = len(coord_cols_guess)
                        print(f"Auto-detected n_dim for {dim}/{method}/{name}: {n_dim}")
                        if n_dim not in (2,3):
                            raise ValueError(f"Unknown embedding dimension string: {dim}, and could not infer from columns: {emb_df.columns.tolist()}")
                    coord_cols = get_embedding_coordinate_cols(emb_df, n_dim)
                except Exception as e:
                    print(f"Failed to extract coordinates for {dim}/{method}/{name}. Error: {e}")
                    continue
                emb_arr = emb_df[coord_cols].values
                print(f"Computing metrics for {dim} / {method} / {name} using columns: {coord_cols}")

                print(f" emb_arr shape: {emb_arr.shape}, min: {emb_arr.min()}, max: {emb_arr.max()}, sum: {emb_arr.sum()}")
                print(f" Sample rows (first 3):\n{embeddings[dim][method][name].head()}")
                try:
                    
                    metrics = evaluate_embedding(X, emb_arr) 
                    save_metrics(metrics, dim, method, name)
                    print(f"  [Computed] metrics for {dim}/{method}/{name}")
                except Exception as e:
                    print(f"  [ERROR] Could not compute metrics for {dim}/{method}/{name} ({e})")


		



# --- UI COMPONENTS ---

def get_dims_methods_names():
    dims = sorted(embeddings.keys())
    methods = []
    names = []
    if dims:
        methods = sorted(embeddings[dims[0]].keys())
        if methods:
            names = sorted(embeddings[dims[0]][methods[0]].keys())
    return dims, methods, names

def get_methods_names_for_dim(dim):
    methods = sorted(embeddings[dim].keys())
    names = []
    if methods:
        names = sorted(embeddings[dim][methods[0]].keys())
    return methods, names

def get_names_for_dim_method(dim, method):
    return sorted(embeddings[dim][method].keys())

def metric_labels_and_descs(metrics_1, metrics_2):
    # Ensures consistent bar order and label-descr
    all_keys = list(dict.fromkeys(list(metrics_1.keys()) + list(metrics_2.keys())))
    labels = [k for k in all_keys]
    descs = [metrics_1.get(k, (None,""))[1] if k in metrics_1 else metrics_2.get(k,(None,""))[1] for k in labels]
    return labels, descs

def make_metric_barplot(metrics_1, metrics_2, name_1, name_2):
    labels, descs = metric_labels_and_descs(metrics_1, metrics_2)
    y1 = [metrics_1.get(lbl, (None,None))[0] for lbl in labels]
    y2 = [metrics_2.get(lbl, (None,None))[0] for lbl in labels]
    hover1 = [f"{desc}<b>{name_1}:</b> {v:.4f}" if v is not None else desc for v,desc in zip(y1,descs)]
    hover2 = [f"{desc}<b>{name_2}:</b> {v:.4f}" if v is not None else desc for v,desc in zip(y2,descs)]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=y1, marker=dict(color="#1976D2"),
        name=name_1, hovertext=hover1, hoverinfo="text"
    ))
    fig.add_trace(go.Bar(
        x=labels, y=y2, marker=dict(color="#D32F2F"),
        name=name_2, hovertext=hover2, hoverinfo="text"
    ))
    fig.update_layout(
        barmode='group',
        title="Embedding Metric Comparison",
        xaxis_title="Metric",
        yaxis_title="Score",
        legend_title="Embedding",
        margin=dict(l=40, r=20, t=50, b=120),
        xaxis_tickangle=-30,
        hovermode="x unified"
    )
    return fig

def make_metric_table(metrics, side, offset=100):
    # metrics: dict of {metric: (score, desc)}
    rows = []
    for i, (name, (val, desc)) in enumerate(metrics.items()):
        label = html.Span([
            name,
            html.Sup("🛈", id={'type': f'metric-help-{side}', 'index': i+offset})
        ])
        dcomp = dbc.Tooltip(desc, target={'type': f'metric-help-{side}', 'index': i+offset}, placement='right', style={"fontSize":"0.9em"})
        rows.append(html.Tr([
            html.Td(label),
            html.Td(f"{val:.4f}" if val is not None else ""),
            html.Td(dcomp)
        ]))
    return html.Table(rows, style={'width':'100%'})

def create_metric_compare_layout():
    dims, methods, names = get_dims_methods_names()
    return html.Div([
        html.Div([
            html.H4("Embedding A"),
            html.Label("Dimension:"),
            dcc.Dropdown(
                id='cmp-metrics-dim-A', options=[{'label':d, 'value':d} for d in dims], value=dims[0] if dims else None, clearable=False
            ),
            html.Label("Method:"),
            dcc.Dropdown(
                id='cmp-metrics-method-A', options=[{'label':m, 'value':m} for m in methods], value=methods[0] if methods else None, clearable=False
            ),
            html.Label("Name:"),
            dcc.Dropdown(
                id='cmp-metrics-name-A', options=[{'label':n, 'value':n} for n in names], value=names[0] if names else None, clearable=False
            ),
            html.Div(id='cmp-metrics-table-A', style={'marginTop':'1em'})
        ], style={'width':'47%', 'display':'inline-block', 'verticalAlign':'top', 'padding':'10px','borderRight':'1px solid #eee'}),
        html.Div([
            html.H4("Embedding B (Comparison)"),
            html.Label("Dimension:"),
            dcc.Dropdown(
                id='cmp-metrics-dim-B', options=[{'label':d, 'value':d} for d in dims], value=dims[0] if dims else None, clearable=False
            ),
            html.Label("Method:"),
            dcc.Dropdown(
                id='cmp-metrics-method-B', options=[{'label':m, 'value':m} for m in methods], value=methods[0] if methods else None, clearable=False
            ),
            html.Label("Name:"),
            dcc.Dropdown(
                id='cmp-metrics-name-B', options=[{'label':n, 'value':n} for n in names], value=names[0] if names else None, clearable=False
            ),
            html.Div(id='cmp-metrics-table-B', style={'marginTop':'1em'})
        ], style={'width':'47%', 'display':'inline-block', 'verticalAlign':'top', 'padding':'10px','marginLeft':'3%'}),
        html.Div([
            dcc.Graph(id='cmp-metrics-barplot')
        ], style={'width': '100%', 'marginTop':'40px'})
    ])

# --- DASH CALLBACK WIRING ---

def register_callbacks_embedding_compare_panel(app):
    # -- update method and name dropdowns A --
    @app.callback(
        Output('cmp-metrics-method-A', 'options'),
        Output('cmp-metrics-method-A', 'value'),
        Input('cmp-metrics-dim-A', 'value'),
    )
    def update_methods_A(dim):
        if not dim:
            return [], None
        methods = sorted(embeddings[dim].keys())
        return [{'label':m,'value':m} for m in methods], methods[0] if methods else None

    @app.callback(
        Output('cmp-metrics-name-A', 'options'),
        Output('cmp-metrics-name-A', 'value'),
        Input('cmp-metrics-dim-A', 'value'),
        Input('cmp-metrics-method-A', 'value')
    )
    def update_names_A(dim, method):
        if not dim or not method:
            return [], None
        names = sorted(embeddings[dim][method].keys())
        return [{'label':n,'value':n} for n in names], names[0] if names else None

    # -- update method and name dropdowns B --
    @app.callback(
        Output('cmp-metrics-method-B', 'options'),
        Output('cmp-metrics-method-B', 'value'),
        Input('cmp-metrics-dim-B', 'value'),
    )
    def update_methods_B(dim):
        if not dim:
            return [], None
        methods = sorted(embeddings[dim].keys())
        return [{'label':m,'value':m} for m in methods], methods[0] if methods else None

    @app.callback(
        Output('cmp-metrics-name-B', 'options'),
        Output('cmp-metrics-name-B', 'value'),
        Input('cmp-metrics-dim-B', 'value'),
        Input('cmp-metrics-method-B', 'value')
    )
    def update_names_B(dim, method):
        if not dim or not method:
            return [], None
        names = sorted(embeddings[dim][method].keys())
        return [{'label':n,'value':n} for n in names], names[0] if names else None

    # -- compare barplot + tables --
    @app.callback(
        Output('cmp-metrics-barplot', 'figure'),
        Output('cmp-metrics-table-A', 'children'),
        Output('cmp-metrics-table-B', 'children'),
        Input('cmp-metrics-dim-A', 'value'), Input('cmp-metrics-method-A', 'value'), Input('cmp-metrics-name-A', 'value'),
        Input('cmp-metrics-dim-B', 'value'), Input('cmp-metrics-method-B', 'value'), Input('cmp-metrics-name-B', 'value'),
    )
    def compare_metrics(dimA, methodA, nameA, dimB, methodB, nameB):
        if not all([dimA, methodA, nameA, dimB, methodB, nameB]):
            return go.Figure(), None, None
        try:
            metrics_A = load_metrics(dimA, methodA, nameA)
            metrics_B = load_metrics(dimB, methodB, nameB)
        except Exception as e:
            return go.Figure(), html.Div(f"Metrics missing: {e}"), html.Div(f"Metrics missing: {e}")

        # union of all metric names
        all_labels = list(dict.fromkeys(list(metrics_A.keys()) + list(metrics_B.keys())))
        # filter out metrics missing on both sides
        labels = []
        for lbl in all_labels:
            if metrics_A.get(lbl, [None])[0] is not None or metrics_B.get(lbl, [None])[0] is not None:
                labels.append(lbl)
        if not labels:
            return go.Figure(), "No metrics", "No metrics"

        descs = [metrics_A.get(lbl, (None,""))[1] if lbl in metrics_A else metrics_B.get(lbl,(None,""))[1] for lbl in labels]
        y1 = [metrics_A.get(lbl, (None,None))[0] for lbl in labels]
        y2 = [metrics_B.get(lbl, (None,None))[0] for lbl in labels]

        hover1 = [f"{desc} <b>{nameA}:</b> {v:.4f}" if v is not None else desc for v,desc in zip(y1,descs)]
        hover2 = [f"{desc} <b>{nameB}:</b> {v:.4f}" if v is not None else desc for v,desc in zip(y2,descs)]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=labels, y=y1, marker=dict(color="#1976D2"),
            name=nameA, hovertext=hover1, hoverinfo="text"
        ))
        fig.add_trace(go.Bar(
            x=labels, y=y2, marker=dict(color="#D32F2F"),
            name=nameB, hovertext=hover2, hoverinfo="text"
        ))
        fig.update_layout(
            barmode='group', title="Embedding Metric Comparison",
            xaxis_title="Metric", yaxis_title="Score",
            legend_title="Embedding", margin=dict(l=40, r=20, t=50, b=120),
            xaxis_tickangle=-30, hovermode="x unified"
        )
        tableA = make_metric_table(metrics_A, "A", offset=1000)
        tableB = make_metric_table(metrics_B, "B", offset=2000)
        return fig, tableA, tableB
    
# panel wrapper
from plots.dynamic.framework import Panel

class EmbeddingComparisonPanel(Panel):
    panel_type = "embedding-metric-compare"
    def __init__(self, id=None, group='default'):
        super().__init__(title="Embedding Metric Comparison", id=id, group=group, width=2)

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = create_metric_compare_layout()
        return base_layout