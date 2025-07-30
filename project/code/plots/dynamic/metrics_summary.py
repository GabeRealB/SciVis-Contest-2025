from plots.dynamic.framework import Panel
from dash import html, dcc
import plotly.graph_objs as go
import pandas as pd
import os
import json

# --- IMPORT CONFIG AND DATA ---
from utils.cfg import embeddings, DATA_DIR

# --- METRIC METADATA ---
METRIC_DIRECTION = {
    "Trustworthiness":       "high",
    "Continuity":            "high",
    "KNN Preservation":      "high",
    "Silhouette score":      "high",
    "Distance correlation":  "high",
    "Spearman distance correlation":"high",
    "Reconstruction R^2":    "high",
    "Stress":                "low",
    "Reconstruction MSE":    "low",
}
METRIC_USECASE = {
    "Trustworthiness": "local structure",
    "Continuity": "local structure",
    "Silhouette score": "cluster separation",
    "KNN Preservation": "nearest-neighbor preservation",
    "Distance correlation": "global structure",
    "Spearman distance correlation": "global structure",
    "Stress": "global metric preservation",
    "Reconstruction R^2": "autoencoder reconstruction",
    "Reconstruction MSE": "autoencoder reconstruction",
}

METRICS_BASE = os.path.join(DATA_DIR, "embedding_metrics")
def metrics_json_path(dimension, method, name):
    folder = os.path.join(METRICS_BASE, dimension, method)
    return os.path.join(folder, f"{name}.json")

def load_metrics(dim, method, name):
    path = metrics_json_path(dim, method, name)
    with open(path, "r") as f:
        return json.load(f)

def all_metrics_table():
    records = []
    for dim in sorted(embeddings.keys()):
        for method in sorted(embeddings[dim].keys()):
            for name, emb_df in embeddings[dim][method].items():
                try:
                    metrics = load_metrics(dim, method, name)
                except Exception as e:
                    print(f"Could not load metrics for {dim} {method} {name}: {e}")
                    continue
                for metric, (score, desc) in metrics.items():
                    records.append(dict(
                        Dimension=dim,
                        Method=method,
                        Name=name,
                        Metric=metric,
                        Score=score,
                        Desc=desc
                    ))
    df = pd.DataFrame(records)
    return df

# This will cache computed metrics at import for speed.
ALL_METRICS_DF = all_metrics_table()

def summarize_best_embeddings(df):
    lines = []
    for m in METRIC_DIRECTION:
        if m not in df.Metric.values: continue
        direction = METRIC_DIRECTION[m]
        tmp = df[df.Metric==m]
        if direction == "high":
            best = tmp.loc[tmp.Score.idxmax()]
        else:
            best = tmp.loc[tmp.Score.idxmin()]
        lines.append(
            html.Li([
                html.Strong(m+": "),
                f"{best.Name} ({best.Method}, dim={best.Dimension}, Score={best.Score:.4f})",
                html.Span(f" • Best for: {METRIC_USECASE.get(m, '')}", style={'color':'#666','fontSize':'0.9em'})
            ])
        )
    return lines

def plot_all_embeddings_bar(df, direction='high'):
    import plotly.express as px
    color_pal = px.colors.qualitative.Plotly
    sorted_metrics = [m for m,direction_ in METRIC_DIRECTION.items() if direction_ == direction and m in df.Metric.values]
    if not sorted_metrics: return go.Figure()
    filtered = df[df.Metric.isin(sorted_metrics)].copy()
    all_embeddings = sorted(filtered.apply(lambda r: f"{r['Name']} ({r['Method']}, {r['Dimension']})", axis=1).unique())
    group = filtered.groupby(['Name','Method','Dimension'])
    traces = []
    for i, ((name, method, dim), g) in enumerate(group):
        y = [g[g.Metric==m]['Score'].values[0] if m in g.Metric.values else None for m in sorted_metrics]
        descs = [g[g.Metric==m]['Desc'].values[0] if m in g.Metric.values else "" for m in sorted_metrics]
        label = f"{name} ({method}, {dim})"
        trace = go.Bar(
            x=sorted_metrics,
            y=y,
            name=label,
            marker_color=color_pal[i % len(color_pal)],
            hovertemplate=f"%{{y:.4f}}Method: {label}<extra></extra>"
        )
        traces.append(trace)
    fig = go.Figure(traces)
    fig.update_layout(
        barmode='group',
        xaxis_title=f"{direction.title()}-is-better Metrics",
        yaxis_title="Score",
        margin=dict(l=40, r=20, t=50, b=120),
        xaxis_tickangle=-30,
        hovermode="closest",          # <---- USE THIS!
        legend=dict(orientation="v", x=1.01, y=1)
    )
		
    return fig

class EmbeddingMetricsOverviewPanel(Panel):
    panel_type = "embedding-metrics-overview"

    def __init__(self, id=None, group='default'):
        super().__init__(title="Embedding Metrics Overview", id=id, group=group, width=2)

    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        high_better_fig = plot_all_embeddings_bar(ALL_METRICS_DF, direction="high")
        low_better_fig = plot_all_embeddings_bar(ALL_METRICS_DF, direction="low")
        summary = summarize_best_embeddings(ALL_METRICS_DF)
        content_div.children = html.Div([ 
            html.P("This panel summarizes computed metrics for all embeddings. "
                   "Metrics are grouped as 'the higher the better' (e.g. trustworthiness) or 'the lower the better' (e.g. stress)."),
            html.H4("Best Embeddings for Different Metrics"),
            html.Ul(summary),
            html.H4("Metrics: Higher is Better"),
            dcc.Graph(figure=high_better_fig),
            html.H4("Metrics: Lower is Better"),
            dcc.Graph(figure=low_better_fig),
        ])
        return base_layout