import dash
from dash import html, dcc, Input, Output, no_update
import pandas as pd
import plotly.express as px
import os
import uuid

# ---------- Configuration ----------

BASE_DATA_DIR = r"/home/luser/repos/group-01/project/data"  # Adjust this path to your data folder
embedding_files = {
    'All Autoencoder Embeddings': os.path.join(BASE_DATA_DIR, 'all_autoencoder_embeddings_all_points.csv'),
    'All AE with PCA 2D': os.path.join(BASE_DATA_DIR, 'all_autoencoder_embeddings_with_pca2d.csv'),
    'Other AE 2D Variances': os.path.join(BASE_DATA_DIR, 'other_AE_embeddings_2d_with_variances.csv')
}

# Cache for loaded embeddings
_embedding_cache = {}

# ---------- Dash App Setup ----------

app = dash.Dash(__name__)
server = app.server

# Unique ID for embedding panel (just one here)
panel_id = str(uuid.uuid4())

app.layout = html.Div([
    html.H2("Embedding Visualization", style={'margin': '20px 0'}),

    dcc.Dropdown(
        id='embedding-file-dropdown',
        options=[{'label': name, 'value': path} for name, path in embedding_files.items()],
        value=list(embedding_files.values())[0],
        clearable=False,
        style={'width': '400px', 'marginBottom': '15px'}
    ),

    dcc.Dropdown(
        id='embedding-column-dropdown',
        placeholder='Select embedding dimensions',
        style={'width': '400px', 'marginBottom': '15px'},
        options=[],
        value=None
    ),

    dcc.Graph(id='embedding-graph'),
])

# ---------- Callbacks ----------

@app.callback(
    Output('embedding-column-dropdown', 'options'),
    Output('embedding-column-dropdown', 'value'),
    Input('embedding-file-dropdown', 'value'),
)
def update_embedding_columns(selected_file):
    if not selected_file or not os.path.isfile(selected_file):
        return [], None

    # Load CSV
    if selected_file not in _embedding_cache:
        try:
            df = pd.read_csv(selected_file)
            _embedding_cache[selected_file] = df
        except Exception as e:
            print(f"Error loading {selected_file}: {e}")
            return [], None
    else:
        df = _embedding_cache[selected_file]

    col_names = df.columns
    options = []
    # Detect pairs of columns like "embedding_1" and "embedding_2"
    for col in col_names:
        if col.endswith('_1') and (col[:-2] + '_2') in col_names:
            options.append({'label': col[:-2], 'value': col[:-2]})

    if options:
        return options, options[0]['value']
    return [], None


@app.callback(
    Output('embedding-graph', 'figure'),
    Input('embedding-file-dropdown', 'value'),
    Input('embedding-column-dropdown', 'value')
)
def update_embedding_plot(csv_file, embedding_name):
    if not csv_file or not embedding_name:
        return {}

    df = _embedding_cache.get(csv_file)
    if df is None:
        try:
            df = pd.read_csv(csv_file)
            _embedding_cache[csv_file] = df
        except Exception as e:
            print(f"Error loading {csv_file}: {e}")
            return {}

    x_col = embedding_name + '_1'
    y_col = embedding_name + '_2'
    if x_col not in df.columns or y_col not in df.columns:
        return {}

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        title=f"Embedding: {embedding_name}",
        template='plotly_white'
    )
    return fig

# ---------- Run the App ----------

if __name__ == '__main__':
    app.run(debug=True)