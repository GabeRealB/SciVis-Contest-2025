from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
import plotly.graph_objs as go
import numpy as np

class LatentExplorerPanel(SelectableOptionsPanel):
    panel_type = "latent_explorer"

    def __init__(self, id=None, group='default'):
        super().__init__(title="Latent Explorer", id=id, group=group, width=2)

    def get_layout(self, state=None):
        base_layout = super().get_layout(state=state)
        children = list(base_layout.children)
        # Layout: add main latent selector & plot below selection controls
        latent_control_and_plot = self.create_latent_component(state)
        # By convention, controls go after selection panel
        children.append(latent_control_and_plot)
        base_layout.children = children
        base_layout.style['position'] = 'relative'
        return base_layout

    def filter_model_options(self, embeddings):
        # Returns a list of dicts usable as Dash Dropdown options
        out = []
        for dim in embeddings:
            if dim == "other":
                continue
            for method in embeddings[dim]:
                for name in embeddings[dim][method]:
                    if "triple" in name.lower():
                        continue
                    label = f"{dim} | {method} | {name}"
                    value = f"{dim}::{method}::{name}"
                    out.append({"label": label, "value": value})
        return out

    def create_latent_component(self, state=None):
        state = state or {}
        model_options = self.filter_model_options(embeddings)
        default_model = model_options[0]["value"] if model_options else None
        all_attrs = [c for c in original_dataframe.columns if c not in ("index", "id")]

        return html.Div([
            dcc.Store(id={'type': 'panel-state-latent', 'index': self.id, 'group': self.group}),
            html.Div([
                html.Label("Embedding:"),
                dcc.Dropdown(
                    id={'type': 'latent-embedding-dropdown', 'index': self.id, 'group': self.group},
                    options=model_options,
                    value=state.get("selected_model", default_model),
                    clearable=False,
                    style={"minWidth": "270px"}
                ),
                html.Label("Multi-Attribute Coloring:"),
                dcc.Dropdown(
                    id={'type': 'latent-weightedattrs-dropdown', 'index': self.id, 'group': self.group},
                    options=[{'label': a, 'value': a} for a in all_attrs],
                    value=state.get("weighted_attrs", all_attrs[:2] if len(all_attrs) >= 2 else all_attrs),
                    multi=True,
                    style={'minWidth': '180px'}
                ),
                html.Label("Weights:"),
                dcc.Input(
                    id={'type': 'latent-weights-input', 'index': self.id, 'group': self.group},
                    value=state.get("weighted_weights", ','.join(['1'] * min(2, len(all_attrs)))),
                    type="text",
                    placeholder="Weights (comma separated)",
                    style={"minWidth": "115px", "marginLeft": "10px"}
                ),
            ], style={'display': 'flex', "gap": "12px", "marginBottom":"18px"}),
            dcc.Graph(
                id={'type': 'latent-plot', 'index': self.id, 'group': self.group},
                style={'height': '75vh', 'width': '100%', 'maxWidth': '100%'}
            ),
        ])

# ----------------------------------------
# Register callbacks (put in your Dash register init code):
# ----------------------------------------

def register_callbacks_latentexplorerpanel(app):
    @app.callback(
        Output({'type': 'latent-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
        [
            Input({'type': 'latent-embedding-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'latent-weightedattrs-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'latent-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'panel-state-latent', 'index': MATCH, 'group': MATCH}, 'data'),  # optional
        ]
    )
    def update_latent_plot(embedding_val, attrs, weights, panel_state):
        # Safe defaults:
        if not embedding_val:
            return go.Figure()
        try:
            dim, method, name = embedding_val.split("::")
        except Exception:
            return go.Figure()

        # Defensive for provided structure
        df = embeddings.get(dim, {}).get(method, {}).get(name, None)
        if df is None or len(df) == 0:
            return go.Figure()
        
        shown_indices = list(range(df.shape[0]))  # could later restrict in group mode
        plot_df = df

        # --- Coloring ---
        all_attrs = [c for c in original_dataframe.columns if c not in ("index", "id")]
        if not attrs or len(attrs) == 0:
            attrs = all_attrs[:2] if len(all_attrs) >= 2 else all_attrs
        attr_arrays = [original_dataframe.iloc[shown_indices][a].astype(float).values for a in attrs if a in original_dataframe.columns]
        # Parse weights
        try:
            weights_arr = [float(x.strip()) for x in (weights or "").split(",")]
        except Exception:
            weights_arr = []
        while len(weights_arr) < len(attr_arrays):
            weights_arr.append(1.0)
        weights_arr = np.array(weights_arr[:len(attr_arrays)])
        if weights_arr.sum() == 0:
            weights_arr = np.ones(len(attr_arrays))
        weights_arr = weights_arr / weights_arr.sum()
        # Normalize each attribute to [0,1]
        for i in range(len(attr_arrays)):
            arr = attr_arrays[i]
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            attr_arrays[i] = arr
        color_vals = np.sum([w * arr for w, arr in zip(weights_arr, attr_arrays)], axis=0)
        marker_kwargs = {
            'color': color_vals,
            'colorscale': 'Viridis',
            'colorbar': dict(title="Weighted Mean")
        }

        # --- 2D vs 3D
        if dim == "3d" and plot_df.shape[1] >= 3:
            cols = plot_df.columns[:3]
            fig = go.Figure(go.Scatter3d(
                x=plot_df[cols[0]], y=plot_df[cols[1]], z=plot_df[cols[2]],
                mode='markers',
                marker=marker_kwargs,
                hoverinfo='all'
            ))
            fig.update_layout(
                scene=dict(
                    xaxis_title=cols[0], yaxis_title=cols[1], zaxis_title=cols[2]
                ),
                height=800, width=1100,
                margin=dict(l=30, r=30, t=40, b=10),
                showlegend=False
            )
            fig.update_traces(marker_colorbar=dict(title="Weighted Mean"))
        else:
            # Use only first 2 columns
            cols = plot_df.columns[:2]
            fig = go.Figure(go.Scatter(
                x=plot_df[cols[0]], y=plot_df[cols[1]],
                mode='markers',
                marker=marker_kwargs,
                hoverinfo='all'
            ))
            fig.update_layout(
                xaxis_title=cols[0], yaxis_title=cols[1],
                height=700, width=900,
                margin=dict(l=30, r=30, t=40, b=10),
                showlegend=False
            )
        return fig