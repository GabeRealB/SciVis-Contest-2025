from dash import html, dcc, callback, Input, Output, State, MATCH, no_update
import plotly.graph_objs as go 
from plots.dynamic.framework import SelectableOptionsPanel  
from utils.cfg import embeddings  ,original_dataframe
import numpy as np
import pandas as pd  
from scipy.stats import binned_statistic_2d, multivariate_normal
from functools import lru_cache
import dash
import diskcache
cache = diskcache.Cache('./tmp/dash_heatmap_cache')

@cache.memoize()
def fast_grid_binned_disk(x, y, value, bins):
    from scipy.stats import binned_statistic_2d
    H, xedges, yedges, _ = binned_statistic_2d(
        np.asarray(x), np.asarray(y), np.asarray(value), statistic='mean', bins=bins)
    return H, xedges, yedges
    
class LatentExplorerPanel(SelectableOptionsPanel):
    panel_type = "vae_latent_explorer_faster"
    def __init__(self, id=None, group='default'):
        super().__init__(title="VAE Latent Explorer", id=id, group=group, width=2)

    def get_layout(self, state=None):
        base_layout = super().get_layout(state=state)
        children = list(base_layout.children)
        main_div = self.create_latent_component(state)
        children.append(main_div)
        base_layout.children = children
        return base_layout

    def create_latent_component(self, state=None):
        state = state or {}
        all_attrs = [c for c in original_dataframe.columns if c not in ("index", "id")]
        # Restrict dropdown to just these two:
        latent_options = []
        vae_choices = [("other", "AE", "BigVAE"), ("other", "AE", "OrderedVAE")]
        for dim, method, name in vae_choices:
            if dim in embeddings and method in embeddings[dim] and name in embeddings[dim][method]:
                label = f"{dim} | {method} | {name}"
                value = f"{dim}::{method}::{name}"
                latent_options.append({"label": label, "value": value})

        return html.Div([
            dcc.Store(id={'type': 'vae-latent-panel-state', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'current-indices', 'index': self.id, 'group': self.group}, data=None),
            html.Div([
                html.Label("Latent Embedding:"),
                dcc.Dropdown(
                    id={'type': 'vae-latent-embedding-dropdown', 'index': self.id, 'group': self.group},
                    options=latent_options,
                    value=state.get("embedding_sel", latent_options[0]["value"] if latent_options else None),
                    clearable=False,
                    style={"minWidth": "220px", "marginRight": "10px"}
                ),
                html.Label("Select attribute(s) for coloring:"),
                dcc.Dropdown(
                    id={'type': 'vae-latent-attr-dropdown', 'index': self.id, 'group': self.group},
                    options=[{'label': a, 'value': a} for a in all_attrs],
                    value=state.get("weighted_attrs", all_attrs[:2] if len(all_attrs) >= 2 else all_attrs),
                    multi=True,
                    style={"minWidth": "220px", "marginRight":"10px"}
                ),
                html.Label("Weights:"),
                dcc.Input(
                    id={'type': 'vae-latent-weights-input', 'index': self.id, 'group': self.group},
                    value=state.get("weighted_weights", ','.join(['1'] * min(2, len(all_attrs)))),
                    type='text',
                    placeholder="Weights (comma separated)",
                    style={"minWidth": "115px", "marginLeft": "10px"}
                ),
            ], style={'display': 'flex', "gap": "12px", "marginBottom":"18px"}),
            dcc.Graph(
                id={'type': 'vae-latent-plot3d', 'index': self.id, 'group': self.group},
                style={'height': '650px', 'width': '100%'}
            ),
            dcc.Graph(
                id={'type': 'vae-latent-heatmap', 'index': self.id, 'group': self.group},
                style={'height': '400px', 'width': '100%', 'marginTop': '16px'}
            ),
            html.Div(id={'type': 'vae-latent-topk', 'index': self.id, 'group': self.group}),
        ])

def safe_normalize(arr):
    arr = np.asarray(arr)
    return (arr - np.nanmin(arr)) / (np.nanmax(arr) - np.nanmin(arr) + 1e-8)
 

@lru_cache(maxsize=16)
def gaussian_grid_cached(mu1, mu2, std1, std2, N_GRID=18):
    x = np.linspace(mu1 - 2.5 * std1, mu1 + 2.5 * std1, N_GRID)
    y = np.linspace(mu2 - 2.5 * std2, mu2 + 2.5 * std2, N_GRID)
    xx, yy = np.meshgrid(x, y)
    pos = np.empty(xx.shape + (2,))
    pos[:, :, 0] = xx
    pos[:, :, 1] = yy
    rv = multivariate_normal([mu1, mu2], [[std1 ** 2, 0], [0, std2 ** 2]])
    zz = rv.pdf(pos)
    zz = zz / zz.max() if zz.max() > 0 else zz
    return xx, yy, zz

MAX3D = 8000
MAX_GAUSS = 100
TOP_K = 5
@cache.memoize() 
def latent_heatmap_denominator(mu1, mu2, s1, s2, grid_x, grid_y, chunk_size=20000):
    # Convert lists to np.arrays for fast math
    mu1 = np.array(mu1, dtype=np.float32)
    mu2 = np.array(mu2, dtype=np.float32)
    s1 = np.array(s1, dtype=np.float32)
    s2 = np.array(s2, dtype=np.float32)
    grid_x = np.array(grid_x, dtype=np.float32)
    grid_y = np.array(grid_y, dtype=np.float32)
    Xg, Yg = np.meshgrid(grid_x, grid_y)
    den = np.zeros_like(Xg, dtype=np.float32)
    N = len(mu1)
    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        m1 = mu1[start:end]
        m2 = mu2[start:end]
        ss1 = s1[start:end]
        ss2 = s2[start:end]
        X_diff = Xg[None,:,:] - m1[:,None,None]
        Y_diff = Yg[None,:,:] - m2[:,None,None]
        G = np.exp(-0.5*((X_diff/ss1[:,None,None])**2 + (Y_diff/ss2[:,None,None])**2)) \
                / (2*np.pi*ss1[:,None,None]*ss2[:,None,None])
        den += np.sum(G, axis=0)
    return den

def register_callbacks_latentexplorerpanel(app):
    @app.callback(
        Output({'type': 'vae-latent-plot3d', 'index': MATCH, 'group': MATCH}, 'figure'),
        Output({'type': 'vae-latent-heatmap', 'index': MATCH, 'group': MATCH}, 'figure'),
        Output({'type': 'vae-latent-topk', 'index': MATCH, 'group': MATCH}, 'children'),
        Input({'type': 'vae-latent-embedding-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'vae-latent-attr-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'vae-latent-weights-input', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'current-indices',   'group': MATCH}, 'data'),
        Input({'type': 'vae-latent-heatmap', 'index': MATCH, 'group': MATCH}, 'clickData'),
    )
    def update_plots(embedding_sel, attrs, weights, shown_indices, clickData):
        if not embedding_sel:
            return go.Figure(), go.Figure(), ""
        try:
            dim, method, name = embedding_sel.split("::")
        except Exception:
            return go.Figure(), go.Figure(), ""
        df_latent = embeddings[dim][method][name]
        attr_df = original_dataframe

        # Subselect current points
        if shown_indices:
            df2 = df_latent.iloc[shown_indices]
            attr2 = attr_df.iloc[shown_indices]
        else:
            df2 = df_latent
            attr2 = attr_df
        #print(df2[0:10])
        #print(attr2[0:10])
        all_attrs = [c for c in attr2.columns if c not in ("index", "id")]
        if not attrs or len(attrs)==0:
            attrs = all_attrs[:2] if len(all_attrs)>=2 else all_attrs
        arrs = [safe_normalize(attr2[a].astype(float).values) for a in attrs if a in attr2.columns]
        try:
            weights_arr = [float(x.strip()) for x in (weights or "").split(",")]
        except Exception:
            weights_arr = []
        while len(weights_arr) < len(arrs):
            weights_arr.append(1.)
        weights_arr = np.array(weights_arr[:len(arrs)])
        if np.sum(weights_arr)==0:
            weights_arr = np.ones(len(arrs))
        weights_arr = weights_arr / np.sum(weights_arr)
        color_val = np.sum([w*arr for w,arr in zip(weights_arr, arrs)], axis=0)

        # Cols 
        col1 = [c for c in df2.columns if c.endswith("_1")][0]
        col2 = [c for c in df2.columns if c.endswith("_2")][0]
        std1_col = [c for c in df2.columns if c.endswith("_std1")][0]
        std2_col = [c for c in df2.columns if c.endswith("_std2")][0]

        MAX_POINTS = 200
        if len(df2) > MAX_POINTS:
            selection_idx = np.random.choice(len(df2), MAX_POINTS, replace=False)
            df2s = df2.iloc[selection_idx]
            color3d = color_val[selection_idx]
        else:
            df2s = df2
            color3d = color_val

        # 3D Gaussians (subsample, but only from current points)
        MAX_GAUSS = 100
        if len(df2s) > MAX_GAUSS:
            gauss_idx = np.random.choice(len(df2s), MAX_GAUSS, replace=False)
            surf_df = df2s.iloc[gauss_idx]
            color_surf = color3d[gauss_idx]
        else:
            surf_df = df2s
            color_surf = color3d

        N_GRID = 18
        surfaces = []
        for i, row in surf_df.iterrows():
            mu1 = row[col1]
            mu2 = row[col2]
            std1 = row[std1_col]
            std2 = row[std2_col]
            this_weight = color_surf[surf_df.index.get_loc(i)]
            height = 0.3 + this_weight*2.
            x = np.linspace(mu1 - 2.5 * std1, mu1 + 2.5 * std1, N_GRID)
            y = np.linspace(mu2 - 2.5 * std2, mu2 + 2.5 * std2, N_GRID)
            xx, yy = np.meshgrid(x, y)
            pos = np.empty(xx.shape + (2,))
            pos[:, :, 0] = xx
            pos[:, :, 1] = yy
            rv = multivariate_normal([mu1, mu2], [[std1 ** 2, 0], [0, std2 ** 2]])
            zz = rv.pdf(pos)
            zz = zz / zz.max() if zz.max() > 0 else zz
            zz = zz * height
            surfaces.append(go.Surface(
                x=xx, y=yy, z=zz,
                colorscale='Blues',
                showscale=False,
                opacity=0.18,
                name=f"gauss-{i}",
                hoverinfo='skip'
            ))

        scatter3d = go.Scatter3d(
            x=df2s[col1], y=df2s[col2], z=np.zeros(len(df2s)),
            mode='markers',
            marker=dict(size=6, color=color3d, opacity=0.7, colorscale="Viridis", colorbar=dict(title="Color")),
            name="VAE Means"
        )
        fig3d = go.Figure(data=surfaces + [scatter3d], layout=go.Layout(
            scene=dict(xaxis_title=col1, yaxis_title=col2, zaxis_title='Height', aspectmode='cube'),
            margin=dict(l=0, r=0, t=10, b=0)
        ))

        # --- Smoothed heatmap using each sample's latent uncertainty ---

        Ngrid = 100  # Reduce for speed if slow  
        z1_min, z1_max = df2[col1].min(), df2[col1].max()
        z2_min, z2_max = df2[col2].min(), df2[col2].max()
        grid_x = np.linspace(z1_min, z1_max, Ngrid)
        grid_y = np.linspace(z2_min, z2_max, Ngrid)
        Xg, Yg = np.meshgrid(grid_x, grid_y)   # (Ngrid, Ngrid)

        # Get sample parameters and color
        mu1 = df2[col1].values
        mu2 = df2[col2].values
        s1 = df2[std1_col].values + 1e-6
        s2 = df2[std2_col].values + 1e-6
        v = color_val  # shape (Npts,)

        # Vectorized Gaussian weighted smoothing
        # --- Caching denominator --- 
        mu1_list = mu1.astype(np.float32).tolist()
        mu2_list = mu2.astype(np.float32).tolist()
        s1_list = s1.astype(np.float32).tolist()
        s2_list = s2.astype(np.float32).tolist()
        grid_x_list = grid_x.astype(np.float32).tolist()
        grid_y_list = grid_y.astype(np.float32).tolist()
        
        # Compute denominator ONCE ONLY, re-use for each coloring!
        den = latent_heatmap_denominator(
            mu1_list, mu2_list, s1_list, s2_list, grid_x_list, grid_y_list, chunk_size=20000
        ) + 1e-8

        # Numerator: compute in chunks, fast
        num = np.zeros_like(den, dtype=np.float32)
        N = len(mu1)
        chunk_size = 20000
        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            m1 = mu1[start:end]
            m2 = mu2[start:end]
            ss1 = s1[start:end]
            ss2 = s2[start:end]
            vv = v[start:end]   
            X_diff = Xg[None,:,:] - m1[:,None,None]
            Y_diff = Yg[None,:,:] - m2[:,None,None]
            G = np.exp(-0.5 * ((X_diff/ss1[:,None,None])**2 + (Y_diff/ss2[:,None,None])**2)) \
                  / (2*np.pi*ss1[:,None,None]*ss2[:,None,None])
            num += np.sum(G * vv[:,None,None], axis=0)
        heatmap_smooth = num / den

        # Plot
        heatmap = go.Figure(data=[go.Heatmap(
            z=heatmap_smooth,
            x=grid_x,
            y=grid_y,
            colorscale='Viridis',
            colorbar=dict(title="Weighted mean")
        )], layout=go.Layout(
            xaxis_title=col1, yaxis_title=col2,
            margin=dict(l=0, r=0, t=10, b=0)
        ))

        # ---- TopK by click in heatmap ----
        topk_div = ""
        if clickData and "points" in clickData and len(clickData['points']) > 0:
            zx, zy = clickData['points'][0]['x'], clickData['points'][0]['y']
            # Gaussian PDF for all points from mean and stddev
            probs = (1.0 / (2 * np.pi * df2[std1_col] * df2[std2_col])) * np.exp(-0.5 * (
                ((zx - df2[col1]) / df2[std1_col]) ** 2 +
                ((zy - df2[col2]) / df2[std2_col]) ** 2
            ))
            i_topk = np.argsort(probs)[::-1][:TOP_K]
            df_out = df2.iloc[i_topk].copy()
            df_out['Probability'] = probs.iloc[i_topk].values

            # --- Build output columns ---
            # 1. Get global/original index for each point in df_out
            original_indices = df_out.index.tolist()
            # 2. First 5 columns from original_dataframe
            first5_cols = list(original_dataframe.columns[:5])
            # 3. Coloring columns, but only if not already in first5
            sel_cols = [c for c in attrs if c not in first5_cols]
            columns_out = ['Index'] + first5_cols + sel_cols + ['Probability']

            # --- Construct rows ---
            topk_rows = []
            for k in range(len(df_out)):
                orig_idx = original_indices[k]
                row = [orig_idx]
                # First 5 columns from original df
                for col in first5_cols:
                    if col in original_dataframe.columns:
                        row.append(original_dataframe.loc[orig_idx, col])
                    else:
                        row.append("")
                # Coloring columns (that are not already among the first 5)
                for col in sel_cols:
                    if col in original_dataframe.columns:
                        row.append(original_dataframe.loc[orig_idx, col])
                    else:
                        row.append("")
                # Probability
                row.append(df_out.iloc[k]['Probability'])
                topk_rows.append(row)

            # --- Dash Table ----
            topk_div = html.Table([
                html.Thead(html.Tr([html.Th(col) for col in columns_out])),
                html.Tbody([
                    html.Tr([
                        html.Td("{:.4g}".format(val) if isinstance(val, float) else str(val))
                        for val in row
                    ])
                    for row in topk_rows
                ])
            ])
        
            # Add marker to 3D
            fig3d.add_trace(go.Scatter3d(
                x=[zx], y=[zy], z=[0],
                mode='markers+text',
                marker=dict(size=16, color='red', symbol='diamond'),
                name='query_marker',
                text=["<b>Selected</b>"],
                textposition="top center"
            ))
        return fig3d, heatmap, topk_div
    @app.callback(
        Output({'type': 'vae-latent-panel-state', 'index': MATCH, 'group': MATCH}, 'data'),
        [
            Input({'type': 'vae-latent-embedding-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'vae-latent-attr-dropdown', 'index': MATCH, 'group': MATCH}, 'value'),
            Input({'type': 'vae-latent-weights-input', 'index': MATCH, 'group': MATCH}, 'value'), 
        State({'type': 'vae-latent-panel-state', 'index': MATCH, 'group': MATCH}, 'data')]
    )
    def persist_betavae_panel_state(embedding_sel, weighted_attrs, weighted_weights, prev_state):
        print("persist embeddings otions")
        state = dict(prev_state or {})
        state['embedding_sel'] = embedding_sel 
        state['weighted_attrs'] = weighted_attrs
        state['weighted_weights'] = weighted_weights 
        return state