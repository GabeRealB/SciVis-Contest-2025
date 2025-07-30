import pandas as pd
import numpy as np
import plotly.graph_objects as go
import networkx as nx
from plots.dynamic.framework import Panel
from dash import html, dcc, Input, Output, State, MATCH
import matplotlib
import matplotlib.cm
import diskcache
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from utils.cfg import DATA_DIR,numeric_cols,inpt_sens_vol_corr,original_dataframe
import math

regression_path = os.path.join(DATA_DIR, "regression_coefficients.csv")
regression_df = pd.read_csv(regression_path, index_col=0)
 
sobol_path = os.path.join(DATA_DIR, "sobol_first_order_indices.csv")
sobol_df = pd.read_csv(sobol_path, index_col=0)
 
input_parameters = list(regression_df.columns)
metrics = list(regression_df.index)
class AttributeInfluenceGraphPanel(Panel):
    panel_type = "attr_sens_vol_corr_graph" 
    
    def __init__(self, id=None, state=None):
        super().__init__(
            title="Attribute Influence Graph (Swap views at top!)",
            id=id, width=2, state=state
        )

    def get_layout(self, state=None):
        state = state or {}
        to_change_default = input_parameters
        to_display_default = metrics
        to_change = state.get("to_change", to_change_default)
        to_display = state.get("to_display", to_display_default)
        which_mode = state.get("which_mode", "mi")
        return html.Div([
            html.Div([
                html.Label("Edge Info:"),
                dcc.RadioItems(
                    options=[
                        {"label": "Mutual Info", "value": "mi"},
                        {"label": "Regression", "value": "regression"},
                        {"label": "Sobol Index", "value": "sobol"},
                    ],
                    value=which_mode,
                    id={'type': 'attr-micorr-edgeinfo', 'index': self.id, 'group': self.group},
                    inline=True, style={"marginRight":"16px"}
                ),
                html.Div([
                html.Label("Input parameter (to_change):"),
                dcc.Dropdown(input_parameters, value=to_change,
                    id={'type': 'attr-micorr-to_change', 'index': self.id, 'group': self.group},
                    multi=True, style={"minWidth": "180px", "flex": 1, "marginRight": "24px"}),
                html.Label("Metric (to_display):"),
                dcc.Dropdown(metrics, value=to_display,
                    id={'type': 'attr-micorr-to_display', 'index': self.id, 'group': self.group},
                    multi=True, style={"minWidth": "300px", "flex": 2}),
            ], style={'display': 'flex', 'flexDirection': 'row', 'alignItems': 'center', 'marginBottom': '16px', "width": "100%"})
            ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '16px'}),
            dcc.Graph(id={'type': 'attr-micorr-plot', 'index': self.id, 'group': self.group}, style={"height": "750px"}),
            dcc.Store(id={'type': 'panel-state-attr_mi_corr_graph', 'index': self.id, 'group': self.group}, data=state)
        ], style={"width": "100%", })
        
def register_callbacks_attr_graph_panel(app):
    @app.callback(
        Output({'type': 'panel-state-attr_mi_corr_graph', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({'type':'attr-micorr-edgeinfo', 'index':MATCH, 'group':MATCH},'value'),
        Input({'type':'attr-micorr-to_change','index':MATCH, 'group':MATCH},'value'),
        Input({'type':'attr-micorr-to_display','index':MATCH, 'group':MATCH},'value'),
        State({'type':'panel-state-attr_mi_corr_graph','index':MATCH,'group':MATCH},'data')
    )
    def persist_state(which_mode, to_change, to_display, prev_state):
        state = dict(prev_state or {})
        state["which_mode"] = which_mode
        state["to_change"] = to_change
        state["to_display"] = to_display
        return state

    @app.callback(
        Output({'type': 'attr-micorr-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
        Input({'type': 'attr-micorr-edgeinfo', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'attr-micorr-to_change', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'attr-micorr-to_display', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'attr-micorr-plot', 'index': MATCH, 'group': MATCH}, 'hoverData')
    )
    def update_graph(which_mode, to_change, to_display, hoverData):
        import math
        import matplotlib
        import matplotlib.cm
        import numpy as np
        from copy import deepcopy

        if not to_change or not to_display:
            fig = go.Figure()
            fig.add_annotation(
                text="No input/metric selections.", showarrow=False,
                xref='paper', yref='paper', x=0.5, y=0.5, font=dict(size=16)
            )
            return fig

        nodes = list(set(to_change) | set(to_display))
        G = nx.Graph()
        G.add_nodes_from(nodes)
        edges = []
        values = []
        edge_labels = []
        corr_vals = []  # Pearson correlation for coloring
        all_infos = []  # For hover (dict per edge)
        found_edges = []  # (metric, inp, val) for debug

        print(f"DEBUG: Inputs selected (to_change): {to_change}")
        print(f"DEBUG: Metrics selected (to_display): {to_display}")
        print(f"DEBUG: Which mode: {which_mode}")

        # Helper to get Pearson correlation
        def get_corr(metric, inp):
            dat = None 
            if inp in inpt_sens_vol_corr and metric in inpt_sens_vol_corr[inp]:
                dat = inpt_sens_vol_corr[inp][metric]
            elif metric in inpt_sens_vol_corr and inp in inpt_sens_vol_corr[metric]:
                dat = inpt_sens_vol_corr[metric][inp]
            return dat.get('correlation', None) if dat else None

        # Add edges
        if which_mode == "mi":
            # Gather all available edges and pearson correlation for plotting
            for inp in to_change:
                for metric in to_display:
                    if inp == metric:
                        continue
                    dat = None
                    direction = None
                    if inp in inpt_sens_vol_corr and metric in inpt_sens_vol_corr[inp]:
                        dat = inpt_sens_vol_corr[inp][metric]
                        direction = "inp→metric"
                    elif metric in inpt_sens_vol_corr and inp in inpt_sens_vol_corr[metric]:
                        dat = inpt_sens_vol_corr[metric][inp]
                        direction = "metric→inp"
                    if dat:
                        val = abs(dat.get('sensitivity', 0))
                        corr = dat.get('correlation', 0)
                        edge_txt = (
                            f"{metric} → {inp}<b>MI Sensitivity:</b> {val:.3f}"f"<b>Pearson Correlation:</b> {corr:.3f} ({direction})"
                        )
                    else:
                        val = 0
                        corr = 0
                        edge_txt = f"{metric} → {inp} Sensitivity: - (not found)"
                    if val == 0:
                        continue
                    found_edges.append((metric, inp, val))
                    G.add_edge(metric, inp, weight=val)
                    edges.append((metric, inp))
                    values.append(val)
                    corr_vals.append(corr)
                    all_infos.append(dict(metric=metric, inp=inp, val=val, corr=corr, direction=direction))
                    edge_labels.append(edge_txt)

        elif which_mode == "regression":
            for inp in to_change:
                for metric in to_display:
                    if inp == metric:
                        continue
                    try:
                        val = abs(regression_df.loc[metric, inp])
                        # Also get Pearson correlation for coloring
                        corr = get_corr(metric, inp)
                        edge_txt = (
                            f"{metric} → {inp}<b>Regression Coeff:</b> {val:.3f}"f"<b>Pearson Correlation:</b> {corr if corr is not None else 'N/A'}"
                        )
                    except Exception as e:
                        print(f"KeyError in regression_df: {e}")
                        continue
                    if pd.isna(val) or val == 0:
                        continue
                    found_edges.append((metric, inp, val))
                    G.add_edge(metric, inp, weight=val)
                    edges.append((metric, inp))
                    values.append(val)
                    corr_vals.append(corr if corr is not None else 0)
                    edge_labels.append(edge_txt)
                    all_infos.append(dict(metric=metric, inp=inp, val=val, corr=corr))

        elif which_mode == "sobol":
            for inp in to_change:
                for metric in to_display:
                    if inp == metric:
                        continue
                    try:
                        val = abs(sobol_df.loc[metric, inp])
                        corr = get_corr(metric, inp)
                        edge_txt = (
                            f"{metric} → {inp}<b>Sobol Index:</b> {val:.3f}"f"<b>Pearson Correlation:</b> {corr if corr is not None else 'N/A'}"
                        )
                    except Exception as e:
                        print(f"KeyError in sobol_df: {e}")
                        continue
                    if pd.isna(val) or val == 0:
                        continue
                    found_edges.append((metric, inp, val))
                    G.add_edge(metric, inp, weight=val)
                    edges.append((metric, inp))
                    values.append(val)
                    corr_vals.append(corr if corr is not None else 0)
                    edge_labels.append(edge_txt)
                    all_infos.append(dict(metric=metric, inp=inp, val=val, corr=corr))
        else:
            print("DEBUG: Mode not recognized.")
            fig = go.Figure()
            fig.add_annotation(text="Unknown mode.", showarrow=False, xref='paper', yref='paper', x=0.5, y=0.5)
            return fig 

        if not found_edges:
            print(f"DEBUG: No edges found for which_mode={which_mode}, to_change={to_change}, to_display={to_display}")
            fig = go.Figure()
            fig.add_annotation(
                text="No edges found for these parameters.", showarrow=False,
                xref='paper', yref='paper', x=0.5, y=0.5, font=dict(size=16)
            )
            return fig
        else:
            print(f"DEBUG: Found {len(found_edges)} edges for which_mode={which_mode} (show up to 10):")
            for e in found_edges[:10]:
                print(f"   {e[0]} → {e[1]}: {e[2]:.4f}")

        print(f"DEBUG: Number of nodes: {len(G.nodes)}; nodes: {list(G.nodes)[:10]}")
        print(f"DEBUG: Number of edges: {len(G.edges)}")

        try:
            pos = nx.spring_layout(G, k=0.8, weight='weight', iterations=100, seed=42)
            print("DEBUG: Got spring_layout positions. Sample node positions:",
                {k: v for k, v in list(pos.items())[:5]})
        except Exception as e:
            print(f"DEBUG: spring_layout failed: {e}")
            pos = nx.spring_layout(G)

        # Prepare node coordinates and debug
        node_x, node_y, node_color, text = [], [], [], []
        for n in G.nodes:
            x, y = pos[n]
            node_x.append(x)
            node_y.append(y)
            node_color.append('tomato' if n in to_change else 'royalblue')
            text.append(n)
        print("DEBUG node_x sample:", node_x[:8])
        print("DEBUG node_y sample:", node_y[:8])
        if not node_x or all([math.isclose(x, 0, abs_tol=1e-6) for x in node_x]):
            print("DEBUG: All node_x zero/empty, adding annotation")
            fig = go.Figure()
            fig.add_annotation(
                text="No node positions found—layout failure?", showarrow=False,
                xref="paper", yref="paper", x=0.5, y=0.5, font=dict(size=16)
            )
            fig.update_xaxes(range=[-1, 1])
            fig.update_yaxes(range=[-1, 1])
            return fig

        # Edge coloring: RdYlGn for Pearson correlation
        # corr_vals: floats in [-1, 1], map to 0=red, 0.5=yellow, 1=green
        corr_vals = np.array(corr_vals)
        normed_corr = 0.5 * (corr_vals + 1)  # [-1, 1] -> [0, 1]
        cmap = matplotlib.cm.get_cmap('RdYlGn')
        edge_colors = [matplotlib.colors.to_hex(cmap(c)) for c in normed_corr]

        edge_traces = []
        highlight_edge = None
        hover_metric = None
        hover_inp = None

        if hoverData and 'points' in hoverData and len(hoverData['points']) > 0:
            hover_label = hoverData['points'][0].get('text', '')
            if hoverData and 'points' in hoverData and len(hoverData['points']) > 0:
                hover_label = hoverData['points'][0].get('text', '')
                hover_main = hover_label.split('<br />')[0] if '<br />' in hover_label else hover_label
                for idx, lbl in enumerate(edge_labels):
                    if lbl.startswith(hover_main):
                        highlight_edge = idx
                        hover_metric = all_infos[idx]['metric']
                        hover_inp = all_infos[idx]['inp']
                        break

        for idx, ((a, b), color, val, label) in enumerate(zip(edges, edge_colors, values, edge_labels)):
            x0, y0 = pos[a]
            x1, y1 = pos[b]
            is_highlight = (highlight_edge is not None and idx == highlight_edge)
            edge_trace = go.Scatter(
                x=[x0, x1], y=[y0, y1],
                line=dict(width=4 if is_highlight else 2, color=color),
                opacity=1.0 if is_highlight else 0.2,
                hoverinfo="text",
                text=[label],
                mode='lines'
            )
            edge_traces.append(edge_trace) 
        node_sizes = []
        for n in G.nodes:
            if (n == hover_metric) or (n == hover_inp):
                node_sizes.append(36)
            else:
                node_sizes.append(22)

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=text, textposition='bottom center', hoverinfo='text',
            marker=dict(size=node_sizes, color=node_color, line=dict(width=2, color='black')))
        fig = go.Figure(edge_traces + [node_trace])
        fig.update_layout(
            showlegend=False,
            hovermode='closest',
            margin=dict(b=30, l=20, r=15, t=30),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=750)
        return fig