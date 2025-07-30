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
            id=id, 
            width=1,   
            state=state
        )

    def get_layout(self, state=None): 
        base_layout = super().get_layout(state)
        content_div = base_layout.children[2]  # this is the content panel

        state = state or {}
        to_change_default = input_parameters
        to_display_default = metrics
        to_change = state.get("to_change", to_change_default)
        to_display = state.get("to_display", to_display_default)
        which_mode = state.get("which_mode", "mi")

        content_div.children = html.Div([
            html.Div([
                html.B("Edge Color:"), html.Span(" red = negative Pearson, yellow = zero, green = positive Pearson"),
                html.Br(),
                html.B("Edge thickness:"), html.Span(" thicker edge when hovered"),
                html.Br(),
                html.B("Node position:"), html.Span(" closer nodes = higher influence (weighted by selected index)"),
                html.Br(),
                html.Span("Layout: spring_layout force-directed, edge distance ⬇ if weight ⬆."),
                html.Br(),
                html.Div([
                    html.Div([
                        html.Label("Input parameter (to_change):", style={"fontWeight": "bold"}),
                        dcc.Dropdown(
                            input_parameters,
                            value=to_change,
                            id={'type': 'attr-micorr-to_change', 'index': self.id, 'group': self.group},
                            multi=True,
                            style={
                                "minWidth": "180px",
                                "maxWidth": "250px",
                                "flex": 1,
                                "marginRight": "24px"
                            }
                        ),
                    ], style={"display": "flex", "flexDirection": "column", "flex": "1", "marginRight": "20px"}),
                    html.Div([
                        html.Label("Metric (to_display):", style={"fontWeight": "bold"}),
                        dcc.Dropdown(
                            metrics,
                            value=to_display,
                            id={'type': 'attr-micorr-to_display', 'index': self.id, 'group': self.group},
                            multi=True,
                            style={
                                "minWidth": "240px",
                                "maxWidth": "340px",
                                "flex": 2,
                            }
                        ),
                    ], style={"display": "flex", "flexDirection": "column", "flex": "2"}),
                ], style={
                    "display": "flex",
                    "flexDirection": "row",
                    "alignItems": "flex-end",
                    "gap": "12px"
                }),
                html.Label("Edge Info:", style={"marginRight": "12px", "fontWeight": "bold"}),
                dcc.RadioItems(
                    options=[
                        {"label": "Mutual Info", "value": "mi"},
                        {"label": "Regression", "value": "regression"},
                        {"label": "Sobol Index", "value": "sobol"},
                    ],
                    value=which_mode,
                    id={'type': 'attr-micorr-edgeinfo', 'index': self.id, 'group': self.group},
                    inline=True,
                    style={"marginRight": "16px"}
                ),
            ], style={
                "display": "flex",
                "flexDirection": "column",
                "gap": "18px",
                "marginBottom": "20px"
            }),
            dcc.Graph(
                id={'type': 'attr-micorr-plot', 'index': self.id, 'group': self.group},
                style={"height": "750px", "border": "1px solid #DDD", "borderRadius": "8px"}
            ),
            dcc.Store(
                id={'type': 'panel-state-attr_mi_corr_graph', 'index': self.id, 'group': self.group},
                data=state
            )
        ], style={
            "padding": "6px 0px",
            "maxWidth": "1200px",
            "margin": "auto",
            "background": "#FFF",
            "boxShadow": "0 2px 8px 0 #e5e5e5"
        })
        return base_layout

        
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
        # Prepare node coordinates, color, and text
        node_x, node_y, node_color, node_text = [], [], [], []
        for n in G.nodes:
            x, y = pos[n]
            node_x.append(x)
            node_y.append(y)
            if n in to_change:
                t = f"{n}"
                node_color.append('tomato')
            else:
                t = f"{n}"
                node_color.append('royalblue')
            node_text.append(t)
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

        # Edge coloring
        corr_vals = np.array(corr_vals)
        normed_corr = 0.5 * (corr_vals + 1)  # [-1, 1] -> [0, 1]
        cmap = matplotlib.cm.get_cmap('RdYlGn')
        edge_colors = [matplotlib.colors.to_hex(cmap(c)) for c in normed_corr]

        # --- HIGHLIGHT LOGIC ---
        highlighted_node = None
        adjacent_nodes = set()

        if hoverData and 'points' in hoverData:
            pt = hoverData['points'][0]
            # node_trace is *after* edge traces
            if pt['curveNumber'] == len(edges):  # node is hovered
                node_label = pt['text'].split('<')[0]
                highlighted_node = node_label
                try:
                    adjacent_nodes = set(G.neighbors(node_label))
                except Exception:
                    adjacent_nodes = set()

        # Edge traces (highlight edges if adjacent to hovered node)
        edge_traces = []
        for idx, ((a, b), color, val, label) in enumerate(zip(edges, edge_colors, values, edge_labels)):
            highlight = False
            if highlighted_node is not None and (a == highlighted_node or b == highlighted_node):
                highlight = True
            edge_trace = go.Scatter(
                x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]],
                line=dict(width=4 if highlight else 2, color=color),
                opacity=1.0 if highlight or highlighted_node is None else 0.15,
                hoverinfo="text",
                text=[label],
                mode='lines'
            )
            edge_traces.append(edge_trace)

        # Node traces (selected node biggest, then adjacent, then normal)
        node_sizes = []
        node_hl_colors = []
        for n in G.nodes:
            if n == highlighted_node:
                node_sizes.append(40)
                node_hl_colors.append('limegreen')  # or your highlight color
            elif n in adjacent_nodes:
                node_sizes.append(30)
                node_hl_colors.append('gold')
            else:
                node_sizes.append(22)
                # Use original color
                idx = list(G.nodes).index(n)
                node_hl_colors.append(node_color[idx])  # 'tomato' or 'royalblue'

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=node_text, 
            textposition='bottom center',
            hoverinfo='text',
            marker=dict(
                size=node_sizes,
                color=node_hl_colors,
                line=dict(width=2, color='black')
            )
        )

        fig = go.Figure(edge_traces + [node_trace])
        fig.update_layout(
            showlegend=False,
            hovermode='closest',
            margin=dict(b=30, l=20, r=15, t=30),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=750)
        return fig