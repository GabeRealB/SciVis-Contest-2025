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
from utils.cfg import numeric_cols,inpt_sens_vol_corr,original_dataframe
 
class AttributeInfluenceGraphPanel(Panel):
    panel_type = "attr_sens_vol_corr_graph"  # Changed to reflect new content
    def __init__(self, id=None, state=None):
        # Update title to reflect new data source
        super().__init__(
            title="Attribute Influence Graph (Edge Color=Correlation, Edge Width=Sensitivity)",
            id=id, width=2, state=state
        ) 

    def get_layout(self, state=None):
        state = state or {}
        # Get all unique nodes (sources and targets)
        top_keys = set(inpt_sens_vol_corr.keys())
        nested_keys = set()
        for v in inpt_sens_vol_corr.values():
            nested_keys.update(v.keys())
        all_keys = sorted(top_keys | nested_keys)
        if len(all_keys) > 6:
            to_change_default = all_keys[:6]
            to_display_default = all_keys[6:]
        else:
            half = len(all_keys) // 2
            to_change_default = all_keys[:half]
            to_display_default = all_keys[half:]
        to_change = state.get("to_change", to_change_default)
        to_display = state.get("to_display", to_display_default)
        return html.Div([
            html.Div([
                html.Label("To Change:"),
                dcc.Dropdown(all_keys, value=to_change,
                            id={'type': 'attr-micorr-to_change', 'index': self.id, 'group': self.group},
                            multi=True, style={"minWidth": "180px"}),
                html.Label("To Display:"),
                dcc.Dropdown(all_keys, value=to_display,
                            id={'type': 'attr-micorr-to_display', 'index': self.id, 'group': self.group},
                            multi=True, style={"minWidth": "180px"}),
            ], style={'display': 'flex', 'flexDirection': 'row', 'alignItems': 'center', 'marginBottom': '16px'}),
            dcc.Graph(id={'type': 'attr-micorr-plot', 'index': self.id, 'group': self.group}, style={"height": "750px"}),
            dcc.Store(id={'type': 'panel-state-attr_mi_corr_graph', 'index': self.id, 'group': self.group}, data=state)
        ], style={"maxWidth": "1200px", "margin": "0 auto"})

def register_callbacks_attr_graph_panel(app):
    @app.callback(
        Output({'type': 'panel-state-attr_mi_corr_graph', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({'type':'attr-micorr-to_change','index':MATCH, 'group':MATCH},'value'),
        Input({'type':'attr-micorr-to_display','index':MATCH, 'group':MATCH},'value'),
        State({'type':'panel-state-attr_mi_corr_graph','index':MATCH,'group':MATCH},'data')
    )
    def persist_state(to_change, to_display, prev_state):
        state = dict(prev_state or {})
        state["to_change"] = to_change
        state["to_display"] = to_display
        return state

    @app.callback(
        Output({'type': 'attr-micorr-plot', 'index': MATCH, 'group': MATCH}, 'figure'),
        Input({'type': 'attr-micorr-to_change', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'attr-micorr-to_display', 'index': MATCH, 'group': MATCH}, 'value'),
        Input({'type': 'attr-micorr-plot', 'index': MATCH, 'group': MATCH}, 'hoverData')
    )
    def update_graph(to_change, to_display, hoverData):
        if not to_change or not to_display:
            return go.Figure()
        nodes = list(set(to_change) | set(to_display))
        G = nx.Graph()
        G.add_nodes_from(nodes)
        edges_set = set()
        sensitivities, volatilities, correlations, edges = [], [], [], []

        for a in to_change:
            for b in to_display:
                if a == b: continue
                edge_key = tuple(sorted([a,b]))
                if edge_key in edges_set: continue  # avoid duplicates
                # Try both directions
                dat = inpt_sens_vol_corr.get(a, {}).get(b)
                direction = 'ab'
                if dat is None:
                    dat = inpt_sens_vol_corr.get(b, {}).get(a)
                    direction = 'ba'
                if dat is None:
                    continue
                # Pull the values from the found direction
                sens = dat.get('sensitivity', 0)
                vol = dat.get('volatility', 0)
                corr = dat.get('correlation', 0)
                # If all are zeros or missing, skip
                if sens == 0 and vol == 0 and corr == 0:
                    continue
                G.add_edge(a, b, weight=sens, corr=corr, length=1.0 / (abs(sens) + 1e-4))
                sensitivities.append(sens)
                volatilities.append(vol)
                correlations.append(corr)
                edges.append((a, b))
                edges_set.add(edge_key) # Mark as added

        if not G.edges:
            return go.Figure()
        try:
            pos = nx.spring_layout(G, k=0.8, weight='length', iterations=160)
        except Exception:
            pos = nx.spring_layout(G)

        # Find the currently hovered node
        hovered = None
        if hoverData and 'points' in hoverData and hoverData['points']:
            hovered = hoverData['points'][0].get('text')

        cmap = matplotlib.cm.get_cmap('RdYlGn')
        norm = lambda s: (s + 1) / 2
        edge_colors = [matplotlib.colors.to_hex(cmap(norm(c))) for c in correlations]

        # Build edge traces as before, labeling with sensitivity and correlation
        edge_traces = []
        for (a, b), color, sens, vol, c in zip(edges, edge_colors, sensitivities, volatilities, correlations):
            x0, y0 = pos[a]
            x1, y1 = pos[b]
            txt = f"{a} ↔ {b}    Sensitivity: {sens:.3f} Volatility: {vol:.3f} Corr: {c:.2f}"
            hilite = hovered and (a == hovered or b == hovered)
            edge_traces.append(
                go.Scatter(
                    x=[x0, x1], y=[y0, y1],
                    line=dict(width=5 if hilite else 2.5, color=color),
                    opacity=1 if hilite else 0.5,
                    hoverinfo="text",
                    text=[txt],
                    mode='lines'
                )
            )

        node_x, node_y, node_color, text = [], [], [], []
        for n in G.nodes:
            x, y = pos[n]
            node_x.append(x)
            node_y.append(y)
            node_color.append('tomato' if n in to_change else 'royalblue')
            text.append(n)
        node_sizes = [30 if n == hovered else 22 for n in G.nodes]
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=text, textposition='bottom center', hoverinfo='text',
            marker=dict(size=node_sizes, color=node_color, line=dict(width=2, color='black')))
        fig = go.Figure(edge_traces + [node_trace])
        fig.update_layout(showlegend=False,
                            hovermode='closest',
                            margin=dict(b=30, l=20, r=15, t=30),
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            height=750)
        return fig