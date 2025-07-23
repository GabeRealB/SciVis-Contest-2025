from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, no_update, MATCH, ALL
from utils.utils import get_attribute_options
import plotly.graph_objects as go

class DatasetFilterPanel(Panel):
    panel_type = "filter"
    def __init__(self, title="DF Filter", id=None, width=1, group="default"):
        """A panel for filtering the dataset by attributes."""
        super().__init__(title="Dataset Filter", width=1)
        
    def get_layout(self, state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = self.create_filter_content(state)
        return base_layout

    def create_filter_content(self, state):
        return html.Div([
            dcc.Store(id={'type': 'panel-state-filter', 'index': self.id, 'group': self.group}),
            html.Div([], id={'type': 'filter-rows-container', 'group': self.group}),
            html.Button(
                'Add Filter',
                id={'type': 'add-filter-button', 'group': self.group},
                className='plain-button'
            ),
            html.Div([
                html.Button(
                    'Apply Filter',
                    id='apply-filter-button',
                    className='primary-button'
                )
            ], style={'display': 'flex', 'justifyContent': 'flex-end', 'width': '100%', 'marginTop': '10px'})
        ], style={'display': 'flex', 'flexDirection': 'column', 'gap': '0px', 'height': '100%'})
def register_df_filter_callbacks(app):
    @app.callback(
        Output({'type': 'filter-attribute', 'index': ALL}, 'options'),
        Input({'type': 'current-columns'}, 'data'),
    )
    def update_dropdown_options(columns):
        if columns:
            df = df[[col for col in columns if col in df.columns]]
            return get_attribute_options(df)
        return no_update

    @app.callback(
        Output({'type': 'filter-rows-container', 'group': MATCH}, 'children'),
        Input({'type': 'add-filter-button', 'group': MATCH}, 'n_clicks'),
        State({'type': 'filter-rows-container', 'group': MATCH}, 'children'),
        State({'type': 'current-indices', 'group': MATCH}, 'data'),
        State({'type': 'current-columns', 'group': MATCH}, 'data'),
        prevent_initial_call=True
    )
    def add_filter_row(n_clicks, current_rows, indices, columns):
        if not n_clicks or not indices:
            return no_update
        # Defensive: current_rows could be a single dict if only one row
        if isinstance(current_rows, dict):
            current_rows = [current_rows]

        df = original_dataframe.iloc[indices]
        if columns:
            df = df[[col for col in columns if col in df.columns]]
        
        # Get the next index
        next_index = len(current_rows)
        # Create new filter row
        new_row = html.Div([
            dcc.Dropdown(
                id={'type': 'filter-attribute', 'index': next_index},
                options=get_attribute_options(df),
                placeholder="Select Attribute",
                style={'width': '200px', 'marginRight': '10px'}
            ),
            html.Div([
                dcc.Graph(
                    id={'type': 'filter-hist', 'index': next_index},
                    config={'displayModeBar': False}
                ),
                dcc.RangeSlider(
                    id={'type': 'filter-range', 'index': next_index},
                    min=0,
                    max=100,
                    step=1,
                    value=[0, 100],
                    tooltip={"placement": "bottom", "always_visible": True},
                    marks=None
                )
            ], style={'flex': 1, 'width': '100%', 'display': 'flex', 'flexDirection': 'column', 'alignItems': 'stretch'}),
        ], style={
            'display': 'flex',
            'alignItems': 'center',  # vertical centering
            'marginBottom': '10px',
            'flexDirection': 'row',
            'width': '100%',
            'background': 'white',
            'border': '1px solid #ddd',
            'borderRadius': '10px',
            'padding': '16px',
            'boxSizing': 'border-box',
            'boxShadow': '0 1px 2px rgba(0,0,0,0.03)'
        })
        # Add new row to existing rows
        current_rows.append(new_row)
        return current_rows

    # Callback to collect filter values and store in current-filter
    @app.callback(
        Output({'type':'current-filter', 'group': 'default'}, 'data'),
        Input('apply-filter-button', 'n_clicks'),
        State({'type': 'filter-attribute', 'index': ALL}, 'value'),
        State({'type': 'filter-range', 'index': ALL}, 'value'),
        prevent_initial_call=True
    )
    def apply_filter(n_clicks, attributes, ranges):
        if not n_clicks:
            return no_update
        filter_dict = {}
        for attr, range_vals in zip(attributes, ranges):
            if attr is not None and range_vals is not None:
                filter_dict[attr] = [float(range_vals[0]), float(range_vals[1])]
        return filter_dict

    # Callback to update slider min/max when attribute changes
    @app.callback(
        Output({'type': 'filter-range', 'index': MATCH}, 'min'),
        Output({'type': 'filter-range', 'index': MATCH}, 'max'),
        Output({'type': 'filter-range', 'index': MATCH}, 'value'),
        Output({'type': 'filter-range', 'index': MATCH}, 'step'),
        Input({'type': 'filter-attribute', 'index': MATCH}, 'value'),
        prevent_initial_call=True
    )
    def update_slider_min_max(selected_attr):
        if not selected_attr or selected_attr not in original_dataframe.columns:
            return 0, 100, [0, 100], 1
        col = original_dataframe[selected_attr].dropna()
        if col.empty:
            return 0, 100, [0, 100], 1
        min_val = float(col.min())
        max_val = float(col.max())
        if max_val == min_val:
            step = 0.01
        else:
            step = (max_val - min_val) / 100
        return min_val, max_val, [min_val, max_val], step

    # Callback to update histogram above slider
    @app.callback(
        Output({'type': 'filter-hist', 'index': MATCH}, 'figure'),
        Input({'type': 'filter-attribute', 'index': MATCH}, 'value'),
        prevent_initial_call=True
    )
    def update_histogram(selected_attr):
        print("GÜNTHER")
        import numpy as np
        if not selected_attr or selected_attr not in original_dataframe.columns:
            fig = go.Figure()
            fig.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    mirror=True,
                    ticks='',
                    range=[0, 1],  # dummy range for empty
                    constrain='domain'
                ),
                yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                width=None,
                height=60,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            return fig
        col = original_dataframe[selected_attr].dropna()
        if col.empty:
            fig = go.Figure()
            fig.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    mirror=True,
                    ticks='',
                    range=[0, 1],  # dummy range for empty
                    constrain='domain'
                ),
                yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                width=None,
                height=60,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            return fig
        min_val = float(col.min())
        max_val = float(col.max())
        if max_val == min_val:
            bins = np.array([min_val, max_val+1e-6])
            counts = np.array([len(col)])
            bin_centers = np.array([min_val])
        else:
            bins = np.linspace(min_val, max_val, 101)
            counts, _ = np.histogram(col, bins=bins)
            bin_centers = (bins[:-1] + bins[1:]) / 2
        fig = go.Figure(go.Scatter(x=bin_centers, y=counts, mode='lines', line=dict(width=2, color='#007AFF')))
        fig.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                mirror=True,
                ticks='',
                range=[min_val, max_val],
                constrain='domain'
            ),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
            width=None,
            height=60,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        return fig

    @app.callback(
        Output({'type': 'filter-hist', 'index': MATCH}, 'style'),
        Input({'type': 'filter-attribute', 'index': MATCH}, 'value'),
        prevent_initial_call=False
    )
    def update_histogram_visibility(selected_attr):
        if not selected_attr:
            return {'width': '95%', 'height': '60px', 'display': 'none', 'paddingLeft': '10px'}
        return {'width': '95%', 'height': '60px', 'display': 'block', 'paddingLeft': '10px'}