from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, no_update, MATCH, ALL
from utils.utils import get_attribute_options
import plotly.graph_objects as go
import dash

class DatasetFilterPanel(Panel):
    panel_type = "filter"
    def __init__(self, id=None, state=None):
        """A panel for filtering the dataset by attributes."""
        super().__init__(title="Dataset Filter", id=id, width=1, state=state)
        
    def get_layout(self, state=None):
        print(f"[GET FILTER LAYOUT] state={state}")
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = self.create_filter_content(state)
        return base_layout

    def create_filter_rows_from_state(self, state):
        """
        Erzeugt die Filter-Row-Children basierend auf dem Filter-Dict (direkt, nicht mehr in {'filters': ...}).
        """
        filter_rows = []
        filters = state.get("filters", {})
        print(f"[CREATE FILTER ROWS FROM STATE] filters={filters}")
        for i, (attr, filter_info) in enumerate(filters.items()):
            if not isinstance(filter_info, dict):
                # Fallback für altes Format
                min_val = float(filter_info[0]) if filter_info and len(filter_info) > 0 else 0
                max_val = float(filter_info[1]) if filter_info and len(filter_info) > 1 else 100
                orig_min = float(original_dataframe[attr].min()) if attr in original_dataframe.columns else 0
                orig_max = float(original_dataframe[attr].max()) if attr in original_dataframe.columns else 100
            else:
                orig_min = filter_info.get('original_min', 0)
                orig_max = filter_info.get('original_max', 100)
                min_val = filter_info.get('current_min', orig_min)
                max_val = filter_info.get('current_max', orig_max)

            # Histogram-Logik (wie in update_histogram)
            import plotly.graph_objects as go
            import numpy as np
            if attr and attr in original_dataframe.columns:
                col = original_dataframe[attr].dropna()
                if not col.empty:
                    min_hist = float(col.min())
                    max_hist = float(col.max())
                    if max_hist == min_hist:
                        bins = np.array([min_hist, max_hist+1e-6])
                        counts = np.array([len(col)])
                        bin_centers = np.array([min_hist])
                    else:
                        bins = np.linspace(min_hist, max_hist, 101)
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
                            range=[min_hist, max_hist],
                            constrain='domain'
                        ),
                        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                        width=None,
                        height=60,
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                else:
                    fig = go.Figure()
                    fig.update_layout(
                        margin=dict(l=0, r=0, t=0, b=0),
                        xaxis=dict(
                            showticklabels=False,
                            showgrid=False,
                            zeroline=False,
                            mirror=True,
                            ticks='',
                            range=[0, 1],
                            constrain='domain'
                        ),
                        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                        width=None,
                        height=60,
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
            else:
                fig = go.Figure()
                fig.update_layout(
                    margin=dict(l=0, r=0, t=0, b=0),
                    xaxis=dict(
                        showticklabels=False,
                        showgrid=False,
                        zeroline=False,
                        mirror=True,
                        ticks='',
                        range=[0, 1],
                        constrain='domain'
                    ),
                    yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                    width=None,
                    height=60,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )

            filter_rows.append(
                html.Div([
                    dcc.Dropdown(
                        id={'type': 'filter-attribute', 'index': i},
                        options=get_attribute_options(original_dataframe),
                        value=attr,
                        placeholder="Select Attribute",
                        style={'width': '200px', 'marginRight': '10px'}
                    ),
                    html.Div([
                        dcc.Graph(
                            id={'type': 'filter-hist', 'index': i},
                            config={'displayModeBar': False},
                            figure=fig
                        ),
                        dcc.RangeSlider(
                            id={'type': 'filter-range', 'index': i},
                            min=orig_min,
                            max=orig_max,
                            step=(orig_max - orig_min) / 100 if orig_max != orig_min else 0.01,
                            value=[min_val, max_val],
                            tooltip={"placement": "bottom", "always_visible": True},
                            marks=None
                        )
                    ], style={'flex': 1, 'width': '100%', 'display': 'flex', 'flexDirection': 'column', 'alignItems': 'stretch'}),
                ], style={
                    'display': 'flex',
                    'alignItems': 'center',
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
            )
        return filter_rows

    def create_filter_content(self, state):
        # Initialisiere den Filter-State wie nach Apply
        initial_filter_state = state.get("filters", {}) if state else {}
        return html.Div([
            dcc.Store(id={'type': 'panel-state-filter', 'index': self.id, 'group': self.group}),
            dcc.Store(id={'type': 'auto-apply-filter', 'index': self.id, 'group': self.group}, data=initial_filter_state),
            html.Div(self.create_filter_rows_from_state(state), id={'type': 'filter-rows-container', 'group': self.group}),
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
        # Default: nimm das erste Attribut, das noch nicht verwendet wurde
        used_attrs = [row['props']['children'][0]['props'].get('value') for row in current_rows if isinstance(row, dict) and 'props' in row and 'children' in row['props'] and len(row['props']['children']) > 0]
        available_attrs = [col for col in df.columns if col not in used_attrs]
        attr = available_attrs[0] if available_attrs else (df.columns[0] if len(df.columns) > 0 else None)
        if attr is None:
            return current_rows
        col = original_dataframe[attr].dropna()
        orig_min = float(col.min()) if not col.empty else 0
        orig_max = float(col.max()) if not col.empty else 100
        min_val = orig_min
        max_val = orig_max
        new_row = html.Div([
            dcc.Dropdown(
                id={'type': 'filter-attribute', 'index': next_index},
                options=get_attribute_options(df),
                value=attr,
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
                    min=orig_min,
                    max=orig_max,
                    step=(orig_max - orig_min) / 100 if orig_max != orig_min else 0.01,
                    value=[min_val, max_val],
                    tooltip={"placement": "bottom", "always_visible": True},
                    marks=None
                )
            ], style={'flex': 1, 'width': '100%', 'display': 'flex', 'flexDirection': 'column', 'alignItems': 'stretch'}),
        ], style={
            'display': 'flex',
            'alignItems': 'center',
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
        [Input('apply-filter-button', 'n_clicks'),
        Input({'type': 'auto-apply-filter', 'index': ALL, 'group': ALL}, 'data')],
        State({'type': 'filter-attribute', 'index': ALL}, 'value'),
        State({'type': 'filter-range', 'index': ALL}, 'value'),
        prevent_initial_call=True
    )
    def apply_filter(n_clicks, auto_apply_data, attributes, ranges):
        ctx_trigger = dash.callback_context.triggered
        # Wenn auto_apply_data getriggert wurde und nicht leer ist, gib es direkt zurück
        if ctx_trigger and ctx_trigger[0]["prop_id"].endswith(".data") and auto_apply_data and auto_apply_data[0]:
            return auto_apply_data[0]
        if not n_clicks:
            return no_update
        filter_dict = {}
        for attr, range_vals in zip(attributes, ranges):
            if attr is not None and range_vals is not None and attr in original_dataframe.columns:
                col = original_dataframe[attr].dropna()
                orig_min = float(col.min()) if not col.empty else 0
                orig_max = float(col.max()) if not col.empty else 100
                filter_dict[attr] = {
                    'original_min': orig_min,
                    'original_max': orig_max,
                    'current_min': float(range_vals[0]),
                    'current_max': float(range_vals[1])
                }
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