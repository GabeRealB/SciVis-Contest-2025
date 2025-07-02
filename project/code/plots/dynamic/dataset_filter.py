from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State, no_update, MATCH, ALL
from utils.utils import get_attribute_options

class DatasetFilterPanel(Panel):
    def __init__(self, title="DF Filter", id=None, width=1, group="default"):
        """Ein Panel zum Filtern des Datasets nach Attributen."""
        super().__init__(title="Dataset Filter", width=1)
        
    def get_layout(self,state=None):
        base_layout = super().get_layout()
        content_div = base_layout.children[2]  # Get the content div
        
        # Create the initial filter row
        filter_rows = html.Div([
            html.Div([
                dcc.Dropdown(
                    id={'type': 'filter-attribute', 'index': 0},
                    options=get_attribute_options(original_dataframe),
                    placeholder="Attribut auswählen",
                    style={'width': '200px', 'marginRight': '10px'}
                ),
                html.Div([
                    dcc.RangeSlider(
                        id={'type': 'filter-range', 'index': 0},
                        min=0,
                        max=100,
                        step=1,
                        value=[0, 100],
                        marks={0: '0', 25: '25', 50: '50', 75: '75', 100: '100'},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '300px', 'marginRight': '10px'})
            ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '10px'})
        ], id='filter-rows-container')
        
        # Add button to add more filters
        add_filter_button = html.Button(
            'Filter hinzufügen',
            id='add-filter-button',
            style={
                'padding': '8px 16px',
                'backgroundColor': '#007bff',
                'color': 'white',
                'border': 'none',
                'borderRadius': '5px',
                'cursor': 'pointer',
                'marginTop': '10px',
                'marginRight': '10px'
            }
        )

        # Add apply button
        apply_button = html.Button(
            'Filter anwenden',
            id='apply-filter-button',
            style={
                'padding': '8px 16px',
                'backgroundColor': '#28a745',
                'color': 'white',
                'border': 'none',
                'borderRadius': '5px',
                'cursor': 'pointer',
                'marginTop': '10px'
            }
        )
        
        content_div.children = html.Div([
            filter_rows,
            html.Div([add_filter_button, apply_button], style={'display': 'flex'}), 
        ], style={})
        
        return base_layout


# Callback to add new filter row
@callback(
    Output('filter-rows-container', 'children'),
    Input('add-filter-button', 'n_clicks'),
    State('filter-rows-container', 'children'),
    prevent_initial_call=True
)
def add_filter_row(n_clicks, current_rows):
    if not n_clicks:
        return no_update
    
    # Get the next index
    next_index = len(current_rows)
    
    # Create new filter row
    new_row = html.Div([
        dcc.Dropdown(
            id={'type': 'filter-attribute', 'index': next_index},
            options=get_attribute_options(original_dataframe),
            placeholder="Attribut auswählen",
            style={'width': '200px', 'marginRight': '10px'}
        ),
        html.Div([
            dcc.RangeSlider(
                id={'type': 'filter-range', 'index': next_index},
                min=0,
                max=100,
                step=1,
                value=[0, 100],
                marks={0: '0', 25: '25', 50: '50', 75: '75', 100: '100'},
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={'width': '300px', 'marginRight': '10px'})
    ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '10px'})
    
    # Add new row to existing rows
    current_rows.append(new_row)
    
    return current_rows

# Callback to collect filter values and store in current-filter
@callback(
    Output({'type':'current-filter', 'group': 'default'}, 'data'),
    Input('apply-filter-button', 'n_clicks'),
    State({'type': 'filter-attribute', 'index': ALL}, 'value'),
    State({'type': 'filter-range', 'index': ALL}, 'value'),
    #prevent_initial_call=True
)
def apply_filter(n_clicks, attributes, ranges):
    print("apply filter call", n_clicks,attributes,ranges)
    if not n_clicks:
        return no_update
    filter_dict = {}
    for attr, range_vals in zip(attributes, ranges):
        if attr is not None and range_vals is not None:
            filter_dict[attr] = [float(range_vals[0]), float(range_vals[1])]
    print("Output current filter",filter_dict)
    return filter_dict
