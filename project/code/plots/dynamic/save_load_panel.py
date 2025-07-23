from plots.dynamic.framework import Panel
from dash import html

class SaveLoadPanel(Panel):
    def __init__(self):
        super().__init__(title="Save/Load Panels", width=1)

    def get_layout(self, state=None):
        base_layout = super().get_layout(state)
        # Remove the delete button from the header
        # base_layout.children[0] is dcc.Store, [1] is header, [2] is content
        header = base_layout.children[1]
        # Remove the delete button (second child)
        header.children = [header.children[0]]
        # Add Save/Load buttons to the content div
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            html.Button(
                'Save',
                id='panel-selector-save-btn',
                n_clicks=0,
                className='primary-button',
                style={'marginRight': '10px'}
            ),
            html.Button(
                'Load',
                id='panel-selector-load-btn',
                n_clicks=0,
                className='primary-button'
            )
        ], style={'marginTop': '10px', 'display': 'flex', 'flexDirection': 'row'})
        return base_layout 