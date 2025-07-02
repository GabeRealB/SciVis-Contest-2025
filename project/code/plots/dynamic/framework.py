from dash import html, dcc
import uuid

class Panel:
    def __init__(self, title: str = "Panel", id: str = None, width: int = 1, group: str = 'default'):
        """
        Base class for all graph panels in the project.
        Args:
            title (str): The title of the panel, displayed in the top-left corner
            id (str): Optional ID for the panel. If not provided, a new UUID will be generated.
            width (int): Width of the panel in columns (1 or 2)
            group (str): A group name/id for group-specific behavior/callbacks
        """
        self.title = title
        self.id = id if id is not None else str(uuid.uuid4())
        self.group = group  # <=== New group field!
        self.width = min(max(width, 1), 2)
        self.state = dict()  # hold this panel's state variables

    def get_layout(self, state=None):
        """
        Returns the Dash layout for the panel.
        Override this method in subclasses to implement specific panel layouts.
        """
        # Use group in all ids!
        common_id = {'type': 'panel-state', 'index': self.id, 'group': self.group}
        content_id = {'type': 'panel-content', 'index': self.id, 'group': self.group}
        delete_id = {'type': 'delete-panel', 'index': self.id, 'group': self.group}

        return html.Div(
            [
                dcc.Store(id=common_id, data=self.state),
                html.Div([
                    html.H3(
                        self.title,
                        style={
                            'margin': '0',
                            'fontSize': '1.2em',
                            'fontWeight': 'bold',
                            'flex': '1'
                        }
                    ),
                    html.Button(
                        '×',
                        id=delete_id,
                        style={
                            'margin': '0',
                            'fontSize': '1.5em',
                            'backgroundColor': 'transparent',
                            'border': 'none',
                            'color': '#666',
                            'cursor': 'pointer',
                            'padding': '0'
                        }
                    )
                ], style={
                    'display': 'flex',
                    'justifyContent': 'space-between',
                    'alignItems': 'center',
                    'minWidth': '0',
                    'marginBottom': '10px'
                }),
                html.Div(
                    id=content_id,
                    style={
                        'width': '100%',
                        'minWidth': '0'
                    }
                )
            ],
            style={
                'width': '100%',
                'backgroundColor': 'white',
                'borderRadius': '10px',
                'border': '1px solid #ddd',
                'padding': '20px',
                'boxSizing': 'border-box',
                'gridColumn': f'span {self.width}',
                'minWidth': '0'
            }
        )
