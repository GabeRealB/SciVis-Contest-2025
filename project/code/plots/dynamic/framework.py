from dash import html, dcc, callback, Input, Output, State
import uuid

class Panel:
    def __init__(self, title: str = "Panel", id: str = None, width: int = 1):
        """
        Base class for all graph panels in the project.
        
        Args:
            title (str): The title of the panel, displayed in the top-left corner
            id (str): Optional ID for the panel. If not provided, a new UUID will be generated.
            width (int): Width of the panel in columns (1 or 2)
        """
        self.title = title
        self.id = id if id is not None else str(uuid.uuid4())
        self.width = min(max(width, 1), 2)  # Ensure width is either 1 or 2
        
    def get_layout(self):
        """
        Returns the Dash layout for the panel.
        Override this method in subclasses to implement specific panel layouts.
        """
        return html.Div(
            [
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
                        id={'type': 'delete-panel', 'index': self.id},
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
                    'minWidth': '0',  # Allow header to shrink
                    'marginBottom': '10px'
                }),
                html.Div(
                    id={'type': 'panel-content', 'index': self.id},
                    style={
                        'width': '100%',
                        'minWidth': '0'  # Allow content to shrink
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
                'gridColumn': f'span {self.width}',  # Make panel span multiple columns based on width
                'minWidth': '0' # Allow panel to shrink
            }
        )