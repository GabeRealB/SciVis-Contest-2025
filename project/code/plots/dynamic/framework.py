from dash import html, dcc
import uuid
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.correlation import create_correlation_component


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
                            'margin': '10px',
                            'fontSize': '1.2em',
                            'fontWeight': 'bold',
                            'flex': '1'
                        }
                    ),
                    html.Button(
                        '×',
                        id={'type': 'delete-panel', 'index': self.id},
                        style={
                            'margin': '10px',
                            'fontSize': '1.5em',
                            'backgroundColor': 'transparent',
                            'border': 'none',
                            'color': '#666',
                            'cursor': 'pointer',
                            'padding': '0 10px'
                        }
                    )
                ], style={
                    'display': 'flex',
                    'justifyContent': 'space-between',
                    'alignItems': 'center',
                    'minWidth': '0'  # Allow header to shrink
                }),
                html.Div(
                    id={'type': 'panel-content', 'index': self.id},
                    style={
                        'width': '100%',
                        'padding': '10px',
                        'minWidth': '0'  # Allow content to shrink
                    }
                )
            ],
            style={
                'width': '100%',
                'backgroundColor': 'white',
                'borderRadius': '10px',
                'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                'padding': '10px',
                'boxSizing': 'border-box',
                'gridColumn': f'span {self.width}',  # Make panel span multiple columns based on width
                'minWidth': '0' # Allow panel to shrink
            }
        )


class TextPanel(Panel):
    def __init__(self, text: str = "Dies ist ein Test-Panel"):
        """
        Ein einfaches Panel, das nur Text anzeigt.
        
        Args:
            text (str): Der anzuzeigende Text
        """
        super().__init__(title="Text Panel")
        self.text = text
        
    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = html.P(
            self.text,
            style={
                'fontSize': '1.1em',
                'color': '#333',
                'margin': '20px'
            }
        )
        return base_layout


class ButtonPanel(Panel):
    def __init__(self):
        """Ein Panel mit einem Button."""
        super().__init__(title="Button Panel")
        
    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = html.Div([
            html.Button(
                'Klick mich!',
                id={'type': 'test-button', 'index': self.id},
                style={
                    'padding': '10px 20px',
                    'fontSize': '1em',
                    'backgroundColor': '#007bff',
                    'color': 'white',
                    'border': 'none',
                    'borderRadius': '5px',
                    'cursor': 'pointer'
                }
            )
        ], style={'margin': '20px'})
        return base_layout


class DatasetSelectorPanel(Panel):
    _cached_layout = None

    def __init__(self):
        """Ein Panel für die Dataset-Auswahl."""
        super().__init__(title="Dataset Selection")
        
    def get_layout(self):
        if self._cached_layout is None:
            print("New layout!!!")
            base_layout = super().get_layout()
            content_div = base_layout.children[1]  # Get the content div
            content_div.children = create_dataset_selector()
            self._cached_layout = base_layout
        return self._cached_layout


class CorrelationPanel(Panel):
    def __init__(self):
        """Ein Panel für die Korrelationsmatrix."""
        super().__init__(title="Correlation Matrix", width=2)  # Use full width
        
    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        content_div.children = create_correlation_component()
        return base_layout


class PanelSelector(Panel):
    def __init__(self):
        """Ein Panel zum Auswählen und Hinzufügen von anderen Panels."""
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Text Panel': TextPanel,
            'Button Panel': ButtonPanel,
            'Dataset Selector': DatasetSelectorPanel,
            'Correlation Matrix': CorrelationPanel
        }
        
    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div
        
        content_div.children = html.Div([
            dcc.Dropdown(
                id='panel-selector',
                options=[
                    {'label': name, 'value': name}
                    for name in self.available_panels.keys()
                ],
                placeholder="Wähle einen Panel-Typ",
                style={'width': '300px'}
            )
        ], style={'margin': '20px', 'position': 'relative', 'zIndex': '9999'})
        return base_layout

