from dash import html, dcc
import uuid
import os
from plots.dynamic.dataset_selector import create_dataset_selector
from plots.dynamic.correlation import create_correlation_component


class Panel:
    def __init__(self, title="Panel", id=None, width=1):
        self.title = title
        self.id = id or str(uuid.uuid4())
        self.width = min(max(width, 1), 2)

    def get_layout(self):
        return html.Div([
            html.Div([
                html.H3(
                    self.title,
                    style={'margin': '10px', 'fontSize': '1.2em', 'fontWeight': 'bold', 'flex': '1'}
                ),
                html.Button(
                    '×',
                    id={'type': 'delete-panel', 'index': self.id},
                    style={
                        'margin': '10px', 'fontSize': '1.5em', 'backgroundColor': 'transparent',
                        'border': 'none', 'color': '#666', 'cursor': 'pointer', 'padding': '0 10px'
                    }
                )
            ], style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center', 'minWidth': '0'}),
            html.Div(id={'type': 'panel-content', 'index': self.id}, style={'width': '100%', 'padding': '10px', 'minWidth': '0'})
        ], style={
            'width': '100%', 'backgroundColor': 'white', 'borderRadius': '10px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)', 'padding': '10px', 'boxSizing': 'border-box',
            'gridColumn': f'span {self.width}', 'minWidth': '0'
        })


class TextPanel(Panel):
    def __init__(self, text="Dies ist ein Test-Panel"):
        super().__init__(title="Text Panel")
        self.text = text

    def get_layout(self):
        base = super().get_layout()
        base.children[1].children = html.P(
            self.text,
            style={'fontSize': '1.1em', 'color': '#333', 'margin': '20px'}
        )
        return base


class ButtonPanel(Panel):
    def __init__(self):
        super().__init__(title="Button Panel")

    def get_layout(self):
        base = super().get_layout()
        base.children[1].children = html.Div([
            html.Button(
                'Klick mich!',
                id={'type': 'test-button', 'index': self.id},
                style={
                    'padding': '10px 20px', 'fontSize': '1em', 'backgroundColor': '#007bff',
                    'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'}
            )
        ], style={'margin': '20px'})
        return base


class DatasetSelectorPanel(Panel):
    _cached_layout = None

    def __init__(self):
        super().__init__(title="Dataset Selection")

    def get_layout(self):
        if self._cached_layout is None:
            base = super().get_layout()
            base.children[1].children = create_dataset_selector()
            self._cached_layout = base
        return self._cached_layout


class CorrelationPanel(Panel):
    def __init__(self):
        super().__init__(title="Correlation Matrix", width=2)

    def get_layout(self):
        base = super().get_layout()
        base.children[1].children = create_correlation_component()
        return base


class PanelSelector(Panel):
    def __init__(self):
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Text Panel': TextPanel,
            'Button Panel': ButtonPanel,
            'Dataset Selector': DatasetSelectorPanel,
            'Correlation Matrix': CorrelationPanel
        }

    def get_layout(self):
        base = super().get_layout()
        base.children[1].children = html.Div([
            dcc.Dropdown(
                id='panel-selector',
                options=[{'label': n, 'value': n} for n in self.available_panels.keys()],
                placeholder="Select panel type",
                style={'width': '300px'}
            ),
            html.Button('Add Panel', id='add-panel-button', style={'marginTop': '10px'}),
        ], style={'margin': '20px', 'position': 'relative', 'zIndex': '9999'})
        return base


class EmbeddingPanel(Panel):
    def __init__(self):
        super().__init__(title="Embedding Visualization", width=2)
        self.id = str(uuid.uuid4())
        base = r"F:/repos/group-01/project/data"
        self.embedding_files = {
            'All Autoencoder Embeddings': os.path.join(base, 'all_autoencoder_embeddings_all_points.csv'),
            'All AE with PCA 2D': os.path.join(base, 'all_autoencoder_embeddings_with_pca2d.csv'),
            'Other AE 2D Variances': os.path.join(base, 'other_AE_embeddings_2d_with_variances.csv')
        }

    def get_layout(self):
        base = super().get_layout()
        base.children[1].children = html.Div([
            dcc.Dropdown(
                id={'type': 'embedding-file-dropdown', 'index': self.id},
                options=[{'label': k, 'value': v} for k, v in self.embedding_files.items()],
                value=list(self.embedding_files.values())[0],
                clearable=False,
                style={'width': '300px', 'marginBottom': '10px'},
            ),
            dcc.Dropdown(
                id={'type': 'embedding-column-dropdown', 'index': self.id},
                placeholder="Select X,Y columns",
                style={'width': '300px'}
            ),
            dcc.Graph(id={'type': 'embedding-graph', 'index': self.id}),
            dcc.Store(id={'type': 'embedding-data-store', 'index': self.id}),
        ], style={'margin': '10px'})
        return base