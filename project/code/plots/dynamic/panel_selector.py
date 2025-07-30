#panel selector.py
from plots.dynamic.framework import Panel
from plots.dynamic.correlation import CorrelationPanel
from plots.dynamic.dataset_selector import ClusterSelectorPanel
from plots.dynamic.dataset_filter import DatasetFilterPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
from plots.dynamic.visualization import VisualizationPanel
from plots.dynamic.metrics import MetricsPanel
from plots.dynamic.column_selector import ColumnSelectorPanel
from plots.dynamic.radviz import RadVizPanel
from plots.dynamic.parallel_coordinates import ParallelCoordinatesPanel
from plots.dynamic.mixture_selector import InputMixtureSelectorPanel, TargetMixtureSelectorPanel
from plots.dynamic.feature_sequence import FeatureSequencePanel
from dash import html, dcc
from plots.dynamic.point_table import TableViewPanel
from plots.dynamic.embedding_explorer_2d_3d import EmbeddingsPanel
from plots.dynamic.embedding_metrics import EmbeddingComparisonPanel
from plots.dynamic.latent_explorer_vae import LatentExplorerPanel
from plots.dynamic.optimize_score_selector import IntervalScorePanel
from plots.dynamic.mi_matrix import SensitivityHeatmapPanel
from plots.dynamic.attr_influence_graph import AttributeInfluenceGraphPanel
from plots.dynamic.point_table import TableViewPanel
from plots.dynamic.metrics_summary import EmbeddingMetricsOverviewPanel
class PanelSelector(Panel):
    def __init__(self):
        """A panel for selecting and adding other panels."""
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Input': {
                'Cluster Selector': ClusterSelectorPanel,
                'RadViz': RadVizPanel,
                'Input Mixture Selector': InputMixtureSelectorPanel,
                'Target Mixture Selector': TargetMixtureSelectorPanel,
            },
            'Filter': {
                'Dataset Filter': DatasetFilterPanel,
                'Column Filter': ColumnSelectorPanel,
                "Score Optimizer":IntervalScorePanel,
                'Dimension Reduced Filter': VisualizationPanel,
            },
            'Graphs': {
                
                'Correlation Matrix': CorrelationPanel,
                "Embeddings":EmbeddingsPanel,
                "βVAE":LatentExplorerPanel, 
                'RadViz': RadVizPanel,
                'Parallel Coordinates': ParallelCoordinatesPanel,
                'Feature Sequence': FeatureSequencePanel,
            },
            "Metrics & Insight":{
                'Dataset Info': DatasetInfoPanel,
                'Embeddings Metrics Comparison': EmbeddingComparisonPanel,
                "Embedding Metrics Summary": EmbeddingMetricsOverviewPanel,
                'Cluster Metrics & Coverage': MetricsPanel,
                "Sensitivity Matrix": SensitivityHeatmapPanel,
                "Attr Influence Graph": AttributeInfluenceGraphPanel, 
                },
            "SelectionOutput":{
                'Pointtable': TableViewPanel, 
                }

        }
    """"'Input': {
                'Cluster Selector': ClusterSelectorPanel,
                'RadViz': RadVizPanel,
                'Input Mixture Selector': InputMixtureSelectorPanel,
                'Target Mixture Selector': TargetMixtureSelectorPanel,
            },
            'Filter': {
                'Dataset Filter': DatasetFilterPanel,
                'Column Filter': ColumnSelectorPanel,
                'Dimension Reduced Filter': VisualizationPanel,
            },
            'Graphs': {
                'Dataset Info': DatasetInfoPanel,
                'Correlation Matrix': CorrelationPanel,
                'Cluster Metrics & Coverage': MetricsPanel,
                'Embeddings Metrics': EmbeddingComparisonPanel,
                "Embeddings":EmbeddingsPanel,
                "Embed ßVAE":LatentExplorerPanel,
                "Score Optimizer":IntervalScorePanel,
                'RadViz': RadVizPanel,
                'Parallel Coordinates': ParallelCoordinatesPanel,
                'Feature Sequence': FeatureSequencePanel,
                "MI Matrix": MutualInfoPanel,
                "Attr Influence Graph": AttributeInfluenceGraphPanel,
            }"""
    def get_layout(self):
        base_layout = super().get_layout()
        # Entferne den X-Button (Delete-Button) aus dem Header
        header = base_layout.children[1]
        header.children = [header.children[0]]
        content_div = base_layout.children[2]

        dropdowns = []
        for category, panels in self.available_panels.items():
            dropdowns.append(
                html.Div([
                    html.Label(category, className='dropdown-label'),
                    dcc.Dropdown(
                        id=f'panel-selector-{category.lower().replace(" ", "-")}',
                        options=[
                            {'label': name, 'value': name}
                            for name in panels.keys()
                        ],
                        placeholder=f"Choose a {category} Panel",
                        style={'width': '100%', 'minWidth': '180px', 'maxWidth': '320px'}
                    )
                ], style={'flex': '1 1 220px', 'minWidth': '180px', 'maxWidth': '340px', 'marginRight': '20px', 'marginBottom': '10px'})
            )

        # Responsive flex-wrap Layout für Dropdowns
        content_div.children = html.Div(
            dropdowns,
            style={
                'display': 'flex',
                'flexWrap': 'wrap',
                'gap': '20px',
                'width': '100%',
                'boxSizing': 'border-box',
                'alignItems': 'flex-start',
                'justifyContent': 'flex-start',
                'minWidth': 0
            }
        )
        return base_layout
