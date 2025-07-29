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
from plots.dynamic.mixture_selector import InputMixtureSelectorPanel, TargetMixtureSelectorPanel
from plots.dynamic.input_segment_feature_plots import InputSegmentFeaturePlotsPanel
from plots.dynamic.feature_optimizer import FtOptimizeDatapointFilterPanel, FtOptimizeRadVizPanel, FtOptimizeFeaturePlotsPanel, FtOptimizeParallelCoordinatesPanel
from dash import html, dcc
from plots.dynamic.point_table import TableViewPanel
from plots.dynamic.embedding_explorer_2d_3d import EmbeddingsPanel
from plots.dynamic.embedding_metrics import EmbeddingComparisonPanel
from plots.dynamic.latent_explorer_vae import LatentExplorerPanel
from plots.dynamic.optimize_score_selector import IntervalScorePanel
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
                'Dimension Reduced Filter': VisualizationPanel,
            },
            'Graphs': {
                'Dataset Info': DatasetInfoPanel,
                'Correlation Matrix': CorrelationPanel,
                'Features on Input Segment': InputSegmentFeaturePlotsPanel,
                'Cluster Metrics & Coverage': MetricsPanel,
                'Embeddings Metrics': EmbeddingComparisonPanel,
                "Embeddings":EmbeddingsPanel,
                "Embed ßVAE":LatentExplorerPanel,
                "Score Optimizer":IntervalScorePanel,
            },
            'Feature Optimizer': {
                'Datapoint Filter': FtOptimizeDatapointFilterPanel,
                'RadViz': FtOptimizeRadVizPanel,
                'Feature Behavior': FtOptimizeFeaturePlotsPanel,
                'Parallel Coordinates': FtOptimizeParallelCoordinatesPanel
            }
        }
        
    def get_layout(self):
        base_layout = super().get_layout()
        content_div = base_layout.children[1]  # Get the content div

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
                        style={'width': '300px'}
                    )
                ], style={'marginRight': '20px'})
            )

        content_div.children = html.Div(
            dropdowns,
            style={'position': 'relative', 'zIndex': '9999', 'display': 'flex', 'gap': '20px'}
        )
        return base_layout
