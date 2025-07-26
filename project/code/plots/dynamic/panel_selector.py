from plots.dynamic.framework import Panel
from plots.dynamic.correlation import CorrelationPanel
from plots.dynamic.dataset_selector import DatasetSelectorPanel
from plots.dynamic.dataset_filter import DatasetFilterPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
from plots.dynamic.visualization import VisualizationPanel
from plots.dynamic.metrics import MetricsPanel
from plots.dynamic.column_selector import ColumnSelectorPanel
from plots.dynamic.radviz import RadVizPanel
from plots.dynamic.parallel_coordinates import ParallelCoordinatesPanel
from plots.dynamic.mixture_selector import InputMixtureSelectorPanel, TargetMixtureSelectorPanel
from plots.dynamic.input_segment_feature_plots import InputSegmentFeaturePlotsPanel
from plots.dynamic.feature_optimizer import FtOptimizeDatapointFilterPanel, FtOptimizeRadVizPanel, FtOptimizeFeaturePlotsPanel, FtOptimizeParallelCoordinatesPanel
from plots.dynamic.feature_sequence import FeatureSequencePanel
from dash import html, dcc

class PanelSelector(Panel):
    def __init__(self):
        """A panel for selecting and adding other panels."""
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Input': {
                'Dataset Selector': DatasetSelectorPanel,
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
                'Metrics & Coverage': MetricsPanel,
                'RadViz': RadVizPanel,
                'Parallel Coordinates': ParallelCoordinatesPanel,
                'Feature Sequence': FeatureSequencePanel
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
