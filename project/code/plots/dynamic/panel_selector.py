from plots.dynamic.framework import Panel
from plots.dynamic.correlation import CorrelationPanel
from plots.dynamic.dataset_selector import DatasetSelectorPanel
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

class PanelSelector(Panel):
    def __init__(self):
        """A panel for selecting and adding other panels."""
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Input': {
                'Dataset Selector': DatasetSelectorPanel,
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
                'Metrics & Coverage': MetricsPanel,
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

        # Add Save and Load buttons below dropdowns
        layout_with_save_load = html.Div([
            html.Div(
                dropdowns,
                style={'position': 'relative', 'zIndex': '9999', 'display': 'flex', 'gap': '20px'}
            ),
            html.Div([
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
            ], style={'marginTop': '20px', 'display': 'flex', 'flexDirection': 'row'})
        ])
        content_div.children = layout_with_save_load
        return base_layout
