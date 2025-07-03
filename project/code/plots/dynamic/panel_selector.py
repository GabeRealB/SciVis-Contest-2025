from plots.dynamic.framework import Panel
from plots.dynamic.correlation import CorrelationPanel
from plots.dynamic.dataset_selector import DatasetSelectorPanel
from plots.dynamic.dataset_filter import DatasetFilterPanel
from plots.dynamic.dataset_info import DatasetInfoPanel
from plots.dynamic.visualization import VisualizationPanel
from plots.dynamic.column_selector import ColumnSelectorPanel
from plots.dynamic.radviz import InputRadVizPanel
from plots.dynamic.mixture_selector import InputMixtureSelectorPanel, TargetMixtureSelectorPanel
from plots.dynamic.input_segment_feature_plots import InputSegmentFeaturePlotsPanel
from plots.dynamic.feature_optimizer import FtOptimizeDatapointFilterPanel, FtOptimizeRadVizPanel, FtOptimizeFeaturePlotsPanel, FtOptimizeParallelCoordinatesPanel
from dash import html, dcc
from plots.dynamic.point_table import TableViewPanel

class PanelSelector(Panel):
    def __init__(self):
        """Ein Panel zum Auswählen und Hinzufügen von anderen Panels."""
        super().__init__(title="Panel Selector")
        self.available_panels = {
            'Dataset Selector': DatasetSelectorPanel,
            'Correlation Matrix': CorrelationPanel,
            'Dataset Filter': DatasetFilterPanel,
            'Dataset Info': DatasetInfoPanel,
            'Reduced Data Visualization': VisualizationPanel,
            'Column Selector': ColumnSelectorPanel,
            'Input Parameter Space RadViz': InputRadVizPanel,
            'Input Mixture Selector': InputMixtureSelectorPanel,
            'Target Mixture Selector': TargetMixtureSelectorPanel,
            'Features on Input Segment': InputSegmentFeaturePlotsPanel,
            'Feature Optimizer: Datapoint Filter': FtOptimizeDatapointFilterPanel,
            'Feature Optimizer: RadViz': FtOptimizeRadVizPanel,
            'Feature Optimizer: Feature Behavior': FtOptimizeFeaturePlotsPanel,
            'Feature Optimizer: Parallel Coordinates': FtOptimizeParallelCoordinatesPanel,
            'Table View (Selected Points)' : TableViewPanel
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
        ], style={'position': 'relative', 'zIndex': '9999'})
        return base_layout
