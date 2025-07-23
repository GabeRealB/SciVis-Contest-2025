#framework.py holds the panel blueprints for the app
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


class SelectableOptionsPanel(Panel):
    def __init__(
        self, 
        title="Selectable Options Panel",
        id=None, 
        width=1, 
        group="default",
        highlight_default=True,
        restrict_mode_default="n",  #"restrict", "n", or "exclude"
        expand_default=True,  # default checked
        collapse_default=False,
        show_clustersize_default=False,
    ):
        super().__init__(title=title, id=id, width=width, group=group)
        self.state.update({
            'highlight_selected': highlight_default,
            'restrict_mode': restrict_mode_default,
            'expand': expand_default,
            'collapse': collapse_default,
            'show_clustersize': show_clustersize_default,
        })

    def get_selection_controls(self):
        # IDs
        checklist_id = {'type': 'selectpanel-checklist', 'index': self.id, 'group': self.group}
        radio_id = {'type': 'selectpanel-radio', 'index': self.id, 'group': self.group}
        extra_options_id = {'type': 'selectpanel-extra-options', 'index': self.id, 'group': self.group}
        # Compose controls as a horizontal/vertical group
        controls = html.Div([
            html.Div([
                html.Span('Selections:', style={'fontWeight': 'bold', 'marginRight': '4px'}),
                dcc.Checklist(
                    options=[{'label': 'Highlight', 'value': 'highlight'}],
                    value=['highlight'] if self.state.get('highlight_selected') else [],
                    id=checklist_id,
                    inline=True,
                    style={'display': 'inline-block', 'marginRight': '8px'}
                ),
                # Mutually exclusive radio for restrict/exclude/n
                dcc.RadioItems(
                    options=[
                        {'label': 'Restrict', 'value': 'restrict'},
                        {'label': 'N', 'value': 'n'},
                        {'label': 'Exclude', 'value': 'exclude'}
                    ],
                    value=self.state.get('restrict_mode', 'restrict'),
                    id=radio_id,
                    inline=True,
                    style={'display': 'inline-block', 'marginRight': '8px'}
                ),
            ], style={'marginRight': '20px', 'display': 'inline-block'}),
            # Extra options
            dcc.Checklist(
                options=[
                    {'label': 'Expand', 'value': 'expand'},
                    {'label': 'Collapse', 'value': 'collapse'},
                    {'label': 'Show Clustersize', 'value': 'show_clustersize'}
                ],
                value=[
                    v for v, flag in [
                        ('expand', self.state.get('expand', True)),
                        ('collapse', self.state.get('collapse', False)),
                        ('show_clustersize', self.state.get('show_clustersize', False))
                    ] if flag
                ],
                id=extra_options_id,
                inline=True,
                style={'display': 'inline-block'}
            )
        ],
        style={
            'position': 'absolute',
            'right': '12px',
            'top': '12px',
            'zIndex': 10,
            'fontSize': '0.9em'
        })
        return controls

    def get_layout(self, state=None):
        if state:
            self.state.update(state)
        outer = super().get_layout(state=self.state)
        children = list(outer.children)
        # Insert controls top right
        children.insert(1, self.get_selection_controls())
        outer.children = children
        outer.style['position'] = 'relative'
        return outer
class SelectablePanel(Panel):
    def __init__(
        self, 
        title="Selectable Panel",
        id=None, 
        width=1, 
        group="default",
        highlight_default=True,  # default checked
        restrict_default=False,  # default unchecked
    ):
        super().__init__(title=title, id=id, width=width, group=group)
        self.state['highlight_selected'] = highlight_default
        self.state['restrict_to_selected'] = restrict_default

    def get_selection_controls(self):
        """
        Returns a Dash html.Div with the two checkboxes and their ids.
        """
        highlight_id = {'type': 'selectpanel-highlight', 'index': self.id, 'group': self.group}
        restrict_id = {'type': 'selectpanel-restrict', 'index': self.id, 'group': self.group}
        controls = html.Div([
            dcc.Checklist(
                options=[
                    {'label': 'Highlight selected', 'value': 'highlight'},
                    {'label': 'Restrict to selection', 'value': 'restrict'}
                ],
                value=[
                    v for v in ['highlight', 'restrict']
                    if (
                        (v == 'highlight' and self.state.get('highlight_selected')) or
                        (v == 'restrict' and self.state.get('restrict_to_selected'))
                    )
                ],
                id={'type': 'selectpanel-checklist', 'index': self.id, 'group': self.group},
                inline=True
            )
        ],
        style={
            'position': 'absolute',
            'right': '12px',
            'top': '12px',
            'zIndex': 10,
            'fontSize': '0.9em'
        })
        return controls

    def get_layout(self, state=None):
        """
        Typical panel layout with the checkboxes on the side (top-right).
        """
        # Merge state if supplied
        if state:
            self.state.update(state)
        outer = super().get_layout(state=self.state)
        # Insert the controls
        # Trick: shallow copy and add controls at desired location
        children = list(outer.children)
        # Place the checkboxes at the top right "absolute", relative to panel
        children.insert(1, self.get_selection_controls())
        outer.children = children
        # Style: parent div needs 'position:relative' for absolute child to work
        outer.style['position'] = 'relative'
        return outer