from plots.dynamic.framework import Panel
from dash import html, dcc, callback, Input, Output, State
from utils.utils import data
import glob
import os
import json

class SaveLoadPanel(Panel):
    def __init__(self):
        super().__init__(title="Save and Load", width=1)

    def get_layout(self, state=None):
        base_layout = super().get_layout(state)
        # Remove the delete button from the header
        # base_layout.children[0] is dcc.Store, [1] is header, [2] is content
        header = base_layout.children[1]
        # Remove the delete button (second child)
        header.children = [header.children[0]]
        # Zweispaltiges Layout: links Load, rechts Save

        preset_dir = data('states')
        print(f"[PRESET DROPDOWN] preset_dir={preset_dir}")
        try:
            files = glob.glob(os.path.join(preset_dir, '*.json'))
            options = [
                {'label': os.path.basename(f), 'value': os.path.basename(f)}
                for f in files
            ]
            print(f"[PRESET DROPDOWN] options={options}")
        except Exception as e:
            print(f'[Preset Dropdown] Fehler beim Lesen der Presets: {e}')
            options = []
        
        content_div = base_layout.children[2]
        content_div.children = html.Div([
            # Load-Bereich (links)
            html.Div([
                dcc.Upload(
                    id='panel-selector-load-upload',
                    children=html.Div([
                        html.Div('Drag file here', style={
                            'fontSize': '1em',
                            'color': '#888',
                            'height': '100%',
                            'display': 'flex',
                            'alignItems': 'center',
                            'justifyContent': 'center',
                            'width': '100%'
                        }),
                    ]),
                    multiple=False,
                    style={
                        'width': '100%',
                        'height': '48px',
                        'border': '2px dashed #aaa',
                        'borderRadius': '8px',
                        'padding': '0',
                        'textAlign': 'center',
                        'background': '#fafafa',
                        'marginBottom': '12px',
                        'display': 'flex',
                        'alignItems': 'center',
                        'justifyContent': 'center',
                    },
                    style_active={
                        'border': '2px solid #1976d2',
                        'background': '#e3f2fd'
                    }
                ),
                dcc.Dropdown(
                    id='panel-selector-preset-dropdown',
                    options=options,
                    placeholder='Choose preset...',
                    style={'width': '100%', 'marginBottom': '12px'}
                ),
            ], style={'flex': '1', 'display': 'flex', 'flexDirection': 'column', 'marginRight': '20px', 'minWidth': '180px'}),
            # Save-Bereich (rechts)
            html.Div([
                html.Div([
                    dcc.Input(
                        id='panel-selector-save-filename',
                        type='text',
                        value='panels_store',
                        style={
                            'width': '100%',
                            'background': '#fff',
                            'border': '1px solid #ccc',
                            'borderRadius': '6px',
                            'padding': '8px 48px 8px 12px',
                            'fontSize': '1em',
                            'boxSizing': 'border-box',
                            'appearance': 'none',
                            'outline': 'none',
                            'transition': 'border-color 0.2s',
                            'position': 'relative',
                        },
                        placeholder='Filename...'
                    ),
                    html.Div('.json', style={
                        'position': 'absolute',
                        'right': '16px',
                        'top': 0,
                        'bottom': 0,
                        'display': 'flex',
                        'alignItems': 'center',
                        'height': '100%',
                        'color': '#888',
                        'fontSize': '1em',
                        'pointerEvents': 'none',
                        'paddingLeft': '4px',
                    })
                ], style={'position': 'relative', 'width': '100%', 'marginBottom': '12px'}),
                html.Button(
                    'Save',
                    id='panel-selector-save-btn',
                    n_clicks=0,
                    className='primary-button',
                    style={'width': '100%', 'marginBottom': '0px'}
                ),
                dcc.Download(id='panel-selector-save-download'),
            ], style={'flex': '1', 'display': 'flex', 'flexDirection': 'column', 'minWidth': '180px'})
        ], style={'display': 'flex', 'flexDirection': 'row', 'gap': '10px', 'width': '100%'})
        return base_layout

 