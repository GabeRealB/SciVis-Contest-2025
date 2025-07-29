import numpy as np
from scipy.spatial import cKDTree

from dash import html, dcc, callback, ctx, Input, Output, State, MATCH, ALL, no_update

from utils.cfg import original_dataframe
from plots.dynamic.framework import Panel



fts = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]

slider_ids = {
    ft: ft[:-3].lower()
    for ft in fts
}



def mixture_selector_layout(ptype="", state=None, id=None, group=None, suffix: str = "") -> html.Div:
    state = state or {}

    start_values = {
        "KS1295[%]" : 20.0, 
        "6082[%]"   : 20.0, 
        "2024[%]"   : 20.0, 
        "bat-box[%]": 20.0, 
        "3003[%]"   : 20.0, 
        "4032[%]"   :  0.0
    }

    return html.Div([
        dcc.Store(id={"type": f"panel-state-{ptype}", "index": id, "group": group}),

        html.Label("Unlocked Element:"),
        dcc.RadioItems(
            id={"type": "unlocked-element" + suffix, "index": id, "group": group},
            options=[
                {
                    "label": ft,
                    "value": slider_ids[ft]
                }
                for ft in fts
            ],
            value=state.get("unlocked-element", "4032"),
            inline=True
        ),

        html.Div([
            html.Div([
                html.Label(ft[:-3] + ":"),
                dcc.Slider(
                    id={"type": slider_ids[ft] + suffix, "index": id, "group": group},
                    min = 0.0,
                    max = 100.0,
                    step = 1.0,
                    value = state.get(slider_ids[ft], start_values[ft]),
                    marks = {i: (str(int(i)) + "%" if i % 5 == 0 else "") for i in range(0, 101, 1)}
                )
            ])
            for ft in fts
        ])
    ])



class InputMixtureSelectorPanel(Panel):
    panel_type= "input_mixture"
    def __init__(self, id=None, state=None):
        super().__init__(title="Input Mixture Selector", id=id, width=1, state=state)


    def get_layout(self, state=None) -> html.Div:
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = mixture_selector_layout("input_mixture", state, self.id, self.group, "")
        return base_layout


class TargetMixtureSelectorPanel(Panel):
    panel_type= "target_mixture"
    def __init__(self, id=None, state=None):
        super().__init__(title="Target Mixture Selector", id=id, width=1, state=state)


    def get_layout(self, state=None) -> html.Div:
        base_layout = super().get_layout()
        content_div = base_layout.children[2]
        content_div.children = mixture_selector_layout("target_mixture", state, self.id, self.group, "-target")
        return base_layout








def register_callbacks_mixture_selector(app):
    @app.callback(
        Output({'type': 'panel-state-input_mixture', 'index': MATCH, 'group': MATCH}, 'data'),
        State({'type': 'panel-state-input_mixture', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({"type": "unlocked-element", "index": MATCH, "group": MATCH}, "value"),
        [Input({"type": slider_ids[ft], "index": MATCH, "group": MATCH}, "value") for ft in fts],
    )
    @app.callback(
        Output({'type': 'panel-state-target_mixture', 'index': MATCH, 'group': MATCH}, 'data'),
        State({'type': 'panel-state-target_mixture', 'index': MATCH, 'group': MATCH}, 'data'),
        Input({"type": "unlocked-element-target", "index": MATCH, "group": MATCH}, "value"),
        [Input({"type": slider_ids[ft]+"-target", "index": MATCH, "group": MATCH}, "value") for ft in fts],
    )
    def persist_mixture_selector_state(prev_state, unlocked, *values):
        state = dict(prev_state or {})
        
        idx2sid = [slider_ids[fts[i]] for i in range(len(fts))] 

        # Update only if not None
        if unlocked is not None:
            state["unlocked-element"] = unlocked

        if values is not None:
            for i in range(len(values)):
                if values[i] is not None:
                    state[idx2sid[i]] = values[i]
        
        return state
        
    @app.callback(
        [Output({"type": slider_ids[ft], "index": MATCH, "group": MATCH}, "disabled") for ft in fts],
        Input({"type": "unlocked-element", "index": MATCH, "group": MATCH}, "value")
    )
    @app.callback(
        [Output({"type": slider_ids[ft]+"-target", "index": MATCH, "group": MATCH}, "disabled") for ft in fts],
        Input({"type": "unlocked-element-target", "index": MATCH, "group": MATCH}, "value")
    )
    def update_unlocked_element(selection):
        return [slider_ids[ft] == selection for ft in fts]


    @app.callback(
        [Output({"type": slider_ids[ft], "index": MATCH, "group": MATCH}, "value") for ft in fts],
        Input({"type": "unlocked-element", "index": MATCH, "group": MATCH}, "value"),
        [Input({"type": slider_ids[ft], "index": MATCH, "group": MATCH}, "value") for ft in fts]
    )
    @app.callback(
        [Output({"type": slider_ids[ft]+"-target", "index": MATCH, "group": MATCH}, "value") for ft in fts],
        Input({"type": "unlocked-element-target", "index": MATCH, "group": MATCH}, "value"),
        [Input({"type": slider_ids[ft]+"-target", "index": MATCH, "group": MATCH}, "value") for ft in fts]
    )
    def update_sliders(unlocked, *values):
        changed = ctx.triggered_id
        if changed is not None:
            changed = changed["type"]

        out_values = list(values)[0:len(slider_ids)]
        sid2value = dict(zip(slider_ids.values(), out_values))
        sid2idx = dict(zip(slider_ids.values(), range(0, len(slider_ids))))

        if sum(out_values) - sid2value[unlocked] > 100.0:
            # invalid input
            out_values[sid2idx[changed]] = 0.0
            out_values[sid2idx[changed]] = 100.0 - sum(out_values)
        else:
            out_values[sid2idx[unlocked]] = 0.0
            out_values[sid2idx[unlocked]] = 100.0 - sum(out_values)
        
        return tuple(out_values)


    @app.callback(
        Output({"type": "selected-input-mixture", "group": MATCH}, "data"),
        [Input({"type": slider_ids[ft], "index": ALL, "group": MATCH}, "value") for ft in fts]
    )
    @app.callback(
        Output({"type": "selected-target-mixture", "group": MATCH}, "data"),
        [Input({"type": slider_ids[ft]+"-target", "index": ALL, "group": MATCH}, "value") for ft in fts]
    )
    def update_selected_input_mixture(*values):
        if len(values[0]) < 1:
            return None

        mixture_values = [v[0] for v in values]

        sid2idx = dict(zip(slider_ids.values(), range(0, len(slider_ids))))

        return {
            fts[i]: mixture_values[i]
            for i in range(len(fts))
        }
        

@callback(
    Output({"type": "sampled-datapoint-ids", "group": MATCH}, "data"),
    Output({"type": "selected-datapoint-indices", "group": MATCH}, "data", allow_duplicate = True),
    Input({"type": "current-indices", "group": MATCH}, "data"),
    Input({"type": "selected-input-mixture", "group": MATCH}, "data"),
    Input({"type": "selected-target-mixture", "group": MATCH}, "data"),
    prevent_initial_call = True
)
def update_sampled_datapoints(indices, input_mixture, target_mixture):
    print("update_sampled_datapoints MIXTURE SELECTOR")
    if indices is None or input_mixture is None or target_mixture is None:
        return no_update, no_update #DO NOT clear selections from other sources!

        df = original_dataframe.iloc[indices]
        
        marker_dir = {
            ft: target_mixture[ft] - input_mixture[ft]
            for ft in fts
        }

        origin_vec = np.array([
            input_mixture[ft] 
            for ft in fts
        ])
        
        dir_vec = np.array([ 
            marker_dir[ft]
            for ft in fts
        ])

        samples = 1000
        indices = None
        datapoints = df[fts].to_numpy()

        ts = np.linspace(0, 1, samples)
        sample_points = origin_vec + dir_vec[None, :] * ts[:, None]

        tree = cKDTree(datapoints)

    distances, indices = tree.query(sample_points)
    
    sample_ids = [0]
    filtered_indices = [indices[0]]
    last_index = indices[0]
    for i in range(1, samples):
        if indices[i] != indices[i-1]:
            last_index = indices[i]
            sample_ids.append(i+1)
            filtered_indices.append(indices[i])
    indices = filtered_indices

    #transform to global indices
    indices = df.index[indices]

    return sample_ids, indices