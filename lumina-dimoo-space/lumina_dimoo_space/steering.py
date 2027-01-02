"""Apply per-layer directions to selected rows of the conditional pass."""
from contextlib import ExitStack, contextmanager

import torch

from .capture import Capture


@contextmanager
def intervention(adapter, ids, target, strength, layer_vectors, step_ids, response_length=0):
    layout = adapter.alignment(ids[0])
    text = layout["prompt_text_positions"] + list(range(ids.size(1), ids.size(1) + response_length))
    visual = layout["visual_positions"]
    rows = {"text": text, "visual": visual, "text+visual": text + visual}[target]
    positions = torch.tensor(rows, dtype=torch.long, device=adapter.device)

    def steer_layer(direction):
        def apply(module, args, output):
            if not counter.conditional or counter.evaluations not in step_ids:
                return
            hidden = output[0].clone()
            selected = hidden[0].index_select(0, positions)
            edited = (selected.float() + strength * direction).to(hidden.dtype)
            hidden[0].index_copy_(0, positions, edited)
            return (hidden, *output[1:])

        return apply

    with Capture(adapter, [], step=0) as counter, ExitStack() as hooks:
        for layer, direction in layer_vectors.items():
            handle = adapter.layers[layer].register_forward_hook(steer_layer(direction))
            hooks.callback(handle.remove)
        yield


def steer_answer(adapter, ids, target, strength, layer_vectors, step_ids, settings):
    with intervention(adapter, ids, target, strength, layer_vectors, step_ids, settings["max_new_tokens"]):
        return adapter.answer(ids, **settings)


def steer_generate(adapter, prompt, target, strength, layer_vectors, step_ids, settings):
    inputs = adapter.prepare_generation(prompt)
    with intervention(adapter, inputs["prompt"], target, strength, layer_vectors, step_ids):
        codes = adapter.generate_codes(inputs, **settings)
    return adapter.decode(codes)
