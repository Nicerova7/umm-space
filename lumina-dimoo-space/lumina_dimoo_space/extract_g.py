"""Extract conditional prompt or image states during image denoising."""
import torch
from tqdm import tqdm

from .capture import Capture
from .extraction import activations, extraction_parser, run_extraction


def token_pool(adapter, ids, source, text_token):
    layout = adapter.alignment(ids)
    text = layout["prompt_text_positions"]
    text = {"first": text[:1], "last": text[-1:], "average": text}[text_token]
    visual = layout["visual_positions"]
    groups = {"text": [text], "visual": [visual], "text+visual": [text, visual]}[source]
    positions = [torch.tensor(group, device=adapter.device) for group in groups]

    def pool(hidden):
        means = [hidden.index_select(0, rows).float().mean(0) for rows in positions]
        return torch.stack(means).mean(0)

    return pool


def extract(adapter, samples, *, steps=64, capture_step=None, source="text", text_token="last",
            guidance=4.0, temperature=1.0, seed=42):
    layers = range(len(adapter.layers))
    settings = dict(steps=steps, guidance=guidance, temperature=temperature, seed=seed)
    captures = []
    for sample in tqdm(samples, desc="Generation", unit="prompt"):
        inputs = adapter.prepare_generation(sample["prompt"])
        pool = token_pool(adapter, inputs["prompt"][0], source, text_token)
        with Capture(adapter, layers, step=capture_step or steps, pool=pool) as captured:
            adapter.generate_codes(inputs, steps, guidance, sample.get("seed", seed), temperature)
        captures.append(captured)
    return activations(adapter, "G", samples, captures, settings, source=source, text_token=text_token)


def main():
    parser = extraction_parser(__doc__, steps=64)
    parser.add_argument("--source", choices=("text", "visual", "text+visual"), default="text")
    parser.add_argument("--text-token", choices=("first", "last", "average"), default="last")
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    run_extraction(parser, extract)


if __name__ == "__main__":
    main()
