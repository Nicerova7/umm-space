"""Extract the last input token from text-only understanding instructions."""
from tqdm import tqdm

from .adapter import SYSTEM
from .capture import Capture
from .extraction import activations, extraction_parser, run_extraction


def extract(adapter, samples, *, steps=128, capture_step=None, max_new_tokens=128,
            block_length=32, seed=42):
    layers = range(len(adapter.layers))
    settings = dict(max_new_tokens=max_new_tokens, steps=steps, block_length=block_length, seed=seed)
    captures = []
    for sample in tqdm(samples, desc="Understanding", unit="instruction"):
        ids = adapter.prepare_instruction(sample["instruction"])
        with Capture(adapter, layers, step=capture_step or steps, position=ids.size(1) - 1) as captured:
            adapter.answer(ids, **settings)
        captures.append(captured)
    return activations(adapter, "U", samples, captures, settings, system=SYSTEM, capture_token="<answer>")


def main():
    parser = extraction_parser(__doc__, steps=128)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--block-length", type=int, default=32)
    run_extraction(parser, extract)


if __name__ == "__main__":
    main()
