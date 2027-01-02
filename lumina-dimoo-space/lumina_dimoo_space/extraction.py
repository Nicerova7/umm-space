"""Common options and activation files for U and G."""
import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from .adapter import LuminaDiMOOAdapter


def extraction_parser(description, steps):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--samples-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for hidden_states.pt.")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--capture-step", type=int, help="One-based evaluation. Default: last.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run_extraction(parser, extract):
    args = parser.parse_args()
    path = args.output / "hidden_states.pt"
    if path.exists():
        parser.error(f"output already exists: {path}")
    if args.capture_step is None:
        args.capture_step = args.steps
    if not 1 <= args.capture_step <= args.steps:
        parser.error("--capture-step must be between 1 and --steps")

    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    with args.samples_file.open(encoding="utf-8-sig") as source:
        records = (json.loads(line) for line in source if line.strip())
        samples = list(islice(records, args.max_samples))
    if not samples:
        parser.error("no samples found")
    settings = {key: value for key, value in vars(args).items()
                if key not in ("samples_file", "output", "max_samples")}
    payload = extract(LuminaDiMOOAdapter(), samples, **settings)
    payload["metadata"]["samples_file"] = str(args.samples_file.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(payload, output)
    print(path)


def activations(adapter, task, samples, captures, settings, **details):
    states = torch.stack([torch.stack([c.states[i] for i in c.layers]) for c in captures])
    metadata = dict(
        model=adapter.metadata(), source_task=task, layers=captures[0].layers,
        capture_step=captures[0].step, extraction_settings=settings,
        state_dtype=str(states.dtype), **details,
    )
    records = [dict(input_ids=c.input_ids.tolist(), evaluations=c.evaluations) for c in captures]
    return dict(hidden_states=states, samples=samples, sample_metadata=records, metadata=metadata)
