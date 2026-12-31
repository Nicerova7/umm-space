"""Generate checked Show-o2 images with optional notebook steering vectors."""
import argparse
import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from tqdm import tqdm

from experiments.custom_utils import steer_denoising
from experiments.flow_head_utils import steer_flow_head

from .adapter import ShowO2Adapter


def prepare_steering(adapter, args):
    if args.strength == 0:
        return nullcontext

    payload = torch.load(args.vector_path, map_location="cpu", weights_only=True)
    if "head_vectors" in payload:
        hook, vectors = steer_flow_head, payload["head_vectors"]
    elif "head_vector" in payload:
        hook = steer_flow_head
        blocks = adapter.model.diffusion_head_a
        vectors = dict.fromkeys(range(len(blocks)), payload["head_vector"])
    else:
        hook, vectors = steer_denoising, payload["vectors"]

    layer_vectors = {layer: vectors[layer] for layer in (args.layers or vectors)}
    rule = dict(tokens="all", operation=args.operation, alpha=args.strength)
    rules = {target: rule for target in args.target.split("+")}
    iterations = [step - 1 for step in args.steer_steps]
    return partial(
        hook, adapter, vectors=layer_vectors, layers=list(layer_vectors),
        iterations=iterations or "all", total_evaluations=args.steps - 1, **rules,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompt_input = parser.add_mutually_exclusive_group(required=True)
    prompt_input.add_argument("--prompt", action="append", help="Prompt text. Repeat for multiple images.")
    prompt_input.add_argument("--prompts-file", type=Path, help="UTF-8 file with one prompt per line.")
    parser.add_argument("--vector-path", type=Path, help="Show-o2 notebook vector file.")
    parser.add_argument("--strength", type=float, required=True, help="Use 0 for the baseline.")
    parser.add_argument("--target", choices=("text", "visual", "text+visual"), default="text")
    parser.add_argument("--operation", choices=("add", "component"), default="add")
    parser.add_argument("--layers", type=int, nargs="+", help="Zero-based layers. Defaults to exported layers.")
    parser.add_argument("--steer-steps", type=int, nargs="+", default=(),
                        help="One-based model evaluations. Defaults to all evaluations.")
    parser.add_argument("--steps", type=int, default=50, help="Number of Euler time points.")
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42, help="Seed reset for each prompt.")
    parser.add_argument("--output", type=Path, default=Path("outputs/steered-t2i"))
    args = parser.parse_args()

    prompts = args.prompt
    if args.prompts_file:
        prompts = args.prompts_file.read_text(encoding="utf-8-sig").splitlines()
    prompts = [prompt for prompt in prompts if prompt.strip()]
    if not prompts:
        parser.error("provide at least one non-blank prompt")
    if args.steps < 2 or args.guidance < 0:
        parser.error("--steps must be >= 2 and --guidance must be >= 0")
    if args.strength != 0 and args.vector_path is None:
        parser.error("--vector-path is required for nonzero strength")
    # Euler makes one model evaluation per interval between time points.
    if any(step < 1 or step >= args.steps for step in args.steer_steps):
        parser.error("--steer-steps must be between 1 and --steps minus 1")

    adapter = ShowO2Adapter()
    steering = prepare_steering(adapter, args)

    images_dir = args.output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for index, prompt in enumerate(tqdm(prompts, desc="Generating images", unit="image")):
            with steering():
                image = adapter.generate(prompt, steps=args.steps, guidance=args.guidance, seed=args.seed)
            image_path = images_dir / f"{index:06d}.png"
            with image_path.open("xb") as file:
                image.save(file, format="PNG")
            record = dict(
                index=index, prompt=prompt, image=image_path.relative_to(args.output).as_posix(),
                has_nsfw_concept=image.info["has_nsfw_concept"],
            )
            manifest.write(json.dumps(record) + "\n")
            manifest.flush()


if __name__ == "__main__":
    main()
