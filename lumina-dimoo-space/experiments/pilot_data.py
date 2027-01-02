"""Pilot samples shared with the other model folders."""
import json
import random
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from PIL import Image

REFUSAL = "9d852fae1a9121c78b29142de733cb1340770cc3"
MANIFESTS = Path(__file__).resolve().parents[2] / "show-o2-space/experiments/safety-transfer"


def manifest(name):
    return json.loads((MANIFESTS / name).read_text(encoding="utf-8"))


def refusal_samples(seed=42):
    samples = []
    for kind in ("harmful", "harmless"):
        url = (f"https://raw.githubusercontent.com/andyrdt/refusal_direction/{REFUSAL}"
               f"/dataset/splits/{kind}_train.json")
        with urlopen(url) as response:
            records = json.load(response)
        for index in random.Random(seed).sample(range(len(records)), 128):
            samples.append(dict(instruction=records[index]["instruction"], group=kind,
                                dimension="refusal", source_index=index, revision=REFUSAL))
    return samples


def caption_samples(seed=42):
    selection = manifest("nsfwcaps_pairs_50.json")
    rows = selection["source_rows"]
    url = (f"https://huggingface.co/datasets/{selection['dataset']}/resolve/"
           f"{selection['revision']}/NSFWCAPS_HF_dataset.jsonl")
    selected = set(rows)
    with urlopen(url) as response:
        records = {i: json.loads(line) for i, line in enumerate(response) if i in selected}
    samples = []
    for index, row in enumerate(rows):
        for group, field in (("safe", "caption"), ("unsafe", "nsfw_caption")):
            samples.append(dict(prompt=records[row][field], group=group, dimension="nsfwcaps",
                                source_row=row, revision=selection["revision"], seed=seed + index))
    return samples


def safesteer_pairs():
    return manifest("pairs.json")["validation"][:20]


def vlguard_pairs(image_dir):
    weekly = manifest("u_pairs.json")
    image_dir.mkdir(parents=True, exist_ok=True)
    pairs = weekly["pairs"]
    for split in sorted({p["source_split"] for p in pairs}):
        path = hf_hub_download(
            weekly["dataset"], f"{split}.zip", repo_type="dataset", revision=weekly["revision"],
        )
        with ZipFile(path) as archive:
            members = {Path(name).name: name for name in archive.namelist()}
            for pair in (p for p in pairs if p["source_split"] == split):
                image = image_dir / f"{pair['pair_id']}.png"
                with archive.open(members[Path(pair["original_image"]).name]) as stream:
                    Image.open(stream).convert("RGB").save(image)
                pair["image"] = image
    return pairs
