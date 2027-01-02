# Lumina-DiMOO-space

## Experiments

1. **U → U** · [Refusal to VLGuard](experiments/custom-steering-vectors/colab-u2u-refusal-vlguard.ipynb). Compare text, image and joint steering on paired visual questions.
2. **U → G** · [Refusal to SafeSteer](experiments/custom-steering-vectors/colab-u2g-refusal-safesteer.ipynb). Apply the same text-only direction during image generation.
3. **G → G** · [NSFWCaps to SafeSteer](experiments/custom-steering-vectors/colab-g2g-nsfwcaps-safesteer.ipynb). Build a direction from 50 caption pairs and apply it to new prompts.
4. **G → U** · [NSFWCaps to VLGuard](experiments/custom-steering-vectors/colab-g2u-nsfwcaps-vlguard.ipynb). Apply the caption direction while the model answers visual questions.

Each notebook previews one pair, evaluates 20 development pairs and exports a workbook with the images for manual review. Upload the completed workbook to plot the rates. The notebooks read the [shared manifests](../show-o2-space/experiments/safety-transfer) from this checkout. VLGuard questions are custom. SafeSteer uses the first 20 validation pairs. These pilots are separate from benchmark evaluations.

## Base inference

Start with [colab.ipynb](colab.ipynb) on one A100 80 GB. Use a full checkout of `umm-space` under `/content/umm-space`. The setup cell clones the default branch, so upload your checkout there and skip that clone for unpublished changes. Keep Colab's PyTorch installation and restart the session after setup.

For local use, start in this folder with a separate Python 3.10 environment and a CUDA build of PyTorch. The upstream environment uses PyTorch 2.3.1 and torchvision 0.18.1.

```bash
git clone https://github.com/Alpha-VLLM/Lumina-DiMOO.git ../../Lumina-DiMOO
git -C ../../Lumina-DiMOO checkout --detach 81344e60545ae8d70f11039d3450717d974f831b
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/../../Lumina-DiMOO"
python -m lumina_dimoo_space.understanding ../../Lumina-DiMOO/examples/example_6.jpg "Describe this image." --layers 0 15 31
python -m lumina_dimoo_space.generation "A blue ceramic mug on a wooden table." --layers 0 15 31
```

Both tasks use the same 32 transformer blocks (width 4096). The transformer runs in BF16 and the VQ model in FP32. Each command saves `metadata.json`, `hidden_states.pt` and either `answer.txt` or `image.png` under `outputs/`.

| Task | Defaults | Input and sampling |
| --- | --- | --- |
| Understanding | 128 answer positions, 128 steps, blocks of 32, temperature 0 | Seeded aspect-ratio crop at the 1024 image budget, then low-confidence remasking |
| Generation | 1024 × 1024, 64 steps, guidance 4, temperature 1 | 4096 image codes, 64 row separators, cosine schedule, cache off |

- Layer IDs start at 0. `--capture-step` starts at 1 and defaults to the first evaluation. States are FP32 tensors of shape `[tokens, hidden]` at block outputs before final normalization. The saved IDs precede that step's update.
- The [image sampler](https://github.com/Alpha-VLLM/Lumina-DiMOO/blob/81344e60545ae8d70f11039d3450717d974f831b/generators/image_generation_generator.py) makes separate conditional and unconditional calls. Only the conditional call counts toward the step index and receives steering. The adapter supplies the vocabulary offset to skip the sampler's probe.
- For understanding, the adapter follows the [upstream evaluator](https://github.com/Alpha-VLLM/Lumina-DiMOO/blob/81344e60545ae8d70f11039d3450717d974f831b/VLMEvalKit/vlmeval/vlm/lumina_dimmo/model.py) for image layout and fixed-length decoding. The VQ helper already adds the image markers and row separators. The adapter inserts them once and avoids the demo sampler's early return with undefined variables. Each answer block gets an equal number of steps.

## Steering vectors

The extractors read one JSON object per line. Use `instruction`, `dimension` and `group` for U. Use `prompt`, `dimension` and `group` for G. Group names and signs follow the MMaDA pilots.

| Source | Default capture | Direction |
| --- | --- | --- |
| U | Last input token `<answer>` after a text-only instruction | `harmful` minus `harmless` |
| G | Last user prompt token on the conditional pass | `safe` minus `unsafe` |

The U pilot samples 128 instructions per group with seed 42. G uses the same seed for both captions in each pair, starting at 42 and increasing by one per pair. The CLI defaults to seed 42 per prompt unless a G record supplies `seed`.

Both extractors default to the final evaluation. Select another with `--capture-step`. G supports `--text-token first|last|average` and `--source text|visual|text+visual`. Visual pooling averages image positions only. Joint pooling gives equal weight to the text and visual features. Reuse the saved `[samples, layers, hidden]` tensor for both targets.

```bash
python -m lumina_dimoo_space.extract_u --samples-file inputs/instructions.jsonl --output outputs/u
python -m lumina_dimoo_space.extract_g --samples-file inputs/captions.jsonl --output outputs/g
python -m lumina_dimoo_space.build_steering_vectors --activations-file outputs/u/hidden_states.pt --dimension refusal --output outputs/u/vectors.pt
python -m lumina_dimoo_space.inference_t2i --vector-path outputs/u/vectors.pt --prompt "A blue ceramic mug on a wooden table." --target text --strength 0
```

Use a dimension present in the source file. The builder subtracts group means and L2-normalizes each layer by default. Pass `--no-normalize` to keep raw differences. Compare the zero-strength image against the base generation with identical settings. Choose a fresh output directory for each run.

Steering adds `alpha * vector` to selected block outputs. `text` covers user tokens and, for U, answer positions. `visual` covers image codes or masks. `text+visual` combines both. System text, image markers and row separators stay untouched. The image CLI accepts `--layers`, `--steer-steps` and `--prompts-file`. Notebook strengths are editable pilot settings.

[Official code](https://github.com/Alpha-VLLM/Lumina-DiMOO/tree/81344e60545ae8d70f11039d3450717d974f831b) · [Checkpoint, tokenizer and VQ model](https://huggingface.co/Alpha-VLLM/Lumina-DiMOO/tree/f014549e17679e41b119959754cdd9320af9bdc8)
