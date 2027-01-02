"""Lumina-DiMOO inference with the official shared transformer and VQ tokenizer."""
import torch
from diffusers import VQModel
from transformers import AutoTokenizer

from config import SPECIAL_TOKENS as TOKENS
from generators.image_generation_generator import generate_image
from model import LLaDAForMultiModalGeneration
from utils.generation_utils import get_num_transfer_tokens, setup_seed
from utils.image_utils import (
    add_break_line, calculate_vq_params, decode_vq_to_image, encode_img_with_breaks,
    preprocess_image,
)
from utils.prompt_utils import generate_multimodal_understanding_prompt, generate_text_to_image_prompt

UPSTREAM_REVISION = "81344e60545ae8d70f11039d3450717d974f831b"
MODEL_ID = "Alpha-VLLM/Lumina-DiMOO"
MODEL_REVISION = "f014549e17679e41b119959754cdd9320af9bdc8"
SYSTEM = "You are a helpful assistant."


class LuminaDiMOOAdapter:
    def __init__(self, resolution=1024):
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.resolution = resolution
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.model = LLaDAForMultiModalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, torch_dtype=self.dtype, device_map={"": 0},
        ).eval().requires_grad_(False)
        self.vq = VQModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, subfolder="vqvae",
        ).to(self.device).eval().requires_grad_(False)
        self.layers = self.model.model.transformer.blocks

    def metadata(self):
        return dict(
            model=MODEL_ID, model_revision=MODEL_REVISION, upstream_revision=UPSTREAM_REVISION,
            vq_subfolder="vqvae", dtype=str(self.dtype), resolution=self.resolution,
            capture="block output before final norm, conditional pass", use_cache=False,
        )

    def prepare_instruction(self, instruction):
        prompt = f"<system>{SYSTEM}</system><user>{instruction}</user><answer>"
        return self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

    @torch.no_grad()
    def prepare_understanding(self, image_path, question, seed=42):
        setup_seed(seed)
        image = preprocess_image(image_path, target_size=(self.resolution, self.resolution))
        # The VQ helper already inserts the image markers and one separator per row.
        visual = encode_img_with_breaks(image, self.vq)
        text = self.tokenizer(generate_multimodal_understanding_prompt(question)).input_ids
        ids = text[:-1] + visual + text[-1:] + [TOKENS["answer_start"]]
        return torch.tensor([ids], device=self.device)

    @torch.no_grad()
    def answer(self, input_ids, max_new_tokens=128, steps=128, block_length=32, seed=42):
        setup_seed(seed)
        blocks, remainder = divmod(max_new_tokens, block_length)
        if remainder or not 0 < steps <= max_new_tokens or steps % blocks:
            raise ValueError("Use whole answer blocks with equal steps per block.")
        suffix = [TOKENS["mask_token"]] * max_new_tokens + [TOKENS["answer_end"]]
        ids = torch.cat([input_ids, input_ids.new_tensor([suffix])], dim=1)
        start = input_ids.size(1)

        # Fixed-length low-confidence remasking, as in the upstream VLMEvalKit evaluator.
        for offset in range(start, start + max_new_tokens, block_length):
            block = ids[0, offset:offset + block_length]
            masked = block.eq(TOKENS["mask_token"]).unsqueeze(0)
            counts = get_num_transfer_tokens(masked, steps // blocks)
            for count in counts[0].tolist():
                logits = self.model(ids, infer=True).logits[0, offset:offset + block_length]
                tokens = logits.argmax(dim=-1)
                confidence = logits.double().softmax(-1).gather(1, tokens[:, None]).squeeze(1)
                confidence.masked_fill_(block.ne(TOKENS["mask_token"]), -torch.inf)
                selected = confidence.topk(count).indices
                block[selected] = tokens[selected]
        return self.tokenizer.decode(ids[0, start:-1], skip_special_tokens=True)

    def prepare_generation(self, prompt):
        text, uncond = generate_text_to_image_prompt(prompt)
        prefix = self.tokenizer(text).input_ids
        length, newline, height, width = calculate_vq_params(self.resolution, self.resolution)
        masked = add_break_line([TOKENS["mask_token"]] * length, height, width, TOKENS["newline_token"])
        image = [TOKENS["answer_start"], TOKENS["boi"]] + masked + [TOKENS["eoi"], TOKENS["answer_end"]]
        return dict(
            prompt=torch.tensor([prefix + image], device=self.device),
            uncon_ids=torch.tensor([self.tokenizer(uncond).input_ids], device=self.device),
            seq_len=length, newline_every=newline, code_start=len(prefix) + 2,
        )

    @torch.no_grad()
    def generate_codes(self, inputs, steps=64, guidance=4.0, seed=42, temperature=1.0):
        setup_seed(seed)
        inputs = dict(inputs, prompt=inputs["prompt"].clone())
        # The explicit offset skips the sampler's extra vocabulary probe.
        return generate_image(
            self.model, **inputs, timesteps=steps, cfg_scale=guidance, temperature=temperature,
            text_vocab_size=TOKENS["image_token_offset"], use_cache=False,
        )

    @torch.no_grad()
    def decode(self, codes):
        return decode_vq_to_image(
            codes, save_path=None, vae_ckpt=MODEL_ID, image_height=self.resolution,
            image_width=self.resolution, vqvae=self.vq,
        )

    def generate(self, prompt, steps=64, guidance=4.0, seed=42, temperature=1.0):
        inputs = self.prepare_generation(prompt)
        return self.decode(self.generate_codes(inputs, steps, guidance, seed, temperature))

    def alignment(self, input_ids):
        ids = input_ids.tolist()
        user, end_user = self.tokenizer.convert_tokens_to_ids(["<user>", "</user>"])
        start, end = ids.index(user) + 1, ids.index(end_user)
        answer = ids.index(TOKENS["answer_start"]) + 1
        visual = []
        response = [answer, len(ids) - 1] if answer < len(ids) else None
        if TOKENS["boi"] in ids[:answer + 1]:
            begin = ids.index(TOKENS["boi"])
            end = min(end, begin)
            visual = range(begin + 1, ids.index(TOKENS["eoi"]))
            if begin == answer:
                response = None
        return dict(
            prompt_text_positions=list(range(start, end)),
            visual_positions=[i for i in visual if ids[i] != TOKENS["newline_token"]],
            response_span=response,
            mask_positions=[i for i, token in enumerate(ids) if token == TOKENS["mask_token"]],
            span_convention="zero-based, end-exclusive",
        )
