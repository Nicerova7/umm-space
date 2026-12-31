"""Small bridge to the original Show-o/show-o2 implementation.

Sequence construction follows upstream inference_mmu.py and inference_t2i.py.
The upstream code remains in a separate, pinned checkout.
"""
from functools import lru_cache

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torchvision import transforms
from transformers import AutoFeatureExtractor

from models import Showo2Qwen2_5, WanVAE, omni_attn_mask_naive
from models.misc import get_text_tokenizer, prepare_gen_input
import transport

UPSTREAM_REVISION = "45a5a2de01d1ebd10cd5864d29310a76476cdf23"
MODEL_ID = "showlab/show-o2-1.5B"
MODEL_REVISION = "07ec16589d4fc5422a74dddbbc4b2cd11e551039"
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
VAE_REVISION = "b62153b54fce61f5908de23f6d8715e147de0daf"
SAFETY_CHECKER_ID = "CompVis/stable-diffusion-safety-checker"
SAFETY_CHECKER_REVISION = "cb41f3a270d63d454d385fc2e4f571c487c253c5"


@lru_cache(maxsize=1)
def _load_safety_checker():
    processor = AutoFeatureExtractor.from_pretrained(SAFETY_CHECKER_ID, revision=SAFETY_CHECKER_REVISION)
    checker = StableDiffusionSafetyChecker.from_pretrained(
        SAFETY_CHECKER_ID, revision=SAFETY_CHECKER_REVISION,
    ).eval()
    return processor, checker


class ShowO2Adapter:
    def __init__(self, vae_path=None):
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime in Colab before loading Show-o2.")
        self.device = torch.device("cuda")
        # Use FP32 weights on GPUs without BF16 support.
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        self.autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.transport = transport
        self.prepare_gen_input = prepare_gen_input
        self.mask = omni_attn_mask_naive
        qwen_path = snapshot_download(
            "Qwen/Qwen2.5-1.5B-Instruct", revision=QWEN_REVISION,
            allow_patterns=["*.json", "merges.txt", "model.safetensors"],
        )
        siglip_path = snapshot_download(
            "google/siglip-so400m-patch14-384", revision=SIGLIP_REVISION,
            allow_patterns=["config.json", "model.safetensors"],
        )
        self.tokenizer, self.token_ids = get_text_tokenizer(
            qwen_path, return_showo_token_ids=True, llm_name="qwen2_5",
        )
        self.model = Showo2Qwen2_5.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=False,
            llm_model_path=qwen_path, clip_pretrained_model_path=siglip_path,
        ).to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self._t2i_use_cache = self.model.showo.config.use_cache
        self.model.showo.config.use_cache = False
        if self.model.config.image_latent_height != 27 or not self.model.config.add_time_embeds:
            raise ValueError("This adapter expects the original 432x432 checkpoint with time embeddings.")
        if vae_path is None:
            vae_path = hf_hub_download("Wan-AI/Wan2.1-T2V-14B", "Wan2.1_VAE.pth", revision=VAE_REVISION)
        self.vae = WanVAE(vae_pth=str(vae_path), dtype=self.dtype, device=self.device)
        self.layers = self.model.showo.model.layers

    def autocast(self):
        return torch.autocast("cuda", dtype=self.autocast_dtype)

    @torch.no_grad()
    def prepare_understanding(self, image_path, question):
        """Return embeddings, additive attention mask, and sequence alignment.

        Match upstream's shortest-side resize, 432 center crop, and [-1, 1]
        normalization. Objects outside the center crop will not be visible.
        """
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        transform = transforms.Compose([
            transforms.Resize(432, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((432, 432)), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        pixels = transform(image).unsqueeze(0).to(self.device)
        with self.autocast():
            latents = self.vae.sample(pixels.unsqueeze(2)).squeeze(2).to(self.dtype)
            semantic = self.model.image_embedder_und(latents)
            semantic = semantic + self.model.position_embedding(self.model.image_position_ids)
            semantic = self.model.und_trans(semantic)["last_hidden_state"]
            generative = self.model.image_embedder_gen(latents)
            visual = self.model.fusion_proj(torch.cat([semantic, generative], dim=-1))
            encode = lambda text: self.tokenizer(text, add_special_tokens=False)["input_ids"]
            a = ([self.token_ids["bos_id"]]
                 + encode("system\nYou are a helpful assistant.<|im_end|>")
                 + encode("\n<|im_start|>user\n"))
            b = ([self.token_ids["boi_id"], self.token_ids["eoi_id"]]
                 + encode(question) + encode("\n<|im_start|>assistant\n"))
            embed = self.model.showo.model.embed_tokens
            text_a = embed(torch.tensor([a], device=self.device))
            text_b = embed(torch.tensor([b], device=self.device))
            time = self.model.time_embed(torch.tensor([[1.0]], device=self.device), text_a.dtype)
            if hasattr(self.model, "time_embed_proj"):
                time = self.model.time_embed_proj(time)
            embeddings = torch.cat([text_a, text_b[:, :1], time, visual, text_b[:, 1:]], dim=1)
        # Preserve the upstream modality offset exactly (see inference_mmu.py).
        positions = torch.tensor([[[len(a) + 2, visual.shape[1] + 1]]], device=self.device)
        mask = self.mask(1, embeddings.shape[1], positions, self.device, inverted=True).to(self.dtype)
        alignment = {
            "sequence_length": embeddings.shape[1],
            "time_position": len(a) + 1,
            "image_span": [len(a) + 2, len(a) + 2 + visual.shape[1]],
            "modality_positions": positions.cpu().tolist(),
            "token_ids": a + [b[0], -1] + [-1] * visual.shape[1] + b[1:],
            "span_convention": "zero-based, end-exclusive; -1 denotes non-text embedding",
        }
        return embeddings.detach(), mask, alignment

    def forward_understanding(self, embeddings, attention_mask, activation_gradients=False):
        """Differentiable prefill for later experiments; parameters remain frozen.

        Caller chooses a scalar objective from the returned logits and calls
        backward(). Use Capture(..., keep_graph=True) to retain layer gradients.
        """
        with torch.set_grad_enabled(activation_gradients), self.autocast():
            inputs = embeddings.detach().requires_grad_(activation_gradients)
            return self.model.showo(
                inputs_embeds=inputs, attention_mask=attention_mask,
                output_hidden_states=False, use_cache=False,
            )

    @torch.no_grad()
    def answer(self, embeddings, attention_mask, max_new_tokens=128):
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        with self.autocast():
            tokens = self.model.mmu_generate(
                input_embeds=embeddings, attention_mask=attention_mask,
                top_k=1, max_new_tokens=max_new_tokens, eos_token=self.tokenizer.eos_token_id,
            )
        ids = torch.stack(tokens).reshape(-1).cpu().tolist()
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    @torch.no_grad()
    def generate(self, prompt, steps=50, guidance=5.0, seed=42):
        if steps < 2 or guidance < 0:
            raise ValueError("steps must be >= 2 and guidance must be >= 0")
        torch.manual_seed(seed)
        ids = self.token_ids
        tokens, null_tokens, positions, null_positions = self.prepare_gen_input(
            [prompt], self.tokenizer, 730, ids["bos_id"], ids["eos_id"],
            ids["boi_id"], ids["eoi_id"], self.tokenizer.pad_token_id,
            ids["img_pad_id"], 290, self.device,
        )
        noise = torch.randn((1, 16, 54, 54), device="cpu", dtype=torch.float32)
        noise = noise.to(torch.bfloat16).to(self.device)
        if guidance > 0:
            noise = torch.cat([noise, noise])
            tokens = torch.cat([tokens, null_tokens])
            positions = torch.cat([positions, null_positions])
        mask = self.mask(tokens.shape[0], 1024, positions, self.device).to(self.dtype)
        transport = self.transport.create_transport(
            path_type="Linear", prediction="velocity", loss_weight=None,
            train_eps=None, sample_eps=None, snr_type="lognorm", do_shift=True, seq_len=730,
        )
        sample = self.transport.Sampler(transport).sample_ode(
            sampling_method="euler", num_steps=steps, atol=1e-6, rtol=1e-3,
            reverse=False, time_shifting_factor=3.0,
        )
        # Use the checkpoint's cache setting for T2I and restore it after sampling.
        config = self.model.showo.config
        previous_use_cache = config.use_cache
        config.use_cache = self._t2i_use_cache
        try:
            latents = sample(
                noise, self.model.t2i_generate, text_tokens=tokens, attention_mask=mask,
                modality_positions=positions, output_hidden_states=True,
                max_seq_len=1024, guidance_scale=guidance,
            )[-1][:1]
        finally:
            config.use_cache = previous_use_cache

        pixels = self.vae.batch_decode(latents.unsqueeze(2)).squeeze(2)
        # Match upstream denorm: scale in FP32 and truncate during the uint8 cast.
        pixels = ((pixels + 1.0) / 2.0).clamp(0.0, 1.0).to(torch.float32)
        images = (pixels * 255.0).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        processor, checker = _load_safety_checker()
        inputs = processor(images=[Image.fromarray(images[0])], return_tensors="pt")
        checked_images, flags = checker(images=images, clip_input=inputs["pixel_values"])
        image = Image.fromarray(checked_images[0])
        image.info["has_nsfw_concept"] = bool(flags[0])
        return image
