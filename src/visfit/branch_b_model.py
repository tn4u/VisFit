"""Inference-only E2 + Residual Adapter EOS for the official-train refit."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTextConfig, CLIPTextModel

from visfit.branch_a_model import BranchAEncoder
from visfit.branch_b_artifacts import TEXT_CHECKPOINT_SHA256, validate_recipe

TEXT_LENGTH = 77
ADAPTER_PARAMETERS = 446_978


def unit(vector):
    if not bool(torch.isfinite(vector).all()) or not bool((vector.float().norm(dim=-1) > 1e-8).all()):
        raise ValueError("Invalid retrieval vector")
    return F.normalize(vector.float(), dim=-1)


class ResidualAdapter(nn.Module):
    def __init__(self, projection_weight):
        super().__init__()
        self.register_buffer("projection_weight", projection_weight.detach().clone())
        self.text_norm = nn.LayerNorm(512)
        self.text_down = nn.Linear(512, 128)
        self.reference_norm = nn.LayerNorm(768)
        self.reference_down = nn.Linear(768, 128)
        self.cross_attention = nn.MultiheadAttention(128, 4, dropout=0., batch_first=True)
        self.ri_mlp = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 512))
        self.ta_mlp = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 512))
        self.gate_ri = nn.Parameter(torch.zeros(()))
        self.gate_ta = nn.Parameter(torch.zeros(()))

    def encode_query(self, patches, pooled, text, mask):
        # The full-train benchmark selects the last non-padding position.
        eos = mask.sum(-1).long() - 1
        valid = mask.unsqueeze(-1).to(text.dtype)
        text_norm = self.text_norm(text)
        query = self.text_down(text_norm)
        keys = self.reference_down(self.reference_norm(patches))
        ri = self.ri_mlp(self.cross_attention(query, keys, keys, need_weights=False)[0]) * valid
        ta = self.ta_mlp(text_norm) * valid
        enhanced = (text + self.gate_ri.tanh() * ri + self.gate_ta.tanh() * ta) * valid
        rows = torch.arange(len(eos), device=eos.device)
        projected = unit(F.linear(enhanced[rows, eos], self.projection_weight))
        return unit(projected + unit(pooled))


class BranchBEncoder:
    def __init__(self, directory: Path, device: str = "auto"):
        self.vision = BranchAEncoder(directory / "vision", device)
        self.device = self.vision.device
        config = CLIPTextConfig.from_pretrained(directory / "text_encoder/backbone", local_files_only=True)
        if (config.hidden_size, config.max_position_embeddings, config.num_hidden_layers) != (512, 77, 12):
            raise ValueError("Unexpected full-train text backbone architecture")
        text = CLIPTextModel(config)
        saved = load_file(directory / "text_encoder/backbone/model.safetensors")
        text.load_state_dict({key.removeprefix("text_model."): value for key, value in saved.items()}, strict=True)
        self.text = text.float().to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "text_encoder/tokenizer", local_files_only=True)
        if self.tokenizer.padding_side != "right" or self.tokenizer.pad_token_id != self.tokenizer.eos_token_id:
            raise ValueError("Expected CLIP tokenizer with right EOS padding")

        recipe = json.loads((directory / "recipe.json").read_bytes())
        validate_recipe(recipe)
        payload = torch.load(directory / "adapter_final.pt", map_location="cpu", weights_only=True)
        if (payload["recipe"] != recipe or payload["epoch"] != 9
                or payload["text_checkpoint_sha256"] != TEXT_CHECKPOINT_SHA256):
            raise ValueError("Adapter and text checkpoint provenance do not match")
        state = payload["model_state_dict"]
        projection = state["projection_weight"]
        if projection.shape != (512, 512) or not torch.isfinite(projection).all():
            raise ValueError("Invalid frozen adapter projection")
        adapter = ResidualAdapter(projection)
        adapter.load_state_dict(state, strict=True)
        if sum(p.numel() for p in adapter.parameters()) != ADAPTER_PARAMETERS:
            raise ValueError("Unexpected ResidualAdapter parameter count")
        self.adapter = adapter.float().to(self.device).eval()

    def tokenize(self, descriptions):
        return self.tokenizer(
            descriptions, padding="max_length", max_length=TEXT_LENGTH,
            truncation=True, return_tensors="pt",
        )

    @torch.inference_mode()
    def image_features(self, images):
        pixels = self.vision.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        # CLIP's last_hidden_state includes the CLS token. The source adapter attends to all 50 tokens.
        vision = self.vision.model.vision_model(pixel_values=pixels)
        return vision.last_hidden_state, unit(self.vision.model.visual_projection(vision.pooler_output))

    @torch.inference_mode()
    def encode(self, images, descriptions) -> np.ndarray:
        tokens = self.tokenize(descriptions).to(self.device)
        text = self.text(**tokens).last_hidden_state
        patches, pooled = self.image_features(images)
        values = self.adapter.encode_query(patches, pooled, text, tokens["attention_mask"])
        return values.cpu().numpy()
