"""Local Fashion-CLIP vision encoder shared by gallery preparation and serving."""
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessorPil, CLIPVisionConfig, CLIPVisionModelWithProjection

from visfit.branch_a_artifacts import DIMENSION


class BranchAEncoder:
    def __init__(self, directory: Path, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.processor = CLIPImageProcessorPil.from_pretrained(directory, local_files_only=True)
        config = CLIPVisionConfig.from_pretrained(directory, local_files_only=True)
        if config.projection_dim != DIMENSION:
            raise ValueError("Branch A requires a 512D visual projection")
        model = CLIPVisionModelWithProjection(config)
        model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        self.model = model.float().to(self.device).eval()

    @torch.inference_mode()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        projected = self.model(pixel_values=pixels.to(self.device)).image_embeds
        return F.normalize(projected.float(), dim=-1).cpu().numpy()
