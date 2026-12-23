"""Exact Fashion-CLIP image branch used to prepare Task C vectors."""

import hashlib
from pathlib import Path

import torch
from torch.nn.functional import normalize

MODEL = "patrickjohncyh/fashion-clip"
REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"
WEIGHTS_SHA256 = "7b2e2766a4372167f9db95876b897dcecfe1ca5963f2bf620b3a8393f3ad6366"
FILES_SHA256 = {
    "config.json": "79595b5c6be8867e3ba42c34b1e6b9a0f957e549c1e7f43b5c6945f4f6f59471",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "model.safetensors": "4977e3a54929eccf065ce449aeaf296f0e5cb6b28e8798c3c97d67cb2f6dafc9",
}
PROCESSOR = {
    "do_resize": True, "size": {"shortest_edge": 224}, "resample": 3,
    "do_center_crop": True, "crop_size": {"height": 224, "width": 224},
    "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711], "do_convert_rgb": True,
}


def verify_encoder_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path.name}. Chạy python -m visfit_taskc.fetch_encoder.")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != FILES_SHA256[path.name]:
        raise ValueError(f"SHA-256 của Fashion-CLIP không khớp: {path}")


class ImageEncoder:
    def __init__(self, model_dir: Path):
        from transformers import CLIPImageProcessorPil, CLIPModel

        for name in FILES_SHA256:
            verify_encoder_file(model_dir / name)
        self.model = CLIPModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).float().eval().requires_grad_(False)
        h = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            h.update(name.encode())
            h.update(str(tensor.dtype).encode())
            h.update(tensor.contiguous().numpy().tobytes())
        if h.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Trọng số Fashion-CLIP khác fingerprint trong notebook.")
        self.processor = CLIPImageProcessorPil.from_pretrained(model_dir, local_files_only=True)
        config = self.processor.to_dict()
        for key, value in PROCESSOR.items():
            actual = config.get(key)
            if isinstance(actual, tuple):
                actual = list(actual)
            if actual != value:
                raise ValueError(f"Cấu hình tiền xử lý Fashion-CLIP sai ở {key}.")

    @torch.inference_mode()
    def encode(self, images):
        pixels = self.processor(images=[image.convert("RGB") for image in images],
                                return_tensors="pt")["pixel_values"].float()
        if pixels.shape != (len(images), 3, 224, 224) or not torch.isfinite(pixels).all():
            raise ValueError("Tensor ảnh đầu vào sai kích thước hoặc có giá trị không hữu hạn.")
        pooled = self.model.vision_model(pixel_values=pixels).pooler_output
        vectors = normalize(self.model.visual_projection(pooled), dim=-1)
        if not torch.isfinite(vectors).all() or vectors.shape != (len(images), 512):
            raise ValueError("Fashion-CLIP trả về vector không hợp lệ.")
        return vectors
