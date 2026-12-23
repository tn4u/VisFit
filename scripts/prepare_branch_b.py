"""Build a portable Branch B bundle and audit the benchmark gallery against catalog pixels."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import faiss
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from transformers import CLIPConfig

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.branch_a_artifacts import COUNT, DIMENSION, INDEX_FILES, MODEL_ID, REVISION, read_catalog, sha256, verify_hashes
from visfit.branch_b_artifacts import (
    ADAPTER_SHA256, BUNDLE_MODEL_FILES, FULLTRAIN_HASHES, TEXT_CHECKPOINT_SHA256,
    load_gallery, validate_recipe,
)
from visfit.branch_b_model import BranchBEncoder
from visfit.catalog import GALLERY_CATEGORIES
from visfit.config import DATA_DIR, MAX_DESCRIPTION


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_model(snapshot, fulltrain, model_dir):
    if snapshot.name != REVISION:
        raise ValueError(f"Expected snapshot revision {REVISION}")
    verify_hashes(fulltrain, tuple(FULLTRAIN_HASHES), FULLTRAIN_HASHES)
    last = fulltrain / "text_encoder/text_last.pt"
    if sha256(last) != TEXT_CHECKPOINT_SHA256:
        raise ValueError("Unexpected text_last.pt checksum")
    recipe = json.loads((fulltrain / "recipe.json").read_bytes())
    validate_recipe(recipe)
    state = torch.load(last, map_location="cpu", weights_only=True)
    if state["recipe"] != recipe or state["epoch"] != 10:
        raise ValueError("Wrong source text recipe or epoch")
    tensors = state["model_state_dict"]
    source = fulltrain / "text_encoder/backbone/model.safetensors"
    with safe_open(source, framework="pt", device="cpu") as exported:
        keys = {f"text_model.{key.removeprefix('encoder.')}": key
                for key in tensors if key.startswith("encoder.")}
        if set(keys) != set(exported.keys()) or not all(
            torch.equal(exported.get_tensor(key), tensors[source_key]) for key, source_key in keys.items()
        ):
            raise ValueError("Exported text backbone does not match text_last.pt")
    del state, tensors
    for name in BUNDLE_MODEL_FILES:
        if not name.startswith("vision/"):
            target = model_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fulltrain / name, target)

    vision_dir = model_dir / "vision"
    vision_dir.mkdir()
    clip = CLIPConfig.from_pretrained(snapshot, local_files_only=True)
    clip.vision_config.projection_dim = clip.projection_dim
    clip.vision_config.save_pretrained(vision_dir)
    shutil.copyfile(snapshot / "preprocessor_config.json", vision_dir / "preprocessor_config.json")
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as source:
        vision = {key: source.get_tensor(key) for key in source.keys()
                  if key.startswith("vision_model.") or key == "visual_projection.weight"}
        # The original snapshot serialized the deterministic position buffer.
        # The current CLIP implementation regenerates it and treats it as nonpersistent.
        positions = vision.pop("vision_model.embeddings.position_ids", None)
        if positions is not None and not torch.equal(positions, torch.arange(50).reshape(1, 50)):
            raise ValueError("Unexpected Fashion-CLIP vision position IDs")
        adapter = torch.load(fulltrain / "adapter_final.pt", map_location="cpu", weights_only=True)
        if not torch.equal(adapter["model_state_dict"]["projection_weight"], source.get_tensor("text_projection.weight")):
            raise ValueError("Adapter projection differs from Fashion-CLIP")
    save_file(vision, vision_dir / "model.safetensors")
    return len(keys), len(vision)


def load_benchmark_gallery(official, paths):
    mapping = json.loads((official / "official_gallery_id2idx.json").read_bytes())
    if (set(mapping) != set(paths) or any(type(row) is not int for row in mapping.values())
            or sorted(mapping.values()) != list(range(COUNT))):
        raise ValueError("Official gallery mapping must cover each catalog row exactly once")
    ids = sorted(mapping, key=mapping.__getitem__)
    vectors = np.load(official / "official_gallery_embeds.npy", allow_pickle=False)
    if (vectors.shape != (COUNT, DIMENSION) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Invalid official gallery vectors")
    return ids, vectors


def gallery_examples(official, data_dir, generation):
    examples = []
    for category in GALLERY_CATEGORIES:
        name = f"split.{category}.val.json"
        local = json.loads((data_dir / "metadata" / generation / name).read_bytes())
        origin = json.loads((official / name).read_bytes())
        if set(local) != set(origin):
            raise ValueError(f"Mismatching official split: {category}")
        ids = set(local)
        for row in json.loads((official / f"cap.{category}.val.json").read_bytes()):
            captions = row["captions"]
            text = " and ".join(captions)
            if (row["candidate"] in ids and len(captions) == 2 and 20 <= len(text) <= MAX_DESCRIPTION
                    and all(len(caption.split()) >= 3 for caption in captions)
                    and not any("the same" in caption.lower() for caption in captions)):
                examples.append({"category": category, "reference_id": row["candidate"], "description": text})
                break
    if len(examples) != len(GALLERY_CATEGORIES):
        raise ValueError("Missing examples from the official captions")
    return examples


def validate_image(path, product_id):
    try:
        if path.resolve(strict=True) != path:
            raise ValueError("Image path traverses a link")
        with Image.open(path, formats=["JPEG"]) as image:
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid gallery image {product_id}: {exc}") from exc


def build(args):
    if args.output.exists() or args.batch_size < 1:
        raise ValueError("Choose a new --output directory and a positive --batch-size")
    data_dir = args.data_dir.resolve()
    generation, paths = read_catalog(data_dir, check_splits=True)
    ids, benchmark = load_benchmark_gallery(args.official_val, paths)
    examples = gallery_examples(args.official_val, data_dir, generation)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".branch-b-", dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        model_dir = stage / "model"
        text_keys, vision_keys = export_model(args.snapshot, args.fulltrain, model_dir)
        encoder = BranchBEncoder(model_dir, args.device)
        regenerated = np.empty_like(benchmark)
        start = time.monotonic()
        print(f"Auditing {COUNT} gallery rows on {encoder.device}; text/vision strict keys: {text_keys}/{vision_keys}", flush=True)
        for offset in range(0, COUNT, args.batch_size):
            batch = ids[offset:offset + args.batch_size]
            images = [validate_image(data_dir / paths[i], i) for i in batch]
            regenerated[offset:offset + len(batch)] = encoder.vision.encode(images)
            end = offset + len(batch)
            if offset == 0 or end == COUNT or end % (args.batch_size * 30) == 0:
                print(f"{end}/{COUNT} images ({time.monotonic() - start:.1f}s)", flush=True)
        cosines = np.einsum("ij,ij->i", benchmark, regenerated)
        max_error = np.max(np.abs(benchmark - regenerated), axis=1)
        # Reuse the original audit tolerances, now checked against every mapped row.
        mismatches = (cosines < .9999) | (max_error > .003)
        vectors = regenerated if mismatches.any() else benchmark
        audit = {
            "rows": COUNT, "min_cosine": float(cosines.min()), "max_abs_error": float(max_error.max()),
            "outside_tolerance": int(mismatches.sum()),
            "worst_cosine_id": ids[int(cosines.argmin())],
            "min_cosine_threshold": .9999, "max_abs_error_threshold": .003,
            "gallery_source": "catalog_pixels" if mismatches.any() else "benchmark_official_gallery",
            "benchmark_embeds_sha256": sha256(args.official_val / "official_gallery_embeds.npy"),
            "benchmark_mapping_sha256": sha256(args.official_val / "official_gallery_id2idx.json"),
        }
        np.save(stage / "gallery_embeds.npy", vectors, allow_pickle=False)
        write_json(stage / "image_ids.json", ids)
        write_json(stage / "examples.json", examples)
        index = faiss.IndexFlatIP(DIMENSION)
        index.add(vectors)
        faiss.write_index(index, str(stage / "gallery.faiss"))
        metadata = {
            "schema_version": 1, "head": "residual_adapter_eos", "model_id": MODEL_ID,
            "revision": REVISION, "count": COUNT, "dimension": DIMENSION, "index_type": "IndexFlatIP",
            "catalog_generation": generation, "checkpoint_sha256": ADAPTER_SHA256,
            "text_checkpoint_sha256": TEXT_CHECKPOINT_SHA256, "gallery_audit": audit,
            "model_sha256": {name: sha256(model_dir / name) for name in BUNDLE_MODEL_FILES},
            "index_sha256": {name: sha256(stage / name) for name in (*INDEX_FILES, "examples.json")},
        }
        write_json(stage / "metadata.json", metadata)
        load_gallery(stage, model_dir, data_dir, deep=True)
        stage.rename(output)
        print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fulltrain", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--official-val", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
