"""Files and provenance for the fixed official-train Branch B model."""
import json
from pathlib import Path

from visfit.branch_a_artifacts import COUNT, DIMENSION, MODEL_FILES, MODEL_ID, REVISION, load_index, verify_hashes
from visfit.catalog import GALLERY_CATEGORIES, valid_product_id
from visfit.config import MAX_DESCRIPTION

TRAINING = {"seed": 42, "text_epochs": 10, "adapter_epochs": 9, "official_train_rows": 18000}
ADAPTER_SHA256 = "f1484766f2d758c743a62d6b58faa27a3abd9d5557ba1f3d8639be95c37233bd"
TEXT_CHECKPOINT_SHA256 = "fd0f718b3fb9c2ccb3501dd006e25f33f90018372f3b9da6596a051d450156df"
FULLTRAIN_HASHES = {
    "adapter_final.pt": ADAPTER_SHA256,
    "recipe.json": "9e94be00f67e73a3165d7bc5bb088e0b4343c42c1bb04c851ab30c17071e3615",
    "text_encoder/backbone/config.json": "691bd9e08f7965e6d763a33a070db06367c4098ec2e9913c6ba1cfe9f62e8940",
    "text_encoder/backbone/model.safetensors": "a0aa4bf021a7957338abe4c8f0f678b8314ea27106a4f8c5e6b393c8f50b846c",
    "text_encoder/tokenizer/tokenizer_config.json": "4b4a0f51e659aff42509717059e6bb48b40e138fbabdd70581752b35ba90a375",
    "text_encoder/tokenizer/tokenizer.json": "d656a0f8bc9d30a93ea9f2858ebf4f076b1ff914b8e79290ed9687721e7ac74a",
}
BUNDLE_MODEL_FILES = (
    "recipe.json", "adapter_final.pt", *(f"vision/{name}" for name in MODEL_FILES),
    "text_encoder/backbone/config.json", "text_encoder/backbone/model.safetensors",
    "text_encoder/tokenizer/tokenizer_config.json", "text_encoder/tokenizer/tokenizer.json",
)


def validate_recipe(recipe):
    if any(recipe.get(key) != value for key, value in TRAINING.items()):
        raise ValueError("Branch B requires the official-train seed 42, text 10 / adapter 9 run")
    if (recipe["adapter_recipe"]["width"], recipe["adapter_recipe"]["heads"]) != (128, 4):
        raise ValueError("Unexpected ResidualAdapter architecture")


def load_gallery(index_dir: Path, model_dir: Path, data_dir: Path, *, deep: bool = False):
    metadata = json.loads((index_dir / "metadata.json").read_bytes())
    expected = {
        "schema_version": 1, "model_id": MODEL_ID, "revision": REVISION, "count": COUNT,
        "dimension": DIMENSION, "index_type": "IndexFlatIP", "head": "residual_adapter_eos",
        "checkpoint_sha256": ADAPTER_SHA256, "text_checkpoint_sha256": TEXT_CHECKPOINT_SHA256,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Metadata Branch B không khớp bộ official-train đã chốt")
    hashes = metadata["model_sha256"]
    if any(hashes.get(path) != sha for path, sha in FULLTRAIN_HASHES.items()):
        raise ValueError("Sai model hoặc tokenizer Branch B official-train")
    verify_hashes(model_dir, BUNDLE_MODEL_FILES, hashes)
    verify_hashes(index_dir, ("examples.json",), metadata["index_sha256"])
    ids, index = load_index(index_dir, data_dir, metadata, deep=deep)
    return metadata, ids, index


def read_examples(index_dir: Path):
    """A missing bundle must not prevent the search page from loading."""
    try:
        examples = json.loads((index_dir / "examples.json").read_bytes())
        return {
            row["category"]: row for row in examples
            if row["category"] in GALLERY_CATEGORIES and valid_product_id(row["reference_id"])
            and isinstance(row["description"], str) and 0 < len(row["description"]) <= MAX_DESCRIPTION
        }
    except (OSError, ValueError, TypeError, KeyError):
        return {}
