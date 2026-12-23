"""Install a verified Branch A gallery and model into this demo."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.branch_a_artifacts import INDEX_FILES, MODEL_FILES, load_gallery
from visfit.config import BRANCH_A_INDEX_DIR, BRANCH_A_MODEL_DIR, DATA_DIR


def install(artifact_source: Path, model_source: Path):
    return install_bundle(
        artifact_source, model_source, INDEX_FILES, MODEL_FILES,
        BRANCH_A_INDEX_DIR, BRANCH_A_MODEL_DIR, load_gallery,
    )


def install_bundle(artifact_source, model_source, index_files, model_files,
                   index_dir, model_dir, validate):
    with TemporaryDirectory(prefix=".search-install-", dir=DATA_DIR) as temp:
        stage = Path(temp)
        index_stage, model_stage = stage / "index", stage / "model"
        index_stage.mkdir()
        model_stage.mkdir()
        for name in (*index_files, "metadata.json"):
            shutil.copyfile(artifact_source / name, index_stage / name)
        for name in model_files:
            target = model_stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model_source / name, target)

        _, ids, _ = validate(index_stage, model_stage, DATA_DIR, deep=True)
        directories = {index_dir, *((model_dir / name).parent for name in model_files)}
        for directory in directories:
            if directory.resolve() != directory:
                raise ValueError(f"Destination must be inside the demo: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
        for name in model_files:
            os.replace(model_stage / name, model_dir / name)
        for name in index_files:
            os.replace(index_stage / name, index_dir / name)
        # Publish the manifest last. Runtime verifies every persisted file against it.
        os.replace(index_stage / "metadata.json", index_dir / "metadata.json")
    print(f"Installed bundle for {len(ids)} images.")
    print(f"Index: {index_dir}")
    print(f"Model: {model_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        install(args.artifacts_dir, args.model_dir)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        parser.exit(1, f"Cannot install Branch A: {exc}\n")


if __name__ == "__main__":
    main()
