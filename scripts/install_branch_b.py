"""Install the verified official-train Branch B model and gallery."""
import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from install_branch_a import install_bundle
from visfit.branch_a_artifacts import INDEX_FILES
from visfit.branch_b_artifacts import BUNDLE_MODEL_FILES, load_gallery
from visfit.config import BRANCH_B_INDEX_DIR, BRANCH_B_MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        install_bundle(
            args.artifacts_dir, args.model_dir, (*INDEX_FILES, "examples.json"),
            BUNDLE_MODEL_FILES, BRANCH_B_INDEX_DIR, BRANCH_B_MODEL_DIR, load_gallery,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        parser.exit(1, f"Cannot install Branch B: {exc}\n")


if __name__ == "__main__":
    main()
