"""Verify and install the Branch C handoff and pinned local Fashion-CLIP snapshot."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.branch_c import OutfitService
from visfit.branch_c.encoder import FILES_SHA256, verify_encoder_file
from visfit.config import BRANCH_C_GALLERY_DIR, BRANCH_C_MODEL_DIR, PROJECT_ROOT


def install(package: Path, encoder_dir: Path):
    assets = package / "assets"
    destinations = (BRANCH_C_GALLERY_DIR, BRANCH_C_MODEL_DIR)
    for destination in destinations:
        if destination.resolve() != destination:
            raise ValueError(f"Destination must be inside the demo: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".branch-c-install-", dir=PROJECT_ROOT) as temp:
        stage = Path(temp)
        gallery, model = stage / "gallery", stage / "model"
        encoder = model / "fashion_clip"
        encoder.mkdir(parents=True)
        shutil.copytree(assets / "gallery", gallery, ignore=shutil.ignore_patterns(".DS_Store"))
        shutil.copytree(assets / "checkpoints", model / "checkpoints")
        for name in FILES_SHA256:
            shutil.copyfile(encoder_dir / name, encoder / name)
            verify_encoder_file(encoder / name)
        service = OutfitService(model, gallery_dir=gallery)
        if service.recommender.errors:
            raise ValueError(str(service.recommender.errors))

        backups = {}
        published = []
        try:
            for source, destination in zip((gallery, model), destinations):
                if destination.exists():
                    backups[destination] = destination.replace(stage / f"previous-{source.name}")
                source.replace(destination)
                published.append((source, destination))
        except OSError:
            for source, destination in reversed(published):
                destination.replace(source)
            for destination, backup in backups.items():
                backup.replace(destination)
            raise
        return len(service.catalog.items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = install(args.package_dir, args.encoder_dir)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot install Branch C: {exc}\n")
    print(f"Installed Branch C with {count} verified images.")


if __name__ == "__main__":
    main()
