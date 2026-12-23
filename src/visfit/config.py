"""Portable paths: never depend on the shell's working directory."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = PROJECT_ROOT / "data" / "demo"
INDEXES_DIR = PROJECT_ROOT / "indexes" / "fashioniq"
MODELS_DIR = PROJECT_ROOT / "models"
BRANCH_A_INDEX_DIR = INDEXES_DIR / "branch_a"
BRANCH_A_MODEL_DIR = MODELS_DIR / "branch_a"
BRANCH_B_INDEX_DIR = INDEXES_DIR / "branch_b"
BRANCH_B_MODEL_DIR = MODELS_DIR / "branch_b"
BRANCH_C_GALLERY_DIR = DATA_DIR / "branch_c"
BRANCH_C_VALIDATION_GALLERY_DIR = DATA_DIR / "branch_c_validation"
BRANCH_C_MODEL_DIR = MODELS_DIR / "branch_c"
MAX_DESCRIPTION = 500

CATEGORIES = {"all": "Tất cả", "dress": "Váy", "shirt": "Áo sơ mi", "toptee": "Áo thun"}
