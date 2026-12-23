"""Compare demo Branch B to fixed official-train benchmark queries and direct cosine."""
import argparse
import ast
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.branch_a_artifacts import ranked_matches, read_catalog, sha256
from visfit.branch_b_artifacts import load_gallery, read_examples
from visfit.branch_b_model import ADAPTER_PARAMETERS, BranchBEncoder
from visfit.config import BRANCH_B_INDEX_DIR, BRANCH_B_MODEL_DIR, DATA_DIR


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original_adapter(notebook, model_dir):
    recipe = json.loads((model_dir / "recipe.json").read_bytes())
    require(sha256(notebook) == recipe["source_adapter_notebook_sha256"], "Wrong source adapter notebook")
    cells = json.loads(notebook.read_bytes())["cells"]
    source = next("".join(cell["source"]) for cell in cells
                  if "class ResidualAdapter(" in "".join(cell["source"]))
    definitions = [node for node in ast.parse(source).body
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name in ("unit", "ResidualAdapter")]
    scope = {"torch": torch, "nn": nn, "F": F, "require": require}
    # Only two source definitions are evaluated, in this standalone verification tool.
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(notebook), "exec"), scope)
    state = torch.load(model_dir / "adapter_final.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    adapter = scope["ResidualAdapter"](state["projection_weight"], width=128, heads=4)
    adapter.load_state_dict(state, strict=True)
    return adapter.eval()


def max_difference(a, b):
    return float(np.max(np.abs(a - b)))


def compare_rank(index, ids, vectors, query, reference):
    direct = vectors @ query[0]
    id_to_row = {product_id: i for i, product_id in enumerate(ids)}
    direct[id_to_row[reference]] = -np.inf
    direct_top = sorted(direct, reverse=True)[:20]
    ranked = ranked_matches(index, ids, query, 20, reference)
    require(len(ranked) == 20 and all(name != reference for name, _ in ranked), "Failed self exclusion")
    scores = np.array([score for _, score in ranked])
    require(np.all(scores[:-1] >= scores[1:]), "FAISS did not return decreasing scores")
    require(np.allclose(scores, direct_top, atol=2e-6, rtol=0), "Direct top-20 differs")
    error = max_difference(scores, np.array([direct[id_to_row[name]] for name, _ in ranked]))
    require(error <= 2e-6, "FAISS ID/score mapping differs from cosine")
    return error


@torch.inference_mode()
def verify(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, ids, index = load_gallery(args.index_dir, args.model_dir, args.data_dir, deep=True)
    _, paths = read_catalog(args.data_dir)
    model = BranchBEncoder(args.model_dir, args.device)
    original = original_adapter(args.adapter_notebook, args.model_dir).to(model.device)
    reference_tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_source, local_files_only=True)
    with args.master.open(encoding="utf-8-sig", newline="") as file:
        master = list(csv.DictReader(file))
    with (args.official_val / "official_query_rows.csv").open(encoding="utf-8-sig", newline="") as file:
        official = list(csv.DictReader(file))
    selected = {0, 500, 2017, 2517, 4055, 4555}
    for example in read_examples(args.index_dir).values():
        matched = [i for i, r in enumerate(official) if r["category"] == example["category"]
                   and r["reference"] == example["reference_id"]
                   and master[int(r["row"])]["modification_text"] == example["description"]]
        require(bool(matched), f"Example differs from the E2 master text: {example['reference_id']}")
        selected.add(matched[0])

    hidden = np.load(args.fulltrain / "fashionclip_text_fulltrain_hidden_states.npy", mmap_mode="r")
    masks = np.load(args.fulltrain / "fashionclip_text_fulltrain_attention_masks.npy", mmap_mode="r")
    expected_query = np.load(args.fulltrain / "official_query_embeds.npy", mmap_mode="r")
    ref_hidden = np.load(args.image_features / "reference_image_hidden_states.npy", mmap_mode="r")
    ref_rows = json.loads((args.image_features / "reference_id2idx.json").read_bytes())
    vectors = np.load(args.index_dir / "gallery_embeds.npy")
    vision = model.vision.model
    report = []
    for position in sorted(selected):
        entry = official[position]
        row = int(entry["row"])
        ref = entry["reference"]
        text = master[row]["modification_text"]
        require(master[row]["reference_image_id"] == ref, "Reference row mismatch")
        tokens = model.tokenize([text])
        original_tokens = reference_tokenizer(
            [text], padding="max_length", max_length=77, truncation=True, return_tensors="pt",
        )
        require(all(torch.equal(tokens[key], original_tokens[key])
                    for key in ("input_ids", "attention_mask")), "Tokenizer mismatch")
        require(np.array_equal(tokens["attention_mask"][0].numpy(), masks[row]), "Cached mask mismatch")
        tokens = tokens.to(model.device)
        text_hidden = model.text(**tokens).last_hidden_state
        cached_text = torch.tensor(hidden[row:row + 1], device=model.device)
        mask = tokens["attention_mask"]
        eos = mask.sum(-1).long() - 1
        require(int(tokens["input_ids"][0, eos].item()) == model.tokenizer.eos_token_id, "Wrong EOS")
        cached_patches = torch.tensor(ref_hidden[ref_rows[ref]:ref_rows[ref] + 1], device=model.device)
        cached_pool = F.normalize(vision.visual_projection(vision.vision_model.post_layernorm(cached_patches[:, 0])),
                                  dim=-1)
        replay = original.encode_query({"tokens": cached_patches, "pooled": cached_pool},
                                       cached_text, mask, eos).cpu().numpy()[0]
        with Image.open(args.data_dir / paths[ref]) as source:
            image = source.convert("RGB")
        with image:
            patches, pooled = model.image_features([image])
            from_original = original.encode_query({"tokens": patches, "pooled": pooled},
                                                  text_hidden, mask, eos).cpu().numpy()[0]
            query = model.encode([image], [text])
        live = query[0]
        metrics = {
            "id": ref, "category": entry["category"], "position": position,
            "text_hidden_max_abs": float((text_hidden - cached_text).abs().max()),
            "cached_replay_max_abs": max_difference(replay, expected_query[position]),
            "source_same_input_max_abs": max_difference(live, from_original),
            "live_vs_benchmark_max_abs": max_difference(live, expected_query[position]),
            "live_vs_benchmark_cosine": float(live @ expected_query[position]),
            "faiss_cosine_max_abs": compare_rank(index, ids, vectors, query, ref),
        }
        print(json.dumps(metrics), flush=True)
        require(np.isfinite(live).all() and abs(np.linalg.norm(live) - 1) < 1e-5, "Invalid query norm")
        require(metrics["text_hidden_max_abs"] <= 0.003, "Cached hidden-state comparison failed")
        require(metrics["cached_replay_max_abs"] <= 2e-5, "Source replay differs from benchmark")
        require(metrics["source_same_input_max_abs"] <= 2e-5, "Demo differs from source on same inputs")
        require(metrics["live_vs_benchmark_cosine"] >= 0.9999
                and metrics["live_vs_benchmark_max_abs"] <= 0.004, "Raw-image query differs from benchmark")
        report.append(metrics)
    print(f"Verified {len(report)} queries on {model.device}; {ADAPTER_PARAMETERS:,} adapter parameters.")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("master", "fulltrain", "official-val", "adapter-notebook", "image-features", "tokenizer-source"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=BRANCH_B_INDEX_DIR)
    parser.add_argument("--model-dir", type=Path, default=BRANCH_B_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--report", type=Path)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
